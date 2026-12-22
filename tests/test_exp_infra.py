import json
import subprocess
import threading
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose
from sklearn.metrics import f1_score
from exp_infra import (
    BatchedTorchLR,
    BatchedTorchMLP,
    BlindPoolAccessError,
    CaShCache,
    CompiledCoalitionBank,
    CostLedger,
    GuardedDataset,
    MaskProber,
    MultiGPUDispatcher,
    PredictionBank,
    SharedMemoryArena,
    calibrated_f1,
    configure_single_thread_blas,
    guarded_market,
    hard_utility,
    lava_class_distances,
    lpt_parallel_map,
    materialize_coalition_bank,
    permutation_stream,
    probe_hardware,
    resolve_execution_plan,
    ridge_logdet,
    sample_cache_matrix,
    sample_game,
    soft_utility,
    solve,
    unmasked_cv,
)
from exp_infra import hardware, metrics_v2 as metrics
from exp_infra.utilities import confusion
from exp_infra.solvers import least_core


class Infra(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        configure_single_thread_blas()
        cls.rng = np.random.default_rng(17)
        cls.x = cls.rng.normal(size=(60, 7)).astype("float32")
        cls.y = np.repeat([0, 2, 1], 20)
        cls.sellers = [np.arange(i, i + 20) for i in (0, 20, 40)]

    def test_probe(self):
        for response in [
            subprocess.CompletedProcess([], 0, "", "orion"),
            subprocess.CompletedProcess([], 3, "", "error"),
            subprocess.TimeoutExpired([], 1, stderr=b"bootstrap"),
        ]:
            with patch.object(
                subprocess,
                "run",
                side_effect=response if isinstance(response, Exception) else None,
                return_value=response,
            ):
                h = probe_hardware(True)
                self.assertFalse(h.gpu_available)
                self.assertTrue(h.gpu_error)
                self.assertEqual(resolve_execution_plan().devices, ["cpu"])
        data = json.dumps([["cuda:0", "A800", 80000], ["cuda:1", "A800", 80000]])
        with patch.object(
            subprocess,
            "run",
            return_value=subprocess.CompletedProcess([], 0, hardware._MARK + data, ""),
        ):
            self.assertEqual(len(probe_hardware(True).gpu_details), 2)
            self.assertEqual(resolve_execution_plan("cuda:1").devices, ["cuda:1"])
        hardware._cached = None

    def test_guard(self):
        with (
            patch("exp_infra.access_guard.Dataset") as loader,
            tempfile.TemporaryDirectory() as d,
        ):
            for name in (
                "bank_marketing",
                "credit_card_default",
                "covertype",
                "civilcomments",
                "ag_news",
            ):
                with self.assertRaises(BlindPoolAccessError):
                    GuardedDataset(name)
            loader.assert_not_called()
            ds = GuardedDataset("adult")
            for key in (
                "train_pool_idx",
                "val_pool_idx",
                "val_buckets_idx",
                "ref_idx",
                "ref_A_idx",
                "ref_B_idx",
                "test_idx",
                "dev_fake",
            ):
                with self.assertRaises(BlindPoolAccessError):
                    ds.pool(key)
            loader.return_value.indices.assert_not_called()
            for reason, allow in [(" ", True), ("valid", False)]:
                with self.assertRaises(BlindPoolAccessError):
                    GuardedDataset(
                        "adult", "blind_eval", audit_reason=reason, allow_blind=allow
                    )
            path = Path(d) / "mock.jsonl"
            ds = GuardedDataset(
                "adult",
                "blind_eval",
                allow_blind=True,
                audit_reason="mock",
                audit_log_path=path,
            )
            ds.indices("dev_train_idx")
            self.assertEqual(
                json.loads(path.read_text().splitlines()[-1])["key"], "dev_train_idx"
            )
        with self.assertRaises(BlindPoolAccessError):
            guarded_market(self.y, 202701, "label", allow_custom_dev_seed=True)

    def test_parallel(self):
        with SharedMemoryArena() as a:
            ref = a.put(self.x[:, ::2])
            b, x = ref.attach()
            assert_allclose(x, self.x[:, ::2])
            self.assertFalse(x.flags.writeable)
            b.close()
        with self.assertRaises(FileNotFoundError):
            ref.attach()
        self.assertEqual(
            lpt_parallel_map(abs, [-2, 1, -8], workers=2, cost_fn=abs), [2, 1, 8]
        )
        shards = MultiGPUDispatcher(["cpu", "cpu"])
        self.assertEqual(
            shards.map_shards(lambda dev, g: [2 * i for i in g], [2, 6, 1, 4], float),
            [4, 12, 2, 8],
        )

        ready = threading.Barrier(2)

        def simultaneous(device, ids):
            ready.wait(timeout=5)
            return [threading.get_ident()] * len(ids)

        self.assertEqual(len(set(shards.map_shards(simultaneous, [1, 2]))), 2)

    def test_bank(self):
        q = self.x[:12].reshape(2, 6, 7)
        with tempfile.TemporaryDirectory() as root:
            for kind in ("LR", "MLP", "GBDT", "SVM", "KNN"):
                with self.subTest(kind=kind):
                    args = dict(continuous_indices=[1, 3], workers=2, cache_dir=root)
                    bank = materialize_coalition_bank(
                        self.x, self.y, self.sellers, kind, **args
                    )
                    hot = materialize_coalition_bank(
                        self.x, self.y, self.sellers, kind, **args
                    )
                    self.assertTrue(hot.cache_hit)
                    engine = CompiledCoalitionBank(
                        bank, device=["cpu", "cpu"], workers=2
                    )
                    p, h = engine.evaluate(q)
                    for i, m in enumerate(bank.models):
                        ref = np.zeros_like(p[i])
                        ref[:, m.model.classes_] = m.predict_proba(self.x[:12])
                        gpu_fp32 = any(
                            d != "cpu" for d in engine.dispatcher.devices
                        ) and kind in ("LR", "MLP")
                        assert_allclose(
                            p[i],
                            ref,
                            rtol=0,
                            atol=1e-5
                            if gpu_fp32
                            else (1e-6 if kind in ("SVM", "GBDT") else 1e-10),
                        )
                        np.testing.assert_array_equal(h[i], m.predict(self.x[:12]))
                    cached = PredictionBank(root).get(engine, self.x[:12], "synthetic")
                    assert_allclose(cached["proba"], p)
                    stored = PredictionBank(root).load(bank.signature, self.x[:12], "synthetic")
                    np.testing.assert_array_equal(stored["hard_pred"], h)

    def test_torch(self):
        for trainer in (BatchedTorchLR, BatchedTorchMLP):
            m = trainer(device=["cpu", "cpu"], epochs=2).fit(
                self.x, self.y, self.sellers, [1, 2, 7], [0, 1]
            )
            assert_allclose(m.means_[0, :2], self.x[:20, :2].astype(float).mean(0))
            assert_allclose(m.scales_[1, :2], self.x[20:40, :2].astype(float).std(0))
            assert_allclose(m.predict_proba(self.x[:3]).sum(-1), 1, atol=1e-6)
            self.assertEqual(m.trainer, "torch_batched")

    def test_cash(self):
        with tempfile.TemporaryDirectory() as d:
            c = CaShCache(d)
            keys = [
                (1, "s", "acc", "hard", 2),
                (2, "s", "acc", "hard", 2),
                (1, "v", "acc", "hard", 2),
                (1, "s", "f1", "hard", 2),
                (1, "s", "acc", "mask", 2),
                (1, "s", "acc", "hard", 3),
            ]
            for i, k in enumerate(keys):
                self.assertEqual(c.get(*k, lambda: i), i)
            self.assertEqual(c.get(*keys[0], lambda: 10), 0)
            self.assertEqual(c.hits, 1)
            c.close()

    def test_utilities(self):
        p = np.array([0.2, 0.7, 0.5, 0.9])
        probs = np.stack((1 - p, p), -1)
        y = np.array([0, 1, 0, 1])
        pred = np.broadcast_to(p > 0.5, (2, 3, 4, 4))
        assert_allclose(
            hard_utility(pred, y, "macro_f1", 2), f1_score(y, p > 0.5, average="macro")
        )
        self.assertAlmostEqual(soft_utility(probs, y, "auroc"), 1)
        self.assertAlmostEqual(
            soft_utility(probs, y, "Square"), np.mean([0.8**2, 0.7**2, 0.5**2, 0.9**2])
        )
        points = confusion(p > 0.5, y, per_point=True)[:, 0, :]
        for correction in ("delta", "jackknife"):
            self.assertEqual(
                calibrated_f1(
                    points, np.ones((4, 1)), np.ones(1), [0, 1, 0, 1], correction
                ),
                1,
            )

    def test_games(self):
        u = self.rng.normal(size=(3, 256))
        assert_allclose(solve(u), solve(u, "beta"), atol=1e-12)
        assert_allclose(solve(u).sum(-1), u[:, -1] - u[:, 0])
        unanimity = np.array([0, 0, 0, 0, 0, 0, 0, 1.0])
        assert_allclose(solve(unanimity, "banzhaf"), 0.25)
        assert_allclose(least_core(unanimity), 1 / 3)
        for method in ("permutation", "stratified", "tmc"):
            curve = sample_game(
                14, int.bit_count, permutation_stream(14, 30, 11), method, tau_stop=0.05
            )
            self.assertGreaterEqual(len(curve), 28)
            assert_allclose(curve[-1]["phi"], 1)

    def test_metrics(self):
        self.assertTrue(np.isnan(metrics.pcc([0.1] * 3, [0.2] * 3)))
        d = self.rng.normal(size=(10, 8))
        a, b = metrics.median_cv_v2(d), metrics.median_cv_v2(1e-7 * d)
        self.assertAlmostEqual(a["median_cv"], b["median_cv"])
        self.assertTrue(np.isnan(metrics.spearman([1, 1], [2, 3])))
        f = metrics.fidelity(d, d + 3)
        assert_allclose(f["mse"], f["centered_mse"] + f["mean_shift_bias2"])
        u = np.array([0, 1, 3, 2.0])
        g = metrics.procurement([1, 1], [2, 1], 1, u, -u)
        self.assertEqual(g, dict(regret=-1.0, delta_u=1.0, overlap=0.5))
        self.assertEqual(metrics.wmd([1, 1], u)["full"], 0)
        self.assertEqual(metrics.equivalent_labels(np.arange(6), 7)["bound"], ">=")
        self.assertAlmostEqual(
            metrics.equivalent_labels(np.arange(6), 0.5)["n_eq"], 50 * 2**0.5
        )
        assert_allclose(metrics.cluster_bootstrap(np.ones((3, 5))), 1)
        self.assertEqual(metrics.paired_tests([1, 1, 1])["sign_flip"], 0.25)
        nan_p = metrics.paired_tests([1.0, float("nan"), 0.5])
        self.assertTrue(np.isnan(nan_p["sign_flip"]) and np.isnan(nan_p["wilcoxon"]))
        with self.assertRaises(ValueError):
            metrics.top_masks([float("nan"), 1.0, 2.0], 1)
        assert_allclose(metrics.holm([0.05, 0.01]), [0.05, 0.02])
        self.assertEqual(CostLedger(3, 2, 1).end_to_end_seconds, 6)
        for p in Path(hardware.__file__).parent.glob("*.py"):
            self.assertNotIn("L1" + " pp", p.read_text())

    def test_probes_baselines(self):
        x = np.tile(np.eye(2), (8, 1))
        m = MaskProber(x, onehot_groups=[[0, 2]], unit_sphere=True)
        v = next(m.views(x, 1, rate=1))
        assert_allclose(v.sum(1), 1)
        _, stats = m.run(x, lambda v: v.sum(), tolerance=0)
        self.assertEqual(stats["k_eff"], 4)
        self.assertAlmostEqual(
            ridge_logdet(self.x[:3]),
            0.5
            * np.linalg.slogdet(np.eye(7) + self.x[:3].astype(float).T @ self.x[:3])[1],
        )
        self.assertEqual(
            lava_class_distances(x[:1], np.array([0]), x[:1], np.array([1])),
            {(0, 1): 0},
        )
        probs = np.tile([0.1, 0.9], (12, 1))
        for mode in ("A", "B"):
            self.assertEqual(
                unmasked_cv(
                    np.ones(12),
                    probs,
                    np.arange(12) % 3,
                    mode=mode,
                    unlab_proba=probs if mode == "B" else None,
                ),
                1,
            )

    def test_precision_modes(self):
        # With no continuous columns sklearn preserves native float64 arithmetic.
        x = self.x.astype(float)
        for kind in ("LR", "MLP"):
            bank = materialize_coalition_bank(
                x, self.y, self.sellers, kind, masks=[3, 7], workers=1, cache_dir=None
            )
            for dtype, tol in [("float32", 1e-5), ("float64", 1e-10)]:
                engine = CompiledCoalitionBank(bank, "cpu", dtype, workers=1)
                p, h = engine.evaluate(x)
                for i, m in enumerate(bank.models):
                    assert_allclose(
                        p[i][:, m.model.classes_], m.predict_proba(x), atol=tol, rtol=0
                    )
                    np.testing.assert_array_equal(h[i], m.predict(x))

    def test_sampled_cache_and_large_masks(self):
        x, y = self.x, self.y
        sellers = np.arange(60).reshape(30, 2)
        with tempfile.TemporaryDirectory() as root:
            opts = dict(masks=[1 << 29, 3, 3], workers=1, cache_dir=root, n_classes=4)
            bank = materialize_coalition_bank(x, y, sellers, **opts)
            self.assertEqual(bank.masks, (3, 1 << 29))
            changed = x.copy()
            changed[0] += 1
            other = materialize_coalition_bank(changed, y, sellers, **opts)
            self.assertNotEqual(bank.signature, other.signature)
            c = CaShCache(root)
            result = sample_game(
                14,
                int.bit_count,
                permutation_stream(14, 35, 13),
                tau_stop=0.08,
                cache=c,
                cache_key=("market1-draw1", "acc", "hard", None),
            )
            self.assertEqual(c.misses - 1, result[-1]["unique_train"])
            self.assertGreater(c.hit_rate, 0)
            c.close()

    def test_degeneracy_and_reversal(self):
        self.assertEqual(metrics.median_cv_v2(np.zeros((2, 3)))["all_zero_rate"], 1)
        refs = np.array([[0.3, 0.4], [-0.3, 0.2]])
        stat = metrics.reversal_recovery(
            refs, refs, np.full((2, 2), 0.1), np.full((2, 2), 0.1), refs
        )
        self.assertEqual(stat, dict(screened=1, confirmed=1, recovery=1))
        u = np.array([0, 0.2, 0.7, 0.9])
        a = metrics.adverse([0.2, 0.4], [-0.1, 0.4], [0], u)
        self.assertEqual(a["detection_auroc"], 1)
        self.assertEqual(a["inflation_plus"][0], 0)
        self.assertAlmostEqual(a["delta_u_clean"], -0.2)
        u3 = np.array([0.0, 0.8, 0.2, 0.3, 0.2, 0.4, 0.1, 0.5])
        a2 = metrics.adverse([0.5, 0.3, 0.3], [0.9, -0.5, -0.4], [1, 2], u3)
        self.assertAlmostEqual(a2["delta_u_clean"], 0.3)
        b = metrics.cluster_bootstrap([[1, 1], [5, 5]], B=1000)
        self.assertEqual(set(b), {1, 3, 5})
        assert_allclose(metrics.aggregate([[1, 9], [2, 6]])[0], [5, 4])

    def test_noncontiguous_mask_and_fallback(self):
        probe = MaskProber(self.x, collinear_blocks=[(0, 2, 6)], train_y=self.y)
        v = next(probe.views(self.x[:4], 1, rate=1, y=self.y[:4], fill="nearest"))
        for row in v:
            self.assertTrue(
                np.any((self.x[self.y == 0][:, [0, 2, 6]] == row[[0, 2, 6]]).all(1))
            )
        bank = materialize_coalition_bank(
            self.x, self.y, self.sellers, "SVM", masks=[7], workers=1, cache_dir=None
        )
        engine = CompiledCoalitionBank(bank, "cpu", workers=2)
        p, h = engine.evaluate(self.x)
        assert_allclose(p[0], bank.models[0].predict_proba(self.x))
        np.testing.assert_array_equal(h[0], bank.models[0].predict(self.x))
        uncal = materialize_coalition_bank(
            self.x,
            self.y,
            self.sellers,
            "SVM",
            continuous_indices=[0, 1],
            masks=[3, 7],
            calibrate_svm=False,
            workers=1,
            cache_dir=None,
        )
        self.assertNotEqual(uncal.signature, bank.signature)
        uncal_engine = CompiledCoalitionBank(uncal, "cpu", workers=1)
        for i, m in enumerate(uncal.models):
            np.testing.assert_array_equal(
                uncal_engine.predict(self.x)[i], m.predict(self.x)
            )
        with self.assertRaises(ValueError):
            uncal_engine.predict_proba(self.x)
        from sklearn.neural_network import MLPClassifier
        deep_bank = materialize_coalition_bank(
            self.x,
            self.y,
            self.sellers,
            "MLP",
            continuous_indices=[0, 1],
            masks=[7],
            workers=1,
            cache_dir=None,
        )
        deep_m = deep_bank.models[0]
        deep_m.model = MLPClassifier(
            hidden_layer_sizes=(16, 8), max_iter=500, random_state=7
        ).fit(deep_m.transform(self.x), self.y)
        deep_engine = CompiledCoalitionBank(deep_bank, "cpu", workers=1)
        assert_allclose(
            deep_engine.predict_proba(self.x)[0],
            deep_m.predict_proba(self.x),
            atol=1e-6,
            rtol=0,
        )

    def test_cache_matrix_and_dispatch_order(self):
        observed = []
        result = lpt_parallel_map(
            lambda i: observed.append(i) or i, [3, 1, 8, 4], cost_fn=int, workers=1
        )
        self.assertEqual(observed, [8, 4, 3, 1])
        self.assertEqual(result, [3, 1, 8, 4])
        with tempfile.TemporaryDirectory() as root, CaShCache(root) as cache:
            args = dict(
                count=6,
                seed=202601,
                cache=cache,
                slice_id="synthetic1/val1",
                metric="accuracy",
                mask_seed=7,
            )
            run = sample_cache_matrix(
                4, int.bit_count, lambda m: 2 * m.bit_count(), **args
            )
            for method, scale in (("Hard", 1), ("MaskVal", 2)):
                for mode in ("NoCache", "CaSh"):
                    assert_allclose(run[method, mode]["anytime"][-1]["phi"], scale)
            warm = sample_cache_matrix(
                4, int.bit_count, lambda m: 2 * m.bit_count(), **args
            )
            self.assertEqual(warm["Hard", "CaSh"]["anytime"][-1]["unique_train"], 0)
            self.assertEqual(warm["MaskVal", "CaSh"]["hit_rate"], 1)
