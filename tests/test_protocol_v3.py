"""Comprehensive unit & adversarial regression tests for Protocol V3."""

from __future__ import annotations

import functools
import json
from pathlib import Path
import time
import unittest
import numpy as np

from exp_infra import BlindPoolAccessError
from protocol_v3 import (
    COVERTYPE_TOP4_CLASSES,
    CoalitionAnchorStats,
    CoalitionInvarianceError,
    CostAccountingError,
    CostLedgerV3,
    FixedPoolAnchorStats,
    ModalityMaskViolationError,
    PurityViolationError,
    REGISTRY_V3,
    RawTextSpanMasker,
    SemanticUnitMasker,
    SpatialBlurPatchMasker,
    adverse_robustness_v3,
    assert_no_retired_metrics,
    chronological_campaign_split,
    downstream_sampled_utility_v3,
    downstream_utility_v3,
    draw_stability_v3,
    eval_hard_utility_v3,
    eval_masked_roe_utility_v3,
    expand_credit_pay_status_onehot,
    get_v3_spec,
    guarded_dev_dataset,
    holm_bonferroni,
    market_level_inference_v3,
    natural_disjoint_val_draws,
    pcc,
    reference_fidelity_v3,
    remap_covertype_top4,
    sample_top_k_coalition_masks,
    spearman,
    stratified_disjoint_val_draws,
    top_k_coalition_masks,
    top_k_inclusion_probs,
    verify_coalition_invariant_masker,
    verify_modality_mask_legitimacy,
    verify_sample_wise_purity,
    verify_text_sample_wise_purity,
)


ROOT = Path(__file__).resolve().parents[1]
DATA_V2 = ROOT / "data/benchmark_v2"


class TestProtocolV3SchemasAndModality(unittest.TestCase):
    def test_all_tabular_specs_match_on_disk_schema_metadata(self) -> None:
        """Verify V3 semantic units, onehot_groups, and class counts align with schema.json."""
        expected_classes = {
            "adult": 2,
            "bank_marketing": 2,
            "credit_card_default": 2,
            "covertype": 4,
        }
        for name in ("adult", "bank_marketing", "credit_card_default", "covertype"):
            meta = json.loads((DATA_V2 / name / "schema.json").read_text())
            spec = get_v3_spec(name)
            self.assertEqual(spec.dim, meta["shape"][1])
            self.assertEqual(spec.n_classes, expected_classes[name])
            self.assertEqual(list(spec.continuous_indices), meta["continuous_indices"])
            covered = [idx for unit in spec.semantic_units for idx in unit.indices]
            self.assertEqual(sorted(covered), list(range(spec.dim)))
            self.assertEqual(len(set(covered)), spec.dim)
            meta_oh = sorted(tuple(bounds) for bounds in meta["onehot_groups"].values())
            self.assertEqual(sorted(spec.onehot_groups), meta_oh)

        bank_units = {u.name: u.indices for u in get_v3_spec("bank_marketing").semantic_units}
        self.assertEqual(bank_units["prior_campaign_history"], (4, 5, 46, 47, 48, 49))

        cov_units = {u.name: u.indices for u in get_v3_spec("covertype").semantic_units}
        self.assertEqual(cov_units["terrain_solar_geometry"], (1, 2, 6, 7, 8))
        self.assertEqual(get_v3_spec("covertype_binary").n_classes, 2)

    def test_frozen_embeddings_prohibit_coordinate_feature_masking_and_honor_neg_control(self) -> None:
        """Axiom 2 + [P1-3]: frozen embeddings reject coordinate masks; negative_control uses X_pool."""
        for frozen_name in ("cifar10", "ag_news", "civilcomments"):
            spec = get_v3_spec(frozen_name)
            self.assertFalse(spec.allow_coordinate_feature_masking)
            with self.assertRaises(ModalityMaskViolationError):
                verify_modality_mask_legitimacy(spec, "input_feature_mask")
            with self.assertRaises(ModalityMaskViolationError):
                SemanticUnitMasker(spec)
            with self.assertRaises(ModalityMaskViolationError):
                FixedPoolAnchorStats.from_seller_pool(np.full((8, spec.dim), 3.5, dtype=np.float32), spec)

            verify_modality_mask_legitimacy(spec, "predictor_internal_probe")
            neg_anchor = FixedPoolAnchorStats.from_seller_pool(
                np.full((8, spec.dim), 3.5, dtype=np.float32),
                spec,
                cont_fill="pool_mean",
                negative_control=True,
            )
            np.testing.assert_allclose(neg_anchor.fill_vector, 3.5)

    def test_raw_continuous_rejects_default_zero_ood_fill(self) -> None:
        """Regression [P1-3]: raw Adult/Covertype specs refuse silent 0.0 continuous fills."""
        adult_spec = get_v3_spec("adult")
        with self.assertRaises(ValueError):
            SemanticUnitMasker(adult_spec, mode="louo")
        with self.assertRaises(ValueError):
            FixedPoolAnchorStats.neutral_schema_only(adult_spec)

        # Explicit opt-in for pre-standardized synthetic arrays works
        masker_std = SemanticUnitMasker(adult_spec, mode="louo", allow_zero_continuous_fill=True)
        self.assertEqual(masker_std.n_masks, 12)

        # Regression [R2-P2-2]: manual NaN / non-1D FixedPoolAnchorStats rejected at construction
        with self.assertRaises(ValueError):
            FixedPoolAnchorStats(fill_vector=np.full(91, np.nan, dtype=np.float32), source="bad")
        with self.assertRaises(ValueError):
            FixedPoolAnchorStats(fill_vector=np.zeros((2, 91), dtype=np.float32), source="bad2d")

    def test_cifar_spatial_patches_sample_rgb_fill_and_encoder_wrapper(self) -> None:
        """Regression [P1-4]: Vision Track I enforces CHW patches and bills CostLedgerV3."""
        spec8 = get_v3_spec("cifar10_raw_patch8_reencoded")
        self.assertEqual(len(spec8.semantic_units), 16)
        self.assertEqual(spec8.n_classes, 10)
        top_left = spec8.semantic_units[0].indices
        self.assertEqual(len(top_left), 3 * 8 * 8)
        self.assertIn(0, top_left)
        self.assertIn(1024, top_left)
        self.assertIn(2048, top_left)
        self.assertNotIn(8, top_left)

        rng = np.random.default_rng(17)
        X_img = rng.uniform(0.0, 255.0, size=(6, 3072)).astype(np.float32)
        masker = SemanticUnitMasker(
            spec8,
            mode="random_units",
            drop_rate=0.25,
            n_masks=3,
            sample_rgb_channel_mean=True,
        )
        purity = verify_sample_wise_purity(masker, X_img)
        self.assertTrue(purity["passed"])

        ledger = CostLedgerV3(requires_encoder_accounting=True)
        with self.assertRaises(CostAccountingError):
            ledger.validate()

        encoded = masker.encode_masked_views(
            X_img,
            lambda flat: np.ones((len(flat), 32), dtype=np.float32),
            ledger,
        )
        self.assertEqual(encoded.shape, (3, 6, 32))
        validated = ledger.validate()
        self.assertEqual(validated["n_encoder_forwards"], 18)
        self.assertEqual(validated["n_masked_forwards"], 0)
        self.assertGreater(validated["t_encode_sec"], 0.0)

        # Regression [R2-P1-2]: canonical 255-coalition shared-backbone multi-draw loop
        shared_ledger = CostLedgerV3(requires_encoder_accounting=True, n_models_sharing_encoder=255)
        for _ in range(3):
            z_draw = masker.encode_masked_views(
                X_img,
                lambda flat: np.ones((len(flat), 32), dtype=np.float32),
                shared_ledger,
            )
            shared_ledger.record_masked_forwards(255 * z_draw.shape[0] * z_draw.shape[1])
        shared_summary = shared_ledger.validate()
        self.assertEqual(shared_summary["n_encoder_forwards"], 3 * 18)
        self.assertEqual(shared_summary["n_masked_forwards"], 3 * 255 * 18)

    def test_credit_pay_status_expansion_and_per_month_onehot_simplex(self) -> None:
        """Regression [P1-3]: each of the 6 PAY months sums to 1.0 under uniform_prior; floats rejected."""
        rng = np.random.default_rng(7)
        X = rng.normal(size=(12, 29)).astype(np.float32)
        # Fractional pre-standardized PAY columns must be rejected before rint corruption
        with self.assertRaises(ValueError):
            expand_credit_pay_status_onehot(X)

        X[:, 2:8] = np.array([[-2, -1, 0, 1, 8, 99]] * 12, dtype=np.float32)
        X[:, 20:22] = np.array([[1, 0]] * 12, dtype=np.float32)
        X[:, 22:26] = np.array([[0, 1, 0, 0]] * 12, dtype=np.float32)
        X[:, 26:29] = np.array([[0, 0, 1]] * 12, dtype=np.float32)
        expanded = expand_credit_pay_status_onehot(X)
        spec_cat = get_v3_spec("credit_card_default_cat_pay")
        self.assertEqual(expanded.shape, (12, spec_cat.dim))
        pay_block = expanded[:, 14:86].reshape(12, 6, 12)
        np.testing.assert_allclose(pay_block.sum(axis=-1), 1.0)
        np.testing.assert_allclose(pay_block[:, 5, 11], 1.0)

        anchor_uni = FixedPoolAnchorStats.from_seller_pool(
            expanded,
            spec_cat,
            cont_fill="pool_mean",
            cat_fill="uniform_prior",
        )
        fill_months = anchor_uni.fill_vector[14:86].reshape(6, 12)
        np.testing.assert_allclose(fill_months, 1.0 / 12.0)
        np.testing.assert_allclose(fill_months.sum(axis=-1), 1.0)
        np.testing.assert_allclose(anchor_uni.fill_vector[86:88].sum(), 1.0)
        np.testing.assert_allclose(anchor_uni.fill_vector[88:92].sum(), 1.0)
        np.testing.assert_allclose(anchor_uni.fill_vector[92:95].sum(), 1.0)

    def test_covertype_top4_remapper(self) -> None:
        """Regression [P1-5]: remap raw {1..7} Covertype labels to contiguous {0..3}."""
        raw = np.array([1, 2, 3, 4, 5, 6, 7, 2, 7], dtype=np.int64)
        keep, y4 = remap_covertype_top4(raw)
        self.assertEqual(COVERTYPE_TOP4_CLASSES, (1, 2, 3, 7))
        np.testing.assert_array_equal(keep, [True, True, True, False, False, False, True, True, True])
        np.testing.assert_array_equal(y4, [0, 1, 2, 3, 1, 3])


class TestProtocolV3PurityAndCoalitionInvariance(unittest.TestCase):
    def test_pure_semantic_unit_masker_and_signed_zero_hash_stability(self) -> None:
        """Verify pure maskers pass all checks and IEEE-754 -0.0 matches +0.0 (`[P1-1].5`)."""
        rng = np.random.default_rng(42)
        spec = get_v3_spec("adult")
        X_train = rng.normal(loc=10.0, scale=3.0, size=(60, spec.dim)).astype(np.float32)
        X_val = rng.normal(loc=10.0, scale=3.0, size=(25, spec.dim)).astype(np.float32)
        y_val = rng.integers(0, 2, size=25)
        anchor = CoalitionAnchorStats.from_coalition(X_train, spec)

        for mode, shared in (("louo", True), ("random_units", True), ("random_units", False)):
            masker = SemanticUnitMasker(
                spec,
                anchor,
                mode=mode,
                drop_rate=0.25,
                n_masks=6,
                seed=20261202,
                shared_across_samples=shared,
            )
            res = verify_sample_wise_purity(masker, X_val, y_val)
            self.assertTrue(res["passed"])
            self.assertEqual(res["checked_rows"], 25)
            self.assertEqual(res["max_corruption_diff"], 0.0)
            self.assertEqual(res["max_singleton_diff"], 0.0)
            self.assertEqual(res["max_permutation_diff"], 0.0)

        # Signed zero test on shared_across_samples=False
        masker_row = SemanticUnitMasker(
            spec,
            anchor,
            mode="random_units",
            drop_rate=0.25,
            n_masks=6,
            seed=20261202,
            shared_across_samples=False,
        )
        x_pos0 = np.zeros((2, spec.dim), dtype=np.float32)
        x_pos0[:, 1] = 25.0
        x_neg0 = x_pos0.copy()
        x_neg0[0, 0] = -0.0
        np.testing.assert_array_equal(masker_row(x_pos0), masker_row(x_neg0))

    def test_adversarial_purity_evasions_are_caught(self) -> None:
        """Regression [P1-1]: catch kwonly y, prevalence y.mean(), required y, lazy stats & memoization."""
        rng = np.random.default_rng(11)
        X_val = rng.normal(size=(40, 10)).astype(np.float32)
        y_val = np.array([0, 1] * 20, dtype=np.int64)  # exact 0.50 prevalence

        # 1. Keyword-only label argument (`def evade(X, *, y=None)`)
        def evade_kwonly_y(X: np.ndarray, *, y: np.ndarray | None = None) -> np.ndarray:
            out = X[None, :, :].copy()
            if y is not None:
                out[0, :, 0] += np.asarray(y, dtype=np.float32)
            return out

        with self.assertRaises(PurityViolationError):
            verify_sample_wise_purity(evade_kwonly_y, X_val, y_val)
        with self.assertRaises(PurityViolationError):
            verify_sample_wise_purity(evade_kwonly_y, X_val)  # caught even when y_val omitted!

        # 2. Label prevalence leak (`y.mean()`) invariant to permutations of y_val
        def evade_y_prevalence(X: np.ndarray, y: np.ndarray | None = None) -> np.ndarray:
            out = X[None, :, :].copy()
            if y is not None:
                out[0, :, 0] += float(np.mean(y))
            return out

        with self.assertRaises(PurityViolationError):
            verify_sample_wise_purity(evade_y_prevalence, X_val, y_val)

        # 3. Required 2nd positional parameter (`def evade_req(X, y)`) raises PurityViolationError
        def evade_required_y(X: np.ndarray, y: np.ndarray) -> np.ndarray:
            return X[None, :, :].copy() + float(np.mean(y))

        with self.assertRaises(PurityViolationError):
            verify_sample_wise_purity(evade_required_y, X_val, y_val)

        # 4. First-call lazy batch-mean caching (class & closure)
        class LazyBatchMeanMasker:
            def __init__(self) -> None:
                self.mu: np.ndarray | None = None

            def __call__(self, X: np.ndarray) -> np.ndarray:
                if self.mu is None:
                    self.mu = X.mean(axis=0).copy()
                out = X[None, :, :].copy()
                out[0, :, :3] = self.mu[:3]
                return out

        with self.assertRaises(PurityViolationError):
            verify_sample_wise_purity(LazyBatchMeanMasker(), X_val)

        lazy_cell: list[np.ndarray | None] = [None]

        def lazy_closure_masker(X: np.ndarray) -> np.ndarray:
            if lazy_cell[0] is None:
                lazy_cell[0] = X.mean(axis=0).copy()
            out = X[None, :, :].copy()
            out[0, :, :2] = lazy_cell[0][:2]
            return out

        with self.assertRaises(PurityViolationError):
            verify_sample_wise_purity(lazy_closure_masker, X_val)

        # 5. Row-byte memoized cross-sample smoother (class & closure)
        class MemoizedCrossSampleMasker:
            def __init__(self) -> None:
                self.memo: dict[bytes, np.ndarray] = {}

            def __call__(self, X: np.ndarray) -> np.ndarray:
                batch_mean = X.mean(axis=0)
                rows = []
                for r in X:
                    key = np.ascontiguousarray(r, dtype=np.float32).tobytes()
                    if key not in self.memo:
                        self.memo[key] = (0.5 * r + 0.5 * batch_mean).astype(np.float32)
                    rows.append(self.memo[key])
                return np.stack(rows, axis=0)[None, :, :]

        with self.assertRaises(PurityViolationError):
            verify_sample_wise_purity(MemoizedCrossSampleMasker(), X_val)

        prewarmed_memo = MemoizedCrossSampleMasker()
        _ = prewarmed_memo(X_val)  # pre-populate memo cache before calling purity gate
        with self.assertRaises(PurityViolationError):
            verify_sample_wise_purity(prewarmed_memo, X_val)

        # 6. Rare single-row smoother at row 117 of N=120 (caught by full-row check when N <= 200)
        X_120 = rng.normal(size=(120, 6)).astype(np.float32)
        X_120[117, 0] = 999.0

        def rare_row_smoother(X: np.ndarray) -> np.ndarray:
            out = X[None, :, :].copy()
            if len(X) > 1:
                hit = X[:, 0] > 500.0
                if np.any(hit):
                    out[0, hit, 1] = X[:, 1].mean()
            return out

        with self.assertRaises(PurityViolationError):
            verify_sample_wise_purity(rare_row_smoother, X_120)

        # 7. Regression [R2-P1-1]: functools.partial(lazy), wrapper-held closure, class-attr lazy cache
        p_cell: list[np.ndarray | None] = [None]

        def batch_only_lazy(X: np.ndarray, *, s: float = 1.0) -> np.ndarray:
            if len(X) > 1 and p_cell[0] is None:
                p_cell[0] = X.mean(axis=0).copy()
            out = (X * s)[None, :, :].copy()
            out[0, :, 0] = (X[0] if p_cell[0] is None else p_cell[0])[0]
            return out

        with self.assertRaises(PurityViolationError):
            verify_sample_wise_purity(functools.partial(batch_only_lazy, s=1.0), X_val, y_val)

        w_cell: list[np.ndarray | None] = [None]

        def inner_lazy(X: np.ndarray) -> np.ndarray:
            if len(X) > 1 and w_cell[0] is None:
                w_cell[0] = X.mean(axis=0).copy()
            out = X[None, :, :].copy()
            out[0, :, 0] = (X[0] if w_cell[0] is None else w_cell[0])[0]
            return out

        class WrapperHoldingClosure:
            def __init__(self, f) -> None:
                self.f = f

            def __call__(self, X: np.ndarray) -> np.ndarray:
                return self.f(X)

        with self.assertRaises(PurityViolationError):
            verify_sample_wise_purity(WrapperHoldingClosure(inner_lazy), X_val, y_val)

        class ClassAttrLazyMasker:
            mu: np.ndarray | None = None

            def __call__(self, X: np.ndarray) -> np.ndarray:
                if len(X) > 1 and ClassAttrLazyMasker.mu is None:
                    ClassAttrLazyMasker.mu = X.mean(axis=0).copy()
                out = X[None, :, :].copy()
                out[0, :, 0] = (X[0] if ClassAttrLazyMasker.mu is None else ClassAttrLazyMasker.mu)[0]
                return out

        with self.assertRaises(PurityViolationError):
            verify_sample_wise_purity(ClassAttrLazyMasker(), X_val, y_val)

        # 8. Regression [R2-P1-1]: 2nd kwonly y, 3rd pos y, **kwargs['target'], unmarked cls_vec, AND pure scalar default
        def evade_2nd_kwonly_y(X: np.ndarray, *, tag: str | None = None, y: np.ndarray | None = None) -> np.ndarray:
            out = X[None, :, :].copy()
            if y is not None:
                out[0, :, 0] += np.asarray(y, dtype=np.float32)
            return out

        with self.assertRaises(PurityViolationError):
            verify_sample_wise_purity(evade_2nd_kwonly_y, X_val, y_val)

        def evade_3rd_pos_y(X: np.ndarray, drop_rate: float = 0.0, y: np.ndarray | None = None) -> np.ndarray:
            if not isinstance(drop_rate, (int, float)):
                raise TypeError("drop_rate must be float")
            out = X[None, :, :].copy()
            if y is not None:
                out[0, :, 0] += np.asarray(y, dtype=np.float32)
            return out

        with self.assertRaises(PurityViolationError):
            verify_sample_wise_purity(evade_3rd_pos_y, X_val, y_val)

        def evade_var_kw_target(X: np.ndarray, **kwargs) -> np.ndarray:
            out = X[None, :, :].copy()
            if "target" in kwargs and kwargs["target"] is not None:
                out[0, :, 0] += np.asarray(kwargs["target"], dtype=np.float32)
            return out

        with self.assertRaises(PurityViolationError):
            verify_sample_wise_purity(evade_var_kw_target, X_val, y_val)

        def evade_cls_vec(X: np.ndarray, *, aux_vec: tuple[int, ...] | np.ndarray = ()) -> np.ndarray:
            out = X[None, :, :].copy()
            if len(aux_vec) == len(X):
                out[0, :, 0] += np.asarray(aux_vec, dtype=np.float32)
            return out

        with self.assertRaises(PurityViolationError):
            verify_sample_wise_purity(evade_cls_vec, X_val, y_val)

        # Pure masker with innocent scalar optional parameter MUST NOT crash with TypeError!
        def pure_with_scalar_default(X: np.ndarray, scale: float = 0.5) -> np.ndarray:
            if not isinstance(scale, (int, float)):
                raise TypeError("scale must be a Python float")
            return (np.asarray(X, dtype=np.float32) * float(scale))[None, :, :]

        pure_res = verify_sample_wise_purity(pure_with_scalar_default, X_val, y_val)
        self.assertTrue(pure_res["passed"])

    def test_coalition_invariance_guard_blocks_null_player_violation(self) -> None:
        """Blind-Audit Red Line 3: T must be identical across all coalitions S."""
        rng = np.random.default_rng(29)
        spec = get_v3_spec("adult")
        X_s1 = rng.normal(loc=30.0, scale=5.0, size=(30, spec.dim)).astype(np.float32)
        X_s2 = rng.normal(loc=55.0, scale=5.0, size=(30, spec.dim)).astype(np.float32)
        X_pool = np.concatenate([X_s1, X_s2], axis=0)
        X_val = rng.normal(loc=40.0, scale=5.0, size=(16, spec.dim)).astype(np.float32)

        fixed_anchor = FixedPoolAnchorStats.from_seller_pool(X_pool, spec)
        m_fixed_1 = SemanticUnitMasker(spec, fixed_anchor, mode="louo")
        m_fixed_2 = SemanticUnitMasker(spec, fixed_anchor, mode="louo")
        ok = verify_coalition_invariant_masker({1: m_fixed_1, 3: m_fixed_2}, X_val)
        self.assertTrue(ok["passed"])

        # Varying anchor per coalition S violates Null-Player invariance
        m_vary_1 = SemanticUnitMasker(spec, FixedPoolAnchorStats.from_seller_pool(X_s1, spec), mode="louo")
        m_vary_2 = SemanticUnitMasker(spec, FixedPoolAnchorStats.from_seller_pool(X_s2, spec), mode="louo")
        with self.assertRaises(CoalitionInvarianceError):
            verify_coalition_invariant_masker({1: m_vary_1, 3: m_vary_2}, X_val)

    def test_raw_text_span_masker_purity_two_word_guard_and_strict_ledger(self) -> None:
        """Regression [P1-1], [P1-4], [P2-2]: text purity, >=1 unmasked token on 2-word doc, strict ledger."""
        texts = [
            "rate hike",  # 2-word document at high drop_rate=0.90 must keep 1 word unmasked
            "central bank raises benchmark interest rate sharply today",
            "local football club wins championship final match",
        ]
        masker = RawTextSpanMasker(drop_rate=0.90, n_masks=3, seed=20261202)
        purity = verify_text_sample_wise_purity(masker, texts)
        self.assertTrue(purity["passed"])

        masked = masker.mask_texts(texts)
        for k in range(3):
            toks = masked[k][0].split()
            self.assertEqual(len(toks), 2)
            self.assertEqual(toks.count("[MASK]"), 1)

        def leaky_text_masker(docs: list[str]) -> list[list[str]]:
            joined_len = sum(len(d) for d in docs)
            return [[f"{d}_{joined_len}" for d in docs]]

        with self.assertRaises(PurityViolationError):
            verify_text_sample_wise_purity(leaky_text_masker, texts)

        # Regression [R2-P1-1]: pre-warmed text memoization dictionary caught by unseen-doc probe
        class PrewarmedTextMemoMasker:
            def __init__(self) -> None:
                self.memo: dict[str, str] = {}

            def mask_texts(self, docs: list[str]) -> list[list[str]]:
                total = sum(len(d) for d in docs)
                out_row = []
                for d in docs:
                    if d not in self.memo:
                        self.memo[d] = f"{d}_{total}" if len(docs) > 1 else f"{d}_{len(d)}"
                    out_row.append(self.memo[d])
                return [out_row]

        pw_txt = PrewarmedTextMemoMasker()
        _ = pw_txt.mask_texts(texts)  # pre-warm before calling gate
        with self.assertRaises(PurityViolationError):
            verify_text_sample_wise_purity(pw_txt, texts)

        # CostLedgerV3 rejects default n_masked_forwards=0 bypass & under-reported encoder forwards
        with self.assertRaises(CostAccountingError):
            CostLedgerV3(requires_encoder_accounting=True, t_train_sec=1.0, t_val_sec=0.5).validate()
        with self.assertRaises(CostAccountingError):
            CostLedgerV3(
                requires_encoder_accounting=True,
                t_encode_sec=0.1,
                n_masked_forwards=1000,
                n_encoder_forwards=1,
            ).validate()
        # Explicit unmasked baseline with 0 masked forwards is allowed
        unmasked_ok = CostLedgerV3(
            requires_encoder_accounting=True,
            unmasked_baseline=True,
            t_train_sec=1.0,
            t_val_sec=0.2,
        ).validate()
        self.assertEqual(unmasked_ok["t_encode_sec"], 0.0)
        # Multi-coalition shared-backbone accounting works when n_models_sharing_encoder is set
        shared_ok = CostLedgerV3(
            requires_encoder_accounting=True,
            n_models_sharing_encoder=255,
            t_encode_sec=0.25,
            n_masked_forwards=255 * 9,
            n_encoder_forwards=9,
        ).validate()
        self.assertEqual(shared_ok["n_encoder_forwards"], 9)


class TestProtocolV3SamplingAndMetrics(unittest.TestCase):
    def test_natural_and_stratified_draws_preserve_classes_and_nesting(self) -> None:
        """Regression [P0-1] & [P2-2]: stratified draws preserve minority/10-class coverage & nesting."""
        rng = np.random.default_rng(123)
        pool = np.arange(4000, dtype=np.int64)
        y_bin = (rng.random(4000) < 0.24).astype(np.int64)

        d50 = natural_disjoint_val_draws(pool, 50, seed=20261202)
        d100 = natural_disjoint_val_draws(pool, 100, seed=20261202)
        d200 = natural_disjoint_val_draws(pool, 200, seed=20261202)
        np.testing.assert_array_equal(d50, d100[:, :50])
        np.testing.assert_array_equal(d100, d200[:, :100])
        self.assertEqual(len(np.unique(d200)), 4000)
        self.assertGreater(np.std(y_bin[d50].sum(axis=1)), 0.5)

        # Regression [R2-P2-1]: small pool N=150 < base_bucket_size=200 cleanly falls back to stride=50
        d_small = natural_disjoint_val_draws(150, 50, seed=20261202)
        self.assertEqual(d_small.shape, (3, 50))
        self.assertEqual(len(np.unique(d_small)), 150)

        # Group-disjoint natural draws
        grp = np.repeat(np.arange(2000, dtype=np.int64), 2)
        dg50 = natural_disjoint_val_draws(pool, 50, max_draws=10, seed=20261202, group_ids=grp)
        dg200 = natural_disjoint_val_draws(pool, 200, max_draws=10, seed=20261202, group_ids=grp)
        np.testing.assert_array_equal(dg50, dg200[:, :50])
        for r1 in range(10):
            g1 = set(grp[dg200[r1]].tolist())
            for r2 in range(r1 + 1, 10):
                self.assertTrue(g1.isdisjoint(set(grp[dg200[r2]].tolist())))

        # Regression [P0-1]: binary p=0.24 stratified draws at n_val=50, 100, 200
        s50 = stratified_disjoint_val_draws(pool, y_bin, 50, max_draws=20, seed=20261202)
        s100 = stratified_disjoint_val_draws(pool, y_bin, 100, max_draws=20, seed=20261202)
        s200 = stratified_disjoint_val_draws(pool, y_bin, 200, max_draws=20, seed=20261202)
        np.testing.assert_array_equal(s50, s100[:, :50])
        np.testing.assert_array_equal(s100, s200[:, :100])
        self.assertEqual(len(np.unique(s200)), 4000)
        self.assertGreater(int(y_bin[s50].sum()), 200)  # ~240 positives (was 0 before!)
        self.assertTrue(np.all(y_bin[s50].sum(axis=1) >= 8))

        # Regression [P0-1]: 10-class balanced pool at n_val=50 covers all 10 classes in every draw
        y_10 = np.repeat(np.arange(10, dtype=np.int64), 400)
        s50_10 = stratified_disjoint_val_draws(pool, y_10, 50, max_draws=20, seed=20261202)
        self.assertEqual(np.unique(y_10[s50_10]).tolist(), list(range(10)))
        for r in range(20):
            self.assertEqual(np.unique(y_10[s50_10[r]]).tolist(), list(range(10)))

    def test_chronological_split_handles_same_day_ties_strictly(self) -> None:
        """Regression [P1-2]: 60 days x 500 calls/day with mid-day train_size=4200 leaks 0 Day-8 rows."""
        temporal = np.repeat(np.arange(60, dtype=np.int64), 500)
        rng = np.random.default_rng(99)
        groups = rng.integers(0, 22000, size=len(temporal), dtype=np.int64)
        splits = chronological_campaign_split(
            temporal,
            groups,
            train_size=4200,
            val_pool_size=2000,
            ref_half_size=2500,
            test_size=2500,
            seed=20261202,
        )
        self.assertEqual(int(splits["max_train_time"]), 8)
        self.assertGreater(int(splits["min_buyer_time"]), 8)
        for key in ("val_pool_idx", "ref_idx", "test_idx"):
            self.assertTrue(np.all(temporal[splits[key]] > 8))

        keys = ("train_pool_idx", "val_pool_idx", "ref_A_idx", "ref_B_idx", "test_idx")
        for i, k1 in enumerate(keys):
            g1 = set(groups[splits[k1]].tolist())
            for k2 in keys[i + 1 :]:
                self.assertTrue(g1.isdisjoint(set(groups[splits[k2]].tolist())))

        with self.assertRaises(ValueError):
            chronological_campaign_split(np.array([0.0, np.nan, 1.0, 2.0]), train_size=1, val_pool_size=1, ref_half_size=1, test_size=1)

    def test_roe_utilities_and_global_n_classes_guard(self) -> None:
        """Blind-Audit Red Line 3 + [P1-5]: Ratio-of-Expectations F1 & global n_classes enforcement."""
        # Missing classes 3..9 in small draw of CIFAR-10 must still divide Macro-F1 by C=10
        y_small = np.array([0, 0, 1, 1, 2, 2], dtype=np.int64)
        pred_perfect = y_small.copy()
        with self.assertRaises(ValueError):
            eval_hard_utility_v3(pred_perfect, y_small, "macro_f1")  # missing explicit C / spec
        m_f1 = eval_hard_utility_v3(pred_perfect, y_small, "macro_f1", spec=get_v3_spec("cifar10"))
        self.assertAlmostEqual(float(m_f1), 0.3, places=12)  # 3 active classes x 1.0 / 10 = 0.3

        # Un-remapped Covertype labels {1,2,3,7} raise ValueError when C=4
        with self.assertRaises(ValueError):
            eval_hard_utility_v3(np.array([1, 2, 3, 7]), np.array([1, 2, 3, 7]), "macro_f1", spec=get_v3_spec("covertype"))

        # K=1 RoE matches exact unmasked F1; K=2 RoE computes exact ratio of expected counts
        y_bin = np.array([1, 1, 0, 0], dtype=np.int64)
        masked_preds = np.array(
            [
                [1, 0, 0, 0],  # view 0
                [0, 1, 1, 0],  # view 1
            ],
            dtype=np.int64,
        )  # p_surv = [0.5, 0.5, 0.5, 0.0] -> TP_exp = 1.0, sum(y)=2.0, sum(p)=1.5 -> 2*1 / 3.5 = 4/7
        roe_f1 = eval_masked_roe_utility_v3(masked_preds, y_bin, "binary_f1")
        self.assertAlmostEqual(float(roe_f1), 4.0 / 7.0, places=12)
        k1_f1 = eval_masked_roe_utility_v3(masked_preds[:1], y_bin, "binary_f1")
        self.assertAlmostEqual(float(k1_f1), float(eval_hard_utility_v3(masked_preds[0], y_bin, "binary_f1")), places=12)

    def test_fidelity_consistency_and_draw_stability_survivor_bias_guard(self) -> None:
        """Regression [P1-5] & [P2-1]: same_estimand=False keys & 18/20 zero-draw survivor guard."""
        rng = np.random.default_rng(2026)
        ref = rng.normal(size=(3, 8))
        draws = ref[:, None, :] + rng.normal(loc=0.05, scale=0.2, size=(3, 20, 8))

        fid_true = reference_fidelity_v3(draws, ref, same_estimand=True)
        fid_false = reference_fidelity_v3(draws, ref, same_estimand=False)
        self.assertEqual(set(fid_true.keys()), set(fid_false.keys()))
        np.testing.assert_allclose(fid_true["expected_rmse"] ** 2, fid_true["expected_mse"], atol=1e-14)
        np.testing.assert_allclose(fid_true["centered_expected_rmse"] ** 2, fid_true["centered_expected_mse"], atol=1e-14)
        np.testing.assert_allclose(
            fid_true["centered_expected_mse"],
            fid_true["centered_bias_sq"] + fid_true["centered_variance"],
            atol=1e-14,
        )

        # Affine invariance of pairwise_rank_rho
        stab_raw = draw_stability_v3(draws)
        stab_shrunk = draw_stability_v3(1e-5 * draws + 3.7)
        np.testing.assert_allclose(stab_raw["pairwise_rank_rho"], stab_shrunk["pairwise_rank_rho"])

        # Regression [P1-5]: 18/20 all-zero draws + 2 identical draws on (2, 20, 8)
        deg_draws = np.zeros((2, 20, 8), dtype=float)
        deg_draws[:, 0, 0] = 1.0
        deg_draws[:, 1, 0] = 1.0
        stab_deg = draw_stability_v3(deg_draws)
        self.assertEqual(stab_deg["all_zero_rate"].shape, (2,))
        np.testing.assert_allclose(stab_deg["all_zero_rate"], [0.9, 0.9])
        self.assertTrue(np.all(np.isnan(stab_deg["pairwise_rank_rho"])))

        # Regression [R2-P1-4]: 19/20 zero draws (or literal NaN draws) in reference_fidelity_v3 -> NaN
        ref12 = np.tile(np.arange(8, dtype=float), (12, 1))
        deg19 = np.zeros((12, 20, 8), dtype=float)
        deg19[:, 0, :] = ref12  # 1 lucky draw, 19 constant zero draws
        fid_deg19 = reference_fidelity_v3(deg19, ref12)
        self.assertTrue(np.all(np.isnan(fid_deg19["spearman"])))
        self.assertTrue(np.all(np.isnan(fid_deg19["pcc"])))

        nan_est = np.tile(ref12[:, None, :], (1, 20, 1))
        nan_est[0, 1:, :] = np.nan  # literal NaNs must NOT be silently skipped!
        fid_nan_est = reference_fidelity_v3(nan_est, ref12)
        self.assertTrue(np.isnan(fid_nan_est["spearman"][0]))
        self.assertTrue(np.isnan(fid_nan_est["centered_expected_rmse"][0]))

        # Regression [R2-P1-4]: 1D fid["spearman"] and 2D fid["spearman_draws"] give 100% identical inference
        honest_a = ref12[:, None, :] + rng.normal(scale=0.8, size=(12, 20, 8))
        honest_b = ref12[:, None, :] + rng.normal(scale=1.2, size=(12, 20, 8))
        honest_a[0, 0, :] = 0.0  # 1/20 constant draw in Market 0 (95% valid >= 50%)
        fid_ha = reference_fidelity_v3(honest_a, ref12)
        fid_hb = reference_fidelity_v3(honest_b, ref12)
        inf_1d = market_level_inference_v3(fid_ha["spearman"], fid_hb["spearman"], seed=20261202)
        inf_2d = market_level_inference_v3(fid_ha["spearman_draws"], fid_hb["spearman_draws"], seed=20261202)
        self.assertFalse(inf_1d["has_nonfinite_markets"])
        self.assertAlmostEqual(inf_1d["mean"], inf_2d["mean"], places=14)
        self.assertAlmostEqual(inf_1d["p_sign_flip_exact"], inf_2d["p_sign_flip_exact"], places=14)

    def test_downstream_exact_and_sampled_m20_plus_nan_micro_inference(self) -> None:
        """Regression [P0-2] & [P1-5]: NaN/5e-16 inference & scalable M=20 downstream utility."""
        m = 4
        u_ref = np.linspace(0.0, 1.0, 1 << m)
        u_test = np.linspace(0.0, 2.0, 1 << m)
        phi_tied = np.array([1.0, 1.0, 1.0, 0.0])
        ref_phi = np.array([0.1, 0.2, 0.3, 0.4])
        res = downstream_utility_v3(phi_tied, ref_phi, u_ref, u_test, k=2)
        self.assertAlmostEqual(res["test_utility_at_k"], float(np.mean([u_test[3], u_test[5], u_test[6]])), places=12)

        # Scalable M=20 sampled downstream utility without 2^20 dense arrays
        phi_20 = np.arange(20, dtype=float)
        ref_20 = np.arange(20, dtype=float)[::-1]
        sampled_res = downstream_sampled_utility_v3(
            phi_20,
            lambda mask: float(mask.bit_count()) * 0.05 + (0.01 if (mask & (1 << 19)) else 0.0),
            ref_phi=ref_20,
            u_ref_candidates={(1 << 10) - 1: 0.4, sum(1 << i for i in range(10, 20)): 0.9},
            k=10,
        )
        self.assertEqual(sampled_res["k"], 10)
        self.assertLessEqual(sampled_res["n_test_coalitions_evaluated"], 3)
        self.assertEqual(sampled_res["sampled_pool_regret_at_k"], 0.0)

        # Regression [R2-P1-3]: exact O(M) tie symmetry on M=20 & O(max_masks * M) speed at M=30
        phi_zero_20 = np.zeros(20, dtype=float)
        ov_first = downstream_sampled_utility_v3(
            phi_zero_20,
            lambda msk: 0.5,
            ref_phi=np.array([1.0] * 10 + [0.0] * 10),
            k=10,
        )["overlap_at_k"]
        ov_last = downstream_sampled_utility_v3(
            phi_zero_20,
            lambda msk: 0.5,
            ref_phi=np.array([0.0] * 10 + [1.0] * 10),
            k=10,
        )["overlap_at_k"]
        self.assertAlmostEqual(ov_first, 0.5, places=12)
        self.assertAlmostEqual(ov_last, 0.5, places=12)
        np.testing.assert_allclose(top_k_inclusion_probs(phi_zero_20, 10), 0.5)

        t0 = time.perf_counter()
        res_m30 = downstream_sampled_utility_v3(
            np.zeros(30, dtype=float),
            lambda msk: 0.5,
            ref_phi=np.arange(30, dtype=float),
            k=15,
            max_tie_evals=32,
        )
        self.assertLess(time.perf_counter() - t0, 0.2)
        self.assertAlmostEqual(res_m30["overlap_at_k"], 0.5, places=12)
        self.assertEqual(len(sample_top_k_coalition_masks(np.zeros(30), 15, max_masks=16)), 16)
        with self.assertRaises(ValueError):
            top_k_coalition_masks(np.zeros(30), 15)

        adv = adverse_robustness_v3(
            phi_clean=np.array([0.2, 0.2, 0.2, 0.2]),
            phi_adv=np.array([0.2, -0.3, 0.2, 0.2]),
            ref_clean=np.array([0.2, 0.2, 0.2, 0.2]),
            ref_adv=np.array([0.2, -0.25, 0.2, 0.2]),
            adv_targets=[1],
            u_test_adv=u_test,
        )
        self.assertEqual(adv["detection_auroc"], 1.0)

        # Regression [P0-2]: 1 NaN market -> p_sign_flip_exact == NaN (NEVER 0.0!)
        a_nan = np.array([np.nan, 0.52, 0.49, 0.51, 0.50, 0.48, 0.53, 0.50, 0.49, 0.51, 0.50, 0.52])
        b_nan = np.array([0.50, 0.52, 0.49, 0.51, 0.50, 0.48, 0.53, 0.50, 0.49, 0.51, 0.50, 0.52])
        inf_nan = market_level_inference_v3(a_nan, b_nan)
        self.assertTrue(inf_nan["has_nonfinite_markets"])
        self.assertTrue(np.isnan(inf_nan["p_sign_flip_exact"]))
        self.assertTrue(np.isnan(inf_nan["p_wilcoxon"]))

        # Holm-Bonferroni preserves NaN while adjusting finite entries
        adj_nan = holm_bonferroni([np.nan, 0.04, 0.01, 0.20])
        self.assertTrue(np.isnan(adj_nan[0]))
        np.testing.assert_allclose(adj_nan[1:], [0.08, 0.03, 0.20])

        # Regression [P0-2]: 8 markets strict dominance at 5e-16 -> exact p = 2/256 = 0.0078125
        inf_tiny = market_level_inference_v3(np.full(8, 1e-15), np.full(8, 5e-16))
        self.assertAlmostEqual(inf_tiny["p_sign_flip_exact"], 2.0 / 256.0, places=12)
        assert_no_retired_metrics(inf_tiny)

    @unittest.skipUnless((DATA_V2 / "adult/features.npy").is_file(), "Requires prepared benchmark_v2 arrays")
    def test_dev_guard_blocks_blind_pools_and_works_on_adult_dev_with_pool_anchor(self) -> None:
        for blind_ds in ("bank_marketing", "credit_card_default", "covertype", "civilcomments", "ag_news"):
            with self.assertRaises(BlindPoolAccessError):
                guarded_dev_dataset(blind_ds)
        ds = guarded_dev_dataset("adult")
        with self.assertRaises(BlindPoolAccessError):
            ds.pool("val_pool_idx")
        X_dev_train, _ = ds.pool("dev_train_idx")
        X_dev_val, y_dev_val = ds.pool("dev_val_idx")
        spec = get_v3_spec("adult")
        anchor = FixedPoolAnchorStats.from_seller_pool(X_dev_train, spec)
        self.assertGreater(float(anchor.fill_vector[0]), 30.0)  # realistic Adult age (~38.8), not 0.0!
        draws = natural_disjoint_val_draws(len(X_dev_val), 50, max_draws=8, seed=20261202)
        masker = SemanticUnitMasker(spec, anchor, mode="louo")
        purity = verify_sample_wise_purity(masker, X_dev_val[draws[0]], y_dev_val[draws[0]])
        self.assertTrue(purity["passed"])

    def test_pool_median_breakdown_point_and_deterministic_kfold_blur_text_maskers(self) -> None:
        """Verify 50%-breakdown pool_median anchor, kfold tabular/text maskers, and SpatialBlurPatchMasker."""
        rng = np.random.default_rng(2026)
        spec_adult = get_v3_spec("adult")
        X_clean = rng.normal(loc=40.0, scale=4.0, size=(240, spec_adult.dim)).astype(np.float32)
        # Ensure valid One-Hot simplices on categorical columns
        for s, e in spec_adult.onehot_groups:
            X_clean[:, s:e] = 0.0
            X_clean[:, s] = 1.0
        X_poisoned = X_clean.copy()
        # 1 out of 8 sellers (30/240 rows = 12.5% < 50%) injects +1e6 extreme outlier features
        X_poisoned[:30, list(spec_adult.continuous_indices)] = 1e6

        anc_default_med = FixedPoolAnchorStats.from_seller_pool(X_poisoned, spec_adult)
        anc_mean = FixedPoolAnchorStats.from_seller_pool(X_poisoned, spec_adult, cont_fill="pool_mean")
        self.assertTrue(anc_default_med.source.startswith("pool_median+"))
        # Median stays right on clean manifold (~40), whereas pool_mean explodes > 1e5
        self.assertLess(float(np.max(np.abs(anc_default_med.fill_vector[list(spec_adult.continuous_indices)] - 40.0))), 5.0)
        self.assertGreater(float(np.min(anc_mean.fill_vector[list(spec_adult.continuous_indices)])), 1e5)

        # Deterministic K-Fold unit masker partitions all semantic units cleanly
        kf_tab = SemanticUnitMasker(spec_adult, anc_default_med, mode="kfold", n_masks=6, seed=20261202)
        self.assertTrue(verify_sample_wise_purity(kf_tab, X_clean[:20])["passed"])
        self.assertTrue(verify_coalition_invariant_masker([kf_tab, kf_tab], X_clean[:20])["passed"])

        # SpatialBlurPatchMasker LOUO passes purity, coalition invariance, and CostLedgerV3
        spec_p8 = get_v3_spec("cifar10_raw_patch8_reencoded")
        blur_louo = SpatialBlurPatchMasker(spec_p8, mode="louo", blur_kernel=7)
        X_img = rng.uniform(0.0, 255.0, size=(8, 3072)).astype(np.float32)
        self.assertTrue(verify_sample_wise_purity(blur_louo, X_img)["passed"])
        self.assertTrue(verify_coalition_invariant_masker([blur_louo, blur_louo], X_img)["passed"])
        blur_ledger = CostLedgerV3(requires_encoder_accounting=True, n_models_sharing_encoder=255)
        z_blur = blur_louo.encode_masked_views(
            X_img, lambda flat: np.ones((len(flat), 512), dtype=np.float32), blur_ledger
        )
        self.assertEqual(z_blur.shape, (16, 8, 512))
        blur_ledger.record_masked_forwards(255 * 16 * 8)
        self.assertEqual(blur_ledger.validate()["n_encoder_forwards"], 128)

        # Deterministic K-Fold RawTextSpanMasker (`mode='kfold', n_masks=8`)
        kf_txt = RawTextSpanMasker(mode="kfold", n_masks=8, seed=20261202)
        docs = [
            "two words",  # 2-word short text -> cycles Leave-One-Word-Out, always >=1 unmasked word
            "one two three four five six seven eight nine ten eleven twelve",
        ]
        self.assertTrue(verify_text_sample_wise_purity(kf_txt, docs)["passed"])
        views_txt = kf_txt.mask_texts(docs)
        self.assertEqual(len(views_txt), 8)
        for k in range(8):
            self.assertEqual(views_txt[k][0].split().count("[MASK]"), 1)
        # On 12-token doc, each of the 12 words is masked in EXACTLY 1 of the 8 folds!
        total_masks_doc1 = sum(views_txt[k][1].split().count("[MASK]") for k in range(8))
        self.assertEqual(total_masks_doc1, 12)


if __name__ == "__main__":
    unittest.main()
