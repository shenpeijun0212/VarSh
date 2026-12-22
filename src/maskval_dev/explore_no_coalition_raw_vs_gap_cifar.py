"""No-Coalition Single-Model Validation Benchmark (`mode="dev"` ONLY):
Compares pure single-sample input masking (ZERO coalition Shapley game, ZERO cross-model EB calibration,
ZERO buyer validation-set neighbor/same-class smoothing!) across 3 clean settings:

1. `CIFAR-10` Setting A (Models trained on frozen ResNet-18 512d GAP):
   - Unmasked Hard Accuracy vs Unmasked Soft Prob / Brier
   - Masking on 512d GAP vector (`ZeroDrop15`, `TrainMean15`, `TrainMarg15`)
   - Masking on RAW 32x32x3 Image Pixels (`Cutout8x8`, `Patch4x4_15_Mean`, `Patch4x4_25_Mean`, `Patch4x4_15_TrainMarg`) -> ResNet-18 -> Classifier!
2. `CIFAR-10` Setting B (Models trained DIRECTLY on Raw 32x32x3 = 3072d Pixels, NO pretrained ResNet-18!):
   - Unmasked Hard Accuracy vs Unmasked Soft Prob / Brier
   - Spatial Patch Masking (`Cutout8x8`, `Patch4x4_15_Mean`, `Patch4x4_25_Mean`, `Patch4x4_15_TrainMarg`) & Indep Pixel Masking
3. `Adult` Setting C (Models trained on Raw 91d Tabular Features, NO coalitions — both `Accuracy` and `Binary F1`):
   - Unmasked Hard vs Unmasked Soft Prob / Soft-F1 vs Pure Tabular Masking (`TrainMarg15`, `TrainMean15`)

In each setting, we train 16 independent single models per architecture (`LR, MLP, GBDT, SVM`) spanning training sizes
from `60` to `2,400` rows (via `infra.materialize_coalition_bank` + `CompiledCoalitionBank`), and score each model
STRICTLY ON ITS OWN (`0` cross-model calibration!) across 16 disjoint `n=50` draws and 8 disjoint `n=100` draws against `4,000`-row `dev_ref`.
"""

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path
import pickle
from time import perf_counter

import exp_infra as infra
import numpy as np
from exp_infra import metrics_v2 as m
from exp_infra.access_guard import DEFAULT_LOG

from .explore_ws1b_stratum_audit import soft_f1_utility
from .fast_predict import predict_hard_only
from .masks import point_scores, reduce_scores, smooth_points
from .splits import build_dev_buckets

RAW_CIFAR_DIR = (Path(__file__).resolve().parents[2] / "data/raw/cifar10/cifar-10-batches-py")
RESNET_WEIGHTS = Path("data/benchmark_v2/weights/checkpoints/resnet18-f37072fd.pth")

_ENC_STATE = {}


def load_raw_cifar_for_indices(row_indices: np.ndarray) -> np.ndarray:
    batch_idx_map = np.load("data/benchmark_v2/cifar10/batch_image_index.npy")
    names = [f"data_batch_{i}" for i in range(1, 6)] + ["test_batch"]
    batches = []
    for name in names:
        with (RAW_CIFAR_DIR / name).open("rb") as f:
            d = pickle.load(f, encoding="bytes")
        batches.append(d[b"data"].reshape(10000, 3, 32, 32))
    all_imgs = np.concatenate(batches, axis=0)
    flat_pos = batch_idx_map[row_indices, 0] * 10000 + batch_idx_map[row_indices, 1]
    return all_imgs[flat_pos]


def _init_resnet_worker():
    import torch

    torch.set_num_threads(2)


def _encode_resnet_chunk(bounds):
    import torch
    import torch.nn.functional as F

    st, ed = bounds
    model = _ENC_STATE["model"]
    imgs = _ENC_STATE["imgs"]
    mean = _ENC_STATE["mean"]
    std = _ENC_STATE["std"]
    out = np.empty((ed - st, 512), dtype=np.float32)
    with torch.inference_mode():
        for i in range(st, ed, 32):
            j = min(i + 32, ed)
            t = torch.from_numpy(imgs[i:j]).float().div_(255.0)
            t = F.interpolate(t, (224, 224), mode="bilinear", align_corners=False, antialias=True)
            t.sub_(mean).div_(std)
            out[i - st : j - st] = model(t.contiguous(memory_format=torch.channels_last)).numpy()
    return st, out


def _gpu_encode_child(imgs_arr, out_shm_name, out_shape):
    """Run GPU ResNet-18 encoding inside an isolated child process so main process NEVER calls CUDA directly."""
    from multiprocessing.shared_memory import SharedMemory
    import torch
    import torch.nn.functional as F
    from torchvision.models import resnet18

    shm = SharedMemory(name=out_shm_name)
    try:
        out = np.ndarray(out_shape, dtype=np.float32, buffer=shm.buf)
        dev = torch.device("cuda:0")
        model = resnet18(weights=None)
        model.load_state_dict(torch.load(RESNET_WEIGHTS, map_location="cpu", weights_only=True))
        model.fc = torch.nn.Identity()
        model = model.eval().requires_grad_(False).to(dev, memory_format=torch.channels_last)
        mean = torch.tensor([0.485, 0.456, 0.406], device=dev)[None, :, None, None]
        std = torch.tensor([0.229, 0.224, 0.225], device=dev)[None, :, None, None]
        with torch.inference_mode():
            for i in range(0, len(imgs_arr), 256):
                j = min(i + 256, len(imgs_arr))
                t = torch.from_numpy(imgs_arr[i:j]).to(dev, dtype=torch.float32).div_(255.0)
                t = F.interpolate(t, (224, 224), mode="bilinear", align_corners=False, antialias=True)
                t.sub_(mean).div_(std)
                out[i:j] = model(t.contiguous(memory_format=torch.channels_last)).cpu().numpy()
    finally:
        shm.close()


def encode_images_resnet18(imgs_uint8_or_float: np.ndarray, hw) -> np.ndarray:
    """Encode `(M, 3, 32, 32)` [0..255] images with exact frozen V2 ResNet-18 (isolated GPU child or 32-worker CPU)."""
    if hw.gpu_available and len(hw.gpu_devices) > 0:
        with infra.SharedMemoryArena() as arena:
            placeholder = np.empty((len(imgs_uint8_or_float), 512), dtype=np.float32)
            ref = arena.put(placeholder)
            ctx = get_context("spawn")
            proc = ctx.Process(target=_gpu_encode_child, args=(imgs_uint8_or_float, ref.name, ref.shape))
            proc.start()
            proc.join()
            if proc.exitcode == 0:
                blk, arr = ref.attach()
                try:
                    return arr.copy()
                finally:
                    blk.close()

    import torch
    from torchvision.models import resnet18

    torch.set_num_threads(1)
    model = resnet18(weights=None)
    model.load_state_dict(torch.load(RESNET_WEIGHTS, map_location="cpu", weights_only=True))
    model.fc = torch.nn.Identity()
    model = model.eval().requires_grad_(False).to(memory_format=torch.channels_last)
    _ENC_STATE["model"] = model
    _ENC_STATE["imgs"] = imgs_uint8_or_float
    _ENC_STATE["mean"] = torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
    _ENC_STATE["std"] = torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]
    n_tot = len(imgs_uint8_or_float)
    step = 128
    shards = [(i, min(i + step, n_tot)) for i in range(0, n_tot, step)]
    out = np.empty((n_tot, 512), dtype=np.float32)
    try:
        with ProcessPoolExecutor(
            min(32, hw.physical_cores), mp_context=get_context("fork"), initializer=_init_resnet_worker
        ) as pool:
            for st, chunk in pool.map(_encode_resnet_chunk, shards):
                out[st : st + len(chunk)] = chunk
    finally:
        _ENC_STATE.clear()
    return out


def make_raw_pixel_masks(imgs_val: np.ndarray, imgs_train: np.ndarray, k_views: int = 8, seed: int = 20261202):
    rng = np.random.default_rng(seed)
    n = len(imgs_val)
    base = imgs_val.astype(np.float32)
    train_mean_pix = imgs_train.mean(axis=0, dtype=np.float32)
    self_ch_mean = base.mean(axis=(2, 3), keepdims=True)

    # 1. Cutout 8x8 (1 square = 6.25% area, filled with image's own RGB mean)
    cut8 = np.broadcast_to(base, (k_views, n, 3, 32, 32)).copy()
    # 2. Cutout 12x12 (1 square = 14.1% area, filled with image's own RGB mean)
    cut12 = np.broadcast_to(base, (k_views, n, 3, 32, 32)).copy()
    r8 = rng.integers(0, 32 - 8 + 1, size=(k_views, n))
    c8 = rng.integers(0, 32 - 8 + 1, size=(k_views, n))
    r12 = rng.integers(0, 32 - 12 + 1, size=(k_views, n))
    c12 = rng.integers(0, 32 - 12 + 1, size=(k_views, n))
    for kv in range(k_views):
        for i in range(n):
            cut8[kv, i, :, int(r8[kv, i]) : int(r8[kv, i]) + 8, int(c8[kv, i]) : int(c8[kv, i]) + 8] = self_ch_mean[
                i, :, 0, 0
            ][:, None, None]
            cut12[kv, i, :, int(r12[kv, i]) : int(r12[kv, i]) + 12, int(c12[kv, i]) : int(c12[kv, i]) + 12] = self_ch_mean[
                i, :, 0, 0
            ][:, None, None]

    # 3 & 4. 4x4 patch grid (15% and 25% dropped, filled with train mean or random train image patch)
    p15_mean = np.broadcast_to(base, (k_views, n, 3, 32, 32)).copy()
    p25_mean = np.broadcast_to(base, (k_views, n, 3, 32, 32)).copy()
    p15_marg = np.broadcast_to(base, (k_views, n, 3, 32, 32)).copy()
    don_idx = rng.integers(0, len(imgs_train), size=(k_views, n))
    for gy in range(8):
        for gx in range(8):
            ys, xs = slice(4 * gy, 4 * (gy + 1)), slice(4 * gx, 4 * (gx + 1))
            g15 = rng.random((k_views, n)) < 0.15
            g25 = rng.random((k_views, n)) < 0.25
            g15m = rng.random((k_views, n)) < 0.15
            p15_mean[:, :, :, ys, xs] = np.where(
                g15[:, :, None, None, None], train_mean_pix[None, None, :, ys, xs], base[None, :, :, ys, xs]
            )
            p25_mean[:, :, :, ys, xs] = np.where(
                g25[:, :, None, None, None], train_mean_pix[None, None, :, ys, xs], base[None, :, :, ys, xs]
            )
            don_patch = imgs_train[don_idx][:, :, :, ys, xs].astype(np.float32)
            p15_marg[:, :, :, ys, xs] = np.where(
                g15m[:, :, None, None, None], don_patch, base[None, :, :, ys, xs]
            )

    return {
        "RawPix_Cutout8x8": cut8,
        "RawPix_Cutout12x12": cut12,
        "RawPix_Patch4x4_15_Mean": p15_mean,
        "RawPix_Patch4x4_25_Mean": p25_mean,
        "RawPix_Patch4x4_15_TrainMarg": p15_marg,
    }


def make_gap512_masks(x_val: np.ndarray, x_train: np.ndarray, k_views: int = 8, seed: int = 20261203):
    rng = np.random.default_rng(seed)
    n, d = x_val.shape
    tr_mean = x_train.mean(axis=0, dtype=np.float32)

    drop15 = np.broadcast_to(x_val, (k_views, n, d)).copy()
    drop15[rng.random((k_views, n, d)) < 0.15] = 0.0
    drop15 /= 0.85

    blk_mean = np.broadcast_to(x_val, (k_views, n, d)).copy()
    blk_marg = np.broadcast_to(x_val, (k_views, n, d)).copy()
    don_arr = x_train[rng.integers(0, len(x_train), size=(k_views, n))]
    for lo in range(0, 512, 32):
        hi = lo + 32
        gm = rng.random((k_views, n)) < 0.15
        blk_mean[:, :, lo:hi] = np.where(gm[:, :, None], tr_mean[None, None, lo:hi], x_val[None, :, lo:hi])
        gd = rng.random((k_views, n)) < 0.15
        blk_marg[:, :, lo:hi] = np.where(gd[:, :, None], don_arr[:, :, lo:hi], x_val[None, :, lo:hi])

    return {
        "GAP512_ZeroDrop15": drop15,
        "GAP512_TrainMean15": blk_mean,
        "GAP512_TrainMarg15": blk_marg,
    }


def build_16_independent_model_banks(
    x_train, y_train, continuous_indices, n_classes, hw, seed=202601, archs=("LR", "MLP", "GBDT", "SVM")
):
    """Use `infra.materialize_coalition_bank` with 16 prefix/singleton masks (`[1, 3, 7, ..., 65535]`, NO Shapley solver!)
    to materialize 16 independent single models spanning sample sizes ~60..2400 via `/dev/shm` + LPT parallelism!
    """
    sellers, _ = infra.guarded_market(
        y_train, seed, "quantity", mode="dev", dataset="synthetic", m=16, per_seller=150, minimum=40
    )
    rng = np.random.default_rng(seed + 7)
    perm = rng.permutation(16)
    masks_16 = []
    cur = 0
    for j in perm:
        cur |= 1 << int(j)
        masks_16.append(cur)

    banks = {}
    for arch in archs:
        bank = infra.materialize_coalition_bank(
            x_train,
            y_train,
            sellers,
            arch,
            continuous_indices=continuous_indices,
            seed=seed,
            masks=masks_16,
            workers=min(16, hw.physical_cores),
            cache_dir=None,
            n_classes=n_classes,
        )
        eng = infra.CompiledCoalitionBank(bank, device="auto", workers=16)
        banks[arch] = (bank, eng)
    return banks


def evaluate_no_coalition_banks(banks, x_val, y_val, x_ref, y_ref, masked_feature_sets, buckets, metric="accuracy", n_classes=10):
    n_val_pool = len(y_val)
    k_views = next(iter(masked_feature_sets.values())).shape[0]
    results = []

    # Stack all masked queries once for fast vectorized `predict_hard_only`!
    mnames = list(masked_feature_sets.keys())
    big_queries = np.concatenate([masked_feature_sets[k].reshape(-1, x_val.shape[1]) for k in mnames], axis=0)

    for arch, (bank, eng) in banks.items():
        _, h_ref = eng.evaluate(x_ref)
        v_ref = infra.hard_utility(h_ref, y_ref, metric, n_classes)  # (16,)

        p_val, h_val = eng.evaluate(x_val)  # (16, N_val, C), (16, N_val)
        h_big = predict_hard_only(bank, eng, big_queries, workers=24)
        chunks = np.split(h_big, len(mnames), axis=1)
        h_masked = {
            mn: ch.reshape(len(h_val), k_views, n_val_pool).transpose(1, 0, 2)
            for mn, ch in zip(mnames, chunks)
        }  # each shape (k_views, 16, N_val)

        for n_bud in (50, 100):
            draw_slices = [b[n_bud] for b in buckets]
            if n_bud == 50:
                draw_slices = [b[50] for b in buckets] + [b[100][50:100] for b in buckets]

            per_method_scores = defaultdict(list)
            for ids in draw_slices:
                yi = y_val[ids]
                hi = h_val[:, ids]
                pi = p_val[:, ids, :]

                u_hard = infra.hard_utility(hi, yi, metric, n_classes)
                per_method_scores["Unmasked_Hard"].append(u_hard)
                per_method_scores["Unmasked_SoftExpect"].append(soft_f1_utility(pi, yi, metric, n_classes))
                if metric == "accuracy":
                    eye_y = np.eye(n_classes)[yi][None, :, :]
                    brier_acc = (1.0 - 0.5 * np.sum((pi - eye_y) ** 2, axis=-1)).mean(axis=1)
                    per_method_scores["Unmasked_OneMinusBrier"].append(brier_acc)

                anc20 = np.full(len(yi), 0.2)
                vw80 = np.full((k_views, len(yi)), 0.8 / k_views)
                anc0 = np.zeros(len(yi))
                vw100 = np.full((k_views, len(yi)), 1.0 / k_views)
                for mn, hm_v in h_masked.items():
                    hm_sub = hm_v[:, :, ids]
                    sm_pure = smooth_points(hi, hm_sub, anc0, vw100, yi, metric, n_classes)
                    sm_anc = smooth_points(hi, hm_sub, anc20, vw80, yi, metric, n_classes)
                    per_method_scores[mn + "_Pure"].append(reduce_scores(sm_pure.mean(axis=1), metric))
                    per_method_scores[mn + "_Anc20"].append(reduce_scores(sm_anc.mean(axis=1), metric))

            for mn, est_list in sorted(per_method_scores.items()):
                est_mat = np.stack(est_list)  # (R_draws, 16)
                # 1. Single-model direct utility RMSE (averaged over all 16 models & draws)
                abs_rmse = float(np.sqrt(np.mean((est_mat - v_ref[None, :]) ** 2)))
                # 2. Pairwise / relative model-difference RMSE (`centered_rmse`)
                c_est = est_mat - est_mat.mean(axis=1, keepdims=True)
                c_ref = v_ref - v_ref.mean()
                c_rmse = float(np.sqrt(np.mean((c_est - c_ref[None, :]) ** 2)))
                # 3. Model ranking correlation (`PCC` & `Spearman`)
                pcc_v = float(np.mean([m.pcc(row, v_ref) for row in est_mat if np.isfinite(m.pcc(row, v_ref))]))
                rho_v = float(np.mean([m.spearman(row, v_ref) for row in est_mat if np.isfinite(m.spearman(row, v_ref))]))
                results.append(
                    dict(
                        arch=arch,
                        budget=n_bud,
                        method=mn,
                        abs_rmse=abs_rmse,
                        centered_rmse=c_rmse,
                        pcc=pcc_v,
                        spearman=rho_v,
                    )
                )
    return results


def summarize_table(rows):
    grp = defaultdict(list)
    for r in rows:
        grp[r["budget"], r["method"]].append(r)
    out = []
    for (nb, mn), items in sorted(grp.items()):
        out.append(
            dict(
                budget=nb,
                method=mn,
                abs_rmse=float(np.mean([x["abs_rmse"] for x in items])),
                centered_rmse=float(np.mean([x["centered_rmse"] for x in items])),
                pcc=float(np.mean([x["pcc"] for x in items])),
                spearman=float(np.mean([x["spearman"] for x in items])),
            )
        )
    return out


def run():
    if DEFAULT_LOG.exists():
        raise RuntimeError("Blind access audit log exists!")
    infra.configure_single_thread_blas()
    hw = infra.probe_hardware()
    t0 = perf_counter()

    # ================= CIFAR-10 DATA =================
    cifar = infra.GuardedDataset("cifar10", mode="dev")
    x_tr_gap, y_tr = cifar.pool("dev_train_idx")
    x_v_gap, y_v = cifar.pool("dev_val_idx")
    x_r_gap, y_r = cifar.pool("dev_ref_idx")

    buckets_full = build_dev_buckets(y_v, budgets=[50, 100, 200])
    eval_val_ids = np.concatenate([b[100] for b in buckets_full])  # 800 validation images
    id_remap = {int(old): idx for idx, old in enumerate(eval_val_ids)}
    buckets = [
        {50: np.array([id_remap[int(r)] for r in b[50]]), 100: np.array([id_remap[int(r)] for r in b[100]])}
        for b in buckets_full
    ]

    imgs_tr = load_raw_cifar_for_indices(cifar.indices("dev_train_idx"))
    imgs_v800 = load_raw_cifar_for_indices(cifar.indices("dev_val_idx")[eval_val_ids])
    imgs_r = load_raw_cifar_for_indices(cifar.indices("dev_ref_idx"))
    x_v800_gap = x_v_gap[eval_val_ids]
    y_v800 = y_v[eval_val_ids]

    chk = encode_images_resnet18(imgs_v800[:16], hw)
    max_diff = float(np.max(np.abs(chk - x_v800_gap[:16])))
    print(f"[Sanity] ResNet-18 re-encoding max abs diff vs sealed features.npy = {max_diff:.6e} (gpu_available={hw.gpu_available})", flush=True)
    assert max_diff < 1e-4

    out_dir = Path("results/no_coalition_cifar_raw_vs_gap_20261202")
    out_dir.mkdir(parents=True, exist_ok=True)
    enc_cache = out_dir / "encoded_raw_pix_views.npz"

    # --- SETTING A: ResNet-18 Backbone (512d GAP Mask vs Raw 32x32 Pixel Mask -> ResNet-18) ---
    raw_pix_views = make_raw_pixel_masks(imgs_v800, imgs_tr, k_views=8, seed=20261202)
    if enc_cache.exists():
        print("\n>>> [Setting A] Loading cached K=8 Raw-Pixel ResNet-18 encodings...", flush=True)
        with np.load(enc_cache) as zf:
            encoded_raw_pix_views = {k: zf[k] for k in raw_pix_views}
    else:
        print("\n>>> [Setting A] Encoding K=8 Raw-Pixel Masked Views through frozen ResNet-18...", flush=True)
        encoded_raw_pix_views = {}
        for kname, v_imgs in raw_pix_views.items():
            s0 = perf_counter()
            enc_flat = encode_images_resnet18(v_imgs.reshape(-1, 3, 32, 32), hw)
            encoded_raw_pix_views[kname] = enc_flat.reshape(8, len(y_v800), 512)
            print(f"  Encoded {kname}: {v_imgs.shape[0]*v_imgs.shape[1]} images in {perf_counter() - s0:.1f}s", flush=True)
        np.savez_compressed(enc_cache, **encoded_raw_pix_views)

    gap_views = make_gap512_masks(x_v800_gap, x_tr_gap, k_views=8, seed=20261203)
    banks_a = build_16_independent_model_banks(x_tr_gap, y_tr, [], 10, hw, seed=202601)
    res_a = evaluate_no_coalition_banks(
        banks_a, x_v800_gap, y_v800, x_r_gap, y_r, {**gap_views, **encoded_raw_pix_views}, buckets, "accuracy", 10
    )

    # --- SETTING B: Models Trained DIRECTLY on Raw 32x32x3 = 3072d Pixels (NO ResNet-18!) ---
    print("\n>>> [Setting B] Training & Evaluating 16 Independent Models x 4 Archs DIRECTLY on Raw 3072d Pixels...", flush=True)
    x_tr_raw = imgs_tr.reshape(len(imgs_tr), -1).astype(np.float32) / 255.0
    x_v800_raw = imgs_v800.reshape(len(imgs_v800), -1).astype(np.float32) / 255.0
    x_r_raw = imgs_r.reshape(len(imgs_r), -1).astype(np.float32) / 255.0

    banks_b = build_16_independent_model_banks(x_tr_raw, y_tr, [], 10, hw, seed=202602, archs=("LR", "MLP", "SVM"))
    rng_b = np.random.default_rng(20261204)
    pdrop15 = np.broadcast_to(x_v800_raw, (8, len(y_v800), 3072)).copy()
    tr_pix_mean_flat = x_tr_raw.mean(axis=0)
    pdrop15 = np.where(rng_b.random(pdrop15.shape) < 0.15, tr_pix_mean_flat[None, None, :], pdrop15)
    views_b = {
        "Raw3072_IndepPixel15_Mean": pdrop15,
        "Raw3072_Cutout8x8": raw_pix_views["RawPix_Cutout8x8"].reshape(8, len(y_v800), 3072) / 255.0,
        "Raw3072_Cutout12x12": raw_pix_views["RawPix_Cutout12x12"].reshape(8, len(y_v800), 3072) / 255.0,
        "Raw3072_Patch4x4_15_Mean": raw_pix_views["RawPix_Patch4x4_15_Mean"].reshape(8, len(y_v800), 3072) / 255.0,
        "Raw3072_Patch4x4_25_Mean": raw_pix_views["RawPix_Patch4x4_25_Mean"].reshape(8, len(y_v800), 3072) / 255.0,
        "Raw3072_Patch4x4_15_TrainMarg": raw_pix_views["RawPix_Patch4x4_15_TrainMarg"].reshape(8, len(y_v800), 3072) / 255.0,
    }
    res_b = evaluate_no_coalition_banks(banks_b, x_v800_raw, y_v800, x_r_raw, y_r, views_b, buckets, "accuracy", 10)

    # --- SETTING C: Adult Raw 91d Tabular Features (NO coalitions — Accuracy & Binary F1) ---
    print("\n>>> [Setting C] Training & Evaluating 16 Independent Models x 4 Archs on Adult Raw Tabular Features...", flush=True)
    adult = infra.GuardedDataset("adult", mode="dev")
    xa_tr, ya_tr = adult.pool("dev_train_idx")
    xa_v, ya_v = adult.pool("dev_val_idx")
    xa_r, ya_r = adult.pool("dev_ref_idx")
    b_adult_full = build_dev_buckets(ya_v, budgets=[50, 100, 200])
    aid_eval = np.concatenate([b[100] for b in b_adult_full])
    a_remap = {int(old): idx for idx, old in enumerate(aid_eval)}
    b_adult = [
        {50: np.array([a_remap[int(r)] for r in b[50]]), 100: np.array([a_remap[int(r)] for r in b[100]])}
        for b in b_adult_full
    ]
    xa_v800, ya_v800 = xa_v[aid_eval], ya_v[aid_eval]
    banks_c = build_16_independent_model_banks(xa_tr, ya_tr, adult.schema["continuous_indices"], 2, hw, seed=202601)
    prober_a15 = infra.MaskProber(xa_tr, onehot_groups=list(adult.schema["onehot_groups"].values()), seed=20261205)
    prober_a25 = infra.MaskProber(xa_tr, onehot_groups=list(adult.schema["onehot_groups"].values()), seed=20261206)
    xa_tr_mean = xa_tr.mean(axis=0)
    rng_am = np.random.default_rng(20261207)
    tab_mean15 = np.broadcast_to(xa_v800, (8, len(ya_v800), xa_v800.shape[1])).copy()
    for grp_cols in prober_a15.groups:
        g_m = rng_am.random((8, len(ya_v800))) < 0.15
        tab_mean15[:, :, grp_cols] = np.where(g_m[:, :, None], xa_tr_mean[None, None, grp_cols], xa_v800[None, :, grp_cols])
    views_c = {
        "Tab_TrainMarg15": np.stack(list(prober_a15.views(xa_v800, k=8, rate=0.15, fill="marginal"))),
        "Tab_TrainMarg25": np.stack(list(prober_a25.views(xa_v800, k=8, rate=0.25, fill="marginal"))),
        "Tab_TrainMean15": tab_mean15,
    }
    res_c_f1 = evaluate_no_coalition_banks(banks_c, xa_v800, ya_v800, xa_r, ya_r, views_c, b_adult, "binary_f1", 2)
    res_c_acc = evaluate_no_coalition_banks(banks_c, xa_v800, ya_v800, xa_r, ya_r, views_c, b_adult, "accuracy", 2)

    if DEFAULT_LOG.exists():
        raise RuntimeError("Blind access audit log exists!")

    out_dir = Path("results/no_coalition_cifar_raw_vs_gap_20261202")
    out_dir.mkdir(parents=True, exist_ok=True)
    sum_a = summarize_table(res_a)
    sum_b = summarize_table(res_b)
    sum_c_f1 = summarize_table(res_c_f1)
    sum_c_acc = summarize_table(res_c_acc)

    (out_dir / "results.json").write_text(
        json.dumps(
            {
                "cifar_setting_a_resnet18": sum_a,
                "cifar_setting_a_by_arch": res_a,
                "cifar_setting_b_raw3072": sum_b,
                "cifar_setting_b_by_arch": res_b,
                "adult_setting_c_f1": sum_c_f1,
                "adult_setting_c_acc": sum_c_acc,
            },
            indent=2,
        )
        + "\n"
    )

    for title, tbl in (
        ("CIFAR-10 SETTING A: ResNet-18 Backbone (512d GAP Mask vs Raw 32x32 Pixel Mask -> ResNet-18)", sum_a),
        ("CIFAR-10 SETTING B: Trained Directly on Raw 3072d Pixels (No Pretrained Backbone)", sum_b),
        ("ADULT SETTING C1: Raw 91d Tabular Features (Binary F1, No Coalitions)", sum_c_f1),
        ("ADULT SETTING C2: Raw 91d Tabular Features (Accuracy, No Coalitions)", sum_c_acc),
    ):
        print(f"\n==================== {title} ====================")
        for nb in (50, 100):
            print(f"--- Budget n_val = {nb} ---")
            sub = sorted([r for r in tbl if r["budget"] == nb], key=lambda r: r["centered_rmse"])
            for r in sub:
                print(
                    f"  {r['method']:38s} AbsRMSE={r['abs_rmse']:.4f}  cRMSE={r['centered_rmse']:.4f}  "
                    f"PCC={r['pcc']:.4f}  Spearman={r['spearman']:.4f}"
                )
    print(f"\nAll completed in {perf_counter() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    run()
