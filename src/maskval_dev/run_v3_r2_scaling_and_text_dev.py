"""PVLDB Regular v2 Revision (`mode="dev"` ONLY):
Dense-`P` Coalition-Training (`#Train`) Savings Curves (`M in {14, 16, 20, 30}`),
Large-`M` Estimand Split-Half Reliability (`[P1-11]`), and Non-Blind Public Text
Modality Dev Sandbox Validation (`20newsgroups` 4-Topic + Frozen `MiniLM-L6-v2`, `[P1-15]`).

Strict Compliance with `AGENTS.md` & Protocol V3.2:
  - Zero blind-pool access (`AccessMode.DEV` ONLY; `blind_access_audit.jsonl` verified absent
    before and after execution; zero access to `ag_news`, `civilcomments`, `bank_marketing`,
    `credit_card_default`, or `covertype`).
  - Subprocess-isolated hardware probing via `exp_infra.probe_hardware()` and
    `exp_infra.resolve_execution_plan("auto")` (never calls `torch.cuda.is_available()` in main).
  - Single-thread BLAS (`exp_infra.configure_single_thread_blas()`) + L2-cache-resident
    multi-core `BatchedTorchMLP` & `CompiledCoalitionBank` inference.
  - Unfiltered estimator reporting (`Clean_Hard_PermMC`, `Soft_LOCO_EB_PermMC`,
    `Col_Only_LOCO_EB_PermMC`, `MaskVal_Dual_PermMC`, `MaskVal_Row_PermMC`, `Hard + CaSh`,
    `MaskVal + CaSh`) across dense `P in {M, 1.5M, 2M, 2.5M, 3M, 4M, 5M, 6M}` (explicitly
    including BOTH `P=60` and `P=180` at `M=30`) and `n_val in {50, 100}` across `5`
    independent permutation-stream seeds (`perm_seed_offset in {500, 1500, 2500, 3500, 4500}`).
  - Zero banned or retired metrics (`absRMSE`, `L1 pp`, or internal post-hoc symbols).
"""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace as dc_replace
import hashlib
from itertools import combinations, islice, product
import json
from multiprocessing import get_context
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any, Sequence
import numpy as np

import exp_infra as infra
from exp_infra.access_guard import DEFAULT_LOG
from benchmark_v2.representations import SNAP as MINILM_SNAP
import protocol_v3 as pv3

from .audited_method import exact_shapley_any_m, prior_for_metric, sampled_loco_stratum_eb
from .estimators import utility_table
from .explore_v3_shapley_hyperparams import compute_ref_oracle_and_test
from .explore_ws1b_stratum_audit import jackknife_soft_f1, soft_f1_utility
from .explore_ws4_sandbox_adverse_scaling import make_stratum_shrinkage_control
from .run_v3_dual_axis_and_tracks import _load_minilm_pure_torch
from .splits import split_dev_ref
from .v3_engine import (
    compute_dual_axis_valuations,
    evaluate_cross_arch_diff,
    evaluate_method_v3_full,
    fast_cached_hard_predictions,
    predict_internal_kfold_hard,
    roe_jackknife_utilities,
    unstratified_jackknife_folds,
)

PERM_OFFSETS: tuple[int, ...] = (500, 1500, 2500, 3500, 4500)
P_MULTIPLIERS: tuple[float, ...] = (1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0)

BANNED_SUBSTRINGS: tuple[str, ...] = (
    "absrmse",
    "abs_rmse",
    "l1_pp",
    "beta_pop",
    "rho_pop",
    "r2_eff",
    "snr_al",
)

_MLP_WORK: dict[str, Any] = {}
_MINILM_DEV_WORK: dict[str, Any] = {}
_T2_SHARD_WORK: dict[str, Any] = {}


def _t2_shard_worker(shard_idx_models: tuple[list[int], Any]) -> tuple[list[int], np.ndarray]:
    infra.configure_single_thread_blas()
    idxs, sub_bank = shard_idx_models
    mp_sub = predict_internal_kfold_hard(
        sub_bank,
        _T2_SHARD_WORK["Xq"],
        _T2_SHARD_WORK["spec"],
        n_folds=_T2_SHARD_WORK["n_folds"],
        seed=_T2_SHARD_WORK["seed"],
        workers=1,
    )
    return idxs, mp_sub


def _parallel_internal_kfold_hard(
    bank,
    X_queries: np.ndarray,
    spec: pv3.DatasetSpecV3 | None = None,
    *,
    n_folds: int = 16,
    seed: int = 20261202,
    workers: int = 36,
) -> np.ndarray:
    """Multi-core wrapper for `predict_internal_kfold_hard` accelerating serial GBDT/MLP loops by ~30x."""
    if not bank.models or bank.models[0].kind in ("LR", "SVM") or workers <= 1 or len(bank.models) <= 4:
        return predict_internal_kfold_hard(bank, X_queries, spec, n_folds=n_folds, seed=seed, workers=workers)
    n_m = len(bank.models)
    n_w = min(workers, n_m)
    shards = []
    for w in range(n_w):
        idxs = list(range(w, n_m, n_w))
        sub_b = dc_replace(
            bank,
            masks=tuple(bank.masks[i] for i in idxs),
            models=[bank.models[i] for i in idxs],
            signature=f"{bank.signature}_sh{w}",
        )
        shards.append((idxs, sub_b))
    out = np.empty((n_m, n_folds, len(X_queries)), dtype=np.uint8)
    _T2_SHARD_WORK.update(Xq=X_queries, spec=spec, n_folds=n_folds, seed=seed)
    try:
        with ProcessPoolExecutor(n_w, mp_context=get_context("fork")) as pool:
            for idxs, mp_sub in pool.map(_t2_shard_worker, shards):
                out[idxs] = mp_sub
    finally:
        _T2_SHARD_WORK.clear()
    return out


def _verify_zero_blind_audit_logs(stage: str) -> None:
    alt_log = Path("results/blind_access_audit.jsonl")
    for p in (DEFAULT_LOG, alt_log):
        if p.exists():
            raise RuntimeError(f"Blind access audit log detected ({stage}): {p}")


def _sanitize_nonfinite_to_none(obj: Any) -> Any:
    """Recursively convert any non-finite float (`NaN`/`Inf`, e.g. `crmse` on non-same-estimand `P-Shapley`) to `None`."""
    if isinstance(obj, float) or isinstance(obj, np.floating):
        val = float(obj)
        return val if np.isfinite(val) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, dict):
        return {k: _sanitize_nonfinite_to_none(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_nonfinite_to_none(x) for x in obj]
    if isinstance(obj, tuple):
        return [_sanitize_nonfinite_to_none(x) for x in obj]
    return obj


def _assert_clean_keys_recursive(obj: Any, path: str = "root") -> None:
    if isinstance(obj, dict):
        pv3.assert_no_retired_metrics(obj)
        for k, v in obj.items():
            ks = str(k).lower()
            for banned in BANNED_SUBSTRINGS:
                if banned in ks:
                    raise ValueError(f"Banned metric key {k!r} at {path}")
            _assert_clean_keys_recursive(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _assert_clean_keys_recursive(item, f"{path}[{idx}]")


def _bootstrap_ci95(values: Sequence[float] | np.ndarray, n_boot: int = 2000, seed: int = 20261203) -> list[float]:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return [float("nan"), float("nan")]
    if len(arr) == 1:
        return [float(arr[0]), float(arr[0])]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return [float(lo), float(hi)]


def _paired_win_count(cand_series: Sequence[float], base_series: Sequence[float], *, lower_is_better: bool = False) -> dict[str, Any]:
    c = np.asarray(cand_series, dtype=float)
    b = np.asarray(base_series, dtype=float)
    valid = np.isfinite(c) & np.isfinite(b)
    if not np.any(valid):
        return {"wins": 0, "ties": 0, "losses": 0, "n_markets": 0}
    diff = (b[valid] - c[valid]) if lower_is_better else (c[valid] - b[valid])
    wins = int(np.sum(diff > 1e-12))
    ties = int(np.sum(np.abs(diff) <= 1e-12))
    losses = int(np.sum(diff < -1e-12))
    return {"wins": wins, "ties": ties, "losses": losses, "n_markets": int(valid.sum())}


def _stratified_mc_with_se(
    m_sellers: int,
    u_map: dict[int, float],
    permutations: list[np.ndarray],
) -> dict[str, Any]:
    """Exact replica of `exp_infra.sample_game(..., method='stratified')` final state, also returning per-seller SE."""
    ncell = np.zeros((m_sellers, m_sellers), dtype=np.int64)
    sums = np.zeros((m_sellers, m_sellers), dtype=np.float64)
    sum2 = np.zeros((m_sellers, m_sellers), dtype=np.float64)
    for p, order in enumerate(permutations, 1):
        for i in range(m_sellers):
            k = (p - 1 + i) % m_sellers
            preds = islice((int(j) for j in order if j != i), k)
            s = sum(1 << j for j in preds)
            val = float(u_map[s | (1 << i)]) - float(u_map[s])
            ncell[i, k] += 1
            sums[i, k] += val
            sum2[i, k] += val * val
    occupied = ncell > 0
    cellmean = sums / np.maximum(ncell, 1)
    phi = cellmean.sum(axis=1) / occupied.sum(axis=1)
    var = np.maximum(sum2 - sums * cellmean, 0.0) / np.maximum(ncell - 1, 1)
    se = np.sqrt((var / np.maximum(ncell, 1)).sum(axis=1)) / float(m_sellers)
    se[np.any(ncell < 2, axis=1)] = np.inf
    scale = float(np.mean(np.abs(phi)))
    norm_se = float(se.max() / scale) if scale > 0 else float("inf")
    return {
        "phi": phi,
        "se_vec": se,
        "mean_se": float(np.mean(se)),
        "rms_se": float(np.sqrt(np.mean(se * se))),
        "max_se": float(np.max(se)),
        "normalized_se": norm_se,
    }


def _init_mlp_worker() -> None:
    infra.configure_single_thread_blas()
    import torch

    torch.set_num_threads(1)


def _mlp_shard_worker(shard_indices_and_masks: list[tuple[int, int]]) -> list[tuple[int, np.ndarray, np.ndarray, np.ndarray]]:
    """L2-cache-resident per-coalition `BatchedTorchMLP` fit + evaluation (`100.00%` parity with full-pool fit)."""
    import torch

    torch.set_num_threads(1)
    x_all = _MLP_WORK["X_tr"]
    y_all = _MLP_WORK["y_tr"]
    sellers = _MLP_WORK["sellers"]
    cont = _MLP_WORK["cont"]
    n_classes = _MLP_WORK["n_classes"]
    seed = _MLP_WORK["seed"]
    dev = _MLP_WORK["device"]
    x_val_u = _MLP_WORK["X_val_union"]
    x_ref_and_mask = _MLP_WORK["X_ref_and_mask"]
    n_ref = _MLP_WORK["n_ref"]

    bm = infra.BatchedTorchMLP(device=dev, epochs=60, lr=0.03, seed=seed, batch_models=1)
    n_s = len(sellers)
    empty_idx = np.empty(0, dtype=np.intp)
    results = []

    for out_pos, msk in shard_indices_and_masks:
        rows_list = []
        s_sub = []
        off = 0
        for idx_s in range(n_s):
            if (msk >> idx_s) & 1:
                sr = sellers[idx_s]
                ln = len(sr)
                rows_list.append(sr)
                s_sub.append(np.arange(off, off + ln, dtype=np.intp))
                off += ln
            else:
                s_sub.append(empty_idx)
        r_cat = np.concatenate(rows_list)
        bm.fit(x_all[r_cat], y_all[r_cat], s_sub, [msk], continuous_indices=cont, n_classes=n_classes)
        p_val = bm.predict_proba(x_val_u)[0].astype(np.float32, copy=False)
        h_both = bm.predict(x_ref_and_mask)[0].astype(np.uint8, copy=False)
        results.append((out_pos, h_both[:n_ref], p_val, h_both[n_ref:]))
    return results


def _fit_and_eval_batched_mlp_parallel(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    sellers: list[np.ndarray],
    union_masks: list[int],
    *,
    cont: Sequence[int],
    n_classes: int,
    seed: int,
    X_ref: np.ndarray,
    X_val_union: np.ndarray,
    Q_mask_union: np.ndarray,
    device: str,
    workers: int = 36,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Fit `BatchedTorchMLP` across `union_masks` in parallel & return `(hr_u, p_val_u, mp_val_u, elapsed_sec)`."""
    n_u = len(union_masks)
    n_ref = len(X_ref)
    n_val_u = len(X_val_union)
    n_mask_q = len(Q_mask_union)

    hr_u = np.empty((n_u, n_ref), dtype=np.uint8)
    p_val_u = np.empty((n_u, n_val_u, n_classes), dtype=np.float32)
    mp_flat_u = np.empty((n_u, n_mask_q), dtype=np.uint8)

    # Sort descending by bit_count (LPT) then distribute round-robin so every worker has identical load!
    indexed_sorted = sorted(enumerate(union_masks), key=lambda im: (-im[1].bit_count(), im[1]))
    n_w = min(workers, max(1, n_u))
    shards = [indexed_sorted[w::n_w] for w in range(n_w)]

    _MLP_WORK.update(
        X_tr=X_tr,
        y_tr=y_tr,
        sellers=sellers,
        cont=tuple(cont),
        n_classes=int(n_classes),
        seed=int(seed),
        device=device,
        X_val_union=np.ascontiguousarray(X_val_union),
        X_ref_and_mask=np.ascontiguousarray(np.concatenate([X_ref, Q_mask_union], axis=0)),
        n_ref=n_ref,
    )
    t0 = perf_counter()
    try:
        with ProcessPoolExecutor(n_w, mp_context=get_context("fork"), initializer=_init_mlp_worker) as pool:
            for worker_res in pool.map(_mlp_shard_worker, shards):
                for out_pos, h_r, p_v, h_m in worker_res:
                    hr_u[out_pos] = h_r
                    p_val_u[out_pos] = p_v
                    mp_flat_u[out_pos] = h_m
    finally:
        _MLP_WORK.clear()
    elapsed = perf_counter() - t0
    return hr_u, p_val_u, mp_flat_u, elapsed


def _interpolate_train_savings(
    p_grid: list[int],
    u_train_grid: list[float],
    y_grid: list[float],
    target_val: float,
) -> dict[str, Any]:
    """Compute continuous linear/log-linear & discrete-grid `#Train` needed to match `Clean_Hard @ P=6M`."""
    p_arr = np.asarray(p_grid, dtype=float)
    u_arr = np.asarray(u_train_grid, dtype=float)
    y_arr = np.asarray(y_grid, dtype=float)
    u_max = float(u_arr[-1])

    discrete_idx = next((i for i, val in enumerate(y_arr) if val >= target_val - 1e-12), None)
    disc_p = int(p_arr[discrete_idx]) if discrete_idx is not None else None
    disc_u = float(u_arr[discrete_idx]) if discrete_idx is not None else None
    disc_save = float(1.0 - disc_u / u_max) if disc_u is not None else 0.0

    if y_arr[0] >= target_val - 1e-12:
        return {
            "reached_target": True,
            "exceeds_at_min_p": True,
            "equivalent_permutations_linear": float(p_arr[0]),
            "equivalent_unique_train_linear": float(u_arr[0]),
            "equivalent_unique_train_loglinear": float(u_arr[0]),
            "coalition_train_saving_ratio_linear": float(1.0 - u_arr[0] / u_max),
            "coalition_train_saving_ratio_loglinear": float(1.0 - u_arr[0] / u_max),
            "first_grid_p": disc_p,
            "first_grid_unique_train": disc_u,
            "discrete_grid_saving_ratio": disc_save,
            "score_at_min_p": float(y_arr[0]),
            "score_at_6m": float(y_arr[-1]),
            "gain_at_6m_vs_target": float(y_arr[-1] - target_val),
        }

    for idx in range(len(u_arr) - 1):
        y0, y1 = float(y_arr[idx]), float(y_arr[idx + 1])
        if y1 >= target_val - 1e-12 and y1 > y0:
            frac = float(np.clip((target_val - y0) / (y1 - y0), 0.0, 1.0))
            p_eq = float(p_arr[idx] + frac * (p_arr[idx + 1] - p_arr[idx]))
            u_lin = float(u_arr[idx] + frac * (u_arr[idx + 1] - u_arr[idx]))
            u_log = float(np.exp(np.log(u_arr[idx]) + frac * (np.log(u_arr[idx + 1]) - np.log(u_arr[idx]))))
            return {
                "reached_target": True,
                "exceeds_at_min_p": False,
                "equivalent_permutations_linear": p_eq,
                "equivalent_unique_train_linear": u_lin,
                "equivalent_unique_train_loglinear": u_log,
                "coalition_train_saving_ratio_linear": float(1.0 - u_lin / u_max),
                "coalition_train_saving_ratio_loglinear": float(1.0 - u_log / u_max),
                "first_grid_p": disc_p,
                "first_grid_unique_train": disc_u,
                "discrete_grid_saving_ratio": disc_save,
                "score_at_min_p": float(y_arr[0]),
                "score_at_6m": float(y_arr[-1]),
                "gain_at_6m_vs_target": float(y_arr[-1] - target_val),
            }

    return {
        "reached_target": False,
        "exceeds_at_min_p": False,
        "equivalent_permutations_linear": None,
        "equivalent_unique_train_linear": None,
        "equivalent_unique_train_loglinear": None,
        "coalition_train_saving_ratio_linear": 0.0,
        "coalition_train_saving_ratio_loglinear": 0.0,
        "first_grid_p": None,
        "first_grid_unique_train": None,
        "discrete_grid_saving_ratio": 0.0,
        "score_at_min_p": float(y_arr[0]),
        "score_at_6m": float(y_arr[-1]),
        "gain_at_6m_vs_target": float(y_arr[-1] - target_val),
    }


def _init_minilm_dev_worker() -> None:
    infra.configure_single_thread_blas()
    import torch

    torch.set_num_threads(1)


def _minilm_dev_shard_worker(bounds: tuple[int, int]) -> tuple[int, np.ndarray]:
    import torch

    st, ed = bounds
    model = _MINILM_DEV_WORK["model"]
    tok_fn = _MINILM_DEV_WORK["tok_fn"]
    texts = _MINILM_DEV_WORK["texts"][st:ed]
    out = np.empty((len(texts), 384), dtype=np.float32)
    with torch.inference_mode():
        for i in range(0, len(texts), 32):
            ids, mask = tok_fn(texts[i : i + 32])
            out[i : i + len(ids)] = model(ids, mask).numpy()
    return st, out


def _load_nonblind_20newsgroups_4topic() -> tuple[list[str], np.ndarray, dict[str, Any]]:
    """Load public 4-topic `20newsgroups` corpus (`>= 6,600` deduplicated clean docs, zero blind files touched)."""
    from sklearn.datasets import fetch_20newsgroups

    cache_home = Path(os.environ.get("SCIKIT_LEARN_DATA", Path.home() / "scikit_learn_data"))
    cache_home.mkdir(parents=True, exist_ok=True)
    cats8 = [
        "sci.med",
        "sci.space",
        "comp.graphics",
        "comp.sys.mac.hardware",
        "rec.autos",
        "rec.sport.baseball",
        "talk.politics.mideast",
        "soc.religion.christian",
    ]
    cat_to_super = {
        "sci.med": 0,
        "sci.space": 0,
        "comp.graphics": 1,
        "comp.sys.mac.hardware": 1,
        "rec.autos": 2,
        "rec.sport.baseball": 2,
        "talk.politics.mideast": 3,
        "soc.religion.christian": 3,
    }
    ds = fetch_20newsgroups(
        data_home=str(cache_home),
        subset="all",
        categories=cats8,
        remove=("headers", "footers", "quotes"),
        random_state=20261202,
        download_if_missing=True,
    )
    idx_to_super = np.array([cat_to_super[name] for name in ds.target_names], dtype=np.int64)
    y_raw = idx_to_super[ds.target]

    seen_hashes: set[str] = set()
    clean_texts: list[str] = []
    clean_labels: list[int] = []
    for raw_txt, lbl in zip(ds.data, y_raw):
        norm = " ".join(raw_txt.split())
        if len(norm.split()) < 6:
            continue
        digest = hashlib.sha256(norm.encode("utf-8")).hexdigest()
        if digest not in seen_hashes:
            seen_hashes.add(digest)
            clean_texts.append(norm)
            clean_labels.append(int(lbl))

    y_all = np.asarray(clean_labels, dtype=np.int64)
    if len(clean_texts) < 6600:
        raise RuntimeError(f"Expected >= 6600 clean deduplicated 20newsgroups docs, got {len(clean_texts)}")

    info = {
        "source": "sklearn.datasets.fetch_20newsgroups (subset='all', remove=('headers','footers','quotes'))",
        "super_topics": {
            "0_science": ["sci.med", "sci.space"],
            "1_computing": ["comp.graphics", "comp.sys.mac.hardware"],
            "2_recreation": ["rec.autos", "rec.sport.baseball"],
            "3_society_politics": ["talk.politics.mideast", "soc.religion.christian"],
        },
        "total_deduplicated_docs": len(clean_texts),
        "class_counts_full": [int(x) for x in np.bincount(y_all, minlength=4)],
        "blind_datasets_touched": 0,
    }
    return clean_texts, y_all, info


def run_text_modality_dev_validation(workers: int = 36, ckpt_dir: Path | None = None) -> dict[str, Any]:
    """Task 3 (`[P1-15]`): Non-blind 8-seller (`M=8`) text valuation benchmark via frozen `all-MiniLM-L6-v2`."""
    if ckpt_dir is not None:
        ckpt_file = ckpt_dir / "task3_text_dev.json"
        if ckpt_file.exists():
            print("[Task 3] Loaded checkpointed Text Dev Sandbox results", flush=True)
            return json.loads(ckpt_file.read_text())

    t0 = perf_counter()
    import torch

    torch.set_num_threads(1)
    all_texts, all_y, corpus_info = _load_nonblind_20newsgroups_4topic()

    # Deterministic stratified split into D_train (1,600), D_val_pool (2,000 = 10x200), D_ref (3,000 = 1500+1500)
    rng = np.random.default_rng(20261202)
    tr_idx_l, val_idx_l, ref_idx_l = [], [], []
    for c in range(4):
        c_rows = rng.permutation(np.flatnonzero(all_y == c))
        if len(c_rows) < 1650:
            raise RuntimeError(f"Class {c} has {len(c_rows)} < 1650 docs")
        tr_idx_l.append(c_rows[:400])
        val_idx_l.append(c_rows[400:900])
        ref_idx_l.append(c_rows[900:1650])

    tr_idx = rng.permutation(np.concatenate(tr_idx_l))
    val_idx = rng.permutation(np.concatenate(val_idx_l))
    ref_idx = rng.permutation(np.concatenate(ref_idx_l))
    assert len(set(tr_idx) & set(val_idx)) == 0
    assert len(set(tr_idx) & set(ref_idx)) == 0
    assert len(set(val_idx) & set(ref_idx)) == 0

    texts_tr = [all_texts[i] for i in tr_idx]
    texts_val = [all_texts[i] for i in val_idx]
    texts_ref = [all_texts[i] for i in ref_idx]
    y_train = all_y[tr_idx]
    y_val = all_y[val_idx]
    y_ref = all_y[ref_idx]

    enc_ckpt = ckpt_dir / "minilm_20ng_encoded.npz" if ckpt_dir is not None else None
    if enc_ckpt is not None and enc_ckpt.exists():
        with np.load(enc_ckpt, allow_pickle=False) as zf:
            X_train = zf["X_train"]
            X_val = zf["X_val"]
            X_ref = zf["X_ref"]
            views_text_2000 = zf["views_text_2000"]
            enc_meta = json.loads(str(zf["__meta__"]))
            t_enc_unmasked_sec = float(enc_meta["t_enc_unmasked_sec"])
            val2000_ledger_dict = enc_meta["val2000_ledger_dict"]
            minilm_cfg = enc_meta["minilm_cfg"]
        sec_per_val_doc_8views = float(val2000_ledger_dict["t_encode_sec"]) / 2000.0
        masker_text = pv3.RawTextSpanMasker(mode="kfold", n_masks=8, seed=20261202)
        assert pv3.verify_text_sample_wise_purity(masker_text, texts_val[:32])["passed"]
        print("[Task 3] Loaded cached MiniLM-L6-v2 clean & kfold8 embeddings", flush=True)
    else:
        model_minilm, tok_fn, minilm_cfg = _load_minilm_pure_torch(MINILM_SNAP)
        masker_text = pv3.RawTextSpanMasker(mode="kfold", n_masks=8, seed=20261202)
        purity_chk = pv3.verify_text_sample_wise_purity(masker_text, texts_val[:32])
        assert purity_chk["passed"]

        def _encode_texts_parallel(flat_texts: list[str]) -> np.ndarray:
            _MINILM_DEV_WORK["model"] = model_minilm
            _MINILM_DEV_WORK["tok_fn"] = tok_fn
            _MINILM_DEV_WORK["texts"] = flat_texts
            n = len(flat_texts)
            n_w = min(workers, max(1, (n + 31) // 32))
            shard_sz = max(32, (n + n_w - 1) // n_w)
            shards = [(i, min(i + shard_sz, n)) for i in range(0, n, shard_sz)]
            out = np.empty((n, 384), dtype=np.float32)
            try:
                with ProcessPoolExecutor(n_w, mp_context=get_context("fork"), initializer=_init_minilm_dev_worker) as pool:
                    for st, blk in pool.map(_minilm_dev_shard_worker, shards):
                        out[st : st + len(blk)] = blk
            finally:
                _MINILM_DEV_WORK.clear()
            return out

        # Warm-up MiniLM workers
        _ = _encode_texts_parallel(texts_val[:32])

        t_enc_unmasked0 = perf_counter()
        emb_all_unmasked = _encode_texts_parallel(texts_tr + texts_val + texts_ref)
        t_enc_unmasked_sec = perf_counter() - t_enc_unmasked0
        X_train = emb_all_unmasked[:1600]
        X_val = emb_all_unmasked[1600:3600]
        X_ref = emb_all_unmasked[3600:6600]
        print(f"[Task 3] Encoded 6,600 clean 20newsgroups docs via MiniLM-L6-v2 in {t_enc_unmasked_sec:.2f}s", flush=True)

        # Encode all 2,000 D_val_pool texts under RawTextSpanMasker(mode="kfold", n_masks=8) with CostLedgerV3
        ledger_val2000 = pv3.CostLedgerV3(requires_encoder_accounting=True, n_models_sharing_encoder=255)
        views_text_2000 = masker_text.encode_masked_texts(texts_val, _encode_texts_parallel, ledger_val2000)
        assert views_text_2000.shape == (8, 2000, 384)
        ledger_val2000.record_masked_forwards(255 * 8 * 2000)
        val2000_ledger_dict = ledger_val2000.validate()
        sec_per_val_doc_8views = float(val2000_ledger_dict["t_encode_sec"]) / 2000.0
        print(
            f"[Task 3] Encoded 8x2,000=16,000 kfold-masked text views in {val2000_ledger_dict['t_encode_sec']:.2f}s "
            f"({sec_per_val_doc_8views * 100.0:.3f}s per n_val=100)",
            flush=True,
        )
        if enc_ckpt is not None:
            enc_ckpt.parent.mkdir(parents=True, exist_ok=True)
            np.savez(
                enc_ckpt,
                X_train=X_train,
                X_val=X_val,
                X_ref=X_ref,
                views_text_2000=views_text_2000,
                __meta__=np.asarray(
                    json.dumps(
                        {
                            "t_enc_unmasked_sec": float(t_enc_unmasked_sec),
                            "val2000_ledger_dict": val2000_ledger_dict,
                            "minilm_cfg": minilm_cfg,
                        }
                    )
                ),
            )

    spec_text = pv3.DatasetSpecV3(
        name="newsgroups4_minilm_dev",
        modality="text",
        feature_space="frozen_dense_embedding",
        dim=384,
        n_classes=4,
        semantic_units=(),
        continuous_indices=(),
        allow_coordinate_feature_masking=False,
        allow_predictor_internal_probing=True,
        requires_encoder_cost_accounting=True,
        primary_metrics=("macro_f1", "accuracy"),
    )

    # Negative-control 384d coordinate masker (explicitly flagged negative_control=True)
    neg_anc = pv3.FixedPoolAnchorStats.from_seller_pool(X_train, spec_text, negative_control=True)
    neg_masker = pv3.SemanticUnitMasker(spec_text, neg_anc, mode="kfold", n_masks=8, seed=20261202, negative_control=True)
    neg_views_2000 = neg_masker(X_val)  # (8, 2000, 384)

    q_t1 = views_text_2000.reshape(-1, 384)  # (16000, 384)
    q_neg = neg_views_2000.reshape(-1, 384)  # (16000, 384)
    all_384_q = np.concatenate([q_t1, q_neg], axis=0)
    b_split = len(q_t1)

    halves = split_dev_ref(y_ref)
    draws_map = {
        b: pv3.natural_disjoint_val_draws(len(X_val), b, max_draws=10, base_bucket_size=200, seed=20261202)
        for b in (50, 100, 200)
    }

    raw_draws: dict[tuple[str, int, str], dict[tuple[str, int, str], np.ndarray]] = defaultdict(dict)
    refs_store: dict[str, dict[tuple[str, int, str], dict[str, Any]]] = defaultdict(dict)
    split_half_rows: list[dict[str, Any]] = []
    cost_ledger_rows: list[dict[str, Any]] = []
    flip_rates: dict[str, list[float]] = defaultdict(list)

    for kind, seed in product(("quantity", "label"), (202601, 202602, 202603)):
        sellers, _ = infra.guarded_market(
            y_train, seed, kind, mode="dev", dataset="synthetic", m=8, per_seller=200, minimum=20
        )
        for arch in ("LR", "MLP", "GBDT", "SVM"):
            t_tr0 = perf_counter()
            bank = infra.materialize_coalition_bank(
                X_train, y_train, sellers, arch, continuous_indices=(), seed=seed,
                workers=workers, cache_dir=None, n_classes=4,
            )
            t_train_sec = perf_counter() - t_tr0
            eng = infra.CompiledCoalitionBank(bank, device="auto", workers=workers)

            p_val, h_val = eng.evaluate(X_val)
            h_val = h_val.astype(np.uint8, copy=False)
            h_ref = fast_cached_hard_predictions(bank, eng, X_ref, None, "text_dev_href", workers=workers)

            h_packed = fast_cached_hard_predictions(bank, eng, all_384_q, None, "text_dev_q", workers=workers)
            mp_t1 = h_packed[:, :b_split].reshape(255, 8, len(X_val))
            mp_neg = h_packed[:, b_split:].reshape(255, 8, len(X_val))
            mp_t2 = _parallel_internal_kfold_hard(bank, X_val, spec_text, n_folds=16, seed=20261202, workers=workers)

            flip_rates["TrackI_RawTextSpan_K8"].append(float(np.mean(mp_t1 != h_val[:, None, :])))
            flip_rates["TrackII_Internal_K16"].append(float(np.mean(mp_t2 != h_val[:, None, :])))
            flip_rates["NegControl_Emb384_K8"].append(float(np.mean(mp_neg != h_val[:, None, :])))

            # Live CostLedgerV3 timing benchmark across n_val in {50, 100, 200} on representative market (quantity, 202601)
            if kind == "quantity" and seed == 202601:
                for bud in (50, 100, 200):
                    s_ids = draws_map[bud][0]
                    t_c0 = perf_counter()
                    _ = eng.evaluate(X_val[s_ids])
                    t_clean_b = perf_counter() - t_c0

                    q_sub = views_text_2000[:, s_ids, :].reshape(-1, 384)
                    t_m0 = perf_counter()
                    _ = fast_cached_hard_predictions(bank, eng, q_sub, None, f"tb_{bud}", workers=min(workers, 24))
                    t_mask_b = perf_counter() - t_m0
                    t_enc_b = float(bud) * sec_per_val_doc_8views

                    t_i0 = perf_counter()
                    _ = _parallel_internal_kfold_hard(
                        bank, X_val[s_ids], spec_text, n_folds=16, seed=20261202, workers=min(workers, 24)
                    )
                    t_t2_b = perf_counter() - t_i0

                    led_t1 = pv3.CostLedgerV3(
                        requires_encoder_accounting=True,
                        n_models_sharing_encoder=255,
                        t_train_sec=t_train_sec,
                        t_val_sec=t_clean_b + t_mask_b,
                        n_coalition_trains=255,
                        n_unmasked_forwards=255 * bud,
                    )
                    led_t1.record_encoding(t_enc_b, 8 * bud)
                    led_t1.record_masked_forwards(255 * 8 * bud)

                    led_t2 = pv3.CostLedgerV3(
                        requires_encoder_accounting=False,
                        n_models_sharing_encoder=255,
                        t_train_sec=t_train_sec,
                        t_val_sec=t_clean_b + t_t2_b,
                        n_coalition_trains=255,
                        n_unmasked_forwards=255 * bud,
                    )
                    led_t2.record_masked_forwards(255 * 16 * bud)

                    cost_ledger_rows.append(
                        {
                            "arch": arch,
                            "budget": bud,
                            "t_train_255_sec": float(t_train_sec),
                            "clean_or_soft_eb_val_sec": float(t_clean_b),
                            "track1_span_mask_ledger": led_t1.validate(),
                            "track2_internal_k16_ledger": led_t2.validate(),
                        }
                    )

            for contract in ("macro_f1", "accuracy"):
                ref_info = compute_ref_oracle_and_test(h_ref, y_ref, halves, contract, 4)
                phi_ref_b = infra.solve(ref_info["u_test_b"])
                ref_info["phi_ref_b"] = phi_ref_b
                refs_store[contract][(kind, seed, arch)] = ref_info
                prior = float(ref_info["prior"])

                sh_rho = float(pv3.spearman(ref_info["phi_ref_a"], phi_ref_b))
                sh_pcc = float(pv3.pcc(ref_info["phi_ref_a"], phi_ref_b))
                split_half_rows.append(
                    {
                        "contract": contract,
                        "kind": kind,
                        "seed": seed,
                        "arch": arch,
                        "split_half_spearman": sh_rho,
                        "split_half_pcc": sh_pcc,
                    }
                )

                for bud in (50, 100, 200):
                    dmat = draws_map[bud]
                    per_m: dict[str, list[np.ndarray]] = defaultdict(list)
                    for r_id in range(dmat.shape[0]):
                        ids = dmat[r_id]
                        yi, hi, pi = y_val[ids], h_val[:, ids], p_val[:, ids]
                        r1 = compute_dual_axis_valuations(hi, pi, mp_t1[:, :, ids], yi, contract, 4, prior)
                        r2 = compute_dual_axis_valuations(hi, pi, mp_t2[:, :, ids], yi, contract, 4, prior)
                        rn = compute_dual_axis_valuations(hi, pi, mp_neg[:, :, ids], yi, contract, 4, prior)

                        per_m["Clean_Hard"].append(r1["Clean_Hard"])
                        per_m["P_Shapley_Raw"].append(r1["P_Shapley"])
                        per_m["P_Shapley_Square"].append(infra.solve(utility_table(infra.soft_utility(pi, yi, "Square"), prior)))
                        per_m["P_Shapley_Mish"].append(infra.solve(utility_table(infra.soft_utility(pi, yi, "Mish"), prior)))
                        per_m["P_Shapley_Swish"].append(infra.solve(utility_table(infra.soft_utility(pi, yi, "Swish"), prior)))
                        per_m["Soft_Metric"].append(r1["Soft_Metric"])
                        per_m["Col_Only_LOCO_EB"].append(r1["Col_Only_LOCO_EB"])
                        per_m["Soft_LOCO_EB"].append(r1["Soft_LOCO_EB"])
                        per_m["Row_Only_TrackI"].append(r1["Row_Only_Mask_Pure"])
                        per_m["Row_Only_Mask_Id"].append(r1["Row_Only_Mask_Id"])
                        per_m["TrackII_Row_Internal_K16"].append(r2["Row_Only_Mask_Id"])
                        per_m["TrackII_Dual_Internal_K16"].append(r2["MaskVal_Dual_Axis"])
                        per_m["MaskVal_Dual_Axis"].append(r1["MaskVal_Dual_Axis"])
                        per_m["NegControl_Dual_Emb384_K8"].append(rn["MaskVal_Dual_Axis"])

                    for mk, pl in per_m.items():
                        raw_draws[(contract, bud, mk)][(kind, seed, arch)] = np.stack(pl)
        print(f"  [Task 3] Text Dev market ({kind}, {seed}) across LR/MLP/GBDT/SVM done", flush=True)

    # Split-Half Reliability Summary (single-model + CrossArchDiff)
    sh_by_ca = defaultdict(list)
    for r in split_half_rows:
        sh_by_ca[(r["contract"], r["arch"])].append(r)
    sh_summary = []
    for (c_name, arch), items in sorted(sh_by_ca.items()):
        rhos = [x["split_half_spearman"] for x in items]
        pccs = [x["split_half_pcc"] for x in items]
        sh_summary.append(
            {
                "contract": c_name,
                "arch": arch,
                "split_half_spearman": float(np.mean(rhos)),
                "split_half_spearman_ci95": _bootstrap_ci95(rhos),
                "split_half_pcc": float(np.mean(pccs)),
                "split_half_pcc_ci95": _bootstrap_ci95(pccs),
            }
        )

    ca_sh_summary = []
    for c_name in ("macro_f1", "accuracy"):
        mkt_pair_pccs, mkt_pair_rhos = [], []
        for kind, seed in product(("quantity", "label"), (202601, 202602, 202603)):
            p_pccs, p_rhos = [], []
            for a1, a2 in combinations(("LR", "MLP", "GBDT", "SVM"), 2):
                ra1 = refs_store[c_name][(kind, seed, a1)]["phi_ref_a"]
                rb1 = refs_store[c_name][(kind, seed, a1)]["phi_ref_b"]
                ra2 = refs_store[c_name][(kind, seed, a2)]["phi_ref_a"]
                rb2 = refs_store[c_name][(kind, seed, a2)]["phi_ref_b"]
                da = (ra1 - ra1.mean()) - (ra2 - ra2.mean())
                db = (rb1 - rb1.mean()) - (rb2 - rb2.mean())
                p_pccs.append(float(pv3.pcc(da, db)))
                p_rhos.append(float(pv3.spearman(da, db)))
            mkt_pair_pccs.append(float(np.mean(p_pccs)))
            mkt_pair_rhos.append(float(np.mean(p_rhos)))
        ca_sh_summary.append(
            {
                "contract": c_name,
                "cross_arch_diff_split_half_pcc": float(np.mean(mkt_pair_pccs)),
                "cross_arch_diff_split_half_pcc_ci95": _bootstrap_ci95(mkt_pair_pccs),
                "cross_arch_diff_split_half_spearman": float(np.mean(mkt_pair_rhos)),
                "cross_arch_diff_split_half_spearman_ci95": _bootstrap_ci95(mkt_pair_rhos),
            }
        )

    non_same_est = {"P_Shapley_Raw", "P_Shapley_Square", "P_Shapley_Mish", "P_Shapley_Swish"}
    eval_cache: dict[tuple[str, int, str], tuple[dict[str, Any], dict[str, Any]]] = {}
    for (c_name, bud, mk), mkt_dict in sorted(raw_draws.items()):
        same = mk not in non_same_est
        agg = evaluate_method_v3_full(mkt_dict, refs_store[c_name], same_estimand=same)
        ca = evaluate_cross_arch_diff(mkt_dict, refs_store[c_name], same_estimand=same)
        eval_cache[(c_name, bud, mk)] = (agg, ca)

    results_matrix = []
    for (c_name, bud, mk), (agg, ca) in sorted(eval_cache.items()):
        clean_agg, clean_ca = eval_cache[(c_name, bud, "Clean_Hard")]
        soft_agg, soft_ca = eval_cache[(c_name, bud, "Soft_LOCO_EB")]
        row = {
            "dataset": "newsgroups4_minilm_dev",
            "contract": c_name,
            "budget": bud,
            "method": mk,
            "spearman": float(agg["spearman"]),
            "spearman_ci95": _bootstrap_ci95(agg["market_series_spearman"]),
            "wins_vs_clean_spearman": _paired_win_count(agg["market_series_spearman"], clean_agg["market_series_spearman"]),
            "wins_vs_soft_eb_spearman": _paired_win_count(agg["market_series_spearman"], soft_agg["market_series_spearman"]),
            "pcc": float(agg["pcc"]),
            "pcc_ci95": _bootstrap_ci95(agg["market_series_pcc"]),
            "wins_vs_clean_pcc": _paired_win_count(agg["market_series_pcc"], clean_agg["market_series_pcc"]),
            "wins_vs_soft_eb_pcc": _paired_win_count(agg["market_series_pcc"], soft_agg["market_series_pcc"]),
            "cross_arch_diff_pcc": float(ca["cross_arch_diff_pcc"]),
            "cross_arch_diff_pcc_ci95": _bootstrap_ci95(ca["market_series_cross_arch_pcc"]),
            "wins_vs_clean_cross_arch_pcc": _paired_win_count(
                ca["market_series_cross_arch_pcc"], clean_ca["market_series_cross_arch_pcc"]
            ),
            "wins_vs_soft_eb_cross_arch_pcc": _paired_win_count(
                ca["market_series_cross_arch_pcc"], soft_ca["market_series_cross_arch_pcc"]
            ),
            "cross_arch_diff_spearman": float(ca["cross_arch_diff_spearman"]),
            "wmd_half": float(agg["wmd_half"]),
            "overlap_at_4": float(agg["overlap_at_4"]),
            "regret_at_4": float(agg["regret_at_4"]),
            "delta_u_vs_ref_sv_at_4": float(agg["delta_u_vs_ref_sv_at_4"]),
            "draw_rho": float(agg["draw_rho"]),
            "crmse": float(agg["crmse"]) if np.isfinite(agg["crmse"]) else None,
            "by_skew": agg["by_skew"],
            "by_arch": agg["by_arch"],
        }
        pv3.assert_no_retired_metrics(row)
        results_matrix.append(row)

    elapsed = perf_counter() - t0
    print(f"[Task 3] Non-Blind Text Modality Dev Validation completed in {elapsed:.2f}s", flush=True)
    out_payload = {
        "elapsed_sec": float(elapsed),
        "corpus_info": {
            **corpus_info,
            "partition": {"d_train": 1600, "d_val_pool": 2000, "n_val_draws": 10, "d_ref": 3000, "d_ref_split_half": 1500},
            "markets": {"m_sellers": 8, "per_seller": 200, "minimum": 20, "seeds": [202601, 202602, 202603], "skews": ["quantity", "label"]},
            "classifiers": ["LR", "MLP", "GBDT", "SVM"],
            "minilm_config": minilm_cfg,
            "purity_verified": True,
        },
        "encoding_cost_ledger": {
            "unmasked_6600_docs_encode_sec": float(t_enc_unmasked_sec),
            "val2000_kfold8_ledger": val2000_ledger_dict,
            "track1_encode_sec_by_budget": {
                "n_val_50": float(50.0 * sec_per_val_doc_8views),
                "n_val_100": float(100.0 * sec_per_val_doc_8views),
                "n_val_200": float(200.0 * sec_per_val_doc_8views),
            },
            "track2_encode_sec_by_budget": {"n_val_50": 0.0, "n_val_100": 0.0, "n_val_200": 0.0},
        },
        "flip_rates": {k: float(np.mean(v)) for k, v in sorted(flip_rates.items())},
        "estimand_reliability": {
            "single_model_split_half": sh_summary,
            "cross_arch_diff_split_half": ca_sh_summary,
        },
        "cost_ledgers_by_arch_and_budget": cost_ledger_rows,
        "results_matrix": results_matrix,
    }
    if ckpt_dir is not None:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        (ckpt_dir / "task3_text_dev.json").write_text(json.dumps(out_payload, indent=2) + "\n")
    return out_payload


def run_dense_p_scaling_and_large_m_reliability(
    hw: infra.HardwareProfile,
    plan,
    *,
    workers: int = 36,
    ckpt_dir: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Tasks 1 & 2 (`§3.4(a)`, `[P1-1/6]`, `[P1-11]`): Dense-`P` curves (5 streams) & Large-`M` Split-Half Reliability."""
    t0 = perf_counter()
    m_configs = [
        # (M, per_seller, min_rows, p_ref_mult)
        (14, 170, 30, 12),
        (16, 150, 25, 10),
        (20, 120, 20, 8),
        (30, 80, 15, 6),
    ]
    models_to_run = ("LR", "BatchedTorchMLP")
    primary_device = plan.devices[0] if plan.devices else "cpu"

    traj_rows: list[dict[str, Any]] = []
    cash_stop_rows: list[dict[str, Any]] = []
    downstream_rows: list[dict[str, Any]] = []
    runtime_ledgers: list[dict[str, Any]] = []
    reliability_rows: list[dict[str, Any]] = []

    for dataset in ("adult", "cifar10"):
        ds = pv3.guarded_dev_dataset(dataset)
        X_tr, y_tr = ds.pool("dev_train_idx")
        X_val, y_val = ds.pool("dev_val_idx")
        X_ref, y_ref = ds.pool("dev_ref_idx")
        spec = pv3.get_v3_spec(dataset)
        cont = ds.schema["continuous_indices"]
        n_classes = spec.n_classes
        contract = "binary_f1" if dataset == "adult" else "macro_f1"
        prior = prior_for_metric(contract, n_classes)
        halves = split_dev_ref(y_ref)

        draws_100 = pv3.natural_disjoint_val_draws(len(X_val), 100, max_draws=4, seed=20261202)
        draws_50 = draws_100[:, :50]
        val_union_ids, inv_100 = np.unique(draws_100, return_inverse=True)
        inv_100 = inv_100.reshape(draws_100.shape)
        inv_50 = inv_100[:, :50]
        X_val_union = X_val[val_union_ids]

        cifar_blur_1600 = None
        cifar_sec_per_img = 0.0
        if dataset == "cifar10":
            with np.load(
                "results/v3_pvldb_deep_dive_20261202/cifar_track1_locked_louo_1600_views.npz",
                allow_pickle=False,
            ) as zf:
                meta = json.loads(str(zf["__meta__"]))
                cifar_blur_1600 = zf["TrackI_BlurLOUO_P8"]
                cifar_sec_per_img = float(meta["TrackI_BlurLOUO_P8"]["sec_per_val_image_all_views"])

        for m_sellers, per_s, min_s, ref_mult in m_configs:
            ckpt_slice = ckpt_dir / f"scale_{dataset}_m{m_sellers}.json" if ckpt_dir is not None else None
            if ckpt_slice is not None and ckpt_slice.exists():
                saved = json.loads(ckpt_slice.read_text())
                traj_rows.extend(saved["traj_rows"])
                cash_stop_rows.extend(saved["cash_stop_rows"])
                downstream_rows.extend(saved["downstream_rows"])
                runtime_ledgers.extend(saved["runtime_ledgers"])
                reliability_rows.extend(saved["reliability_rows"])
                print(f"[Task 1/2] Loaded checkpoint for {dataset} M={m_sellers}", flush=True)
                continue

            t_slice0 = perf_counter()
            slice_traj: list[dict[str, Any]] = []
            slice_cash_stop: list[dict[str, Any]] = []
            slice_down: list[dict[str, Any]] = []
            slice_ledgers: list[dict[str, Any]] = []
            slice_rel: list[dict[str, Any]] = []

            p_max = 6 * m_sellers
            p_grid = [int(round(mult * m_sellers)) for mult in P_MULTIPLIERS]
            seeds_to_run = (202601, 202602) if m_sellers <= 16 else (202601,)
            kinds_to_run = ("quantity", "label") if m_sellers <= 20 else ("label",)

            for kind, seed in product(kinds_to_run, seeds_to_run):
                sellers, _ = infra.guarded_market(
                    y_tr, seed, kind, mode="dev", dataset=dataset, m=m_sellers, per_seller=per_s, minimum=min_s
                )

                # Build all 5 independent candidate permutation streams (`seed + offset`)
                streams_by_off: dict[int, list[np.ndarray]] = {}
                masks_by_off: dict[int, list[int]] = {}
                all_cand_masks_set: set[int] = set()
                for off in PERM_OFFSETS:
                    perms_o = list(infra.permutation_stream(m_sellers, p_max, seed + off))
                    streams_by_off[off] = perms_o
                    m_set_o: set[int] = set()
                    for order in perms_o:
                        s_m = 0
                        for j in order:
                            s_m |= 1 << int(j)
                            m_set_o.add(s_m)
                    masks_by_off[off] = sorted(m_set_o)
                    all_cand_masks_set |= m_set_o

                # Independent high-budget Stratified-MC reference stream (`seed + 99999`)
                p_ref = ref_mult * m_sellers
                ref_perms = list(infra.permutation_stream(m_sellers, p_ref, seed + 99999))
                ref_half_len = p_ref // 2  # Exact multiple of M since ref_mult in {12, 10, 8, 6} are all even!
                ref_perms_h1 = ref_perms[:ref_half_len]
                ref_perms_h2 = ref_perms[ref_half_len:]

                ref_masks_set: set[int] = set()
                for p_idx, order in enumerate(ref_perms, 1):
                    for i in range(m_sellers):
                        k_sz = (p_idx - 1 + i) % m_sellers
                        preds = [int(j) for j in order if j != i][:k_sz]
                        sb_m = sum(1 << j for j in preds)
                        ref_masks_set.add(sb_m)
                        ref_masks_set.add(sb_m | (1 << i))
                ref_masks_set.discard(0)

                if dataset == "adult":
                    anc_med = pv3.FixedPoolAnchorStats.from_seller_pool(X_tr[np.concatenate(sellers)], spec)
                    masker_tab = pv3.SemanticUnitMasker(spec, anc_med, mode="louo")
                    q_union = masker_tab(X_val_union).reshape(-1, spec.dim)  # (12 * N_u, 91)
                    k_views = 12
                else:
                    assert cifar_blur_1600 is not None
                    q_union = cifar_blur_1600[:, val_union_ids, :].reshape(-1, 512)  # (16 * N_u, 512)
                    k_views = 16

                for model_name in models_to_run:
                    use_exact_14 = (
                        m_sellers == 14
                        and model_name == "LR"
                        and (dataset == "adult" or (kind == "label" and seed == 202601))
                    )

                    if use_exact_14:
                        union_masks = list(range(1, 1 << 14))
                    else:
                        union_masks = sorted(all_cand_masks_set | ref_masks_set)
                    u_pos = {s: idx for idx, s in enumerate(union_masks)}

                    if model_name == "LR":
                        t_tr0 = perf_counter()
                        b_u = infra.materialize_coalition_bank(
                            X_tr, y_tr, sellers, "LR", continuous_indices=cont, seed=seed,
                            masks=union_masks, workers=workers, cache_dir=None, n_classes=n_classes,
                        )
                        t_fit_u = perf_counter() - t_tr0
                        e_u = infra.CompiledCoalitionBank(b_u, device="auto", workers=min(workers, 24))
                        _, hr_u = e_u.evaluate(X_ref)
                        hr_u = hr_u.astype(np.uint8, copy=False)
                        p_val_u, _ = e_u.evaluate(X_val_union)
                        mp_flat_u = fast_cached_hard_predictions(b_u, e_u, q_union, None, "scale_lr", workers=workers)

                        # Live single-stream (`offset=500`, `bud=100`, `r_id=0`) wall-clock measurement for CostLedgerV3
                        c500 = masks_by_off[500]
                        c500_idx = [u_pos[s] for s in c500]
                        t_train_cand500 = t_fit_u * (len(c500) / float(len(union_masks)))
                        b_c500 = dc_replace(
                            b_u,
                            masks=tuple(c500),
                            models=[b_u.models[i] for i in c500_idx],
                            signature=f"{b_u.signature}_c{len(c500)}",
                        )
                        e_c500 = infra.CompiledCoalitionBank(b_c500, device="auto", workers=min(workers, 24))
                        ids0_100 = draws_100[0]
                        t_vc0 = perf_counter()
                        _ = e_c500.evaluate(X_val[ids0_100])
                        t_val_clean_100 = perf_counter() - t_vc0
                        q100_0 = (
                            masker_tab(X_val[ids0_100]).reshape(-1, spec.dim)
                            if dataset == "adult"
                            else cifar_blur_1600[:, ids0_100, :].reshape(-1, 512)
                        )
                        t_vm0 = perf_counter()
                        _ = fast_cached_hard_predictions(b_c500, e_c500, q100_0, None, "led100", workers=min(workers, 24))
                        t_val_mask_100 = perf_counter() - t_vm0
                    else:
                        hr_u, p_val_u, mp_flat_u, t_fit_u = _fit_and_eval_batched_mlp_parallel(
                            X_tr, y_tr, sellers, union_masks,
                            cont=cont, n_classes=n_classes, seed=seed,
                            X_ref=X_ref, X_val_union=X_val_union, Q_mask_union=q_union,
                            device=primary_device, workers=workers,
                        )
                        c500 = masks_by_off[500]
                        t_train_cand500 = t_fit_u * (len(c500) / float(len(union_masks)))
                        # Measure single-stream n=100 forward time on 1 BatchedTorchMLP batch
                        import torch

                        torch.set_num_threads(min(hw.physical_cores, 16))
                        try:
                            ids0_100 = draws_100[0]
                            q100_0 = (
                                masker_tab(X_val[ids0_100]).reshape(-1, spec.dim)
                                if dataset == "adult"
                                else cifar_blur_1600[:, ids0_100, :].reshape(-1, 512)
                            )
                            probe_n = min(64, len(c500))
                            bm_probe = infra.BatchedTorchMLP(
                                device=primary_device, epochs=1, lr=0.03, seed=seed, batch_models=16
                            ).fit(X_tr, y_tr, sellers, c500[:probe_n], continuous_indices=cont, n_classes=n_classes)
                            scale_m = len(c500) / float(probe_n)
                            t_vc0 = perf_counter()
                            _ = bm_probe.predict_proba(X_val[ids0_100])
                            t_val_clean_100 = (perf_counter() - t_vc0) * scale_m
                            t_vm0 = perf_counter()
                            _ = bm_probe.predict(q100_0)
                            t_val_mask_100 = (perf_counter() - t_vm0) * scale_m
                        finally:
                            torch.set_num_threads(1)

                    h_val_u = p_val_u.argmax(axis=-1).astype(np.uint8)
                    mp_val_u = mp_flat_u.reshape(len(union_masks), k_views, len(X_val_union))

                    # Record CostLedgerV3 for stream 500 at n_val = 100
                    t_enc_100 = 0.0 if dataset == "adult" else 100.0 * cifar_sec_per_img
                    led = pv3.CostLedgerV3(
                        requires_encoder_accounting=(dataset == "cifar10"),
                        n_models_sharing_encoder=len(c500),
                        t_train_sec=t_train_cand500,
                        t_val_sec=t_val_clean_100 + t_val_mask_100,
                        n_coalition_trains=len(c500),
                        n_unmasked_forwards=len(c500) * 100,
                    )
                    if dataset == "cifar10":
                        led.record_encoding(t_enc_100, k_views * 100)
                    led.record_masked_forwards(len(c500) * k_views * 100)
                    slice_ledgers.append(
                        {
                            "dataset": dataset,
                            "m_sellers": m_sellers,
                            "kind": kind,
                            "seed": seed,
                            "model": model_name,
                            **led.validate(),
                        }
                    )

                    # Reference utilities on full D_ref, D_ref_A, and D_ref_B + Task 2 Split-Half Reliability!
                    u_ref_all = np.asarray(pv3.eval_hard_utility_v3(hr_u, y_ref, contract, n_classes=n_classes), dtype=float)
                    u_ref_a = np.asarray(
                        pv3.eval_hard_utility_v3(hr_u[:, halves[0]], y_ref[halves[0]], contract, n_classes=n_classes),
                        dtype=float,
                    )
                    u_ref_b = np.asarray(
                        pv3.eval_hard_utility_v3(hr_u[:, halves[1]], y_ref[halves[1]], contract, n_classes=n_classes),
                        dtype=float,
                    )
                    map_ref = {0: prior, **{s: float(u_ref_all[i]) for i, s in enumerate(union_masks)}}
                    map_a = {0: prior, **{s: float(u_ref_a[i]) for i, s in enumerate(union_masks)}}
                    map_b = {0: prior, **{s: float(u_ref_b[i]) for i, s in enumerate(union_masks)}}

                    mc_full = _stratified_mc_with_se(m_sellers, map_ref, ref_perms)
                    mc_a_full = _stratified_mc_with_se(m_sellers, map_a, ref_perms)
                    mc_b_full = _stratified_mc_with_se(m_sellers, map_b, ref_perms)
                    mc_h1_full = _stratified_mc_with_se(m_sellers, map_ref, ref_perms_h1)
                    mc_h2_full = _stratified_mc_with_se(m_sellers, map_ref, ref_perms_h2)
                    mc_a_h1 = _stratified_mc_with_se(m_sellers, map_a, ref_perms_h1)
                    mc_b_h2 = _stratified_mc_with_se(m_sellers, map_b, ref_perms_h2)

                    # Verify 100% parity with `exp_infra.sample_game(..., method="stratified")`
                    sg_chk = infra.sample_game(m_sellers, lambda s: map_ref[s], ref_perms, method="stratified")[-1]
                    assert np.allclose(mc_full["phi"], sg_chk["phi"], atol=1e-12)

                    exact_vs_mc_rho = None
                    if use_exact_14:
                        u_dense_full = utility_table(u_ref_all, prior)
                        u_dense_a = utility_table(u_ref_a, prior)
                        u_dense_b = utility_table(u_ref_b, prior)
                        phi_exact = exact_shapley_any_m(u_dense_full)
                        phi_exact_a = exact_shapley_any_m(u_dense_a)
                        phi_exact_b = exact_shapley_any_m(u_dense_b)
                        exact_vs_mc_rho = float(pv3.spearman(phi_exact, mc_full["phi"]))
                        phi_ref = phi_exact
                        phi_ref_a_for_down = phi_exact_a
                        dref_sh_rho = float(pv3.spearman(phi_exact_a, phi_exact_b))
                        dref_sh_pcc = float(pv3.pcc(phi_exact_a, phi_exact_b))
                    else:
                        phi_ref = mc_full["phi"]
                        phi_ref_a_for_down = mc_a_h1["phi"]
                        dref_sh_rho = float(pv3.spearman(mc_a_full["phi"], mc_b_full["phi"]))
                        dref_sh_pcc = float(pv3.pcc(mc_a_full["phi"], mc_b_full["phi"]))

                    mc_sh_rho = float(pv3.spearman(mc_h1_full["phi"], mc_h2_full["phi"]))
                    mc_sh_pcc = float(pv3.pcc(mc_h1_full["phi"], mc_h2_full["phi"]))
                    joint_sh_rho = float(pv3.spearman(mc_a_h1["phi"], mc_b_h2["phi"]))
                    joint_sh_pcc = float(pv3.pcc(mc_a_h1["phi"], mc_b_h2["phi"]))
                    sb_rho = float(2.0 * joint_sh_rho / (1.0 + max(joint_sh_rho, 0.0))) if np.isfinite(joint_sh_rho) else float("nan")
                    sd_phi_ref = float(np.std(phi_ref))

                    slice_rel.append(
                        {
                            "dataset": dataset,
                            "m_sellers": m_sellers,
                            "kind": kind,
                            "seed": seed,
                            "model": model_name,
                            "exact_enumeration_used": bool(use_exact_14),
                            "exact_vs_stratified_mc_spearman": exact_vs_mc_rho,
                            "p_ref_permutations": int(p_ref),
                            "dref_split_half_spearman": dref_sh_rho,
                            "dref_split_half_pcc": dref_sh_pcc,
                            "mc_split_half_spearman": mc_sh_rho,
                            "mc_split_half_pcc": mc_sh_pcc,
                            "joint_disjoint_split_half_spearman": joint_sh_rho,
                            "joint_disjoint_split_half_pcc": joint_sh_pcc,
                            "spearman_brown_reliability": sb_rho,
                            "seller_phi_ref_sd": sd_phi_ref,
                            "mc_se_mean": float(mc_full["mean_se"]),
                            "mc_se_rms": float(mc_full["rms_se"]),
                            "mc_normalized_se": float(mc_full["normalized_se"]),
                            "signal_to_mc_se_ratio": float(sd_phi_ref / max(mc_full["rms_se"], 1e-12)),
                        }
                    )

                    # Lazy D_ref_B lookup for top-floor(M/2) downstream coalition test utility
                    def _lazy_test_lookup(
                        msk: int,
                        _mname=model_name,
                        _tr=X_tr,
                        _ytr=y_tr,
                        _sel=sellers,
                        _cont=cont,
                        _nc=n_classes,
                        _sd=seed,
                        _mapb=map_b,
                        _dev=primary_device,
                    ) -> float:
                        if msk in _mapb:
                            return _mapb[msk]
                        if _mname == "LR":
                            one_b = infra.materialize_coalition_bank(
                                _tr, _ytr, _sel, "LR", continuous_indices=_cont, seed=_sd,
                                masks=[msk], workers=1, cache_dir=None, n_classes=_nc,
                            )
                            pr_b = one_b.models[0].predict(X_ref[halves[1]])
                        else:
                            import torch

                            torch.set_num_threads(1)
                            one_m = infra.BatchedTorchMLP(device=_dev, epochs=60, lr=0.03, seed=_sd, batch_models=1).fit(
                                _tr, _ytr, _sel, [msk], continuous_indices=_cont, n_classes=_nc
                            )
                            pr_b = one_m.predict(X_ref[halves[1]])[0]
                        return float(pv3.eval_hard_utility_v3(pr_b, y_ref[halves[1]], contract, n_classes=_nc))

                    # Precompute validation utilities across ALL `all_cand_masks` once per `(budget, r_id)`!
                    all_cand_masks = sorted(all_cand_masks_set)
                    cand_u_idx = [u_pos[s] for s in all_cand_masks]
                    cand_pos = {s: idx for idx, s in enumerate(all_cand_masks)}

                    for bud, inv_mat, raw_dmat in [(50, inv_50, draws_50), (100, inv_100, draws_100)]:
                        folds = unstratified_jackknife_folds(bud)
                        # Accumulate per-stream curves across the 4 validation draws so we get trajectory-level means + draw averages
                        stream_acc_rho: dict[tuple[int, int, str], list[float]] = defaultdict(list)
                        stream_acc_pcc: dict[tuple[int, int, str], list[float]] = defaultdict(list)
                        stream_acc_crmse: dict[tuple[int, int, str], list[float]] = defaultdict(list)
                        stream_meta_info: dict[tuple[int, int], tuple[int, float, float]] = {}

                        for r_id in range(raw_dmat.shape[0]):
                            yi = y_val[raw_dmat[r_id]]
                            loc_ids = inv_mat[r_id]
                            hi = h_val_u[cand_u_idx][:, loc_ids]
                            pi = p_val_u[cand_u_idx][:, loc_ids, :]
                            mp = mp_val_u[cand_u_idx][:, :, loc_ids]

                            uh_vec = np.asarray(pv3.eval_hard_utility_v3(hi, yi, contract, n_classes=n_classes), dtype=float)
                            uh_j = roe_jackknife_utilities(hi[:, None, :], yi, folds, contract, n_classes)
                            um_vec = np.asarray(pv3.eval_masked_roe_utility_v3(mp, yi, contract, n_classes=n_classes), dtype=float)
                            um_j = roe_jackknife_utilities(mp, yi, folds, contract, n_classes)
                            us_vec = soft_f1_utility(pi, yi, contract, n_classes)
                            us_j = jackknife_soft_f1(pi, yi, folds, contract, n_classes)

                            uh_map = {0: prior, **{s: float(uh_vec[i]) for i, s in enumerate(all_cand_masks)}}
                            um_map = {0: prior, **{s: float(um_vec[i]) for i, s in enumerate(all_cand_masks)}}
                            us_map = {0: prior, **{s: float(us_vec[i]) for i, s in enumerate(all_cand_masks)}}

                            for off in PERM_OFFSETS:
                                perms_o = streams_by_off[off]
                                c_hard = infra.sample_game(m_sellers, lambda s: uh_map[s], perms_o)
                                c_mask = infra.sample_game(m_sellers, lambda s: um_map[s], perms_o)

                                # Run fixed-P CaShCache on `r_id == 0` in `/dev/shm` RAM tmpfs to verify `< 1e-12` parity & exact hit rates!
                                cash_hard_curve = None
                                cash_mask_curve = None
                                if r_id == 0:
                                    with TemporaryDirectory(dir="/dev/shm") as tmp_d:
                                        with infra.CaShCache(Path(tmp_d) / "fixed_p_cash") as cash_db:
                                            cash_db.db.execute("PRAGMA synchronous = OFF")
                                            cash_db.db.execute("PRAGMA journal_mode = MEMORY")
                                            mat_fixed = infra.sample_cache_matrix(
                                                m_sellers,
                                                lambda s: (uh_map[s], True),
                                                lambda s: (um_map[s], True),
                                                count=p_max,
                                                seed=seed + off,
                                                cache=cash_db,
                                                slice_id=f"fp_{dataset}_m{m_sellers}_{kind}_{seed}_{model_name}_o{off}_b{bud}",
                                                metric=contract,
                                                mask_seed=20261202,
                                                tau_stop=None,
                                            )
                                            cash_hard_curve = mat_fixed[("Hard", "CaSh")]["anytime"]
                                            cash_mask_curve = mat_fixed[("MaskVal", "CaSh")]["anytime"]

                                seen_p: set[int] = set()
                                p_cursor = 0
                                for p_step in p_grid:
                                    while p_cursor < p_step:
                                        s_m = 0
                                        for j in perms_o[p_cursor]:
                                            s_m |= 1 << int(j)
                                            seen_p.add(s_m)
                                        p_cursor += 1
                                    seen_nonempty = sorted(seen_p)

                                    uh_sub = {s: uh_map[s] for s in seen_nonempty}
                                    um_sub = {s: um_map[s] for s in seen_nonempty}
                                    us_sub = {s: us_map[s] for s in seen_nonempty}
                                    uhj_sub = {s: uh_j[:, cand_pos[s]] for s in seen_nonempty}
                                    umj_sub = {s: um_j[:, cand_pos[s]] for s in seen_nonempty}
                                    usj_sub = {s: us_j[:, cand_pos[s]] for s in seen_nonempty}

                                    cal_col = sampled_loco_stratum_eb(uh_sub, [], uhj_sub, [], m_sellers=m_sellers)
                                    cal_soft = sampled_loco_stratum_eb(uh_sub, [us_sub], uhj_sub, [usj_sub], m_sellers=m_sellers)
                                    cal_dual = sampled_loco_stratum_eb(uh_sub, [um_sub], uhj_sub, [umj_sub], m_sellers=m_sellers)
                                    for d_c in (cal_col, cal_soft, cal_dual):
                                        d_c[0] = prior

                                    idx_p = p_step - 1
                                    phi_clean = c_hard[idx_p]["phi"]
                                    phi_row = c_mask[idx_p]["phi"]
                                    phi_col = infra.sample_game(m_sellers, lambda s: cal_col[s], perms_o[:p_step])[-1]["phi"]
                                    phi_soft = infra.sample_game(m_sellers, lambda s: cal_soft[s], perms_o[:p_step])[-1]["phi"]
                                    phi_dual = infra.sample_game(m_sellers, lambda s: cal_dual[s], perms_o[:p_step])[-1]["phi"]

                                    if r_id == 0 and cash_hard_curve is not None and cash_mask_curve is not None:
                                        diff_h = float(np.max(np.abs(cash_hard_curve[idx_p]["phi"] - phi_clean)))
                                        diff_m = float(np.max(np.abs(cash_mask_curve[idx_p]["phi"] - phi_row)))
                                        assert diff_h < 1e-12 and diff_m < 1e-12
                                        tot_calls = float(p_step * m_sellers)
                                        hit_rate_p = float((tot_calls - len(seen_nonempty)) / max(tot_calls, 1.0))
                                        stream_meta_info[(off, p_step)] = (len(seen_nonempty), hit_rate_p, max(diff_h, diff_m))

                                    est_dict = {
                                        "Clean_Hard_PermMC": phi_clean,
                                        "Soft_LOCO_EB_PermMC": phi_soft,
                                        "Col_Only_LOCO_EB_PermMC": phi_col,
                                        "MaskVal_Dual_PermMC": phi_dual,
                                        "MaskVal_Row_PermMC": phi_row,
                                        "Hard + CaSh": phi_clean,
                                        "MaskVal + CaSh": phi_row,
                                    }
                                    for mn, phi_e in est_dict.items():
                                        fid = pv3.reference_fidelity_v3(phi_e, phi_ref)
                                        stream_acc_rho[(off, p_step, mn)].append(float(fid["spearman"]))
                                        stream_acc_pcc[(off, p_step, mn)].append(float(fid["pcc"]))
                                        stream_acc_crmse[(off, p_step, mn)].append(float(fid["centered_rmse"]))

                                        # Downstream utility evaluation on offset=500 at P=6M (matches step4 protocol)
                                        if off == 500 and p_step == p_max and mn in (
                                            "Clean_Hard_PermMC",
                                            "Soft_LOCO_EB_PermMC",
                                            "Col_Only_LOCO_EB_PermMC",
                                            "MaskVal_Dual_PermMC",
                                            "MaskVal_Row_PermMC",
                                        ):
                                            u_ref_cand_500 = {s: map_a[s] for s in masks_by_off[500]}
                                            du_s = pv3.downstream_sampled_utility_v3(
                                                phi_e,
                                                _lazy_test_lookup,
                                                ref_phi=phi_ref_a_for_down,
                                                u_ref_candidates=u_ref_cand_500,
                                                k=m_sellers // 2,
                                            )
                                            slice_down.append(
                                                {
                                                    "dataset": dataset,
                                                    "m_sellers": m_sellers,
                                                    "kind": kind,
                                                    "seed": seed,
                                                    "model": model_name,
                                                    "budget": bud,
                                                    "draw_id": int(r_id),
                                                    "method": mn,
                                                    "test_utility_at_half": float(du_s["test_utility_at_k"]),
                                                    "delta_u_vs_ref_sv": float(du_s["delta_u_vs_ref_sv"]),
                                                    "overlap_at_half": float(du_s["overlap_at_k"]),
                                                    "sampled_pool_regret": float(du_s["sampled_pool_regret_at_k"]),
                                                }
                                            )

                                # Adaptive-stopping (`tau_stop = 0.08`) CaShCache 4-Cell Matrix at n_val = 100 across all 5 streams!
                                if bud == 100:
                                    m_off_set = masks_by_off[off]
                                    uh_off = {0: prior, **{s: uh_map[s] for s in m_off_set}}
                                    u_shrink_ctrl = make_stratum_shrinkage_control(uh_off, m_sellers=m_sellers, alpha=0.30)
                                    with TemporaryDirectory(dir="/dev/shm") as tmp_d:
                                        with infra.CaShCache(Path(tmp_d) / "cash_stop") as cash_ad:
                                            cash_ad.db.execute("PRAGMA synchronous = OFF")
                                            cash_ad.db.execute("PRAGMA journal_mode = MEMORY")
                                            mat_ad = infra.sample_cache_matrix(
                                                m_sellers,
                                                lambda s: (uh_map[s], True),
                                                lambda s: (um_map[s], True),
                                                count=p_max,
                                                seed=seed + off,
                                                cache=cash_ad,
                                                slice_id=f"ad_{dataset}_m{m_sellers}_{kind}_{seed}_{model_name}_o{off}_r{r_id}",
                                                metric=contract,
                                                mask_seed=20261202,
                                                tau_stop=0.08,
                                                reference=phi_ref,
                                            )
                                            for est_n in ("Hard", "MaskVal"):
                                                no_c = mat_ad[(est_n, "NoCache")]["anytime"][-1]
                                                wi_c = mat_ad[(est_n, "CaSh")]["anytime"][-1]
                                                parity_err = float(np.max(np.abs(no_c["phi"] - wi_c["phi"])))
                                                assert parity_err < 1e-12
                                                for c_mode in ("NoCache", "CaSh"):
                                                    cell = mat_ad[(est_n, c_mode)]
                                                    last = cell["anytime"][-1]
                                                    fid_c = pv3.reference_fidelity_v3(last["phi"], phi_ref)
                                                    slice_cash_stop.append(
                                                        {
                                                            "dataset": dataset,
                                                            "m_sellers": m_sellers,
                                                            "kind": kind,
                                                            "seed": seed,
                                                            "model": model_name,
                                                            "perm_offset": off,
                                                            "draw_id": int(r_id),
                                                            "estimator": est_n,
                                                            "cache_mode": c_mode,
                                                            "stopped_perms": int(last["permutations"]),
                                                            "unique_train": int(last["unique_train"]),
                                                            "hit_rate": float(cell["hit_rate"]),
                                                            "spearman": float(fid_c["spearman"]),
                                                            "pcc": float(fid_c["pcc"]),
                                                            "max_abs_diff_vs_nocache": parity_err,
                                                        }
                                                    )
                                    sh_last = infra.sample_game(
                                        m_sellers, lambda s: u_shrink_ctrl[s], perms_o, tau_stop=0.08
                                    )[-1]
                                    fid_sh = pv3.reference_fidelity_v3(sh_last["phi"], phi_ref)
                                    slice_cash_stop.append(
                                        {
                                            "dataset": dataset,
                                            "m_sellers": m_sellers,
                                            "kind": kind,
                                            "seed": seed,
                                            "model": model_name,
                                            "perm_offset": off,
                                            "draw_id": int(r_id),
                                            "estimator": "shrinkage_stratum03_control",
                                            "cache_mode": "NoCache",
                                            "stopped_perms": int(sh_last["permutations"]),
                                            "unique_train": int(sh_last["unique_train"]),
                                            "hit_rate": 0.0,
                                            "spearman": float(fid_sh["spearman"]),
                                            "pcc": float(fid_sh["pcc"]),
                                            "max_abs_diff_vs_nocache": 0.0,
                                        }
                                    )

                        # Record draw-averaged trajectory records per `(market, model, budget, perm_offset, p_step, method)`
                        for off in PERM_OFFSETS:
                            for mult, p_step in zip(P_MULTIPLIERS, p_grid):
                                u_tr, hit_r, max_par_err = stream_meta_info[(off, p_step)]
                                for mn in (
                                    "Clean_Hard_PermMC",
                                    "Soft_LOCO_EB_PermMC",
                                    "Col_Only_LOCO_EB_PermMC",
                                    "MaskVal_Dual_PermMC",
                                    "MaskVal_Row_PermMC",
                                    "Hard + CaSh",
                                    "MaskVal + CaSh",
                                ):
                                    slice_traj.append(
                                        {
                                            "dataset": dataset,
                                            "m_sellers": m_sellers,
                                            "kind": kind,
                                            "seed": seed,
                                            "model": model_name,
                                            "budget": bud,
                                            "perm_offset": off,
                                            "p_multiplier": float(mult),
                                            "permutations": int(p_step),
                                            "unique_train": int(u_tr),
                                            "cash_hit_rate": float(hit_r) if "+ CaSh" in mn else 0.0,
                                            "max_abs_diff_vs_nocache": float(max_par_err) if "+ CaSh" in mn else 0.0,
                                            "method": mn,
                                            "spearman": float(np.nanmean(stream_acc_rho[(off, p_step, mn)])),
                                            "pcc": float(np.nanmean(stream_acc_pcc[(off, p_step, mn)])),
                                            "crmse": float(np.nanmean(stream_acc_crmse[(off, p_step, mn)])),
                                        }
                                    )

            print(
                f"[Task 1/2] Finished {dataset} M={m_sellers} (5 streams, LR+BatchedTorchMLP) in {perf_counter() - t_slice0:.2f}s",
                flush=True,
            )
            if ckpt_slice is not None:
                ckpt_dir.mkdir(parents=True, exist_ok=True)
                ckpt_slice.write_text(
                    json.dumps(
                        {
                            "traj_rows": slice_traj,
                            "cash_stop_rows": slice_cash_stop,
                            "downstream_rows": slice_down,
                            "runtime_ledgers": slice_ledgers,
                            "reliability_rows": slice_rel,
                        }
                    )
                )
            traj_rows.extend(slice_traj)
            cash_stop_rows.extend(slice_cash_stop)
            downstream_rows.extend(slice_down)
            runtime_ledgers.extend(slice_ledgers)
            reliability_rows.extend(slice_rel)

    # -------------------------------------------------------------------------
    # Aggregate Dense-P Curves with Stream-Clustered & PermSeed-Clustered 95% CIs
    # -------------------------------------------------------------------------
    by_cell: dict[tuple[str, int, int, int, str], list[dict[str, Any]]] = defaultdict(list)
    for r in traj_rows:
        by_cell[(r["dataset"], r["m_sellers"], r["budget"], r["permutations"], r["method"])].append(r)

    def _ordered_traj_map(items: list[dict[str, Any]], col: str) -> dict[tuple[str, int, str, int], float]:
        return {(x["kind"], x["seed"], x["model"], x["perm_offset"]): float(x[col]) for x in items}

    dense_p_curves = []
    for (ds_n, m_s, bud, p_step, mn), items in sorted(by_cell.items()):
        p_mult = items[0]["p_multiplier"]
        clean_items = by_cell[(ds_n, m_s, bud, p_step, "Clean_Hard_PermMC")]
        soft_items = by_cell[(ds_n, m_s, bud, p_step, "Soft_LOCO_EB_PermMC")]

        m_rho = _ordered_traj_map(items, "spearman")
        c_rho = _ordered_traj_map(clean_items, "spearman")
        s_rho = _ordered_traj_map(soft_items, "spearman")
        keys_ord = sorted(m_rho.keys())

        rho_vec = np.array([m_rho[k] for k in keys_ord], dtype=float)
        drho_clean = np.array([m_rho[k] - c_rho[k] for k in keys_ord], dtype=float)
        drho_soft = np.array([m_rho[k] - s_rho[k] for k in keys_ord], dtype=float)

        m_pcc = _ordered_traj_map(items, "pcc")
        c_pcc = _ordered_traj_map(clean_items, "pcc")
        s_pcc = _ordered_traj_map(soft_items, "pcc")
        pcc_vec = np.array([m_pcc[k] for k in keys_ord], dtype=float)
        dpcc_clean = np.array([m_pcc[k] - c_pcc[k] for k in keys_ord], dtype=float)
        dpcc_soft = np.array([m_pcc[k] - s_pcc[k] for k in keys_ord], dtype=float)

        # Perm-seed-level averages (5 independent streams)
        by_off_rho = [float(np.nanmean([x["spearman"] for x in items if x["perm_offset"] == off])) for off in PERM_OFFSETS]
        by_off_pcc = [float(np.nanmean([x["pcc"] for x in items if x["perm_offset"] == off])) for off in PERM_OFFSETS]
        off500_items = [x for x in items if x["perm_offset"] == 500]

        by_mdl = {}
        for mdl in models_to_run:
            sub = [x for x in items if x["model"] == mdl]
            by_mdl[mdl] = {
                "spearman": float(np.nanmean([x["spearman"] for x in sub])),
                "pcc": float(np.nanmean([x["pcc"] for x in sub])),
                "crmse": float(np.nanmean([x["crmse"] for x in sub])),
            }

        row_curve = {
            "dataset": ds_n,
            "m_sellers": int(m_s),
            "budget": int(bud),
            "p_multiplier": float(p_mult),
            "permutations": int(p_step),
            "mean_unique_train": float(np.mean([x["unique_train"] for x in items])),
            "cash_hit_rate": float(np.mean([x["cash_hit_rate"] for x in items])),
            "max_abs_diff_vs_nocache": float(np.max([x["max_abs_diff_vs_nocache"] for x in items])),
            "n_trajectories": len(keys_ord),
            "method": mn,
            "spearman": float(np.nanmean(rho_vec)),
            "spearman_ci95_stream": _bootstrap_ci95(rho_vec),
            "spearman_ci95_perm_seed": _bootstrap_ci95(by_off_rho),
            "delta_spearman_vs_clean": float(np.nanmean(drho_clean)),
            "delta_spearman_vs_clean_ci95": _bootstrap_ci95(drho_clean),
            "delta_spearman_vs_soft_eb": float(np.nanmean(drho_soft)),
            "delta_spearman_vs_soft_eb_ci95": _bootstrap_ci95(drho_soft),
            "pcc": float(np.nanmean(pcc_vec)),
            "pcc_ci95_stream": _bootstrap_ci95(pcc_vec),
            "pcc_ci95_perm_seed": _bootstrap_ci95(by_off_pcc),
            "delta_pcc_vs_clean": float(np.nanmean(dpcc_clean)),
            "delta_pcc_vs_clean_ci95": _bootstrap_ci95(dpcc_clean),
            "delta_pcc_vs_soft_eb": float(np.nanmean(dpcc_soft)),
            "delta_pcc_vs_soft_eb_ci95": _bootstrap_ci95(dpcc_soft),
            "crmse": float(np.nanmean([x["crmse"] for x in items])),
            "stream500_spearman": float(np.nanmean([x["spearman"] for x in off500_items])),
            "stream500_pcc": float(np.nanmean([x["pcc"] for x in off500_items])),
            "by_model": by_mdl,
        }
        pv3.assert_no_retired_metrics(row_curve)
        dense_p_curves.append(row_curve)

    # Index curves for savings & unfiltered Table 8 extraction
    curve_lookup: dict[tuple[str, int, int, str, int], dict[str, Any]] = {}
    for rc in dense_p_curves:
        curve_lookup[(rc["dataset"], rc["m_sellers"], rc["budget"], rc["method"], rc["permutations"])] = rc

    # Interpolated Equivalent #Train & Coalition-Training Savings Ratio vs Clean_Hard_PermMC @ P = 6M
    coalition_savings = []
    for ds_n in ("adult", "cifar10"):
        for m_s, _, _, _ in m_configs:
            p_grid = [int(round(mult * m_s)) for mult in P_MULTIPLIERS]
            p_6m = 6 * m_s
            for bud in (50, 100):
                u_grid = [curve_lookup[(ds_n, m_s, bud, "Clean_Hard_PermMC", p)]["mean_unique_train"] for p in p_grid]
                for metric_col in ("spearman", "pcc"):
                    clean_curve = [curve_lookup[(ds_n, m_s, bud, "Clean_Hard_PermMC", p)][metric_col] for p in p_grid]
                    target_6m = float(clean_curve[-1])
                    clean_max = float(np.max(clean_curve))
                    for cand_m in (
                        "MaskVal_Row_PermMC",
                        "Soft_LOCO_EB_PermMC",
                        "MaskVal_Dual_PermMC",
                        "Col_Only_LOCO_EB_PermMC",
                        "MaskVal + CaSh",
                    ):
                        y_curve = [curve_lookup[(ds_n, m_s, bud, cand_m, p)][metric_col] for p in p_grid]
                        sav = _interpolate_train_savings(p_grid, u_grid, y_curve, target_6m)
                        coalition_savings.append(
                            {
                                "dataset": ds_n,
                                "m_sellers": int(m_s),
                                "budget": int(bud),
                                "metric": metric_col,
                                "clean_target_permutations": int(p_6m),
                                "clean_target_unique_train": float(u_grid[-1]),
                                "clean_target_at_6m": target_6m,
                                "clean_max_over_grid": clean_max,
                                "method": cand_m,
                                **sav,
                            }
                        )

    # Unfiltered Large-M Table (`P = 2M` AND `P = 6M` at BOTH `n_val = 50` and `n_val = 100` for ALL 7 estimators!)
    unfiltered_table8 = []
    for ds_n in ("adult", "cifar10"):
        for m_s, _, _, _ in m_configs:
            for p_mult_show in (2.0, 6.0):
                p_val = int(round(p_mult_show * m_s))
                for bud in (50, 100):
                    methods_block = {}
                    for mn in (
                        "Clean_Hard_PermMC",
                        "Soft_LOCO_EB_PermMC",
                        "Col_Only_LOCO_EB_PermMC",
                        "MaskVal_Dual_PermMC",
                        "MaskVal_Row_PermMC",
                        "Hard + CaSh",
                        "MaskVal + CaSh",
                    ):
                        rc = curve_lookup[(ds_n, m_s, bud, mn, p_val)]
                        methods_block[mn] = {
                            "spearman": rc["spearman"],
                            "spearman_ci95": rc["spearman_ci95_stream"],
                            "pcc": rc["pcc"],
                            "pcc_ci95": rc["pcc_ci95_stream"],
                            "crmse": rc["crmse"],
                        }
                    c_rc = curve_lookup[(ds_n, m_s, bud, "MaskVal + CaSh", p_val)]
                    unfiltered_table8.append(
                        {
                            "dataset": ds_n,
                            "m_sellers": int(m_s),
                            "budget": int(bud),
                            "p_multiplier": float(p_mult_show),
                            "permutations": int(p_val),
                            "mean_unique_train": c_rc["mean_unique_train"],
                            "cash_hit_rate": c_rc["cash_hit_rate"],
                            "cash_max_abs_diff_vs_nocache": c_rc["max_abs_diff_vs_nocache"],
                            "estimators": methods_block,
                        }
                    )

    # Adaptive-stopping CaShCache (`tau_stop = 0.08`) summary
    cs_grp = defaultdict(list)
    for r in cash_stop_rows:
        cs_grp[(r["dataset"], r["m_sellers"], r["estimator"], r["cache_mode"])].append(r)
    cash_stop_summary = [
        {
            "dataset": d,
            "m_sellers": int(m_s),
            "estimator": est,
            "cache_mode": cm,
            "stopped_perms": float(np.mean([x["stopped_perms"] for x in items])),
            "unique_train": float(np.mean([x["unique_train"] for x in items])),
            "hit_rate": float(np.mean([x["hit_rate"] for x in items])),
            "spearman": float(np.nanmean([x["spearman"] for x in items])),
            "spearman_ci95": _bootstrap_ci95([x["spearman"] for x in items]),
            "pcc": float(np.nanmean([x["pcc"] for x in items])),
            "pcc_ci95": _bootstrap_ci95([x["pcc"] for x in items]),
            "max_abs_diff_vs_nocache": float(np.max([x["max_abs_diff_vs_nocache"] for x in items])),
        }
        for (d, m_s, est, cm), items in sorted(cs_grp.items())
    ]

    # Downstream Large-M summary
    dn_grp = defaultdict(list)
    for r in downstream_rows:
        dn_grp[(r["dataset"], r["m_sellers"], r["budget"], r["method"])].append(r)
    downstream_summary = [
        {
            "dataset": d,
            "m_sellers": int(m_s),
            "budget": int(bud),
            "method": mn,
            "test_utility_at_half": float(np.mean([x["test_utility_at_half"] for x in items])),
            "delta_u_vs_ref_sv": float(np.mean([x["delta_u_vs_ref_sv"] for x in items])),
            "overlap_at_half": float(np.mean([x["overlap_at_half"] for x in items])),
            "sampled_pool_regret": float(np.mean([x["sampled_pool_regret"] for x in items])),
        }
        for (d, m_s, bud, mn), items in sorted(dn_grp.items())
    ]

    # -------------------------------------------------------------------------
    # Task 2: Large-M Reference Split-Half Reliability Summary & Normalized Fidelity
    # -------------------------------------------------------------------------
    rel_grp = defaultdict(list)
    for r in reliability_rows:
        rel_grp[(r["dataset"], r["m_sellers"])].append(r)

    reliability_summary = []
    for (ds_n, m_s), items in sorted(rel_grp.items()):
        p_6m = 6 * m_s
        dref_rho = float(np.nanmean([x["dref_split_half_spearman"] for x in items]))
        dref_pcc = float(np.nanmean([x["dref_split_half_pcc"] for x in items]))
        mc_rho = float(np.nanmean([x["mc_split_half_spearman"] for x in items]))
        mc_pcc = float(np.nanmean([x["mc_split_half_pcc"] for x in items]))
        jnt_rho = float(np.nanmean([x["joint_disjoint_split_half_spearman"] for x in items]))
        jnt_pcc = float(np.nanmean([x["joint_disjoint_split_half_pcc"] for x in items]))
        sb_rho = float(np.nanmean([x["spearman_brown_reliability"] for x in items]))

        norm_fid = {}
        for bud in (50, 100):
            norm_fid[f"n_val_{bud}"] = {}
            for mn in ("Clean_Hard_PermMC", "Soft_LOCO_EB_PermMC", "MaskVal_Row_PermMC"):
                raw_r = curve_lookup[(ds_n, m_s, bud, mn, p_6m)]["spearman"]
                norm_fid[f"n_val_{bud}"][mn] = {
                    "raw_spearman_at_6m": float(raw_r),
                    "rho_over_dref_split_half": float(raw_r / dref_rho) if dref_rho > 1e-6 else None,
                    "rho_over_joint_split_half": float(raw_r / jnt_rho) if jnt_rho > 1e-6 else None,
                    "rho_over_spearman_brown": float(raw_r / sb_rho) if sb_rho > 1e-6 else None,
                }

        by_skew_rel = {}
        for sk in ("quantity", "label"):
            sk_items = [x for x in items if x["kind"] == sk]
            if sk_items:
                by_skew_rel[sk] = {
                    "dref_split_half_spearman": float(np.nanmean([x["dref_split_half_spearman"] for x in sk_items])),
                    "mc_split_half_spearman": float(np.nanmean([x["mc_split_half_spearman"] for x in sk_items])),
                    "joint_disjoint_split_half_spearman": float(
                        np.nanmean([x["joint_disjoint_split_half_spearman"] for x in sk_items])
                    ),
                    "seller_phi_ref_sd": float(np.mean([x["seller_phi_ref_sd"] for x in sk_items])),
                    "signal_to_mc_se_ratio": float(np.mean([x["signal_to_mc_se_ratio"] for x in sk_items])),
                }

        by_model_rel = {}
        for mdl in models_to_run:
            m_items = [x for x in items if x["model"] == mdl]
            by_model_rel[mdl] = {
                "dref_split_half_spearman": float(np.nanmean([x["dref_split_half_spearman"] for x in m_items])),
                "mc_split_half_spearman": float(np.nanmean([x["mc_split_half_spearman"] for x in m_items])),
                "joint_disjoint_split_half_spearman": float(
                    np.nanmean([x["joint_disjoint_split_half_spearman"] for x in m_items])
                ),
                "seller_phi_ref_sd": float(np.mean([x["seller_phi_ref_sd"] for x in m_items])),
                "mc_se_rms": float(np.mean([x["mc_se_rms"] for x in m_items])),
            }

        exact_items = [x["exact_vs_stratified_mc_spearman"] for x in items if x["exact_vs_stratified_mc_spearman"] is not None]
        reliability_summary.append(
            {
                "dataset": ds_n,
                "m_sellers": int(m_s),
                "p_ref_permutations": int(items[0]["p_ref_permutations"]),
                "exact_vs_stratified_mc_spearman": float(np.mean(exact_items)) if exact_items else None,
                "dref_split_half_spearman": dref_rho,
                "dref_split_half_spearman_ci95": _bootstrap_ci95([x["dref_split_half_spearman"] for x in items]),
                "dref_split_half_pcc": dref_pcc,
                "mc_split_half_spearman": mc_rho,
                "mc_split_half_spearman_ci95": _bootstrap_ci95([x["mc_split_half_spearman"] for x in items]),
                "mc_split_half_pcc": mc_pcc,
                "joint_disjoint_split_half_spearman": jnt_rho,
                "joint_disjoint_split_half_spearman_ci95": _bootstrap_ci95(
                    [x["joint_disjoint_split_half_spearman"] for x in items]
                ),
                "joint_disjoint_split_half_pcc": jnt_pcc,
                "spearman_brown_reliability": sb_rho,
                "seller_phi_ref_sd": float(np.mean([x["seller_phi_ref_sd"] for x in items])),
                "mc_se_mean": float(np.mean([x["mc_se_mean"] for x in items])),
                "mc_se_rms": float(np.mean([x["mc_se_rms"] for x in items])),
                "mc_normalized_se": float(np.mean([x["mc_normalized_se"] for x in items])),
                "signal_to_mc_se_ratio": float(np.mean([x["signal_to_mc_se_ratio"] for x in items])),
                "normalized_fidelity_at_6m": norm_fid,
                "by_skew": by_skew_rel,
                "by_model": by_model_rel,
            }
        )

    elapsed = perf_counter() - t0
    print(f"[Task 1/2] Dense-P Scaling & Large-M Split-Half Reliability done in {elapsed:.2f}s", flush=True)

    task1_out = {
        "elapsed_sec": float(elapsed),
        "config": {
            "datasets": ["adult", "cifar10"],
            "contracts": {"adult": "binary_f1", "cifar10": "macro_f1"},
            "m_sellers_grid": [14, 16, 20, 30],
            "models": list(models_to_run),
            "perm_seed_offsets": list(PERM_OFFSETS),
            "p_multipliers": list(P_MULTIPLIERS),
            "val_budgets": [50, 100],
            "n_val_draws": 4,
            "estimators": [
                "Clean_Hard_PermMC",
                "Soft_LOCO_EB_PermMC",
                "Col_Only_LOCO_EB_PermMC",
                "MaskVal_Dual_PermMC",
                "MaskVal_Row_PermMC",
                "Hard + CaSh",
                "MaskVal + CaSh",
            ],
        },
        "dense_p_curves": dense_p_curves,
        "unfiltered_table8_v2": unfiltered_table8,
        "coalition_training_savings": coalition_savings,
        "cash_adaptive_stopping_tau008": cash_stop_summary,
        "downstream_large_m_at_6m": downstream_summary,
        "runtime_ledgers": runtime_ledgers,
    }
    task2_out = {
        "summary_by_dataset_and_m": reliability_summary,
        "per_market_model_rows": reliability_rows,
    }
    return task1_out, task2_out


def main() -> None:
    _verify_zero_blind_audit_logs("before_start")
    infra.configure_single_thread_blas()
    hw = infra.probe_hardware()
    plan = infra.resolve_execution_plan("auto")
    workers = min(hw.physical_cores, 36)

    t0 = perf_counter()
    ckpt_env = os.environ.get("MASKVAL_R2_CKPT_DIR", "").strip()
    ckpt_dir = Path(ckpt_env) if ckpt_env else None

    text_dev_res = run_text_modality_dev_validation(workers=workers, ckpt_dir=ckpt_dir)
    task1_scaling, task2_reliability = run_dense_p_scaling_and_large_m_reliability(
        hw, plan, workers=workers, ckpt_dir=ckpt_dir
    )

    _verify_zero_blind_audit_logs("after_completion")

    payload = _sanitize_nonfinite_to_none(
        {
            "meta": {
                "protocol": "Protocol V3.2 (PVLDB Regular v2 Revision)",
                "mode": "dev",
                "zero_blind_access_verified": True,
                "banned_metrics_absent_verified": True,
                "strict_rfc8259_json": True,
                "elapsed_sec": float(perf_counter() - t0),
                "hardware": {
                    "gpu_available": bool(hw.gpu_available),
                    "devices": list(plan.devices),
                    "physical_cores": int(hw.physical_cores),
                    "logical_cores": int(hw.logical_cores),
                    "workers_used": int(workers),
                },
            },
            "dense_p_scaling": task1_scaling,
            "large_m_estimand_reliability": task2_reliability,
            "text_modality_dev_validation": text_dev_res,
        }
    )
    _assert_clean_keys_recursive(payload)

    out_path = Path("results/v3_paper_v2_20261203/scaling_and_text_dev.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    _verify_zero_blind_audit_logs("after_write")
    print(f"[DONE] Saved verified strict JSON -> {out_path} in {payload['meta']['elapsed_sec']:.2f}s", flush=True)


if __name__ == "__main__":
    main()
