"""PVLDB Regular v2 Revision — Exact-Enumeration (`M=8`) Dev-Pool Supplements & Diagnostics.

Strictly compliant with `AGENTS.md` & Protocol V3.2:
  - Runs exclusively in `mode="dev"` (`Adult` and `CIFAR-10` dev pools ONLY; zero blind-pool access).
  - Reuses materialized coalition banks, `PredictionBank`, and read-only masked caches on disk.
  - Uses `exp_infra.configure_single_thread_blas()` and `exp_infra.probe_hardware()` (never calls
    `torch.cuda.is_available()` in the main process).
  - Zero retired or banned metrics (`absRMSE`, retired truncated share, or internal diagnostic symbols).

Implements all 4 required M=8 revision modules into `results/v3_paper_v2_20261203/m8_supplements.json`:
  1. `[P1-7]` Full `P-Shapley` Suite (`Raw`, `Square`, `Mish`, `Swish` verified against Xia et al.
     PVLDB 17(7) §4.1 Table 2 & Eq. 8) + contract-matched `Soft_Metric` & calibrated `P_Shapley_SoftF1*`.
  2. `[P1-8/9] & §3.2 L1` `G3` Semivalues (`Beta_Shapley_16_1`, `Beta_Shapley_1_16`, `Data_Banzhaf`, `LOO`),
     isotropic `Gaussian_Bolstering_Row` / `Gaussian_Bolstering_Dual` (`sigma = 1/sqrt(15)`, `K=16` in
     market-standardized feature space via RoE), and `NegControl_Dynamic_TS` (`Adult` coalition-specific
     `mu_hat_S` LOUO imputation + non-degenerate SVM Null-Player violation proof for Proposition 2).
  3. `[P1-1/4]` Complete unfiltered matrix combining all `step2` methods + new baselines with grand mean,
     market-clustered `95%` Bootstrap CI (`B=2000` over the 6 independent markets), paired market
     win/tie/loss counts (`wins/6`) and paired delta CIs vs `Clean_Hard` and vs `Soft_LOCO_EB` across
     all required metrics (`spearman`, `pcc`, `cross_arch_diff_pcc`, `wmd_half`, `overlap_at_4`,
     `regret_at_4`, `delta_u_vs_ref_sv_at_4`, `draw_rho`, `crmse`), plus strict column-optima lookup.
  4. `[P1-11/14] & §3.2–3.3` Exact `Split-Half` (`D_ref_A` vs `D_ref_B`, `2000 vs 2000`) reliability
     table (per arch & for `CrossArchDiff`), `RQ0` Intro Hook Table data + `4x4` cross-arch `phi_ref`
     correlation matrices, empirical disagreement-shell `|D_{S,m}|` distribution & per-stratum (`|S|=1..7`)
     marginal variance case study (`Clean_Hard` vs `Row_RoE`), full `5/5` adverse evaluation completing
     `CIFAR-10` `redundant` & `shuffle`, and a deterministic `3-Seller x 6-Point` Running Example (`{A,B,C}`).
"""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations, permutations, product
import json
import math
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import exp_infra as infra
from exp_infra.access_guard import DEFAULT_LOG
from exp_infra.cache import digest
from benchmark_v2.market_synth import counterfactual_market
import protocol_v3 as pv3
from protocol_v3.masks_v3 import _row_seed

from .audited_method import loco_stratum_eb, prior_for_metric
from .baselines_g4_g5 import (
    cosine_gradient_valuation,
    data_oob_valuations,
    kairos_valuations,
    lava_native,
    volume_valuations,
)
from .estimators import jack_residuals, utility_table
from .explore_no_coalition_raw_vs_gap_cifar import load_raw_cifar_for_indices
from .explore_v3_cifar_shapley import encode_chw3072_resnet18_parallel
from .explore_v3_shapley_hyperparams import compute_ref_oracle_and_test
from .explore_ws1b_stratum_audit import soft_f1_utility
import hashlib
from .fast_predict import unmasked
from .splits import split_dev_ref
from .v3_engine import (
    _compute_hard_predictions,
    compute_dual_axis_valuations,
    fast_ovo_svm_predict,
    predict_internal_kfold_hard,
    roe_jackknife_utilities,
    should_activate_row_probing,
    unstratified_jackknife_folds,
)

_WORK: dict[str, Any] = {}

READONLY_DEEP_DIVE_DIR = Path("results/v3_pvldb_deep_dive_20261202")
READONLY_MASKED_CACHE_DIR = READONLY_DEEP_DIVE_DIR / "masked_cache"

METRIC_DIRECTIONS: dict[str, str] = {
    "spearman": "higher",
    "pcc": "higher",
    "cross_arch_diff_pcc": "higher",
    "cross_arch_diff_spearman": "higher",
    "wmd_half": "higher",
    "overlap_at_4": "higher",
    "regret_at_4": "lower",
    "delta_u_vs_ref_sv_at_4": "lower",
    "draw_rho": "higher",
    "crmse": "lower",
}

METHOD_METADATA: dict[str, tuple[str, bool]] = {
    # G0: Unmasked target hard-metric game
    "Clean_Hard": ("G0", True),
    # G1: Target-consistent variance reduction, probing tracks & negative controls
    "Col_Only_LOCO_EB": ("G1", True),
    "Soft_LOCO_EB": ("G1", True),
    "Row_Only_Mask_Pure": ("G1", True),
    "Row_Only_Mask_Id": ("G1", True),
    "MaskVal_Dual_Axis": ("G1", True),
    "MaskVal_Joint_Soft": ("G1", True),
    "Row_Only_Fold8_Median": ("G1", True),
    "MaskVal_Dual_Fold8_Median": ("G1", True),
    "TrackII_Row_Pure_K16": ("G1", True),
    "TrackII_Row_Internal_K16": ("G1", True),
    "TrackII_Dual_Internal_K16": ("G1", True),
    "Gaussian_Bolstering_Row": ("G1", True),
    "Gaussian_Bolstering_Row_Id": ("G1", True),
    "Gaussian_Bolstering_Dual": ("G1", True),
    "Diag_Row_PoolRGB_LOUO_P8": ("G1", True),
    "Diag_Dual_PoolRGB_LOUO_P8": ("G1", True),
    "NegControl_Row_GAP512_K8": ("G1", True),
    "NegControl_Dual_GAP512_K8": ("G1", True),
    "NegControl_Dynamic_TS_Row": ("G1", True),
    "NegControl_Dynamic_TS_Row_Id": ("G1", True),
    "NegControl_Dynamic_TS_Dual": ("G1", True),
    "MaskVal_CostAware": ("G1", True),
    "MaskVal_CostAware_TrackI": ("G1", True),
    "MaskVal_CostAware_TrackII": ("G1", True),
    # G2: Probability surrogates (P-Shapley PVLDB'24 suite + contract-matched Soft-F1 variants)
    "P_Shapley_Raw": ("G2", False),
    "P_Shapley_Square": ("G2", False),
    "P_Shapley_Mish": ("G2", False),
    "P_Shapley_Swish": ("G2", False),
    "Soft_Metric": ("G2", True),
    "P_Shapley_SoftF1": ("G2", False),
    "P_Shapley_SoftF1_Mish": ("G2", False),
    "P_Shapley_SoftF1_Swish": ("G2", False),
    # G3: Semivalues & alternative game-theoretic solution concepts
    "Beta_Shapley_16_1": ("G3", False),
    "Beta_Shapley_1_16": ("G3", False),
    "Data_Banzhaf": ("G3", False),
    "LOO": ("G3", False),
    # G4: Model-agnostic distribution divergences
    "LAVA_Native_Sum": ("G4", False),
    "KAIROS_Native_Sum": ("G4", False),
    "KAIROS_Coalition_SV": ("G4", False),
    # G5: Buyer-free internal proxies
    "DataOOB_Sum": ("G5", False),
    "Volume_RidgeLogDet": ("G5", False),
    "RobustVolume_LogSpace": ("G5", False),
    "Seller_Internal_CV": ("G5", False),
    "CosineGrad": ("G5", False),
}


def _read_only_cached_hard(
    bank,
    eng,
    queries: np.ndarray,
    queries_tag: str | None = None,
    workers: int = 44,
) -> np.ndarray:
    """Read existing masked cache if present (strictly read-only, zero lock files), else compute in memory."""
    if queries_tag is not None and READONLY_MASKED_CACHE_DIR.exists():
        key = digest(bank.signature, queries_tag)
        path = READONLY_MASKED_CACHE_DIR / f"{key}.npz"
        if path.exists():
            with np.load(path, allow_pickle=False) as stored:
                return stored["hard"]
    return _compute_hard_predictions(bank, eng, queries, workers=workers)


# ---------------------------------------------------------------------------
# Module 1: P-Shapley Verification & Convex Calibration Functions ([P1-7])
# ---------------------------------------------------------------------------


def _pshapley_cf_scalar_or_array(x: np.ndarray | float, cal_name: str) -> np.ndarray:
    """Exact calibration functions from Xia et al., PVLDB 17(7) 2024, Table 2 & Eq. (8)."""
    arr = np.asarray(x, dtype=np.float64)
    key = cal_name.lower()
    if key == "raw":
        return arr
    if key == "square":
        return arr * arr
    if key == "mish":
        return arr * np.tanh(np.log(1.0 + np.exp(arr)))
    if key == "swish":
        return arr / (1.0 + np.exp(-arr))
    raise ValueError(f"Unknown P-Shapley calibration function: {cal_name!r}")


def verify_pshapley_and_g3_identities() -> dict[str, Any]:
    """Verify `exp_infra.soft_utility` against `/tmp/rv/pshap.txt` §4.1 and `Beta(1,1) == Shapley`."""
    rng = np.random.default_rng(20261203)
    logits = rng.normal(0.0, 1.5, size=(255, 100, 4))
    logits -= logits.max(axis=-1, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(axis=-1, keepdims=True)
    y = rng.integers(0, 4, size=100)

    true_prob = probs[:, np.arange(100), y]
    cal_diffs: dict[str, float] = {}
    for cal_name in ("Raw", "Square", "Mish", "Swish"):
        u_infra = infra.soft_utility(probs, y, cal_name)
        u_paper = _pshapley_cf_scalar_or_array(true_prob, cal_name).mean(axis=-1)
        diff = float(np.max(np.abs(u_infra - u_paper)))
        assert diff < 1e-14, f"P-Shapley {cal_name} mismatch: {diff}"
        cal_diffs[cal_name] = diff

    # Check convexity & endpoint values on [0, 1]
    grid = np.linspace(0.0, 1.0, 1001)
    cal_props: dict[str, dict[str, float | bool]] = {}
    for cal_name in ("Raw", "Square", "Mish", "Swish"):
        vals = _pshapley_cf_scalar_or_array(grid, cal_name)
        d1 = np.diff(vals)
        d2 = np.diff(vals, n=2)
        cal_props[cal_name] = {
            "cf_at_0": float(vals[0]),
            "cf_at_1": float(vals[-1]),
            "strictly_increasing_on_0_1": bool(np.all(d1 > 0.0)),
            "convex_on_0_1": bool(np.all(d2 >= -1e-15)),
        }

    # Verify Beta(1, 1) == Exact Shapley and Banzhaf / LOO weights in exp_infra.solvers
    u_rand = rng.uniform(0.0, 1.0, size=256)
    sv_exact = infra.solve(u_rand, method="shapley")
    sv_beta_1_1 = infra.solve(u_rand, method="beta", alpha=1.0, beta=1.0)
    beta_1_1_diff = float(np.max(np.abs(sv_exact - sv_beta_1_1)))
    assert beta_1_1_diff < 1e-14

    w_b16_1 = infra.solvers.weights(8, "beta", alpha=16.0, beta=1.0)
    w_b1_16 = infra.solvers.weights(8, "beta", alpha=1.0, beta=16.0)
    # Confirm alpha=16, beta=1 emphasizes k=0 (empty/small coalitions) whereas alpha=1, beta=16 emphasizes k=7
    assert abs(w_b16_1[0, 1]) > abs(w_b16_1[0, 255])
    assert abs(w_b1_16[0, 255]) > abs(w_b1_16[0, 1])

    return {
        "source_reference": "Xia et al., P-Shapley: Shapley Values on Probabilistic Classifiers, PVLDB 17(7), 2024, §4.1 Table 2 & Eq. (8)",
        "max_abs_diff_vs_exp_infra_soft_utility": cal_diffs,
        "calibration_properties_on_unit_interval": cal_props,
        "beta_1_1_vs_exact_shapley_max_abs_diff": beta_1_1_diff,
        "beta_16_1_weights_k0_vs_k7": [float(w_b16_1[0, 1]), float(w_b16_1[0, 255])],
        "beta_1_16_weights_k0_vs_k7": [float(w_b1_16[0, 1]), float(w_b1_16[0, 255])],
    }


def calibrated_contract_soft_utility(
    proba: np.ndarray,
    y: np.ndarray,
    contract: str,
    n_classes: int,
    cal_name: str,
) -> tuple[np.ndarray, float]:
    """Contract-matched P-Shapley utility:
    - On `accuracy`: exact `exp_infra.soft_utility(proba, y, cal_name)` with `u0 = CF(1/C)`.
    - On `binary_f1` / `macro_f1`: applies normalized convex calibration `CF(p) / CF(1)` in `[0, 1]`
      (for `Square`, `CF(1) == 1.0` natively) to predicted class probabilities inside expected soft F1.
    """
    if contract == "accuracy":
        u_vec = np.asarray(infra.soft_utility(proba, y, cal_name), dtype=float)
        u0 = float(_pshapley_cf_scalar_or_array(1.0 / float(n_classes), cal_name))
        return u_vec, u0

    c1 = float(_pshapley_cf_scalar_or_array(1.0, cal_name))
    p_cal = _pshapley_cf_scalar_or_array(proba, cal_name) / c1
    return np.asarray(soft_f1_utility(p_cal, y, contract, n_classes), dtype=float), 0.0


# ---------------------------------------------------------------------------
# Module 2: Gaussian Bolstering & NegControl_Dynamic_TS ([P1-8/9], §3.2 L1)
# ---------------------------------------------------------------------------


def make_market_gaussian_bolstering_masker(
    X_mkt_pool: np.ndarray,
    *,
    n_views: int = 16,
    sigma: float = 1.0 / math.sqrt(15.0),
    seed: int = 20261202,
):
    """Sample-wise pure, coalition-invariant isotropic Gaussian bolstering in standardized feature space.

    For standardized coordinates `z = (x - mu_mkt) / s_mkt`, adding isotropic `sigma * eps` (`eps ~ N(0, I_d)`)
    and mapping back to native feature space yields `x + sigma * (s_mkt * eps)` identically!
    Each sample `x_i` draws `n_views` deterministic zero-mean probes via canonical `_row_seed(seed, x_i)`.
    """
    s_mkt = np.asarray(X_mkt_pool, dtype=np.float64).std(axis=0).astype(np.float32)
    d_dim = len(s_mkt)
    sig_f = np.float32(sigma)

    def _bolster_fn(X_val: np.ndarray) -> np.ndarray:
        X = np.asarray(X_val, dtype=np.float32)
        if X.ndim != 2 or X.shape[1] != d_dim:
            raise ValueError(f"Expected (N, {d_dim}) array, got {X.shape}")
        n = len(X)
        out = np.empty((n_views, n, d_dim), dtype=np.float32)
        for i in range(n):
            rng = np.random.default_rng(_row_seed(seed, X[i]))
            eps = rng.standard_normal((n_views, d_dim)).astype(np.float32)
            # Antithetic/zero-mean centering across K=16 views eliminates first-order drift
            eps -= eps.mean(axis=0, keepdims=True)
            out[:, i, :] = X[i][None, :] + (sig_f * s_mkt)[None, :] * eps
        return out

    return _bolster_fn


def _dynamic_ts_worker(mi: int) -> tuple[int, np.ndarray]:
    """Evaluate coalition model `mi` on its own coalition-dependent `T_S(X_val)` LOUO views."""
    mdl = _WORK["models"][mi]
    mask = int(_WORK["masks"][mi])
    sellers = _WORK["sellers"]
    X_tr = _WORK["X_tr"]
    X_val = _WORK["X_val"]
    col_drop = _WORK["col_drop"]  # (K, D) bool

    rows_s = np.concatenate([sellers[j] for j in range(len(sellers)) if (mask >> j) & 1])
    # Coalition S's own training mean (continuous) + empirical category prior (One-Hot): exact mean(X_S, axis=0)
    mu_s = X_tr[rows_s].mean(axis=0, dtype=np.float64).astype(np.float32)
    views_s = np.where(col_drop[:, None, :], mu_s[None, None, :], X_val[None, :, :]).astype(
        np.float32, copy=False
    )
    flat_s = views_s.reshape(-1, X_val.shape[1])
    if mdl.kind == "SVM":
        pred = fast_ovo_svm_predict(mdl, flat_s)
    else:
        pred = mdl.predict(flat_s).astype(np.uint8)
    return mi, pred.reshape(col_drop.shape[0], len(X_val))


def evaluate_adult_dynamic_ts_hard(
    bank,
    X_train: np.ndarray,
    X_val: np.ndarray,
    sellers: list[np.ndarray],
    spec: pv3.DatasetSpecV3,
    workers: int = 44,
) -> np.ndarray:
    """Evaluate `NegControl_Dynamic_TS` (`(255, 12, N_val)` uint8) where each coalition `S` imputes LOUO
    units using its own training mean/prior `mu_hat_S` instead of market-fixed `pool_median`.
    """
    infra.configure_single_thread_blas()
    col_drop = np.zeros((len(spec.semantic_units), spec.dim), dtype=bool)
    for u_idx, unit in enumerate(spec.semantic_units):
        col_drop[u_idx, list(unit.indices)] = True

    n_coal = len(bank.models)
    out = np.empty((n_coal, col_drop.shape[0], len(X_val)), dtype=np.uint8)
    # Schedule largest coalitions / heaviest support sets first
    order = sorted(
        range(n_coal),
        key=lambda i: -(
            int(bank.models[i].model.support_.size)
            if hasattr(bank.models[i].model, "support_")
            else int(bank.masks[i]).bit_count()
        ),
    )
    _WORK.update(
        models=bank.models,
        masks=bank.masks,
        sellers=sellers,
        X_tr=X_train,
        X_val=X_val,
        col_drop=col_drop,
    )
    try:
        with ProcessPoolExecutor(min(workers, n_coal), mp_context=get_context("fork")) as pool:
            for mi, arr_m in pool.map(_dynamic_ts_worker, order, chunksize=4):
                out[mi] = arr_m
    finally:
        _WORK.clear()
    return out


def run_null_player_svm_counterexample() -> dict[str, Any]:
    """Non-degenerate empirical & algebraic verification of Proposition 2(2) (resolving `[P2-4]`):
    Constructs a 3-seller 2D hard/high-C linear SVM market where Seller C's points lie strictly beyond
    the margin (`y_i f_S(x_i) >= 2.5 > 1`), so `f_{S union {C}} == f_S` identically on every non-empty `S`
    (zero tie-breaking ambiguity), `Clean_Hard` and `MaskVal` (`pool_median`) assign exact `phi_C = 0`,
    whereas `NegControl_Dynamic_TS` (`mu_hat_S`) assigns spurious `phi_C != 0`.
    """
    spec2 = pv3.DatasetSpecV3(
        name="svm_null_player_2d",
        modality="tabular",
        feature_space="raw_attributes",
        dim=2,
        n_classes=2,
        semantic_units=(
            pv3.SemanticUnit("x1", (0,), "continuous"),
            pv3.SemanticUnit("x2", (1,), "continuous"),
        ),
        continuous_indices=(0, 1),
        onehot_groups=(),
        allow_coordinate_feature_masking=True,
        allow_predictor_internal_probing=True,
        requires_encoder_cost_accounting=False,
        primary_metrics=("accuracy", "binary_f1"),
    )
    # Seller A (3 neg at x1=-1, 2 pos at x1=+1 -> hyperplane x1=0, mean x1 = -0.20 < 0 strictly off boundary!)
    # Seller B (3 neg at x1=-0.8, 2 pos at x1=+1.2 -> hyperplane x1=+0.2, mean x1 = 0.0 < +0.2 strictly negative!)
    # Seller C: points at x1=+8..+9, y=1 (strictly beyond margin y*f_S(x) >= 7.8 > 1 -> dual alpha == 0!)
    X_a = np.array([[-1.0, -0.5], [-1.0, 0.0], [-1.0, 0.5], [1.0, -0.5], [1.0, 0.5]], dtype=np.float32)
    y_a = np.array([0, 0, 0, 1, 1], dtype=np.int64)
    X_b = np.array([[-0.8, -0.4], [-0.8, 0.0], [-0.8, 0.4], [1.2, -0.4], [1.2, 0.4]], dtype=np.float32)
    y_b = np.array([0, 0, 0, 1, 1], dtype=np.int64)
    X_c = np.array([[8.0, -0.2], [8.0, 0.2], [9.0, 0.0], [8.5, 0.1]], dtype=np.float32)
    y_c = np.array([1, 1, 1, 1], dtype=np.int64)

    X_mkt = np.vstack([X_a, X_b, X_c])
    X_val = np.array(
        [[-0.6, 0.1], [-0.4, -0.2], [-1.2, 0.3], [-0.9, -0.1], [0.7, 0.2], [1.4, 0.3]],
        dtype=np.float32,
    )
    y_val = np.array([0, 0, 0, 0, 1, 1], dtype=np.int64)

    anc_med = pv3.FixedPoolAnchorStats.from_seller_pool(X_mkt, spec2, cont_fill="pool_median")
    masker_med = pv3.SemanticUnitMasker(spec2, anc_med, mode="louo")
    views_med = masker_med(X_val)  # (2, 6, 2)

    sellers = [(X_a, y_a), (X_b, y_b), (X_c, y_c)]
    models: dict[int, SVC] = {}
    for mask in range(1, 8):
        xs = np.vstack([sellers[j][0] for j in range(3) if (mask >> j) & 1])
        ys = np.concatenate([sellers[j][1] for j in range(3) if (mask >> j) & 1])
        if len(np.unique(ys)) > 1:
            # Unscaled coordinates in R^2 matching Appendix A.2 exact hyperplane geometry
            clf = SVC(C=1000.0, kernel="linear", random_state=0).fit(xs, ys)
            models[mask] = clf

    # Verify exact functional identity f_{S union {C}} == f_S on all S in {{A}, {B}, {A,B}}
    max_w_diff = 0.0
    margin_deltas_fixed = {}
    margin_deltas_dyn = {}
    names_map = {1: "{A}", 2: "{B}", 3: "{A,B}"}
    for s_mask, s_label in names_map.items():
        sc_mask = s_mask | 4
        w_diff = float(
            max(
                np.max(np.abs(models[sc_mask].coef_ - models[s_mask].coef_)),
                np.max(np.abs(models[sc_mask].intercept_ - models[s_mask].intercept_)),
            )
        )
        max_w_diff = max(max_w_diff, w_diff)

        mp_s_fix = np.stack([models[s_mask].predict(views_med[k]) for k in range(2)])[None, ...]
        mp_sc_fix = np.stack([models[sc_mask].predict(views_med[k]) for k in range(2)])[None, ...]
        u_s_fix = float(pv3.eval_masked_roe_utility_v3(mp_s_fix, y_val, "accuracy", n_classes=2)[0])
        u_sc_fix = float(pv3.eval_masked_roe_utility_v3(mp_sc_fix, y_val, "accuracy", n_classes=2)[0])
        margin_deltas_fixed[f"{s_label}->+C"] = u_sc_fix - u_s_fix

        xs = np.vstack([sellers[j][0] for j in range(3) if (s_mask >> j) & 1])
        xsc = np.vstack([sellers[j][0] for j in range(3) if (sc_mask >> j) & 1])
        mu_s = xs.mean(axis=0)
        mu_sc = xsc.mean(axis=0)
        v_s = np.stack([np.where(np.arange(2) == k, mu_s, X_val) for k in range(2)])
        v_sc = np.stack([np.where(np.arange(2) == k, mu_sc, X_val) for k in range(2)])
        mp_s_dyn = np.stack([models[s_mask].predict(v_s[k]) for k in range(2)])[None, ...]
        mp_sc_dyn = np.stack([models[sc_mask].predict(v_sc[k]) for k in range(2)])[None, ...]
        u_s_dyn = float(pv3.eval_masked_roe_utility_v3(mp_s_dyn, y_val, "accuracy", n_classes=2)[0])
        u_sc_dyn = float(pv3.eval_masked_roe_utility_v3(mp_sc_dyn, y_val, "accuracy", n_classes=2)[0])
        margin_deltas_dyn[f"{s_label}->+C"] = u_sc_dyn - u_s_dyn

    assert max_w_diff < 1e-5
    assert all(abs(v) == 0.0 for v in margin_deltas_fixed.values())
    assert any(abs(v) > 0.10 for v in margin_deltas_dyn.values())
    return {
        "max_hyperplane_param_diff_adding_seller_C": max_w_diff,
        "market_fixed_pool_median_marginal_gains_of_C": margin_deltas_fixed,
        "dynamic_TS_coalition_mean_marginal_gains_of_C": margin_deltas_dyn,
    }


# ---------------------------------------------------------------------------
# Module 3: G4/G5 Parallel Helper & Unified CI / Win-Count Evaluator
# ---------------------------------------------------------------------------


def _fast_jahagirdar_v3_multi(
    bank,
    engine,
    x_train: np.ndarray,
    y_train: np.ndarray,
    sellers: list[np.ndarray],
    contracts: tuple[str, ...],
    n_classes: int,
) -> dict[str, np.ndarray]:
    """Exact `_jahagirdar_v3` computing `hard_all` ONCE via `_compute_hard_predictions` (400x faster on SVM, 0 proba waste)."""
    x_bytes = np.ascontiguousarray(x_train, dtype="<f4")
    hashes = [hashlib.sha256(row).digest() for row in x_bytes]
    _, group_id = np.unique(hashes, return_inverse=True)
    hard_all = _compute_hard_predictions(bank, engine, x_train, workers=44)
    m_cnt = len(sellers)
    mask_to_pos = {int(mask): i for i, mask in enumerate(bank.masks)}
    active_market_rows = np.concatenate([np.asarray(s, int) for s in sellers])

    # Precompute evaluation indices/predictions per coalition once, then score all contracts
    eval_Payloads: list[tuple[np.ndarray, np.ndarray] | None] = []
    for idx, mask in enumerate(bank.masks):
        in_s = np.concatenate([sellers[i] for i in range(m_cnt) if (mask >> i) & 1])
        in_groups = set(group_id[in_s].tolist())
        out_rows = np.array([r for r in active_market_rows if group_id[r] not in in_groups], dtype=int)
        if len(out_rows) >= 10:
            eval_Payloads.append((hard_all[idx, out_rows], y_train[out_rows]))
        else:
            loso_preds, loso_y = [], []
            for j in range(m_cnt):
                if not ((mask >> j) & 1):
                    continue
                sub_mask = int(mask) ^ (1 << j)
                if sub_mask not in mask_to_pos:
                    continue
                other_rows = np.concatenate([sellers[k] for k in range(m_cnt) if ((sub_mask >> k) & 1)])
                other_groups = set(group_id[other_rows].tolist())
                eval_j = np.array([r for r in sellers[j] if group_id[r] not in other_groups], dtype=int)
                if len(eval_j) > 0:
                    loso_preds.append(hard_all[mask_to_pos[sub_mask], eval_j])
                    loso_y.append(y_train[eval_j])
            if loso_preds:
                eval_Payloads.append((np.concatenate(loso_preds), np.concatenate(loso_y)))
            else:
                eval_Payloads.append(None)

    out_by_contract: dict[str, np.ndarray] = {}
    for metric in contracts:
        prior = prior_for_metric(metric, n_classes)
        u_int = np.empty((1 << m_cnt) - 1, dtype=float)
        for idx, item in enumerate(eval_Payloads):
            if item is None:
                u_int[idx] = prior
            else:
                u_int[idx] = float(pv3.eval_hard_utility_v3(item[0], item[1], metric, n_classes=n_classes))
        out_by_contract[metric] = infra.solve(np.r_[prior, u_int])
    return out_by_contract


def _g4_draw_worker(task: tuple[int, int]) -> tuple[int, int, np.ndarray, np.ndarray, np.ndarray]:
    bud, r_id = task
    X_tr = _WORK["X_tr"]
    y_tr = _WORK["y_tr"]
    X_val = _WORK["X_val"]
    y_val = _WORK["y_val"]
    sellers = _WORK["sellers"]
    cont = _WORK["cont"]
    n_classes = _WORK["n_classes"]
    seed = _WORK["seed"]
    ids = _WORK["draws_map"][bud][r_id]
    lv = lava_native(X_tr, y_tr, X_val[ids], y_val[ids], sellers, cont, seed=seed + r_id)["LAVA_Native_Sum"]
    kv = kairos_valuations(X_tr, y_tr, X_val[ids], y_val[ids], sellers, n_classes, cont, seed=seed + r_id)
    return bud, r_id, lv, kv["KAIROS_Native_Sum"], kv["KAIROS_Coalition_SV"]


def compute_g4_g5_market_draws(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    sellers: list[np.ndarray],
    cont: tuple[int, ...] | list[int],
    n_classes: int,
    seed: int,
    draws_map: dict[int, np.ndarray],
    workers: int = 36,
) -> dict[int, dict[str, np.ndarray]]:
    """Compute exact `(R, 8)` draw matrices for G4 & buyer-free G5 baselines in parallel."""
    infra.configure_single_thread_blas()
    oob_vec = data_oob_valuations(X_tr, y_tr, sellers, cont, n_classes=n_classes, n_trees=200, seed=seed)["DataOOB_Sum"]
    vols = volume_valuations(X_tr, sellers, cont)
    vol_vec = vols["Volume_RidgeLogDet"]
    rvol_vec = vols["RobustVolume_LogSpace"]

    tasks = [(bud, r_id) for bud in (50, 100, 200) for r_id in range(draws_map[bud].shape[0])]
    _WORK.update(
        X_tr=X_tr,
        y_tr=y_tr,
        X_val=X_val,
        y_val=y_val,
        sellers=sellers,
        cont=cont,
        n_classes=n_classes,
        seed=seed,
        draws_map=draws_map,
    )
    by_bud: dict[int, list[tuple[int, np.ndarray, np.ndarray, np.ndarray]]] = defaultdict(list)
    try:
        with ProcessPoolExecutor(min(workers, len(tasks)), mp_context=get_context("fork")) as pool:
            for bud, r_id, lv, ks, ksv in pool.map(_g4_draw_worker, tasks, chunksize=1):
                by_bud[bud].append((r_id, lv, ks, ksv))
    finally:
        _WORK.clear()

    out: dict[int, dict[str, np.ndarray]] = {}
    for bud in (50, 100, 200):
        ordered = sorted(by_bud[bud], key=lambda t: t[0])
        r_cnt = len(ordered)
        out[bud] = {
            "LAVA_Native_Sum": np.stack([t[1] for t in ordered]),
            "KAIROS_Native_Sum": np.stack([t[2] for t in ordered]),
            "KAIROS_Coalition_SV": np.stack([t[3] for t in ordered]),
            "DataOOB_Sum": np.tile(oob_vec[None, :], (r_cnt, 1)),
            "Volume_RidgeLogDet": np.tile(vol_vec[None, :], (r_cnt, 1)),
            "RobustVolume_LogSpace": np.tile(rvol_vec[None, :], (r_cnt, 1)),
        }
    return out


def _compute_method_market_series(
    draws_by_market_arch: dict[tuple[str, int, str], np.ndarray],
    refs_by_market_arch: dict[tuple[str, int, str], dict[str, np.ndarray]],
    sorted_markets: list[tuple[str, int]],
    *,
    same_estimand: bool,
) -> dict[str, Any]:
    """Compute per-market series (length 6), by-skew, and by-arch summaries for all 10 metrics."""
    base_keys = (
        "spearman",
        "pcc",
        "regret_at_4",
        "delta_u_vs_ref_sv_at_4",
        "overlap_at_4",
        "wmd_half",
        "draw_rho",
        "crmse",
    )
    by_arch: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    by_skew: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    mkt_buckets: dict[tuple[str, int], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

    for (kind, seed, arch), arr_draws in draws_by_market_arch.items():
        ref_info = refs_by_market_arch[(kind, seed, arch)]
        fid = pv3.reference_fidelity_v3(arr_draws, ref_info["phi_ref"], same_estimand=same_estimand)
        stab = pv3.draw_stability_v3(arr_draws)
        regrets, delta_us, overlaps, wmds = [], [], [], []
        for r_idx in range(arr_draws.shape[0]):
            du = pv3.downstream_utility_v3(
                arr_draws[r_idx],
                ref_info["phi_ref_a"],
                ref_info["u_ref_a"],
                ref_info["u_test_b"],
                k=4,
            )
            regrets.append(du["regret_at_k"])
            delta_us.append(du["delta_u_vs_ref_sv"])
            overlaps.append(du["overlap_at_k"])
            wmds.append(du["wmd_half"])

        vals = {
            "spearman": float(fid["spearman"]),
            "pcc": float(fid["pcc"]),
            "regret_at_4": float(np.mean(regrets)),
            "delta_u_vs_ref_sv_at_4": float(np.mean(delta_us)),
            "overlap_at_4": float(np.mean(overlaps)),
            "wmd_half": float(np.mean(wmds)),
            "draw_rho": float(stab["pairwise_rank_rho"]),
            "crmse": float(fid["centered_expected_rmse"]) if same_estimand else float("nan"),
        }
        for k_m, v_m in vals.items():
            by_arch[arch][k_m].append(v_m)
            by_skew[kind][k_m].append(v_m)
            mkt_buckets[(kind, seed)][k_m].append(v_m)

    def _mean_strict(seq: list[float]) -> float:
        a = np.asarray(seq, dtype=float)
        if len(a) == 0 or not np.all(np.isfinite(a)):
            return float("nan")
        return float(a.mean())

    mkt_series: dict[str, np.ndarray] = {}
    for k_m in base_keys:
        mkt_series[k_m] = np.array([_mean_strict(mkt_buckets[mk][k_m]) for mk in sorted_markets], dtype=float)

    # CrossArchDiff across all available pairs per market (require >= 4 architectures for full 6-pair comparability)
    archs_all = ("LR", "MLP", "GBDT", "SVM")
    cad_pcc_mkt = np.full(len(sorted_markets), np.nan, dtype=float)
    cad_rho_mkt = np.full(len(sorted_markets), np.nan, dtype=float)
    cad_by_pair_pcc: dict[str, list[float]] = defaultdict(list)
    cad_by_pair_rho: dict[str, list[float]] = defaultdict(list)

    for m_idx, (kind, seed) in enumerate(sorted_markets):
        avail = [a for a in archs_all if (kind, seed, a) in draws_by_market_arch]
        if len(avail) < 4:
            continue
        p_list, r_list = [], []
        for a1, a2 in combinations(avail, 2):
            est1 = draws_by_market_arch[(kind, seed, a1)]
            est2 = draws_by_market_arch[(kind, seed, a2)]
            ref1 = refs_by_market_arch[(kind, seed, a1)]["phi_ref"]
            ref2 = refs_by_market_arch[(kind, seed, a2)]["phi_ref"]

            diff_est = (est1 - est1.mean(axis=-1, keepdims=True)) - (est2 - est2.mean(axis=-1, keepdims=True))
            diff_ref = (ref1 - ref1.mean()) - (ref2 - ref2.mean())
            fid_d = pv3.reference_fidelity_v3(diff_est, diff_ref, same_estimand=same_estimand)
            pv = float(fid_d["pcc"])
            rv = float(fid_d["spearman"])
            p_list.append(pv)
            r_list.append(rv)
            cad_by_pair_pcc[f"{a1}_vs_{a2}"].append(pv)
            cad_by_pair_rho[f"{a1}_vs_{a2}"].append(rv)

        cad_pcc_mkt[m_idx] = _mean_strict(p_list)
        cad_rho_mkt[m_idx] = _mean_strict(r_list)

    mkt_series["cross_arch_diff_pcc"] = cad_pcc_mkt
    mkt_series["cross_arch_diff_spearman"] = cad_rho_mkt

    # Skew breakdown including CrossArchDiff
    skew_out: dict[str, dict[str, float]] = {}
    for sk in ("quantity", "label"):
        sk_mask = np.array([mk[0] == sk for mk in sorted_markets], dtype=bool)
        skew_out[sk] = {k_m: _mean_strict(by_skew[sk][k_m]) for k_m in base_keys}
        skew_out[sk]["cross_arch_diff_pcc"] = _mean_strict(cad_pcc_mkt[sk_mask].tolist())
        skew_out[sk]["cross_arch_diff_spearman"] = _mean_strict(cad_rho_mkt[sk_mask].tolist())

    arch_out = {
        arch: {k_m: _mean_strict(by_arch[arch][k_m]) for k_m in base_keys}
        for arch in archs_all
        if arch in by_arch
    }
    return {
        "mkt_series": mkt_series,
        "by_skew": skew_out,
        "by_arch": arch_out,
        "cross_arch_by_pair_pcc": {k: _mean_strict(v) for k, v in sorted(cad_by_pair_pcc.items())},
        "cross_arch_by_pair_spearman": {k: _mean_strict(v) for k, v in sorted(cad_by_pair_rho.items())},
    }


def _paired_summary_vs_baseline(
    mkt_method: np.ndarray,
    mkt_base: np.ndarray,
    direction: str,
    *,
    n_boot: int = 2000,
    seed: int = 20261202,
) -> dict[str, Any]:
    """Compute paired market delta CI (`B=2000`) and win/tie/loss counts out of `S_mkt = 6`."""
    n_m = len(mkt_method)
    if not (np.all(np.isfinite(mkt_method)) and np.all(np.isfinite(mkt_base))):
        return {
            "better_direction": direction,
            "delta_mean": float("nan"),
            "delta_se": float("nan"),
            "delta_ci95": [float("nan"), float("nan")],
            "wins": None,
            "ties": None,
            "losses": None,
            "n_markets": int(n_m),
            "wins_str": None,
            "p_sign_flip_exact": float("nan"),
        }
    inf = pv3.market_level_inference_v3(mkt_method, mkt_base, n_boot=n_boot, seed=seed)
    raw_diff = mkt_method - mkt_base
    tol = 1e-12
    if direction == "higher":
        wins = int(np.sum(raw_diff > tol))
        losses = int(np.sum(raw_diff < -tol))
    else:
        wins = int(np.sum(raw_diff < -tol))
        losses = int(np.sum(raw_diff > tol))
    ties = int(n_m - wins - losses)
    return {
        "better_direction": direction,
        "delta_mean": float(inf["mean"]),
        "delta_se": float(inf["se"]),
        "delta_ci95": [float(inf["ci95"][0]), float(inf["ci95"][1])],
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "n_markets": int(n_m),
        "wins_str": f"{wins}/{n_m}",
        "p_sign_flip_exact": float(inf["p_sign_flip_exact"]),
    }


def build_unified_matrix_for_dataset(
    dataset: str,
    raw_draws: dict[tuple[str, int, str], dict[tuple[str, int, str], np.ndarray]],
    refs_store: dict[str, dict[tuple[str, int, str], dict[str, np.ndarray]]],
    sorted_markets: list[tuple[str, int]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Assemble full unfiltered rows with `B=2000` market Bootstrap CIs, win-counts, & column optima."""
    grouped_methods: dict[tuple[str, int], list[str]] = defaultdict(list)
    for contract, bud, m_key in sorted(raw_draws):
        grouped_methods[(contract, bud)].append(m_key)

    unified_rows: list[dict[str, Any]] = []
    column_optima: list[dict[str, Any]] = []

    for (contract, bud), methods in sorted(grouped_methods.items()):
        precomputed: dict[str, dict[str, Any]] = {}
        for m_key in methods:
            grp, same = METHOD_METADATA[m_key]
            precomputed[m_key] = {
                "group": grp,
                "same_estimand": same,
                **_compute_method_market_series(
                    raw_draws[(contract, bud, m_key)],
                    refs_store[contract],
                    sorted_markets,
                    same_estimand=same,
                ),
            }

        clean_series = precomputed["Clean_Hard"]["mkt_series"]
        soft_eb_series = precomputed["Soft_LOCO_EB"]["mkt_series"]

        cell_rows = []
        for m_key in methods:
            info = precomputed[m_key]
            mkt_s = info["mkt_series"]
            metrics_detail: dict[str, Any] = {}
            vs_clean: dict[str, Any] = {}
            vs_soft_eb: dict[str, Any] = {}
            scalar_means: dict[str, float] = {}

            for metric_name, direction in METRIC_DIRECTIONS.items():
                vec = mkt_s[metric_name]
                inf_self = pv3.market_level_inference_v3(vec, n_boot=2000, seed=20261202)
                scalar_means[metric_name] = float(inf_self["mean"])
                metrics_detail[metric_name] = {
                    "better_direction": direction,
                    "mean": float(inf_self["mean"]),
                    "se": float(inf_self["se"]),
                    "ci95": [float(inf_self["ci95"][0]), float(inf_self["ci95"][1])],
                    "market_values": [float(x) for x in vec],
                }
                vs_clean[metric_name] = _paired_summary_vs_baseline(vec, clean_series[metric_name], direction)
                vs_soft_eb[metric_name] = _paired_summary_vs_baseline(vec, soft_eb_series[metric_name], direction)

            row = {
                "dataset": dataset,
                "contract": contract,
                "budget": int(bud),
                "method": m_key,
                "group": info["group"],
                "same_estimand": bool(info["same_estimand"]),
                **scalar_means,
                "metrics_ci95_and_markets": metrics_detail,
                "vs_clean_hard": vs_clean,
                "vs_soft_loco_eb": vs_soft_eb,
                "by_skew": info["by_skew"],
                "by_arch": info["by_arch"],
                "cross_arch_by_pair_pcc": info["cross_arch_by_pair_pcc"],
                "cross_arch_by_pair_spearman": info["cross_arch_by_pair_spearman"],
            }
            unified_rows.append(row)
            cell_rows.append(row)

        # Column-best lookup (across all methods, and across target-estimand G0+G1 methods)
        opt_all: dict[str, Any] = {}
        opt_same: dict[str, Any] = {}
        for metric_name, direction in METRIC_DIRECTIONS.items():
            for subset_rows, target_dict in (
                (cell_rows, opt_all),
                ([r for r in cell_rows if r["group"] in ("G0", "G1")], opt_same),
            ):
                valid = [(r["method"], r[metric_name]) for r in subset_rows if np.isfinite(r[metric_name])]
                if not valid:
                    target_dict[metric_name] = None
                    continue
                best_v = max(v for _, v in valid) if direction == "higher" else min(v for _, v in valid)
                winners = [m for m, v in valid if abs(v - best_v) <= 1e-12]
                target_dict[metric_name] = {"best_value": float(best_v), "best_methods": winners}

        column_optima.append(
            {
                "dataset": dataset,
                "contract": contract,
                "budget": int(bud),
                "best_across_all_methods": opt_all,
                "best_across_target_estimand_g0_g1": opt_same,
            }
        )

    return unified_rows, column_optima


# ---------------------------------------------------------------------------
# Module 4a & 4b: Split-Half Reliability, RQ0 Hook, Shells & Stratum Variance
# ---------------------------------------------------------------------------


def compute_estimand_reliability_and_rq0(
    dataset: str,
    contracts: tuple[str, ...],
    refs_store: dict[str, dict[tuple[str, int, str], dict[str, np.ndarray]]],
    raw_draws: dict[tuple[str, int, str], dict[tuple[str, int, str], np.ndarray]],
    high_budget_stability: dict[str, dict[int, dict[str, float]]],
    sorted_markets: list[tuple[str, int]],
) -> dict[str, Any]:
    """Compute Split-Half (`D_ref_A` vs `D_ref_B`, `2000 vs 2000`) reliability & `RQ0` Intro Hook Table."""
    archs = ("LR", "MLP", "GBDT", "SVM")
    out_by_contract: dict[str, Any] = {}

    for contract in contracts:
        ref_map = refs_store[contract]
        per_arch_rel: dict[str, Any] = {}
        mkt_rel_rho = np.zeros(len(sorted_markets), dtype=float)
        mkt_rel_pcc = np.zeros(len(sorted_markets), dtype=float)
        mkt_rel_ov4 = np.zeros(len(sorted_markets), dtype=float)

        for arch in archs:
            rhos, pccs, ovs = [], [], []
            for kind, seed in sorted_markets:
                ri = ref_map[(kind, seed, arch)]
                phi_a = ri["phi_ref_a"]
                phi_b = infra.solve(ri["u_test_b"])
                rhos.append(float(pv3.spearman(phi_a, phi_b)))
                pccs.append(float(pv3.pcc(phi_a, phi_b)))
                inc_a = pv3.top_k_inclusion_probs(phi_a, 4)
                inc_b = pv3.top_k_inclusion_probs(phi_b, 4)
                ovs.append(float((inc_a @ inc_b) / 4.0))

            inf_r = pv3.market_level_inference_v3(np.array(rhos), n_boot=2000, seed=20261202)
            inf_p = pv3.market_level_inference_v3(np.array(pccs), n_boot=2000, seed=20261202)
            inf_o = pv3.market_level_inference_v3(np.array(ovs), n_boot=2000, seed=20261202)
            mean_r = float(inf_r["mean"])
            mean_p = float(inf_p["mean"])
            per_arch_rel[arch] = {
                "split_half_spearman_2000v2000": mean_r,
                "split_half_spearman_ci95": [float(inf_r["ci95"][0]), float(inf_r["ci95"][1])],
                "split_half_pcc_2000v2000": mean_p,
                "split_half_pcc_ci95": [float(inf_p["ci95"][0]), float(inf_p["ci95"][1])],
                "split_half_overlap_at_4": float(inf_o["mean"]),
                "spearman_brown_full_4000_rho": float(2.0 * mean_r / (1.0 + mean_r)),
                "spearman_brown_full_4000_pcc": float(2.0 * mean_p / (1.0 + mean_p)),
                "market_values_spearman": rhos,
                "market_values_pcc": pccs,
            }
            mkt_rel_rho += np.array(rhos) / len(archs)
            mkt_rel_pcc += np.array(pccs) / len(archs)
            mkt_rel_ov4 += np.array(ovs) / len(archs)

        inf_all_r = pv3.market_level_inference_v3(mkt_rel_rho, n_boot=2000, seed=20261202)
        inf_all_p = pv3.market_level_inference_v3(mkt_rel_pcc, n_boot=2000, seed=20261202)
        inf_all_o = pv3.market_level_inference_v3(mkt_rel_ov4, n_boot=2000, seed=20261202)

        # CrossArchDiff Split-Half Reliability (`D_ref_A` vs `D_ref_B` across all 6 arch pairs)
        cad_pair_pcc: dict[str, list[float]] = defaultdict(list)
        cad_pair_rho: dict[str, list[float]] = defaultdict(list)
        cad_mkt_pcc = []
        cad_mkt_rho = []

        # Cross-architecture `phi_ref` 4x4 correlation matrix & genuine rank-flip pair counts
        mat_rho_mkts = np.zeros((len(sorted_markets), 4, 4), dtype=float)
        mat_pcc_mkts = np.zeros((len(sorted_markets), 4, 4), dtype=float)
        mat_ov4_mkts = np.zeros((len(sorted_markets), 4, 4), dtype=float)
        mat_cross_half_rho_mkts = np.zeros((len(sorted_markets), 4, 4), dtype=float)
        confirmed_rank_flip_pairs_total = 0
        total_seller_pairs_checked = 0

        for m_idx, (kind, seed) in enumerate(sorted_markets):
            p_pairs, r_pairs = [], []
            for i1, a1 in enumerate(archs):
                ri1 = ref_map[(kind, seed, a1)]
                phi1 = ri1["phi_ref"]
                phi1_a = ri1["phi_ref_a"]
                phi1_b = infra.solve(ri1["u_test_b"])
                for i2, a2 in enumerate(archs):
                    ri2 = ref_map[(kind, seed, a2)]
                    phi2 = ri2["phi_ref"]
                    phi2_a = ri2["phi_ref_a"]
                    phi2_b = infra.solve(ri2["u_test_b"])

                    mat_rho_mkts[m_idx, i1, i2] = float(pv3.spearman(phi1, phi2))
                    mat_pcc_mkts[m_idx, i1, i2] = float(pv3.pcc(phi1, phi2))
                    inc1 = pv3.top_k_inclusion_probs(phi1, 4)
                    inc2 = pv3.top_k_inclusion_probs(phi2, 4)
                    mat_ov4_mkts[m_idx, i1, i2] = float((inc1 @ inc2) / 4.0)
                    mat_cross_half_rho_mkts[m_idx, i1, i2] = 0.5 * (
                        float(pv3.spearman(phi1_a, phi2_b)) + float(pv3.spearman(phi1_b, phi2_a))
                    )

                    if i1 < i2:
                        da = (phi1_a - phi1_a.mean()) - (phi2_a - phi2_a.mean())
                        db = (phi1_b - phi1_b.mean()) - (phi2_b - phi2_b.mean())
                        cp = float(pv3.pcc(da, db))
                        cr = float(pv3.spearman(da, db))
                        cad_pair_pcc[f"{a1}_vs_{a2}"].append(cp)
                        cad_pair_rho[f"{a1}_vs_{a2}"].append(cr)
                        p_pairs.append(cp)
                        r_pairs.append(cr)

                        # Genuine seller-pair rank flips confirmed across BOTH disjoint halves A and B
                        for s_u, s_v in combinations(range(len(phi1)), 2):
                            total_seller_pairs_checked += 1
                            d1_a = phi1_a[s_u] - phi1_a[s_v]
                            d2_a = phi2_a[s_u] - phi2_a[s_v]
                            d1_b = phi1_b[s_u] - phi1_b[s_v]
                            d2_b = phi2_b[s_u] - phi2_b[s_v]
                            if (d1_a * d1_b > 0.0) and (d2_a * d2_b > 0.0) and (d1_a * d2_a < 0.0):
                                confirmed_rank_flip_pairs_total += 1

            cad_mkt_pcc.append(float(np.mean(p_pairs)))
            cad_mkt_rho.append(float(np.mean(r_pairs)))

        inf_cad_p = pv3.market_level_inference_v3(np.array(cad_mkt_pcc), n_boot=2000, seed=20261202)
        inf_cad_r = pv3.market_level_inference_v3(np.array(cad_mkt_rho), n_boot=2000, seed=20261202)

        cad_by_pair_summary = {}
        for p_key in sorted(cad_pair_pcc):
            ip = pv3.market_level_inference_v3(np.array(cad_pair_pcc[p_key]), n_boot=2000, seed=20261202)
            ir = pv3.market_level_inference_v3(np.array(cad_pair_rho[p_key]), n_boot=2000, seed=20261202)
            cad_by_pair_summary[p_key] = {
                "split_half_pcc": float(ip["mean"]),
                "split_half_pcc_ci95": [float(ip["ci95"][0]), float(ip["ci95"][1])],
                "split_half_spearman": float(ir["mean"]),
                "split_half_spearman_ci95": [float(ir["ci95"][0]), float(ir["ci95"][1])],
                "spearman_brown_full_4000_pcc": float(2.0 * ip["mean"] / (1.0 + ip["mean"])),
            }

        # Pairwise cross-draw Top-4 overlap on cold-start draws (`n=50, 100, 200`) for RQ0 (iv)
        cold_start_hook = {}
        for bud in (50, 100, 200):
            bud_entry = {}
            for m_name in ("Clean_Hard", "Row_Only_Mask_Pure", "MaskVal_Dual_Axis", "Soft_LOCO_EB"):
                d_map = raw_draws[(contract, bud, m_name)]
                draw_rhos, draw_ov4s = [], []
                for mk_key, arr in d_map.items():
                    stab = pv3.draw_stability_v3(arr)
                    draw_rhos.append(float(stab["pairwise_rank_rho"]))
                    inc_mat = np.stack([pv3.top_k_inclusion_probs(arr[r], 4) for r in range(arr.shape[0])])
                    ia, ib = np.triu_indices(arr.shape[0], k=1)
                    ov_pairs = np.sum(inc_mat[ia] * inc_mat[ib], axis=-1) / 4.0
                    draw_ov4s.append(float(np.mean(ov_pairs)))
                bud_entry[m_name] = {
                    "cross_draw_spearman": float(np.mean(draw_rhos)),
                    "cross_draw_overlap_at_4": float(np.mean(draw_ov4s)),
                }
            cold_start_hook[f"n_{bud}"] = bud_entry

        mean_rho_mat = mat_rho_mkts.mean(axis=0)
        mean_pcc_mat = mat_pcc_mkts.mean(axis=0)
        mean_ov4_mat = mat_ov4_mkts.mean(axis=0)
        mean_ch_rho_mat = mat_cross_half_rho_mkts.mean(axis=0)
        off_diag = ~np.eye(4, dtype=bool)

        out_by_contract[contract] = {
            "single_model_split_half_overall": {
                "spearman_2000v2000": float(inf_all_r["mean"]),
                "spearman_ci95": [float(inf_all_r["ci95"][0]), float(inf_all_r["ci95"][1])],
                "pcc_2000v2000": float(inf_all_p["mean"]),
                "pcc_ci95": [float(inf_all_p["ci95"][0]), float(inf_all_p["ci95"][1])],
                "overlap_at_4_2000v2000": float(inf_all_o["mean"]),
                "overlap_at_4_ci95": [float(inf_all_o["ci95"][0]), float(inf_all_o["ci95"][1])],
                "spearman_brown_full_4000_rho": float(2.0 * inf_all_r["mean"] / (1.0 + inf_all_r["mean"])),
                "spearman_brown_full_4000_pcc": float(2.0 * inf_all_p["mean"] / (1.0 + inf_all_p["mean"])),
            },
            "single_model_split_half_by_arch": per_arch_rel,
            "cross_arch_diff_split_half": {
                "overall_pcc_2000v2000": float(inf_cad_p["mean"]),
                "overall_pcc_ci95": [float(inf_cad_p["ci95"][0]), float(inf_cad_p["ci95"][1])],
                "overall_spearman_2000v2000": float(inf_cad_r["mean"]),
                "overall_spearman_ci95": [float(inf_cad_r["ci95"][0]), float(inf_cad_r["ci95"][1])],
                "spearman_brown_full_4000_pcc": float(2.0 * inf_cad_p["mean"] / (1.0 + inf_cad_p["mean"])),
                "by_pair": cad_by_pair_summary,
            },
            "rq0_cross_arch_phi_ref_matrix": {
                "architectures": list(archs),
                "spearman_4x4": mean_rho_mat.tolist(),
                "pcc_4x4": mean_pcc_mat.tolist(),
                "overlap_at_4_4x4": mean_ov4_mat.tolist(),
                "disjoint_half_cross_arch_spearman_4x4": mean_ch_rho_mat.tolist(),
                "off_diagonal_mean_spearman": float(mean_rho_mat[off_diag].mean()),
                "off_diagonal_mean_pcc": float(mean_pcc_mat[off_diag].mean()),
                "off_diagonal_mean_overlap_at_4": float(mean_ov4_mat[off_diag].mean()),
                "confirmed_reproducible_rank_flip_seller_pairs": int(confirmed_rank_flip_pairs_total),
                "total_seller_pairs_across_6markets_6archpairs": int(total_seller_pairs_checked),
                "confirmed_rank_flip_rate": float(confirmed_rank_flip_pairs_total / max(total_seller_pairs_checked, 1)),
            },
            "rq0_cold_start_stability_and_overlap": cold_start_hook,
            "rq0_extended_clean_hard_stability_curve": high_budget_stability[contract],
        }
    return out_by_contract


# ---------------------------------------------------------------------------
# Dataset Panorama Runner (Tasks 1, 2, 3, 4a, 4b)
# ---------------------------------------------------------------------------


def _accumulate_shells_and_stratum_stats(
    shell_acc: dict[str, list[np.ndarray]],
    stratum_acc: dict[tuple[str, int, str], dict[int, dict[str, list[float]]]],
    h_val: np.ndarray,
    h_ref: np.ndarray,
    y_val: np.ndarray,
    y_ref: np.ndarray,
    mp_primary: np.ndarray,
    mp_track2: np.ndarray,
    mp_gauss: np.ndarray,
    draws_map: dict[int, np.ndarray],
    contracts: tuple[str, ...],
    n_classes: int,
    arch: str,
) -> None:
    """Collect empirical `|D_{S,m}|` shell counts and per-stratum (`|S|=0..7`) marginal variances."""
    m_sellers = 8
    # Prebuild index pairs `(s_idx_in_0..254, sm_idx_in_0..254)` grouped by `k = |S| in 1..7`
    pairs_by_k: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for k in range(1, m_sellers):
        s_list, sm_list = [], []
        for s_mask in range(1, 1 << m_sellers):
            if s_mask.bit_count() != k:
                continue
            for m in range(m_sellers):
                if (s_mask >> m) & 1:
                    continue
                s_list.append(s_mask - 1)
                sm_list.append((s_mask | (1 << m)) - 1)
        pairs_by_k[k] = (np.array(s_list, dtype=np.int64), np.array(sm_list, dtype=np.int64))

    # Disagreement indicator on all 1,600 validation points for every `(S, S union {m})` with `|S|=1..7`
    for bud, dmat in draws_map.items():
        all_k_counts = []
        for k in range(1, m_sellers):
            s_idx, sm_idx = pairs_by_k[k]
            # Shape: (R, n_pairs_k) integer shell sizes out of `bud`
            counts_rk = np.array(
                [
                    np.sum(h_val[sm_idx][:, dmat[r]] != h_val[s_idx][:, dmat[r]], axis=1)
                    for r in range(dmat.shape[0])
                ],
                dtype=np.int32,
            ).ravel()
            shell_acc[f"b{bud}__k{k}"].append(counts_rk)
            all_k_counts.append(counts_rk)
        merged_counts = np.concatenate(all_k_counts)
        shell_acc[f"b{bud}__all"].append(merged_counts)
        shell_acc[f"b{bud}__arch_{arch}"].append(merged_counts)

    # Population disagreement fraction on 4,000-row D_ref
    ref_fracs = []
    for k in range(1, m_sellers):
        s_idx, sm_idx = pairs_by_k[k]
        ref_fracs.append(np.mean(h_ref[sm_idx] != h_ref[s_idx], axis=1))
    shell_acc["d_ref_pop_frac"].append(np.concatenate(ref_fracs))

    # Per-stratum (`k = 0..7`) cross-draw marginal variance for Clean_Hard vs Row_RoE variants
    seller_pairs_by_k: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
    for k in range(0, m_sellers):
        for m in range(m_sellers):
            s_masks = [s for s in range(1 << m_sellers) if s.bit_count() == k and not ((s >> m) & 1)]
            seller_pairs_by_k[(k, m)] = (
                np.array(s_masks, dtype=np.int64),
                np.array([s | (1 << m) for s in s_masks], dtype=np.int64),
            )

    for contract in contracts:
        prior = prior_for_metric(contract, n_classes)
        u_ref_tab = np.r_[prior, pv3.eval_hard_utility_v3(h_ref, y_ref, contract, n_classes=n_classes)]

        for bud, dmat in draws_map.items():
            r_cnt = dmat.shape[0]
            u_tables: dict[str, np.ndarray] = {
                "Clean_Hard": np.empty((r_cnt, 256), dtype=float),
                "Row_Only_Mask_Pure": np.empty((r_cnt, 256), dtype=float),
                "Row_Only_Mask_Id": np.empty((r_cnt, 256), dtype=float),
                "TrackII_Row_Pure_K16": np.empty((r_cnt, 256), dtype=float),
                "Gaussian_Bolstering_Row": np.empty((r_cnt, 256), dtype=float),
            }
            for r_id in range(r_cnt):
                ids = dmat[r_id]
                yi = y_val[ids]
                hi = h_val[:, ids]
                mp_p = mp_primary[:, :, ids]
                mp_id = np.concatenate([hi[:, None, :], mp_p], axis=1)
                u_tables["Clean_Hard"][r_id] = np.r_[
                    prior, pv3.eval_hard_utility_v3(hi, yi, contract, n_classes=n_classes)
                ]
                u_tables["Row_Only_Mask_Pure"][r_id] = np.r_[
                    prior, pv3.eval_masked_roe_utility_v3(mp_p, yi, contract, n_classes=n_classes)
                ]
                u_tables["Row_Only_Mask_Id"][r_id] = np.r_[
                    prior, pv3.eval_masked_roe_utility_v3(mp_id, yi, contract, n_classes=n_classes)
                ]
                u_tables["TrackII_Row_Pure_K16"][r_id] = np.r_[
                    prior, pv3.eval_masked_roe_utility_v3(mp_track2[:, :, ids], yi, contract, n_classes=n_classes)
                ]
                u_tables["Gaussian_Bolstering_Row"][r_id] = np.r_[
                    prior, pv3.eval_masked_roe_utility_v3(mp_gauss[:, :, ids], yi, contract, n_classes=n_classes)
                ]

            for k in range(0, m_sellers):
                ref_strat = np.array(
                    [
                        np.mean(u_ref_tab[seller_pairs_by_k[(k, m)][1]] - u_ref_tab[seller_pairs_by_k[(k, m)][0]])
                        for m in range(m_sellers)
                    ],
                    dtype=float,
                )
                ref_sig_var = float(np.var(ref_strat, ddof=1))

                for m_name, utab in u_tables.items():
                    pair_vars = []
                    strat_mat = np.empty((r_cnt, m_sellers), dtype=float)
                    for m in range(m_sellers):
                        s0, s1 = seller_pairs_by_k[(k, m)]
                        deltas = utab[:, s1] - utab[:, s0]  # (R, C(7, k))
                        pair_vars.append(float(np.mean(np.var(deltas, axis=0, ddof=1))))
                        strat_mat[:, m] = deltas.mean(axis=1)
                    strat_var = float(np.mean(np.var(strat_mat, axis=0, ddof=1)))
                    stab_k = pv3.draw_stability_v3(strat_mat)["pairwise_rank_rho"]
                    fid_k = pv3.reference_fidelity_v3(strat_mat, ref_strat, same_estimand=False)["spearman"]

                    bucket = stratum_acc[(contract, bud, m_name)][k]
                    bucket["pair_marginal_var"].append(float(np.mean(pair_vars)))
                    bucket["stratified_marginal_var"].append(strat_var)
                    if ref_sig_var > 1e-12:
                        bucket["noise_to_ref_signal_var_ratio"].append(strat_var / ref_sig_var)
                    if np.isfinite(stab_k):
                        bucket["stratum_draw_rho"].append(float(stab_k))
                    if np.isfinite(fid_k):
                        bucket["stratum_ref_spearman"].append(float(fid_k))


def _summarize_shells_and_strata(
    shell_acc: dict[str, list[np.ndarray]],
    stratum_acc: dict[tuple[str, int, str], dict[int, dict[str, list[float]]]],
) -> dict[str, Any]:
    def _dist_stats(arr_list: list[np.ndarray], n_val: int) -> dict[str, Any]:
        flat = np.concatenate(arr_list)
        qs = np.quantile(flat, [0.0, 0.10, 0.25, 0.50, 0.75, 0.90, 1.0])
        return {
            "n_marginal_evaluations": int(len(flat)),
            "mean_points": float(flat.mean()),
            "std_points": float(flat.std()),
            "mean_fraction_of_n": float(flat.mean() / n_val),
            "quantiles_p0_p10_p25_p50_p75_p90_p100": [float(x) for x in qs],
            "frac_eq_0": float(np.mean(flat == 0)),
            "frac_le_1": float(np.mean(flat <= 1)),
            "frac_le_2": float(np.mean(flat <= 2)),
            "frac_le_3": float(np.mean(flat <= 3)),
            "frac_le_5": float(np.mean(flat <= 5)),
        }

    shells_out: dict[str, Any] = {}
    pop_arr = np.concatenate(shell_acc["d_ref_pop_frac"])
    shells_out["population_d_ref_4000_disagreement_fraction"] = {
        "mean": float(pop_arr.mean()),
        "quantiles_p10_p25_p50_p75_p90": [float(x) for x in np.quantile(pop_arr, [0.10, 0.25, 0.50, 0.75, 0.90])],
    }
    for bud in (50, 100, 200):
        shells_out[f"n_val_{bud}"] = {
            "overall_k1_to_7": _dist_stats(shell_acc[f"b{bud}__all"], bud),
            "by_arch": {
                arch: _dist_stats(shell_acc[f"b{bud}__arch_{arch}"], bud)
                for arch in ("LR", "MLP", "GBDT", "SVM")
            },
            "by_stratum_cardinality_k": {
                f"k_{k}": _dist_stats(shell_acc[f"b{bud}__k{k}"], bud) for k in range(1, 8)
            },
        }

    strata_out: dict[str, Any] = defaultdict(lambda: defaultdict(dict))
    for (contract, bud, m_name), by_k in sorted(stratum_acc.items()):
        per_k = {}
        for k in range(0, 8):
            bk = by_k[k]
            per_k[f"k_{k}"] = {
                metric_k: float(np.mean(vals)) if vals else float("nan")
                for metric_k, vals in sorted(bk.items())
            }
        strata_out[contract][f"n_val_{bud}"][m_name] = per_k

    return {
        "disagreement_shell_distribution": shells_out,
        "stratum_marginal_variance_case_study": {c: dict(v) for c, v in strata_out.items()},
    }


def _evaluate_draw_methods_common(
    hi: np.ndarray,
    pi: np.ndarray,
    yi: np.ndarray,
    mp_primary: np.ndarray,
    mp_track2: np.ndarray,
    mp_gauss: np.ndarray,
    contract: str,
    n_classes: int,
    prior: float,
) -> dict[str, np.ndarray]:
    """Evaluate core + P-Shapley suite + G3 semivalues + Track II + Gaussian Bolstering on one draw."""
    res_p = compute_dual_axis_valuations(hi, pi, mp_primary, yi, contract, n_classes, prior)
    res_t2 = compute_dual_axis_valuations(hi, pi, mp_track2, yi, contract, n_classes, prior)
    res_gb = compute_dual_axis_valuations(hi, pi, mp_gauss, yi, contract, n_classes, prior)

    u_clean = np.asarray(pv3.eval_hard_utility_v3(hi, yi, contract, n_classes=n_classes), dtype=float)
    u_tab_clean = utility_table(u_clean, prior)

    out = {
        "Clean_Hard": res_p["Clean_Hard"],
        "Col_Only_LOCO_EB": res_p["Col_Only_LOCO_EB"],
        "Soft_Metric": res_p["Soft_Metric"],
        "Soft_LOCO_EB": res_p["Soft_LOCO_EB"],
        "Row_Only_Mask_Pure": res_p["Row_Only_Mask_Pure"],
        "Row_Only_Mask_Id": res_p["Row_Only_Mask_Id"],
        "MaskVal_Dual_Axis": res_p["MaskVal_Dual_Axis"],
        "MaskVal_Joint_Soft": res_p["MaskVal_Joint_Soft"],
        # Track II
        "TrackII_Row_Pure_K16": res_t2["Row_Only_Mask_Pure"],
        "TrackII_Row_Internal_K16": res_t2["Row_Only_Mask_Id"],
        "TrackII_Dual_Internal_K16": res_t2["MaskVal_Dual_Axis"],
        # Gaussian Bolstering (K=16, sigma = 1/sqrt(15) in standardized market space via RoE)
        "Gaussian_Bolstering_Row": res_gb["Row_Only_Mask_Pure"],
        "Gaussian_Bolstering_Row_Id": res_gb["Row_Only_Mask_Id"],
        "Gaussian_Bolstering_Dual": res_gb["MaskVal_Dual_Axis"],
        # Full P-Shapley PVLDB'24 Suite (accuracy-likelihood game with convex calibrations)
        "P_Shapley_Raw": res_p["P_Shapley"],
        "P_Shapley_Square": infra.solve(
            utility_table(
                infra.soft_utility(pi, yi, "Square"),
                float(_pshapley_cf_scalar_or_array(1.0 / float(n_classes), "Square")),
            )
        ),
        "P_Shapley_Mish": infra.solve(
            utility_table(
                infra.soft_utility(pi, yi, "Mish"),
                float(_pshapley_cf_scalar_or_array(1.0 / float(n_classes), "Mish")),
            )
        ),
        "P_Shapley_Swish": infra.solve(
            utility_table(
                infra.soft_utility(pi, yi, "Swish"),
                float(_pshapley_cf_scalar_or_array(1.0 / float(n_classes), "Swish")),
            )
        ),
        # G3 Semivalues & LOO on exact `u_clean` without post-hoc renormalization
        "Beta_Shapley_16_1": infra.solve(u_tab_clean, method="beta", alpha=16.0, beta=1.0),
        "Beta_Shapley_1_16": infra.solve(u_tab_clean, method="beta", alpha=1.0, beta=16.0),
        "Data_Banzhaf": infra.solve(u_tab_clean, method="banzhaf"),
        "LOO": infra.solve(u_tab_clean, method="loo"),
    }

    # Contract-matched calibrated P-Shapley Soft-F1 variants
    u_sf_sq, u0_sq = calibrated_contract_soft_utility(pi, yi, contract, n_classes, "Square")
    u_sf_mi, u0_mi = calibrated_contract_soft_utility(pi, yi, contract, n_classes, "Mish")
    u_sf_sw, u0_sw = calibrated_contract_soft_utility(pi, yi, contract, n_classes, "Swish")
    out["P_Shapley_SoftF1"] = infra.solve(utility_table(u_sf_sq, u0_sq))
    out["P_Shapley_SoftF1_Mish"] = infra.solve(utility_table(u_sf_mi, u0_mi))
    out["P_Shapley_SoftF1_Swish"] = infra.solve(utility_table(u_sf_sw, u0_sw))
    return out


def run_dataset_m8_supplements(dataset: str, hw) -> dict[str, Any]:
    t0 = perf_counter()
    ds = pv3.guarded_dev_dataset(dataset)
    X_train, y_train = ds.pool("dev_train_idx")
    X_val, y_val = ds.pool("dev_val_idx")
    X_ref, y_ref = ds.pool("dev_ref_idx")
    spec = pv3.get_v3_spec(dataset)
    cont = ds.schema["continuous_indices"]
    n_classes = spec.n_classes
    contracts = ("binary_f1", "accuracy") if dataset == "adult" else ("macro_f1", "accuracy")
    halves = split_dev_ref(y_ref)

    draws_map = {
        b: pv3.natural_disjoint_val_draws(len(X_val), b, max_draws=8, seed=20261202)
        for b in (50, 100, 200)
    }
    extra_draws_400 = pv3.natural_disjoint_val_draws(len(X_val), 400, max_draws=4, base_bucket_size=400, seed=20261202)
    extra_draws_800 = pv3.natural_disjoint_val_draws(len(X_val), 800, max_draws=2, base_bucket_size=800, seed=20261202)

    # Load read-only CIFAR Track I views if dataset == "cifar10"
    cifar_blur_views = None
    cifar_pool_views = None
    cifar_neg_views = None
    if dataset == "cifar10":
        enc_cache = READONLY_DEEP_DIVE_DIR / "cifar_track1_locked_louo_1600_views.npz"
        if enc_cache.exists():
            with np.load(enc_cache, allow_pickle=False) as zf:
                cifar_blur_views = zf["TrackI_BlurLOUO_P8"]
                cifar_pool_views = zf["TrackI_PoolRGB_LOUO_P8"]
        else:
            splits_npz = np.load("data/benchmark_v2/cifar10/splits.npz")
            X_train_raw = load_raw_cifar_for_indices(splits_npz["dev_train_idx"]).reshape(-1, 3072).astype(np.float32)
            X_val_raw = load_raw_cifar_for_indices(splits_npz["dev_val_idx"]).reshape(-1, 3072).astype(np.float32)
            spec_p8 = pv3.get_v3_spec("cifar10_raw_patch8_reencoded")
            blur_louo = pv3.SpatialBlurPatchMasker(spec_p8, mode="louo", blur_kernel=7)
            anc_p8 = pv3.FixedPoolAnchorStats.from_seller_pool(X_train_raw, spec_p8, cont_fill="pool_median")
            pool_louo = pv3.SemanticUnitMasker(spec_p8, anc_p8, mode="louo")
            led1 = pv3.CostLedgerV3(requires_encoder_accounting=True, n_models_sharing_encoder=255)
            led2 = pv3.CostLedgerV3(requires_encoder_accounting=True, n_models_sharing_encoder=255)
            cifar_blur_views = blur_louo.encode_masked_views(X_val_raw, encode_chw3072_resnet18_parallel, led1)
            cifar_pool_views = pool_louo.encode_masked_views(X_val_raw, encode_chw3072_resnet18_parallel, led2)

        neg_anc = pv3.FixedPoolAnchorStats.from_seller_pool(X_train, spec, negative_control=True)
        neg_masker = pv3.SemanticUnitMasker(
            spec, neg_anc, mode="kfold", n_masks=8, seed=20261202, negative_control=True
        )
        cifar_neg_views = neg_masker(X_val)

    sorted_markets = sorted(product(("quantity", "label"), (202601, 202602, 202603)))
    raw_draws: dict[tuple[str, int, str], dict[tuple[str, int, str], np.ndarray]] = defaultdict(lambda: defaultdict(dict))
    refs_store: dict[str, dict[tuple[str, int, str], dict[str, np.ndarray]]] = defaultdict(dict)
    flip_rates: dict[str, list[float]] = defaultdict(list)
    seller_share_records: list[dict[str, Any]] = []

    shell_acc: dict[str, list[np.ndarray]] = defaultdict(list)
    stratum_acc: dict[tuple[str, int, str], dict[int, dict[str, list[float]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    ext_stab_acc: dict[tuple[str, int], list[tuple[float, float]]] = defaultdict(list)

    for kind, seed in sorted_markets:
        sellers, size_q = infra.guarded_market(y_train, seed, kind, mode="dev", dataset=dataset)
        sizes = np.array([len(s) for s in sellers], dtype=float)
        shares = sizes / sizes.sum()
        seller_share_records.append(
            {
                "skew": kind,
                "seed": int(seed),
                "max_seller_share": float(shares.max()),
                "top2_seller_share": float(np.sort(shares)[-2:].sum()),
                "min_seller_share": float(shares.min()),
                "size_quantiles": [float(x) for x in size_q],
            }
        )

        X_mkt_pool = X_train[np.concatenate(sellers)]
        bolster_fn = make_market_gaussian_bolstering_masker(X_mkt_pool, n_views=16, sigma=1.0 / math.sqrt(15.0), seed=20261202)
        if kind == "quantity" and seed == 202601:
            chk_x, chk_y = X_val[draws_map[50][0]], y_val[draws_map[50][0]]
            assert pv3.verify_sample_wise_purity(bolster_fn, chk_x, chk_y)["passed"]
            assert pv3.verify_coalition_invariant_masker([bolster_fn, bolster_fn], chk_x)["passed"]
        views_gauss = bolster_fn(X_val)  # (16, 1600, D)
        q_gauss = views_gauss.reshape(-1, X_val.shape[1])

        if dataset == "adult":
            anc_med = pv3.FixedPoolAnchorStats.from_seller_pool(X_mkt_pool, spec)
            views_louo = pv3.SemanticUnitMasker(spec, anc_med, mode="louo")(X_val)
            views_fold8 = pv3.SemanticUnitMasker(spec, anc_med, mode="kfold", n_masks=8, seed=20261202)(X_val)
            q_louo = views_louo.reshape(-1, spec.dim)
            q_fold8 = views_fold8.reshape(-1, spec.dim)
            q_step2 = np.concatenate([q_louo, q_fold8], axis=0)
            q_step2_tag = f"v3_deep_adult_{kind}_{seed}_louo_f8_v2"
        else:
            assert cifar_blur_views is not None and cifar_pool_views is not None and cifar_neg_views is not None
            q_blur = cifar_blur_views.reshape(-1, 512)
            q_pool = cifar_pool_views.reshape(-1, 512)
            q_neg = cifar_neg_views.reshape(-1, 512)
            q_step2 = np.concatenate([q_blur, q_pool, q_neg], axis=0)
            q_step2_tag = "v3_deep_cifar_blur16_pool16_neg8"

        g4_by_bud = compute_g4_g5_market_draws(
            X_train, y_train, X_val, y_val, sellers, cont, n_classes, seed, draws_map, workers=min(hw.physical_cores, 36)
        )

        for arch in ("LR", "MLP", "GBDT", "SVM"):
            bank = infra.materialize_coalition_bank(X_train, y_train, sellers, arch, continuous_indices=cont, seed=seed)
            eng = infra.CompiledCoalitionBank(bank, device="auto", workers=24)
            p_val, h_val = unmasked(eng, X_val, "dev_val")
            _, h_ref = unmasked(eng, X_ref, "dev_ref")

            h_step2 = _read_only_cached_hard(bank, eng, q_step2, queries_tag=q_step2_tag, workers=44)
            mp_gauss = _read_only_cached_hard(bank, eng, q_gauss, queries_tag=None, workers=44).reshape(
                255, 16, len(X_val)
            )
            mp_track2 = predict_internal_kfold_hard(
                bank, X_val, (spec if dataset == "cifar10" else None), n_folds=16, seed=20261202, workers=44
            )
            flip_rates[f"Gaussian_Bolstering_K16__{arch}"].append(float(np.mean(mp_gauss != h_val[:, None, :])))
            flip_rates[f"TrackII_Internal_K16__{arch}"].append(float(np.mean(mp_track2 != h_val[:, None, :])))

            mp_dyn_ts = None
            if dataset == "adult":
                mp_primary = h_step2[:, : len(q_louo)].reshape(255, 12, len(X_val))
                mp_fold8 = h_step2[:, len(q_louo) :].reshape(255, 8, len(X_val))
                mp_dyn_ts = evaluate_adult_dynamic_ts_hard(bank, X_train, X_val, sellers, spec, workers=44)
                flip_rates[f"TrackI_LOUO_PoolMedian__{arch}"].append(float(np.mean(mp_primary != h_val[:, None, :])))
                flip_rates[f"NegControl_Dynamic_TS__{arch}"].append(float(np.mean(mp_dyn_ts != h_val[:, None, :])))
            else:
                b1 = 16 * len(X_val)
                b2 = 32 * len(X_val)
                mp_primary = h_step2[:, :b1].reshape(255, 16, len(X_val))
                mp_pool = h_step2[:, b1:b2].reshape(255, 16, len(X_val))
                mp_neg = h_step2[:, b2:].reshape(255, 8, len(X_val))
                flip_rates[f"TrackI_BlurLOUO_P8__{arch}"].append(float(np.mean(mp_primary != h_val[:, None, :])))

            _accumulate_shells_and_stratum_stats(
                shell_acc,
                stratum_acc,
                h_val,
                h_ref,
                y_val,
                y_ref,
                mp_primary,
                mp_track2,
                mp_gauss,
                draws_map,
                contracts,
                n_classes,
                arch,
            )

            cos_vec = cosine_gradient_valuation(X_train, y_train, sellers, arch, n_classes, cont, seed=seed)
            jcv_by_contract = _fast_jahagirdar_v3_multi(bank, eng, X_train, y_train, sellers, contracts, n_classes)

            for contract in contracts:
                ref_info = compute_ref_oracle_and_test(h_ref, y_ref, halves, contract, n_classes)
                refs_store[contract][(kind, seed, arch)] = ref_info
                prior = ref_info["prior"]

                # Extended Clean_Hard disjoint draw stability at n=400 (4 draws) & n=800 (2 draws) for RQ0
                for ext_b, ext_dmat in ((400, extra_draws_400), (800, extra_draws_800)):
                    phis_ext = np.stack(
                        [
                            infra.solve(
                                utility_table(
                                    pv3.eval_hard_utility_v3(
                                        h_val[:, ext_dmat[r]], y_val[ext_dmat[r]], contract, n_classes=n_classes
                                    ),
                                    prior,
                                )
                            )
                            for r in range(ext_dmat.shape[0])
                        ]
                    )
                    ext_rho = float(pv3.draw_stability_v3(phis_ext)["pairwise_rank_rho"])
                    ext_fid = float(pv3.reference_fidelity_v3(phis_ext, ref_info["phi_ref"])["spearman"])
                    ext_stab_acc[(contract, ext_b)].append((ext_rho, ext_fid))

                use_probe = should_activate_row_probing(
                    contract,
                    arch,
                    calibrate_svm=True,
                    requires_encoder_accounting=(dataset == "cifar10"),
                )

                for bud in (50, 100, 200):
                    dmat = draws_map[bud]
                    per_m: dict[str, list[np.ndarray]] = defaultdict(list)

                    for r_id in range(dmat.shape[0]):
                        ids = dmat[r_id]
                        yi, hi, pi = y_val[ids], h_val[:, ids], p_val[:, ids]

                        common = _evaluate_draw_methods_common(
                            hi,
                            pi,
                            yi,
                            mp_primary[:, :, ids],
                            mp_track2[:, :, ids],
                            mp_gauss[:, :, ids],
                            contract,
                            n_classes,
                            prior,
                        )
                        for k_name, phi_v in common.items():
                            per_m[k_name].append(phi_v)

                        if dataset == "adult":
                            assert mp_dyn_ts is not None
                            per_m["MaskVal_CostAware"].append(
                                common["MaskVal_Dual_Axis"] if use_probe else common["Soft_LOCO_EB"]
                            )
                            r_f8 = compute_dual_axis_valuations(
                                hi, pi, mp_fold8[:, :, ids], yi, contract, n_classes, prior
                            )
                            per_m["Row_Only_Fold8_Median"].append(r_f8["Row_Only_Mask_Id"])
                            per_m["MaskVal_Dual_Fold8_Median"].append(r_f8["MaskVal_Dual_Axis"])

                            r_dyn = compute_dual_axis_valuations(
                                hi, pi, mp_dyn_ts[:, :, ids], yi, contract, n_classes, prior
                            )
                            per_m["NegControl_Dynamic_TS_Row"].append(r_dyn["Row_Only_Mask_Pure"])
                            per_m["NegControl_Dynamic_TS_Row_Id"].append(r_dyn["Row_Only_Mask_Id"])
                            per_m["NegControl_Dynamic_TS_Dual"].append(r_dyn["MaskVal_Dual_Axis"])
                        else:
                            per_m["MaskVal_CostAware_TrackI"].append(
                                common["MaskVal_Dual_Axis"] if use_probe else common["Soft_LOCO_EB"]
                            )
                            per_m["MaskVal_CostAware_TrackII"].append(
                                common["TrackII_Dual_Internal_K16"] if use_probe else common["Soft_LOCO_EB"]
                            )
                            r_pool = compute_dual_axis_valuations(
                                hi, pi, mp_pool[:, :, ids], yi, contract, n_classes, prior
                            )
                            per_m["Diag_Row_PoolRGB_LOUO_P8"].append(r_pool["Row_Only_Mask_Id"])
                            per_m["Diag_Dual_PoolRGB_LOUO_P8"].append(r_pool["MaskVal_Dual_Axis"])

                            r_neg = compute_dual_axis_valuations(
                                hi, pi, mp_neg[:, :, ids], yi, contract, n_classes, prior
                            )
                            per_m["NegControl_Row_GAP512_K8"].append(r_neg["Row_Only_Mask_Id"])
                            per_m["NegControl_Dual_GAP512_K8"].append(r_neg["MaskVal_Dual_Axis"])

                    for mk, plist in per_m.items():
                        raw_draws[(contract, bud, mk)][(kind, seed, arch)] = np.stack(plist)
                    for g_name, g_arr in g4_by_bud[bud].items():
                        raw_draws[(contract, bud, g_name)][(kind, seed, arch)] = g_arr
                    raw_draws[(contract, bud, "Seller_Internal_CV")][(kind, seed, arch)] = np.tile(
                        jcv_by_contract[contract][None, :], (dmat.shape[0], 1)
                    )
                    if cos_vec is not None:
                        raw_draws[(contract, bud, "CosineGrad")][(kind, seed, arch)] = np.tile(
                            cos_vec[None, :], (dmat.shape[0], 1)
                        )

        print(f"[{dataset}] Finished market {kind} seed={seed} ({perf_counter() - t0:.1f}s)", flush=True)

    unified_rows, column_optima = build_unified_matrix_for_dataset(dataset, raw_draws, refs_store, sorted_markets)

    # Verify exact parity against `step2_dual_axis_tracks_crossarch.json` on all shared methods
    step2_parity_max_diff = 0.0
    step2_path = READONLY_DEEP_DIVE_DIR / "step2_dual_axis_tracks_crossarch.json"
    if step2_path.exists():
        step2_data = json.loads(step2_path.read_text())[dataset]
        u_lookup = {(r["contract"], r["budget"], r["method"]): r for r in unified_rows}
        for s_row in step2_data["summary"]:
            m_match = "P_Shapley_Raw" if s_row["method"] == "P_Shapley" else s_row["method"]
            key = (s_row["contract"], s_row["budget"], m_match)
            if key in u_lookup:
                u_row = u_lookup[key]
                for mk_chk in ("spearman", "pcc", "regret_at_4", "wmd_half", "overlap_at_4", "draw_rho"):
                    if s_row[mk_chk] is not None and np.isfinite(s_row[mk_chk]):
                        diff = abs(float(u_row[mk_chk]) - float(s_row[mk_chk]))
                        assert diff < 1e-6, f"Step2 parity mismatch on {dataset} {key} {mk_chk}: {diff}"
                        step2_parity_max_diff = max(step2_parity_max_diff, diff)

    high_bud_summary: dict[str, dict[int, dict[str, float]]] = defaultdict(dict)
    for (c_name, ext_b), pairs in sorted(ext_stab_acc.items()):
        high_bud_summary[c_name][ext_b] = {
            "clean_hard_cross_draw_spearman": float(np.mean([p[0] for p in pairs])),
            "clean_hard_ref_spearman": float(np.mean([p[1] for p in pairs])),
        }

    rel_and_rq0 = compute_estimand_reliability_and_rq0(
        dataset, contracts, refs_store, raw_draws, high_bud_summary, sorted_markets
    )
    shells_and_strata = _summarize_shells_and_strata(shell_acc, stratum_acc)

    elapsed = perf_counter() - t0
    print(
        f"[{dataset}] Completed 24-bank M=8 supplements in {elapsed:.2f}s "
        f"(step2 max parity diff={step2_parity_max_diff:.2e})",
        flush=True,
    )
    return {
        "elapsed_sec": elapsed,
        "step2_parity_max_abs_diff": step2_parity_max_diff,
        "flip_rates": {k: float(np.mean(v)) for k, v in sorted(flip_rates.items())},
        "seller_share_diagnostics": seller_share_records,
        "unified_matrix": unified_rows,
        "column_optima": column_optima,
        "estimand_reliability_and_rq0": rel_and_rq0,
        **shells_and_strata,
    }


# ---------------------------------------------------------------------------
# Module 4c: Complete 5/5 Adverse Evaluation on CIFAR-10 & Adult ([P1-14])
# ---------------------------------------------------------------------------


def run_complete_5of5_adverse(hw) -> dict[str, Any]:
    """Complete `redundant` & verify `shuffle` on CIFAR-10 (`n_val=100`), plus merge full `5/5` Adult + CIFAR-10."""
    t0 = perf_counter()
    ds = pv3.guarded_dev_dataset("cifar10")
    X_tr, y_tr = ds.pool("dev_train_idx")
    X_val, y_val = ds.pool("dev_val_idx")
    X_ref, y_ref = ds.pool("dev_ref_idx")
    spec = pv3.get_v3_spec("cifar10")
    cont = ds.schema["continuous_indices"]  # () for CoalitionModel training parity!
    adv_schema = {**ds.schema, "continuous_indices": list(range(512))}  # 512 continuous GAP dims for `redundant`
    red_cols = tuple(range(0, 64))  # First 2 of 16 ResNet-18 GAP channel blocks ([0, 32) & [32, 64))

    n_classes = 10
    contract = "accuracy"
    prior = prior_for_metric(contract, n_classes)
    halves = split_dev_ref(y_ref)
    draws_100 = pv3.natural_disjoint_val_draws(len(X_val), 100, max_draws=8, seed=20261202)
    sub_rows = np.sort(np.unique(draws_100.ravel()))
    row_map = np.full(len(X_val), -1, dtype=np.int64)
    row_map[sub_rows] = np.arange(len(sub_rows))

    enc_path = READONLY_DEEP_DIVE_DIR / "cifar_track1_locked_louo_1600_views.npz"
    if enc_path.exists():
        with np.load(enc_path, allow_pickle=False) as zf:
            cifar_blur_sub = zf["TrackI_BlurLOUO_P8"][:, sub_rows, :]
    else:
        splits_npz = np.load("data/benchmark_v2/cifar10/splits.npz")
        x_raw_sub = load_raw_cifar_for_indices(splits_npz["dev_val_idx"][sub_rows]).reshape(-1, 3072).astype(np.float32)
        blur_m = pv3.SpatialBlurPatchMasker(pv3.get_v3_spec("cifar10_raw_patch8_reencoded"), mode="louo", blur_kernel=7)
        led = pv3.CostLedgerV3(requires_encoder_accounting=True, n_models_sharing_encoder=255)
        cifar_blur_sub = blur_m.encode_masked_views(x_raw_sub, encode_chw3072_resnet18_parallel, led)

    non_same = {
        "P_Shapley",
        "P_Shapley_Square",
        "P_Shapley_Mish",
        "P_Shapley_Swish",
        "Beta_Shapley_16_1",
        "Data_Banzhaf",
        "KAIROS_Native_Sum",
        "DataOOB_Sum",
        "Volume_RidgeLogDet",
    }

    raw_rows = []
    for seed in (202601, 202602):
        sellers, _ = infra.guarded_market(y_tr, seed, "quantity", mode="dev", dataset="cifar10")
        for arch in ("LR", "GBDT"):
            bank_clean = infra.materialize_coalition_bank(
                X_tr, y_tr, sellers, arch, continuous_indices=cont, seed=seed, workers=min(hw.physical_cores, 36)
            )
            eng_clean = infra.CompiledCoalitionBank(bank_clean, device="auto", workers=20)
            pv_clean, hv_clean = unmasked(eng_clean, X_val, "dev_val")
            _, hr_clean = unmasked(eng_clean, X_ref, "dev_ref")
            u_ref_clean_a = utility_table(
                pv3.eval_hard_utility_v3(hr_clean[:, halves[0]], y_ref[halves[0]], contract, n_classes=n_classes),
                prior,
            )
            sv_before_ref = infra.solve(u_ref_clean_a)

            def _eval_adv_methods(x_m: np.ndarray, y_m: np.ndarray, b_m, e_m, pv_m: np.ndarray, hv_m: np.ndarray):
                oob = data_oob_valuations(x_m, y_m, sellers, cont, n_classes=n_classes, n_trees=150, seed=seed)["DataOOB_Sum"]
                vol = volume_valuations(x_m, sellers, cont)["Volume_RidgeLogDet"]
                x_pool = x_m[np.concatenate(sellers)]
                bolster_sub = make_market_gaussian_bolstering_masker(x_pool, n_views=16, seed=20261202)(X_val[sub_rows])

                q_blur = cifar_blur_sub.reshape(-1, 512)
                q_gb = bolster_sub.reshape(-1, 512)
                h_both = _compute_hard_predictions(b_m, e_m, np.concatenate([q_blur, q_gb], axis=0), workers=28)
                mp_blur_sub = h_both[:, : len(q_blur)].reshape(255, 16, len(sub_rows))
                mp_gb_sub = h_both[:, len(q_blur) :].reshape(255, 16, len(sub_rows))
                mp_t2_sub = predict_internal_kfold_hard(b_m, X_val[sub_rows], spec, n_folds=16, seed=20261202, workers=28)

                per_m = defaultdict(list)
                for r_id in range(draws_100.shape[0]):
                    ids = draws_100[r_id]
                    s_loc = row_map[ids]
                    yi, hi, pi = y_val[ids], hv_m[:, ids], pv_m[:, ids]
                    r_t1 = compute_dual_axis_valuations(hi, pi, mp_blur_sub[:, :, s_loc], yi, contract, n_classes, prior)
                    r_t2 = compute_dual_axis_valuations(hi, pi, mp_t2_sub[:, :, s_loc], yi, contract, n_classes, prior)
                    r_gb = compute_dual_axis_valuations(hi, pi, mp_gb_sub[:, :, s_loc], yi, contract, n_classes, prior)
                    u_clean = np.asarray(pv3.eval_hard_utility_v3(hi, yi, contract, n_classes=n_classes), dtype=float)
                    u_tab = utility_table(u_clean, prior)

                    per_m["Clean_Hard"].append(r_t1["Clean_Hard"])
                    per_m["P_Shapley"].append(r_t1["P_Shapley"])
                    per_m["P_Shapley_Square"].append(
                        infra.solve(utility_table(infra.soft_utility(pi, yi, "Square"), 0.01))
                    )
                    per_m["P_Shapley_Mish"].append(
                        infra.solve(
                            utility_table(
                                infra.soft_utility(pi, yi, "Mish"),
                                float(_pshapley_cf_scalar_or_array(0.1, "Mish")),
                            )
                        )
                    )
                    per_m["P_Shapley_Swish"].append(
                        infra.solve(
                            utility_table(
                                infra.soft_utility(pi, yi, "Swish"),
                                float(_pshapley_cf_scalar_or_array(0.1, "Swish")),
                            )
                        )
                    )
                    per_m["Beta_Shapley_16_1"].append(infra.solve(u_tab, method="beta", alpha=16.0, beta=1.0))
                    per_m["Data_Banzhaf"].append(infra.solve(u_tab, method="banzhaf"))
                    per_m["Col_Only_LOCO_EB"].append(r_t1["Col_Only_LOCO_EB"])
                    per_m["Soft_LOCO_EB"].append(r_t1["Soft_LOCO_EB"])
                    per_m["Row_Only_PoolMedian"].append(r_t1["Row_Only_Mask_Id"])
                    per_m["MaskVal_Dual_PoolMedian"].append(r_t1["MaskVal_Dual_Axis"])
                    per_m["MaskVal_Dual_PoolMean"].append(r_t1["MaskVal_Dual_Axis"])
                    per_m["TrackII_Dual_Internal_K16"].append(r_t2["MaskVal_Dual_Axis"])
                    per_m["Gaussian_Bolstering_Dual"].append(r_gb["MaskVal_Dual_Axis"])

                    kv = kairos_valuations(
                        x_m, y_m, X_val[ids], yi, sellers, n_classes, cont, seed=seed + r_id, with_coalition_sv=False
                    )["KAIROS_Native_Sum"]
                    per_m["KAIROS_Native_Sum"].append(kv)
                    per_m["DataOOB_Sum"].append(oob)
                    per_m["Volume_RidgeLogDet"].append(vol)
                return {k: np.stack(v) for k, v in per_m.items()}

            clean_draws = _eval_adv_methods(X_tr, y_tr, bank_clean, eng_clean, pv_clean, hv_clean)

            for atk in ("redundant", "shuffle"):
                holder: dict[str, Any] = {}

                def _ref_sv(xc, yc, sc):
                    if xc is X_tr and yc is y_tr:
                        return sv_before_ref
                    bt = infra.materialize_coalition_bank(
                        xc,
                        yc,
                        sc,
                        arch,
                        continuous_indices=cont,
                        seed=seed,
                        workers=min(hw.physical_cores, 36),
                        cache_dir=None,
                    )
                    et = infra.CompiledCoalitionBank(bt, device="auto", workers=20)
                    _, hrt = et.evaluate(X_ref)
                    holder["bank"] = (bt, et, hrt)
                    ua = utility_table(
                        pv3.eval_hard_utility_v3(hrt[:, halves[0]], y_ref[halves[0]], contract, n_classes=n_classes),
                        prior,
                    )
                    return infra.solve(ua)

                x_adv, y_adv, audit = counterfactual_market(
                    X_tr,
                    y_tr,
                    sellers,
                    atk,
                    (adv_schema if atk == "redundant" else ds.schema),
                    _ref_sv,
                    seed=seed + 77,
                    eta=0.3,
                    count=1,
                    redundant=(red_cols if atk == "redundant" else ()),
                )
                b_adv, e_adv, hr_adv = holder["bank"]
                pv_adv, hv_adv = e_adv.evaluate(X_val)
                u_test_b = utility_table(
                    pv3.eval_hard_utility_v3(hr_adv[:, halves[1]], y_ref[halves[1]], contract, n_classes=n_classes),
                    prior,
                )
                sv_after_ref = audit["sv_after"]
                targets = audit["sellers"]
                adv_draws = _eval_adv_methods(x_adv, y_adv, b_adv, e_adv, pv_adv, hv_adv)

                for m_name, c_arr in clean_draws.items():
                    a_arr = adv_draws[m_name]
                    per_r = [
                        pv3.adverse_robustness_v3(c_arr[r], a_arr[r], sv_before_ref, sv_after_ref, targets, u_test_b)
                        for r in range(c_arr.shape[0])
                    ]
                    fid_after = pv3.reference_fidelity_v3(a_arr, sv_after_ref, same_estimand=(m_name not in non_same))
                    raw_rows.append(
                        {
                            "dataset": "cifar10",
                            "seed": int(seed),
                            "arch": arch,
                            "attack": atk,
                            "method": m_name,
                            "detection_auroc": float(np.nanmean([x["detection_auroc"] for x in per_r])),
                            "delta_u_clean_recovery": float(np.mean([x["delta_u_clean_recovery"] for x in per_r])),
                            "excess_inflation_plus": float(np.mean([x["excess_inflation_plus"][0] for x in per_r])),
                            "post_attack_spearman": float(fid_after["spearman"]),
                            "post_attack_pcc": float(fid_after["pcc"]),
                        }
                    )
            print(f"[Adverse CIFAR-10] Completed redundant + shuffle: seed={seed} arch={arch}", flush=True)

    grp = defaultdict(list)
    for r in raw_rows:
        grp[(r["dataset"], r["attack"], r["method"])].append(r)
    new_cifar_summary = []
    for (ds_n, atk, mn), items in sorted(grp.items()):
        new_cifar_summary.append(
            {
                "dataset": ds_n,
                "attack": atk,
                "method": mn,
                "detection_auroc": float(np.nanmean([x["detection_auroc"] for x in items])),
                "delta_u_clean_recovery": float(np.mean([x["delta_u_clean_recovery"] for x in items])),
                "excess_inflation_plus": float(np.mean([x["excess_inflation_plus"] for x in items])),
                "post_attack_spearman": float(np.nanmean([x["post_attack_spearman"] for x in items])),
                "post_attack_pcc": float(np.nanmean([x["post_attack_pcc"] for x in items])),
            }
        )

    # Merge with existing read-only `step3_adverse_and_median_breakdown.json` & verify `shuffle` parity!
    step3_path = READONLY_DEEP_DIVE_DIR / "step3_adverse_and_median_breakdown.json"
    merged_5of5 = list(new_cifar_summary)
    shuffle_parity_max_diff = 0.0
    outlier_50sigma = []
    if step3_path.exists():
        step3_json = json.loads(step3_path.read_text())
        outlier_50sigma = step3_json.get("outlier_50sigma_anchor_stress", [])
        new_lookup = {(r["dataset"], r["attack"], r["method"]): r for r in new_cifar_summary}
        for s3_r in step3_json["standard_4plus1_v3"]:
            key = (s3_r["dataset"], s3_r["attack"], s3_r["method"])
            if key in new_lookup:
                for mk in ("detection_auroc", "delta_u_clean_recovery", "excess_inflation_plus", "post_attack_spearman", "post_attack_pcc"):
                    d = abs(float(new_lookup[key][mk]) - float(s3_r[mk]))
                    assert d < 1e-9, f"Step3 CIFAR shuffle parity mismatch on {key} {mk}: {d}"
                    shuffle_parity_max_diff = max(shuffle_parity_max_diff, d)
            else:
                merged_5of5.append(s3_r)

    merged_5of5.sort(key=lambda r: (r["dataset"], r["attack"], r["method"]))
    attacks_by_ds = {
        ds_k: sorted({r["attack"] for r in merged_5of5 if r["dataset"] == ds_k})
        for ds_k in ("adult", "cifar10")
    }
    assert attacks_by_ds["adult"] == ["duplicate", "flip", "random_features", "redundant", "shuffle"]
    assert attacks_by_ds["cifar10"] == ["duplicate", "flip", "random_features", "redundant", "shuffle"]

    return {
        "elapsed_sec": perf_counter() - t0,
        "cifar10_redundant_subspace": "ResNet-18 GAP channels [0..64) (blocks 0 & 1 of 16)",
        "cifar10_shuffle_step3_parity_max_abs_diff": shuffle_parity_max_diff,
        "attacks_covered_by_dataset": attacks_by_ds,
        "standard_4plus1_complete_5of5": merged_5of5,
        "cifar10_new_redundant_and_shuffle_expanded": new_cifar_summary,
        "outlier_50sigma_anchor_stress": outlier_50sigma,
    }


# ---------------------------------------------------------------------------
# Module 4d: Deterministic 3-Seller x 6-Point Running Example (§2 & §3.2)
# ---------------------------------------------------------------------------


def compute_running_example_3seller_6point() -> dict[str, Any]:
    """Deterministically compute and verify all exact numbers for the §2–§3 Running Example (`{A, B, C}`)."""
    spec4 = pv3.DatasetSpecV3(
        name="running_example_3seller_4unit",
        modality="tabular",
        feature_space="raw_attributes",
        dim=4,
        n_classes=2,
        semantic_units=tuple(pv3.SemanticUnit(f"u{j + 1}", (j,), "continuous") for j in range(4)),
        continuous_indices=(0, 1, 2, 3),
        onehot_groups=(),
        allow_coordinate_feature_masking=True,
        allow_predictor_internal_probing=True,
        requires_encoder_cost_accounting=False,
        primary_metrics=("binary_f1", "accuracy"),
    )

    rng_ref = np.random.default_rng(20261203)
    X_ref = rng_ref.normal(0.0, 1.0, size=(20000, 4)).astype(np.float32)
    w_true = np.array([1.2, 1.0, 0.9, 0.8], dtype=np.float32)
    prob_ref = 1.0 / (1.0 + np.exp(-2.0 * (X_ref @ w_true)))
    y_ref = (rng_ref.random(len(X_ref)) < prob_ref).astype(np.int64)

    r_mkt = np.random.default_rng(1001)
    xa = r_mkt.normal(0.0, 1.0, size=(60, 4)).astype(np.float32)
    ya = (xa @ w_true + r_mkt.normal(0.0, 0.3, 60) > 0.0).astype(np.int64)
    xb = r_mkt.normal(0.0, 1.0, size=(30, 4)).astype(np.float32)
    yb = (xb @ w_true + r_mkt.normal(0.0, 0.9, 30) > 0.0).astype(np.int64)
    xc = r_mkt.normal(0.0, 1.0, size=(30, 4)).astype(np.float32)
    yc = (xc @ np.array([0.2, -0.3, 0.1, -0.2]) + r_mkt.normal(0.0, 1.5, 30) > 0.0).astype(np.int64)

    X_mkt = np.vstack([xa, xb, xc])
    y_mkt = np.concatenate([ya, yb, yc])
    sellers = [np.arange(0, 60), np.arange(60, 90), np.arange(90, 120)]
    coalition_labels = ["empty", "{A}", "{B}", "{A,B}", "{C}", "{A,C}", "{B,C}", "{A,B,C}"]

    models = []
    for mask in range(1, 8):
        rows = np.concatenate([sellers[j] for j in range(3) if (mask >> j) & 1])
        sc = StandardScaler().fit(X_mkt[rows])
        clf = LogisticRegression(C=1.0, max_iter=500, random_state=0).fit(sc.transform(X_mkt[rows]), y_mkt[rows])
        models.append((sc, clf))

    # Fixed 6-point buyer validation set `D_val` (`3` positives, `3` negatives) & 1-label-flipped `D_val_flip6`
    val_indices = [387, 189, 195, 13, 363, 28]
    X_val6 = X_ref[val_indices]
    y_val6 = y_ref[val_indices].copy()  # [1, 1, 1, 0, 0, 0]
    y_val6_flip = y_val6.copy()
    y_val6_flip[5] = 1 - y_val6_flip[5]  # Flip single validation point #6: 0 -> 1

    # 1. Reference ground truth on 20,000 points
    h_ref = np.stack([clf.predict(sc.transform(X_ref)) for sc, clf in models])
    u_ref_f1 = np.r_[0.0, pv3.eval_hard_utility_v3(h_ref, y_ref, "binary_f1", n_classes=2)]
    u_ref_acc = np.r_[0.5, pv3.eval_hard_utility_v3(h_ref, y_ref, "accuracy", n_classes=2)]
    phi_ref_f1 = infra.solve(u_ref_f1)
    phi_ref_acc = infra.solve(u_ref_acc)

    # 2. Unmasked 0/1 predictions & correctness matrix (`7` coalitions x `6` points)
    h_val6 = np.stack([clf.predict(sc.transform(X_val6)) for sc, clf in models]).astype(int)
    correct_01_orig = (h_val6 == y_val6[None, :]).astype(int)
    correct_01_flip = (h_val6 == y_val6_flip[None, :]).astype(int)

    u_clean_f1 = np.r_[0.0, pv3.eval_hard_utility_v3(h_val6, y_val6, "binary_f1", n_classes=2)]
    u_clean_f1_flip = np.r_[0.0, pv3.eval_hard_utility_v3(h_val6, y_val6_flip, "binary_f1", n_classes=2)]
    u_clean_acc = np.r_[0.5, pv3.eval_hard_utility_v3(h_val6, y_val6, "accuracy", n_classes=2)]
    u_clean_acc_flip = np.r_[0.5, pv3.eval_hard_utility_v3(h_val6, y_val6_flip, "accuracy", n_classes=2)]

    phi_clean_f1 = infra.solve(u_clean_f1)
    phi_clean_f1_flip = infra.solve(u_clean_f1_flip)
    phi_clean_acc = infra.solve(u_clean_acc)
    phi_clean_acc_flip = infra.solve(u_clean_acc_flip)

    # 3. Stage L1: K=4 LOUO views anchored to market-fixed `pool_median` (`p_tilde in {0, 0.25, 0.5, 0.75, 1}`)
    anc_med = pv3.FixedPoolAnchorStats.from_seller_pool(X_mkt, spec4, cont_fill="pool_median")
    masker4 = pv3.SemanticUnitMasker(spec4, anc_med, mode="louo")
    views4 = masker4(X_val6)  # (4, 6, 4)
    mp4 = np.stack([[clf.predict(sc.transform(views4[k])) for k in range(4)] for sc, clf in models]).astype(int)
    p_surv_class1 = mp4.mean(axis=1)  # (7, 6) in {0, 0.25, 0.50, 0.75, 1.0}
    p_surv_correct_orig = (mp4 == y_val6[None, None, :]).mean(axis=1)

    u_roe_f1 = np.r_[0.0, pv3.eval_masked_roe_utility_v3(mp4, y_val6, "binary_f1", n_classes=2)]
    u_roe_f1_flip = np.r_[0.0, pv3.eval_masked_roe_utility_v3(mp4, y_val6_flip, "binary_f1", n_classes=2)]
    u_roe_acc = np.r_[0.5, pv3.eval_masked_roe_utility_v3(mp4, y_val6, "accuracy", n_classes=2)]
    u_roe_acc_flip = np.r_[0.5, pv3.eval_masked_roe_utility_v3(mp4, y_val6_flip, "accuracy", n_classes=2)]

    # Naive view-averaged F1 `(1/4) sum_k F1^(k)` vs RoE F1
    u_view_avg_f1 = np.r_[
        0.0,
        np.mean([pv3.eval_hard_utility_v3(mp4[:, k, :], y_val6, "binary_f1", n_classes=2) for k in range(4)], axis=0),
    ]

    phi_roe_f1 = infra.solve(u_roe_f1)
    phi_roe_f1_flip = infra.solve(u_roe_f1_flip)
    phi_roe_acc = infra.solve(u_roe_acc)
    phi_roe_acc_flip = infra.solve(u_roe_acc_flip)

    # Assert Clean_Hard flips A <-> B under 1-sample flip while LOUO RoE preserves A > B > C on BOTH F1 & Acc!
    assert phi_clean_f1[0] > phi_clean_f1[1] and phi_clean_f1_flip[1] > phi_clean_f1_flip[0]
    assert phi_clean_acc[0] > phi_clean_acc[1] and phi_clean_acc_flip[1] > phi_clean_acc_flip[0]
    assert phi_roe_f1[0] > phi_roe_f1[1] > phi_roe_f1[2]
    assert phi_roe_f1_flip[0] > phi_roe_f1_flip[1] > phi_roe_f1_flip[2]
    assert phi_roe_acc[0] > phi_roe_acc[1] > phi_roe_acc[2]
    assert phi_roe_acc_flip[0] > phi_roe_acc_flip[1] > phi_roe_acc_flip[2]

    # 4. Stage L2: Stratum k=1 (`{A},{B},{C}`, masks 1,2,4) & k=2 (`{AB},{AC},{BC}`, masks 3,5,6) shrinkage
    # Delete-1-point jackknife (`F = 6` folds on the 6 validation points)
    folds6 = np.arange(6, dtype=np.int64)
    u_clean_j = roe_jackknife_utilities(h_val6[:, None, :], y_val6, folds6, "binary_f1", 2)  # (6, 7)
    u_roe_j = roe_jackknife_utilities(mp4, y_val6, folds6, "binary_f1", 2)

    sizes3 = np.array([m.bit_count() for m in range(1, 8)])
    u_eb = u_clean_f1.copy()
    stratum_details = {}
    gammas: dict[int, float] = {0: 1.0, 3: 1.0}
    mus: dict[int, float] = {0: 0.0, 3: float(u_clean_f1[7])}

    for k in (1, 2):
        idx_k = sizes3 == k  # 3 coalitions in stratum k
        u_k = u_clean_f1[1:][idx_k]
        mu_k = float(u_k.mean())
        yh = u_k - mu_k
        ry = jack_residuals(u_clean_j[:, idx_k] - u_clean_j[:, idx_k].mean(axis=1, keepdims=True))
        tyy = float(np.sum(ry * ry))
        yy = float(np.sum(yh * yh))
        # Smooth empirical Bayes / Kubokawa factor `yy / (yy + factor * tyy)` with `factor = 1 / (n_k - 1) = 0.5`
        factor = max((3 - 1) - 2, 1) / float(3 - 1)
        gamma_k = yy / max(yy + factor * tyy, 1e-12)
        u_eb_k = mu_k + gamma_k * yh
        u_eb[1:][idx_k] = u_eb_k
        gammas[k] = float(gamma_k)
        mus[k] = mu_k
        stratum_details[f"k_{k}"] = {
            "coalitions": [coalition_labels[m] for m in range(1, 8) if m.bit_count() == k],
            "u_clean": [float(x) for x in u_k],
            "mu_hat_k": mu_k,
            "centered_y_k": [float(x) for x in yh],
            "signal_energy_yy": yy,
            "jackknife_noise_trace_tyy": tyy,
            "gamma_k": float(gamma_k),
            "u_shrunk_k": [float(x) for x in u_eb_k],
        }

    phi_eb_exact = infra.solve(u_eb)
    assert abs(float(phi_eb_exact.sum()) - float(u_clean_f1[7] - 0.0)) < 1e-12
    assert abs(gammas[1] - gammas[2]) > 1e-3

    # 5. Stage L3: Exact Predecessor-Carryover Identity along permutation `pi = (A, B, C)` (`0, 1, 2`)
    # Eq. (8): Delta_hat^EB_j(pi) = (1 - gamma_p)(mu_p - mu_{p-1}) + gamma_p * Delta_j(pi)
    #                                + (gamma_p - gamma_{p-1}) * (u(S_{p-1}) - mu_{p-1})
    perm_demo = (0, 1, 2)  # (A, B, C): S_0=empty(0), S_1={A}(1), S_2={A,B}(3), S_3={A,B,C}(7)
    steps_carryover = []
    s_prev = 0
    seller_names = ("A", "B", "C")
    for p_step, s_idx in enumerate(perm_demo, start=1):
        s_curr = s_prev | (1 << s_idx)
        gp = gammas[p_step]
        gp_prev = gammas[p_step - 1]
        mup = mus[p_step]
        mup_prev = mus[p_step - 1]

        raw_delta = float(u_clean_f1[s_curr] - u_clean_f1[s_prev])
        eb_delta_lhs = float(u_eb[s_curr] - u_eb[s_prev])
        term_stratum_shift = float((1.0 - gp) * (mup - mup_prev))
        term_scaled_marginal = float(gp * raw_delta)
        term_predecessor_carryover = float((gp - gp_prev) * (u_clean_f1[s_prev] - mup_prev))
        eb_delta_rhs = term_stratum_shift + term_scaled_marginal + term_predecessor_carryover
        assert abs(eb_delta_lhs - eb_delta_rhs) < 1e-15

        roe_delta = float(u_roe_f1[s_curr] - u_roe_f1[s_prev])
        steps_carryover.append(
            {
                "step_p": p_step,
                "seller": seller_names[s_idx],
                "predecessor_S": coalition_labels[s_prev],
                "current_S": coalition_labels[s_curr],
                "gamma_prev": gp_prev,
                "gamma_p": gp,
                "raw_clean_marginal": raw_delta,
                "eb_marginal_lhs": eb_delta_lhs,
                "term1_stratum_shift": term_stratum_shift,
                "term2_scaled_true_marginal": term_scaled_marginal,
                "term3_predecessor_carryover": term_predecessor_carryover,
                "identity_lhs_minus_rhs": float(eb_delta_lhs - eb_delta_rhs),
                "maskval_row_roe_marginal_zero_carryover": roe_delta,
            }
        )
        s_prev = s_curr

    # Also show single-permutation estimate on pi=(A,B,C) vs full 6-permutation average!
    all_perms_eb = []
    all_perms_roe = []
    for perm in permutations(range(3)):
        s_mask = 0
        vec_eb = np.zeros(3)
        vec_roe = np.zeros(3)
        for j in perm:
            nxt = s_mask | (1 << j)
            vec_eb[j] = u_eb[nxt] - u_eb[s_mask]
            vec_roe[j] = u_roe_f1[nxt] - u_roe_f1[s_mask]
            s_mask = nxt
        all_perms_eb.append(vec_eb)
        all_perms_roe.append(vec_roe)

    assert np.allclose(np.mean(all_perms_eb, axis=0), phi_eb_exact, atol=1e-14)
    assert np.allclose(np.mean(all_perms_roe, axis=0), phi_roe_f1, atol=1e-14)

    return {
        "sellers": ["A", "B", "C"],
        "seller_sizes": [60, 30, 30],
        "coalition_order": coalition_labels,
        "pool_median_anchor_4d": [float(x) for x in anc_med.fill_vector],
        "val_6points_X": X_val6.tolist(),
        "val_6points_y_orig": y_val6.tolist(),
        "val_6points_y_flip_point6": y_val6_flip.tolist(),
        "stage0_reference_20000": {
            "u_ref_binary_f1": [float(x) for x in u_ref_f1],
            "u_ref_accuracy": [float(x) for x in u_ref_acc],
            "phi_ref_binary_f1": [float(x) for x in phi_ref_f1],
            "phi_ref_accuracy": [float(x) for x in phi_ref_acc],
        },
        "stage1_sec2_binary_matrix_and_1flip_inversion": {
            "hard_predictions_7x6": h_val6.tolist(),
            "correctness_01_matrix_orig_7x6": correct_01_orig.tolist(),
            "correctness_01_matrix_flip6_7x6": correct_01_flip.tolist(),
            "u_clean_binary_f1_orig": [float(x) for x in u_clean_f1],
            "u_clean_binary_f1_flip6": [float(x) for x in u_clean_f1_flip],
            "phi_clean_binary_f1_orig": [float(x) for x in phi_clean_f1],
            "phi_clean_binary_f1_flip6": [float(x) for x in phi_clean_f1_flip],
            "u_clean_accuracy_orig": [float(x) for x in u_clean_acc],
            "u_clean_accuracy_flip6": [float(x) for x in u_clean_acc_flip],
            "phi_clean_accuracy_orig": [float(x) for x in phi_clean_acc],
            "phi_clean_accuracy_flip6": [float(x) for x in phi_clean_acc_flip],
        },
        "stage2_sec3_L1_louo_k4_survival_and_roe": {
            "louo_k4_class1_survival_p_tilde_7x6": p_surv_class1.tolist(),
            "louo_k4_correct_survival_orig_7x6": p_surv_correct_orig.tolist(),
            "u_roe_binary_f1_orig": [float(x) for x in u_roe_f1],
            "u_roe_binary_f1_flip6": [float(x) for x in u_roe_f1_flip],
            "u_naive_view_avg_binary_f1_orig": [float(x) for x in u_view_avg_f1],
            "phi_roe_binary_f1_orig": [float(x) for x in phi_roe_f1],
            "phi_roe_binary_f1_flip6": [float(x) for x in phi_roe_f1_flip],
            "phi_roe_accuracy_orig": [float(x) for x in phi_roe_acc],
            "phi_roe_accuracy_flip6": [float(x) for x in phi_roe_acc_flip],
        },
        "stage3_sec3_L2_stratum_shrinkage": {
            "strata": stratum_details,
            "u_eb_table": [float(x) for x in u_eb],
            "phi_eb_exact": [float(x) for x in phi_eb_exact],
            "grand_coalition_sum_check": float(phi_eb_exact.sum()),
        },
        "stage4_sec3_L3_permutation_carryover": {
            "permutation_pi": ["A", "B", "C"],
            "steps": steps_carryover,
            "single_perm_abc_eb_estimate": [float(x) for x in all_perms_eb[0]],
            "single_perm_abc_roe_estimate": [float(x) for x in all_perms_roe[0]],
            "telescoping_sum_roe_minus_grand": float(sum(all_perms_roe[0]) - (u_roe_f1[7] - u_roe_f1[0])),
        },
    }


# ---------------------------------------------------------------------------
# Strict Sanitizer & Guardrail Auditor
# ---------------------------------------------------------------------------

_BANNED_SUBSTRINGS = (
    "absrmse",
    "beta_pop",
    "rho_pop",
    "snr_al",
    "l1 pp",
    "l1_pp",
    "max(phi,0)/s_+",
    "max(phi, 0) / s_+",
)


def _sanitize_for_strict_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_for_strict_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_strict_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _sanitize_for_strict_json(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, (np.integer, int)) and not isinstance(obj, bool):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def _assert_zero_banned_tokens(payload_json_text: str) -> None:
    lower = payload_json_text.lower()
    for tok in _BANNED_SUBSTRINGS:
        if tok in lower:
            raise ValueError(f"Banned metric/symbol token {tok!r} detected in output JSON!")


def main() -> None:
    if DEFAULT_LOG.exists():
        raise RuntimeError("Blind access audit log exists before M=8 supplements run!")
    infra.configure_single_thread_blas()
    hw = infra.probe_hardware()
    t0 = perf_counter()

    print("[M=8 Supplements] Step 1/5: Verifying P-Shapley §4.1 & G3 exact identities...", flush=True)
    pshapley_verif = verify_pshapley_and_g3_identities()
    null_player_verif = run_null_player_svm_counterexample()
    running_example = compute_running_example_3seller_6point()

    print("[M=8 Supplements] Step 2/5: Running Adult 24-bank M=8 supplements & diagnostics...", flush=True)
    adult_res = run_dataset_m8_supplements("adult", hw)

    print("[M=8 Supplements] Step 3/5: Running CIFAR-10 24-bank M=8 supplements & diagnostics...", flush=True)
    cifar_res = run_dataset_m8_supplements("cifar10", hw)

    print("[M=8 Supplements] Step 4/5: Running complete 5/5 adverse evaluation (CIFAR-10 redundant + shuffle)...", flush=True)
    adverse_res = run_complete_5of5_adverse(hw)

    if DEFAULT_LOG.exists():
        raise RuntimeError("Blind access audit log exists after M=8 supplements run!")

    raw_payload = {
        "schema_version": "v3_paper_v2_m8_supplements_20261203",
        "mode": "dev",
        "elapsed_total_sec": perf_counter() - t0,
        "hardware": {
            "gpu_available": bool(hw.gpu_available),
            "physical_cores": int(hw.physical_cores),
            "logical_cores": int(hw.logical_cores),
        },
        "pshapley_and_g3_verification": pshapley_verif,
        "proposition2_null_player_svm_verification": null_player_verif,
        "running_example_3seller_6point": running_example,
        "adult": adult_res,
        "cifar10": cifar_res,
        "adverse_4plus1_complete": adverse_res,
    }

    pv3.assert_no_retired_metrics(raw_payload)
    clean_payload = _sanitize_for_strict_json(raw_payload)
    json_text = json.dumps(clean_payload, indent=2, allow_nan=False) + "\n"
    _assert_zero_banned_tokens(json_text)

    out_path = Path("results/v3_paper_v2_20261203/m8_supplements.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json_text)
    print(
        f"[M=8 Supplements] Step 5/5: Saved verified strict JSON ({len(json_text) / 1e6:.2f} MB) "
        f"in {clean_payload['elapsed_total_sec']:.2f}s -> {out_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
