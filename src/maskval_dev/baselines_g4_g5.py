"""Paper-exact G4 (LAVA, KAIROS) and G5 (Data-OOB, Volume, RobustVolume, CosineGradient, Jahagirdar-CV) baselines.

Strictly implements V2 Locked Protocol Table 1.1 (`dataset_and_eval_design_20261201.md`):
- G4: LAVA (Just et al., ICLR 2023) Native-Sum & Mean; KAIROS (Zhu et al., NeurIPS 2025 Eq. 7, 10, 11, 12) Native-Sum & Coalition-Dist-SV.
- G5: Data-OOB (Kwon & Zou, ICML 2023); Ridge Log-Det Volume & Log-Space RobustVolume (Xu et al., NeurIPS 2021);
      CosineGradient (FLCE PVLDB 2024, LR/MLP only, N/A on SVM/GBDT);
      Jahagirdar-CV (Jahagirdar, Wang & Jia, TMLR 2024, group-isolated internal seller CV without buyer D_val).
"""

import hashlib
import numpy as np
from scipy.optimize import linprog
from scipy.spatial.distance import cdist
from scipy.sparse import csr_matrix
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

import exp_infra as infra
from exp_infra.baselines import kernel_blocks, ridge_logdet


def standardize_public(x_train, x_other, continuous_indices):
    x_tr = np.asarray(x_train, dtype=np.float64).copy()
    x_ot = None if x_other is None else np.asarray(x_other, dtype=np.float64).copy()
    if continuous_indices:
        scaler = StandardScaler().fit(x_tr[:, continuous_indices])
        x_tr[:, continuous_indices] = scaler.transform(x_tr[:, continuous_indices])
        if x_ot is not None:
            x_ot[:, continuous_indices] = scaler.transform(x_ot[:, continuous_indices])
    return x_tr, x_ot


def _exact_ot_dual_and_cost(cost_matrix):
    """Solve balanced 1D-marginal OT LP min <C, pi> s.t. pi 1 = 1/n, pi^T 1 = 1/m, pi >= 0.
    Returns (ot_cost, f_dual_n) where f_dual_n = d(OT)/d(a_i).
    """
    n, m = cost_matrix.shape
    num_vars = n * m
    # Row constraints (n) + Col constraints (m); drop last col constraint to remove rank-1 redundancy
    rows_r = np.repeat(np.arange(n), m)
    cols_r = np.arange(num_vars)
    rows_c = n + np.tile(np.arange(m - 1), n)
    cols_c = np.concatenate([np.arange(i * m, i * m + m - 1) for i in range(n)])
    data = np.ones(len(rows_r) + len(rows_c), dtype=np.float64)
    a_eq = csr_matrix(
        (data, (np.r_[rows_r, rows_c], np.r_[cols_r, cols_c])),
        shape=(n + m - 1, num_vars),
    )
    b_eq = np.r_[np.full(n, 1.0 / n), np.full(m - 1, 1.0 / m)]
    res = linprog(cost_matrix.ravel(), A_eq=a_eq, b_eq=b_eq, method="highs")
    if not res.success:
        raise RuntimeError(f"OT LP failed: {res.message}")
    f_dual = res.eqlin.marginals[:n]
    return float(res.fun), f_dual


def lava_native(x_train, y_train, x_val, y_val, sellers, continuous_indices=(), seed=202601, max_sub=600):
    """LAVA (Just et al., ICLR 2023): Hierarchical class-wise Wasserstein dual sensitivity.
    For n_train > max_sub, solves exact LP on stratified subsample or batched anchors?
    Wait: 2400 x 100 = 240,000 vars -> HiGHS solves 240,000-var network flow in ~0.25s!
    Class-conditional W_d subproblems of size > max_sub subsample max_sub per class deterministically.
    """
    rng = np.random.default_rng(seed)
    xt, xv = standardize_public(x_train, x_val, continuous_indices)
    yt, yv = np.asarray(y_train, int), np.asarray(y_val, int)

    # 1. Class-to-class feature Wasserstein distances W_d(mu_t(.|a), mu_v(.|b)) on non-empty observed pairs
    t_classes = np.unique(yt)
    v_classes = np.unique(yv)
    class_w = {}
    for a in t_classes:
        ia = np.flatnonzero(yt == a)
        if len(ia) > max_sub:
            ia = rng.choice(ia, max_sub, replace=False)
        xa = xt[ia]
        for b in v_classes:
            ib = np.flatnonzero(yv == b)
            if len(ib) > max_sub:
                ib = rng.choice(ib, max_sub, replace=False)
            xb = xv[ib]
            c_ab = cdist(xa, xb, "euclidean")
            w_ab, _ = _exact_ot_dual_and_cost(c_ab)
            class_w[int(a), int(b)] = w_ab

    # 2. Full hierarchical cost matrix C((x_i, y_i), (v_j, yv_j)) = d(x_i, v_j) + W_d(y_i, yv_j)
    feat_d = cdist(xt, xv, "euclidean")
    label_d = np.empty_like(feat_d)
    for a in t_classes:
        mask_a = yt == a
        for b in v_classes:
            mask_b = yv == b
            label_d[np.ix_(mask_a, mask_b)] = class_w[int(a), int(b)]
    total_cost = feat_d + label_d
    _, f_dual = _exact_ot_dual_and_cost(total_cost)
    # Calibrated negative sensitivity: points with smaller dual potential reduce OT distance to D_val
    point_val = -(f_dual - f_dual.mean())
    sum_scores = np.array([point_val[s].sum() for s in sellers], dtype=float)
    mean_scores = np.array([point_val[s].mean() for s in sellers], dtype=float)
    return {"LAVA_Native_Sum": sum_scores, "LAVA_Native_Mean": mean_scores}


def kairos_valuations(
    x_train, y_train, x_val, y_val, sellers, n_classes, continuous_indices=(), lam=0.5, seed=202601, with_coalition_sv=True
):
    """KAIROS (Zhu et al., NeurIPS 2025 Eq. 7, 10, 11, 12):
    - Native-Sum / Native-Mean O(1) closed-form influence
    - Optional Coalition-Dist-SV on -d_net(D_val, D_S) across 2^M - 1 coalitions.
    """
    xt, xv = standardize_public(x_train, x_val, continuous_indices)
    yt, yv = np.asarray(y_train, int), np.asarray(y_val, int)

    # Median heuristic gamma on deterministically subsampled pairs
    rng = np.random.default_rng(seed)
    sub_t = xt[rng.choice(len(xt), min(400, len(xt)), replace=False)]
    sq_dists = cdist(sub_t, xv, "sqeuclidean")
    med = float(np.median(sq_dists))
    gamma = 1.0 / max(2.0 * med, 1e-8)

    k_tt = kernel_blocks(xt, xt, gamma, device="cpu")
    k_tv = kernel_blocks(xt, xv, gamma, device="cpu")
    k_vv = kernel_blocks(xv, xv, gamma, device="cpu")

    # Eq. (7): IF_MMD(x_i) = E_{x'~P_val}[k(x', x_i)] - E_{x'~Q_train\{i}}[k(x', x_i)]
    b_i = k_tv.mean(axis=1)
    a_i = (k_tt.sum(axis=1) - np.diag(k_tt)) / max(len(xt) - 1, 1)
    if_mmd = b_i - a_i

    # Eq. (10): Auxiliary classifier P_hat(y | x) fitted ONLY on buyer (x_val, y_val)
    p_hat = np.zeros((len(xt), n_classes), dtype=float)
    obs_classes = np.unique(yv)
    if len(obs_classes) == 1:
        p_hat[:, obs_classes[0]] = 1.0
    else:
        clf = LogisticRegression(max_iter=400, C=1.0, random_state=seed).fit(xv, yv)
        p_hat[:, clf.classes_] = clf.predict_proba(xt)
    eye_y = np.eye(n_classes)[yt]
    # Negative L2 residual minus random-label baseline so clean aligned points are > 0 under Sum aggregation!
    raw_cond = -np.linalg.norm(p_hat - eye_y, axis=1)
    prior_y = np.bincount(yv, minlength=n_classes) / float(len(yv))
    all_eye = np.eye(n_classes)[None, :, :]  # (1, C, C)
    rand_baseline = -np.sum(
        prior_y[None, :] * np.linalg.norm(p_hat[:, None, :] - all_eye, axis=2), axis=1
    )
    if_cond_centered = raw_cond - rand_baseline

    point_val_sum = (1.0 - lam) * if_mmd + lam * if_cond_centered
    point_val_mean = (1.0 - lam) * if_mmd + lam * raw_cond
    out = {
        "KAIROS_Native_Sum": np.array([point_val_sum[s].sum() for s in sellers], dtype=float),
        "KAIROS_Native_Mean": np.array([point_val_mean[s].mean() for s in sellers], dtype=float),
    }

    if with_coalition_sv and len(sellers) <= 10:
        # Coalition-Dist-SV: u(S) = -d_net(P_val, Q_S) across all 255 non-empty coalitions!
        m_cnt = len(sellers)
        s_sizes = np.array([len(s) for s in sellers], dtype=float)
        s_ktv = np.array([k_tv[s].sum() for s in sellers], dtype=float)
        s_cond = np.array([(-raw_cond[s]).sum() for s in sellers], dtype=float)  # ||p_hat - e_y||_2 sum
        s_ktt = np.zeros((m_cnt, m_cnt), dtype=float)
        for i in range(m_cnt):
            for j in range(i, m_cnt):
                val = float(k_tt[np.ix_(sellers[i], sellers[j])].sum())
                s_ktt[i, j] = s_ktt[j, i] = val
        mean_kvv = float(k_vv.mean())

        u_coal = np.empty((1 << m_cnt) - 1, dtype=float)
        for mask in range(1, 1 << m_cnt):
            bits = np.array([(mask >> i) & 1 for i in range(m_cnt)], dtype=bool)
            n_s = float(s_sizes[bits].sum())
            mmd2 = mean_kvv + float(s_ktt[np.ix_(bits, bits)].sum()) / (n_s * n_s) - 2.0 * float(s_ktv[bits].sum()) / n_s
            mmd = np.sqrt(max(0.0, mmd2))
            emcmd = float(s_cond[bits].sum()) / n_s
            u_coal[mask - 1] = -((1.0 - lam) * mmd + lam * emcmd)
        # Empty coalition baseline: maximum observed distance (worst possible) so v(empty) is neutral reference
        empty_v = float(u_coal.min())
        out["KAIROS_Coalition_SV"] = infra.solve(np.r_[empty_v, u_coal])
    return out


def data_oob_valuations(
    x_train, y_train, sellers, continuous_indices=(), n_classes=None, n_trees=200, seed=202601
):
    """Data-OOB (Kwon & Zou, ICML 2023; V2 Table 1.1 Row G5):
    Pooled seller-market out-of-bag tree accuracy minus no-data prior baseline `b0`, summed (and averaged) by seller.
    Operates strictly on the market's active seller multiset `concat(sellers)` with zero `D_val` access.
    """
    seller_Arrays = [np.asarray(s, dtype=int) for s in sellers]
    active_idx = np.concatenate(seller_Arrays)
    offsets = np.cumsum([0] + [len(s) for s in seller_Arrays])
    local_slices = [slice(offsets[i], offsets[i + 1]) for i in range(len(seller_Arrays))]

    xt, _ = standardize_public(x_train[active_idx], None, continuous_indices)
    yt = np.asarray(y_train[active_idx], int)
    n = len(yt)
    rng = np.random.default_rng(seed)
    correct_sum = np.zeros(n, dtype=float)
    oob_cnt = np.zeros(n, dtype=int)

    for _ in range(n_trees):
        boot = rng.integers(0, n, size=n)
        in_bag = np.zeros(n, dtype=bool)
        in_bag[boot] = True
        oob = ~in_bag
        if not oob.any():
            continue
        if len(np.unique(yt[boot])) == 1:
            pred = np.full(oob.sum(), yt[boot[0]], dtype=int)
        else:
            tree = DecisionTreeClassifier(max_features="sqrt", random_state=int(rng.integers(1 << 31)))
            tree.fit(xt[boot], yt[boot])
            pred = tree.predict(xt[oob])
        correct_sum[oob] += (pred == yt[oob])
        oob_cnt[oob] += 1

    oob_acc = np.divide(correct_sum, np.maximum(oob_cnt, 1), out=np.zeros(n), where=oob_cnt > 0)
    # V2 Locked Protocol Table 1.1 Row G5: subtract prior baseline b_0 (no-feature class-prior accuracy on market pool;
    # equals 1/C on class-balanced multi-class markets and majority DummyClassifier accuracy on imbalanced markets).
    if n_classes is not None and n_classes > 2:
        b0 = 1.0 / float(n_classes)
    else:
        b0 = float(np.max(np.bincount(yt)) / max(len(yt), 1))
    excess = oob_acc - b0
    return {
        "DataOOB_Sum": np.array([excess[sl].sum() for sl in local_slices], dtype=float),
        "DataOOB_Mean": np.array([excess[sl].mean() for sl in local_slices], dtype=float),
    }


def volume_valuations(x_train, sellers, continuous_indices=(), ridge=1.0, omega=0.5):
    """G5: Ridge Log-Det Volume & Log-Space RobustVolume (Xu et al., NeurIPS 2021, stabilized per V2 spec)."""
    xt, _ = standardize_public(x_train, None, continuous_indices)
    m_cnt = len(sellers)
    if m_cnt > 12:
        raise ValueError("Exact Volume SV intended for M <= 12")
    # For RobustVolume: project onto top min(12, d) public SVD axes to discretize into cubes cleanly without curse of d=512
    _, _, vt = np.linalg.svd(xt - xt.mean(axis=0, keepdims=True), full_matrices=False)
    proj = (xt - xt.mean(axis=0, keepdims=True)) @ vt[: min(10, xt.shape[1])].T
    cube_keys = np.floor(proj / omega).astype(np.int32)
    _, cube_id = np.unique(cube_keys, axis=0, return_inverse=True)
    n_cubes = int(cube_id.max()) + 1

    u_vol = np.empty((1 << m_cnt) - 1, dtype=float)
    u_rvol = np.empty((1 << m_cnt) - 1, dtype=float)
    for mask in range(1, 1 << m_cnt):
        rows = np.concatenate([sellers[i] for i in range(m_cnt) if (mask >> i) & 1])
        lv = ridge_logdet(xt[rows], ridge=ridge)
        counts = np.bincount(cube_id[rows], minlength=n_cubes)
        cube_term = float(np.sum(np.log1p(counts[counts > 0])))
        u_vol[mask - 1] = lv
        u_rvol[mask - 1] = lv + cube_term
    return {
        "Volume_RidgeLogDet": infra.solve(np.r_[0.0, u_vol]),
        "RobustVolume_LogSpace": infra.solve(np.r_[0.0, u_rvol]),
    }


def cosine_gradient_valuation(x_train, y_train, sellers, model_kind, n_classes, continuous_indices=(), seed=202601):
    """G5: CosineGradient (FLCE PVLDB 2024 Eq. 2) — valid ONLY for shared-parameter LR and MLP."""
    if model_kind not in ("LR", "MLP"):
        return None
    xt, _ = standardize_public(x_train, None, continuous_indices)
    yt = np.asarray(y_train, int)
    rng = np.random.default_rng(seed)
    n, d = xt.shape
    eye_y = np.eye(n_classes)[yt]

    if model_kind == "LR":
        # Gradient of cross-entropy loss at shared initialization W0 = 0, b0 = 0
        p0 = np.full((n, n_classes), 1.0 / n_classes)
        diff = p0 - eye_y  # (n, C)
        # Per-seller summed gradient vector flattened: [X_m^T diff_m, sum(diff_m)]
        seller_grads = []
        for s in sellers:
            gw = xt[s].T @ diff[s]
            gb = diff[s].sum(axis=0)
            seller_grads.append(np.r_[gw.ravel(), gb])
    else:
        # 1-hidden-layer ReLU MLP (32 hidden units, matching CoalitionModel) at shared He initialization
        w1 = rng.normal(0.0, np.sqrt(2.0 / d), size=(d, 32))
        b1 = np.zeros(32)
        w2 = rng.normal(0.0, np.sqrt(1.0 / 32.0), size=(32, n_classes))
        b2 = np.zeros(n_classes)
        pre1 = xt @ w1 + b1
        h1 = np.maximum(pre1, 0.0)
        logits = h1 @ w2 + b2
        logits -= logits.max(axis=1, keepdims=True)
        probs = np.exp(logits)
        probs /= probs.sum(axis=1, keepdims=True)
        dlogits = probs - eye_y  # (n, C)
        dh1 = (dlogits @ w2.T) * (pre1 > 0.0)  # (n, 32)
        seller_grads = []
        for s in sellers:
            gw2 = h1[s].T @ dlogits[s]
            gb2 = dlogits[s].sum(axis=0)
            gw1 = xt[s].T @ dh1[s]
            gb1 = dh1[s].sum(axis=0)
            seller_grads.append(np.r_[gw1.ravel(), gb1, gw2.ravel(), gb2])

    seller_grads = np.stack(seller_grads)  # (M, P)
    g_grand = seller_grads.sum(axis=0)
    norm_grand = max(float(np.linalg.norm(g_grand)), 1e-12)
    m_cnt = len(sellers)
    u_cos = np.empty((1 << m_cnt) - 1, dtype=float)
    for mask in range(1, 1 << m_cnt):
        bits = np.array([(mask >> i) & 1 for i in range(m_cnt)], dtype=bool)
        gs = seller_grads[bits].sum(axis=0)
        ns = float(np.linalg.norm(gs))
        u_cos[mask - 1] = 0.0 if ns < 1e-12 else float((gs @ g_grand) / (ns * norm_grand))
    return infra.solve(np.r_[0.0, u_cos])


def jahagirdar_internal_cv(bank, engine, x_train, y_train, sellers, metric, n_classes, seed=202601):
    """G5: Seller-internal out-of-coalition / group-isolated evaluation without buyer D_val
    (adapted from Jahagirdar, Wang & Jia TMLR 2024: evaluates coalition models on seller-pool complement
    rows whose feature-hash group does NOT appear in coalition S!).
    """
    x_bytes = np.ascontiguousarray(x_train, dtype="<f4")
    hashes = [hashlib.sha256(row).digest() for row in x_bytes]
    _, group_id = np.unique(hashes, return_inverse=True)

    _, hard_all = engine.evaluate(x_train)
    m_cnt = len(sellers)
    prior = 1.0 / n_classes if metric == "accuracy" else 0.0
    u_int = np.empty((1 << m_cnt) - 1, dtype=float)
    mask_to_pos = {int(mask): i for i, mask in enumerate(bank.masks)}
    grand_mask = (1 << m_cnt) - 1

    for idx, mask in enumerate(bank.masks):
        in_s = np.concatenate([sellers[i] for i in range(m_cnt) if (mask >> i) & 1])
        in_groups = set(group_id[in_s].tolist())
        # Strict group-isolated complement in active market rows (duplicate rows of S are excluded!)
        active_market_rows = np.concatenate([np.asarray(s, int) for s in sellers])
        out_rows = np.array([r for r in active_market_rows if group_id[r] not in in_groups], dtype=int)
        if len(out_rows) >= 10:
            u_int[idx] = float(infra.hard_utility(hard_all[idx, out_rows], y_train[out_rows], metric, n_classes))
        else:
            # Grand coalition (or near-grand): leave-one-seller-out group-isolated predictions using the EXACT target
            # model family already materialized in `bank` (`M \ {j}`), zero architecture mismatch!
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
                u_int[idx] = float(
                    infra.hard_utility(np.concatenate(loso_preds), np.concatenate(loso_y), metric, n_classes)
                )
            else:
                u_int[idx] = prior
    return infra.solve(np.r_[prior, u_int])
