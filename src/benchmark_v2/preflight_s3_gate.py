"""Exact paired half-reference games. No validation/test pool data access."""

import argparse
import csv
import fcntl
import hashlib
import platform
import sklearn
import scipy
import itertools
import json
import math
import multiprocessing as mp
import os
import warnings
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from .loader import Dataset, DATASETS, PROJECT, ROOT
from .market_synth import CoalitionModel, market

DOC = PROJECT / "current/docs/audit_dataset_eval_20261201"
CSV = DOC / "preflight_s3_results.csv"
MODELS = ("LR", "GBDT", "MLP", "SVM")
MARKETS = ("quantity", "label")
SEEDS = (202691, 202692)
STATE = {}


def utility(y, p, c, metric):
    if metric == "accuracy":
        return np.mean(y == p)
    cm = np.bincount(y * c + p, minlength=c * c).reshape(c, c)
    denom = cm.sum(0) + cm.sum(1)
    f1 = np.divide(2 * cm.diagonal(), denom, out=np.zeros(c), where=denom > 0)
    return f1[1] if metric == "binary_f1" else f1.mean()


def evaluate(mask):
    s = STATE
    idx = np.concatenate(
        [seller for j, seller in enumerate(s["sellers"]) if mask & (1 << j)]
    )
    with warnings.catch_warnings(record=True) as logs:
        warnings.simplefilter("always", ConvergenceWarning)
        model = CoalitionModel(
            s["model"], s["continuous"], s["seed"], calibrate_svm=False
        ).fit(s["x"][idx], s["y"][idx])
        p = model.predict(s["ref"])
    values = [
        [
            utility(y, part, s["c"], metric)
            for y, part in zip(s["targets"], np.split(p, [s["half"]]))
        ]
        for metric in s["metrics"]
    ]
    return (
        mask,
        values,
        int(any(issubclass(w.category, ConvergenceWarning) for w in logs)),
        int(len(model.model.classes_) == 1),
    )


def exact_sv(v):
    phi = np.zeros((8, 2))
    for j in range(8):
        for half in (0, 1):
            phi[j, half] = math.fsum(
                (v[s | (1 << j), half] - v[s, half]) / (8 * math.comb(7, s.bit_count()))
                for s in range(256)
                if not s & (1 << j)
            )
    np.testing.assert_allclose(phi.sum(0), v[-1] - v[0], atol=1e-12)
    return phi


def measure(d, kind, seed, model, workers):
    x, y = d.pool("train_pool_idx")
    a, ya = d.pool("ref_A_idx")
    b, yb = d.pool("ref_B_idx")
    sellers, quantiles = market(y, seed, kind)
    c = len(d.schema["class_counts"])
    metrics = d.schema["metrics"]
    STATE.update(
        x=x,
        y=y,
        sellers=sellers,
        model=model,
        continuous=d.schema["continuous_indices"],
        seed=seed,
        ref=np.concatenate([a, b]),
        targets=(ya, yb),
        half=len(a),
        c=c,
        metrics=metrics,
    )
    v = np.empty((len(metrics), 256, 2))
    for k, metric in enumerate(metrics):
        v[k, 0, :] = 1 / c if metric == "accuracy" else 0.0
    limits = single = 0
    with threadpool_limits(limits=1), mp.get_context("fork").Pool(workers) as pool:
        for mask, values, lim, one in pool.imap_unordered(evaluate, range(1, 256)):
            v[:, mask, :] = values
            limits += lim
            single += one
    for metric, game in zip(metrics, v):
        phi = exact_sv(game)
        constant = np.any(np.ptp(phi, axis=0) == 0)
        r, rho = (
            (float("nan"),) * 2
            if constant
            else (pearsonr(*phi.T).statistic, spearmanr(*phi.T).statistic)
        )
        yield dict(
            dataset=d.schema["dataset"],
            model=model,
            market=kind,
            seed=seed,
            metric=metric,
            pearson_r=r,
            spearman_rho=rho,
            degenerate=int(constant),
            models_evaluated=255,
            convergence_warnings=limits,
            single_class_coalitions=single,
            ref_A=len(a),
            ref_B=len(b),
            seller_sizes=json.dumps(list(map(len, sellers))),
            size_quantiles=json.dumps(quantiles.tolist()),
            sv_A=json.dumps(phi[:, 0].tolist()),
            sv_B=json.dumps(phi[:, 1].tolist()),
        )


def signature(d):
    digest = hashlib.sha256()
    for key in ("train_pool_idx", "ref_A_idx", "ref_B_idx"):
        rows = d.indices(key)
        for value in (rows, d.X[rows], d.y[rows]):
            digest.update(np.ascontiguousarray(value).tobytes())
    for filename in ("market_synth.py", "preflight_s3_gate.py"):
        digest.update(Path(__file__).with_name(filename).read_bytes())
    digest.update(
        json.dumps(
            [
                d.schema["continuous_indices"],
                d.schema["metrics"],
                d.schema["class_counts"],
                platform.python_version(),
                np.__version__,
                sklearn.__version__,
                scipy.__version__,
            ]
        ).encode()
    )
    return digest.hexdigest()


def run(names, workers, refresh=()):
    # A directory lock survives atomic replacement of the CSV and creates no lock file.
    fd = os.open(DOC, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        _run(names, workers, refresh)
    finally:
        os.close(fd)


def _run(names, workers, refresh):
    import pandas as pd

    rows = pd.read_csv(CSV).to_dict("records") if CSV.exists() else []

    for name in names:
        d = Dataset(name)
        sig = signature(d)
        done = {}
        for r in rows:
            if r.get("signature") == sig:
                key = (r["dataset"], r["market"], r["seed"], r["model"])
                done.setdefault(key, []).append(r["metric"])
        for kind, seed, model in itertools.product(MARKETS, SEEDS, MODELS):
            if (
                sorted(done.get((name, kind, seed, model), []))
                == sorted(d.schema["metrics"])
                and model not in refresh
            ):
                continue
            new = list(measure(d, kind, seed, model, workers))
            for row in new:
                row["signature"] = sig
            rows = [
                r
                for r in rows
                if (r["dataset"], r["market"], r["seed"], r["model"])
                != (name, kind, seed, model)
            ]
            rows.extend(new)
            tmp = ROOT / ".preflight_s3_results.part"
            with tmp.open("w") as f:
                writer = csv.DictWriter(f, fieldnames=list(new[0]))
                writer.writeheader()
                writer.writerows(rows)
            os.replace(tmp, CSV)
            print(name, kind, seed, model, flush=True)
    write_report(rows)


def write_report(rows):
    import pandas as pd

    t = pd.DataFrame(rows)
    lines = [
        "# Pre-Flight S3 双半折信度体检",
        "",
        f"已记录 {len(t)} / 128 个指标单元。每个市场使用同一组 255 个非空联盟模型在两半参考集上评分。AG News 的两项合同共享预测。",
        "",
        "表中按数据集、模型和指标汇总两个市场类型、两个种子。均值剔除常量向量（CSV 记 NaN），退化率以全部单元为分母。严格以两项均值均大于 0.90 为达标。",
        "",
        "| 数据集 | 模型 | 指标 | 单元 | Pearson 均值 | Spearman 均值 | 退化率 | 达标 |",
        "|---|---|---|---:|---:|---:|---:|---|",
    ]
    for (name, model, metric), g in t.groupby(["dataset", "model", "metric"]):
        r, rho = g.pearson_r.mean(), g.spearman_rho.mean()
        ok = len(g) == 4 and g.degenerate.sum() == 0 and min(r, rho) > 0.9
        lines.append(
            f"| {name} | {model} | {metric} | {len(g)} | {r:.4f} | {rho:.4f} | {g.degenerate.mean():.1%} | {'是' if ok else '否'} |"
        )
    lines += [
        "",
        "种子为 202691、202692。每次从训练池均匀无放回抽取 2,400 行，按 Dirichlet(0.5) 分配至 8 个卖方，下限 30 行。准确率的空联盟效用为 1/C，F1 为零。CSV 保留两侧完整卖方 SV、样本数、收敛警告和单类联盟数。",
    ]
    unique = t.drop_duplicates(["dataset", "market", "seed", "model"])
    missing = sorted(set(DATASETS) - set(t.dataset))
    weak = t[(t.pearson_r <= 0.90) | (t.spearman_rho <= 0.90)]
    lines.extend(
        [
            "",
            f"实际覆盖 {len(unique)} / 112 张联盟表、{len(unique) * 255:,} 次非空联盟评估。常量向量 {int(t.degenerate.sum())} / {len(t)}，单类联盟 {int(unique.single_class_coalitions.sum())} 个，收敛警告 {int(unique.convergence_warnings.sum())} 次。",
        ]
    )
    if missing:
        lines.append("尚缺 " + "、".join(missing) + "。全基准准入和 B6 替补判定待定。")
    lines.extend(
        [
            "",
            "### 单个市场低于或等于门槛的实测值",
            "",
            "| 数据集 | 模型 | 市场 | 种子 | 指标 | Pearson | Spearman |",
            "|---|---|---|---:|---|---:|---:|",
        ]
    )
    for r in weak.itertuples():
        lines.append(
            f"| {r.dataset} | {r.model} | {r.market} | {r.seed} | {r.metric} | {r.pearson_r:.4f} | {r.spearman_rho:.4f} |"
        )
    lines.extend(
        [
            "",
            "### 模型和运行口径",
            "",
            "LR 使用 L2 正则与 LBFGS（上限 400 次）。SVM 使用 RBF 核，C=1，gamma 取联盟内 scale，仅取硬预测。GBDT 使用 60 轮深度 2 的树，学习率 0.12，每轮抽取 85% 训练行。MLP 使用 32 个 ReLU 隐单元、Adam、学习率 0.003，按训练损失连续 12 轮改善不足 0.0005 停止。初次运行触发 MLP 迭代上限，统一将上限从 300 提高至 3,000 后重新拟合并替换其结果。",
            "",
            f"Python {platform.python_version()}，NumPy {np.__version__}，SciPy {scipy.__version__}，scikit-learn {sklearn.__version__}。每个任务处理一个非空掩码，使用同一个模型预测两半参考集。参考样本和训练样本、两个参考半折分别按组隔离。",
        ]
    )
    (DOC / "preflight_s3_report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("names", nargs="*", default=list(DATASETS))
    p.add_argument("--workers", type=int, default=20)
    p.add_argument("--refresh", nargs="+", choices=MODELS, default=[])
    args = p.parse_args()
    run(args.names, args.workers, args.refresh)
