"""Matched dev-only wall-clock benchmark. Cold stores are isolated for each run."""

from dataclasses import asdict
from functools import partial
import json
import importlib.metadata
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from . import (
    GuardedDataset,
    guarded_market,
    MaskProber,
    CompiledCoalitionBank,
    materialize_coalition_bank,
    configure_single_thread_blas,
    probe_hardware,
    hard_utility,
    soft_utility,
    solve,
    cluster_bootstrap,
    PredictionBank,
)
from .baselines import shrinkage_only, unmasked_cv, uncalibrated_mask
from .coalition_bank import fit_one
from .parallel import lpt_parallel_map
from .utilities import confusion, f1
from .cache import CACHE, atomic_file

OUT = CACHE.parent / "exp_infra_benchmark"
_legacy_data = None


def _legacy_init(x, y, sellers, cols, kind):
    global _legacy_data
    _legacy_data = x, y, sellers, cols, kind


def _legacy_fit(mask):
    x, y, sellers, cols, kind = _legacy_data
    rows = np.concatenate([s for i, s in enumerate(sellers) if mask & (1 << i)])
    return fit_one(kind, x[rows], y[rows], cols, 202601)


def timed(fn, *args, **kwargs):
    start = perf_counter()
    out = fn(*args, **kwargs)
    return out, perf_counter() - start


def legacy_predict(models, q, c):
    p = np.zeros((len(models), len(q), c))
    h = np.empty((len(models), len(q)), int)
    for i, m in enumerate(models):
        p[i][:, m.model.classes_] = m.predict_proba(q)
        h[i] = m.predict(q)
    return p, h


def evaluation(p, h, y, masked, batched):
    metric = "binary_f1" if p.shape[-1] == 2 else "accuracy"

    # Four disjoint labeled draws within this one development market.
    def pipeline(p, h, labels, masked):
        hard = hard_utility(h, labels, metric)
        uniform = np.full_like(p[..., 0:1, :, :], 1 / p.shape[-1])
        prior = 0.0 if metric == "binary_f1" else 1 / p.shape[-1]
        base = np.concatenate((np.full((*hard.shape[:-1], 1), prior), hard), axis=-1)
        out = [
            solve(base, m, a, b)
            for m, a, b in [
                ("shapley", 1, 1),
                ("beta", 16, 1),
                ("beta", 1, 16),
                ("banzhaf", 1, 1),
                ("loo", 1, 1),
                ("individual", 1, 1),
                ("leastcore", 1, 1),
            ]
        ]

        def values(u, empty=prior):
            return solve(
                np.concatenate([np.broadcast_to(empty, (*u.shape[:-1], 1)), u], axis=-1)
            )

        out += [
            values(soft_utility(p, labels, soft), soft_utility(uniform, labels, soft))
            for soft in (
                "Raw",
                "Square",
                "Mish",
                "Swish",
                "neg_logloss",
                "neg_brier",
                "auroc",
            )
        ]
        correct = h == labels
        for kind in ("prob", "margin"):

            def calibrate(points):
                return unmasked_cv(
                    points, p, np.arange(h.shape[-1]) % 4, kind, labels=labels
                )

            if metric == "accuracy":
                out.append(values(calibrate(correct)))
            else:
                points = confusion(h, labels, per_point=True)[..., 0, :]
                out.append(
                    values(
                        f1(
                            np.stack(
                                [calibrate(points[..., j]) for j in range(3)], axis=-1
                            )
                        )
                    )
                )
        out += [
            shrinkage_only(out[0]),
            shrinkage_only(out[0], noise_variance=0.0001),
            values(uncalibrated_mask(masked)),
        ]
        return np.stack(out, axis=-2)

    draws = np.arange(len(y)).reshape(4, -1)
    labels = y[draws][:, None, :]
    p = p[:, draws, :].transpose(1, 0, 2, 3)
    h = h[:, draws].transpose(1, 0, 2)
    masked = hard_utility(masked[:, :, draws], y[draws], metric).transpose(2, 0, 1)
    if batched:
        tables = pipeline(p, h, labels, masked)
        samples = cluster_bootstrap(tables[None])
    else:
        tables = np.stack(
            [pipeline(p[i], h[i], labels[i], masked[i]) for i in range(len(draws))]
        )
        rng = np.random.default_rng(202601)
        samples = np.stack(
            [
                tables[rng.integers(len(draws), size=len(draws))].mean(0)
                for _ in range(2000)
            ]
        )
    return tables, samples.mean(0)


def save(report):
    with atomic_file(OUT / "speed_report.json") as f:
        f.write(json.dumps(report, indent=2, allow_nan=False).encode())
    lines = [
        "# MaskVal 开发池测速",
        "",
        "每个市场比较 255 个独立拟合的联盟。两条路径使用相同的卖方、种子和 3,200 行查询。"
        "表内倍数为旧路径墙钟时间除以新路径墙钟时间，小于 1 表示新路径较慢。",
        "",
        f"设备为 {report['hardware']['gpu_devices'] or ['CPU']}，新拟合使用 {report['workers']} 个进程，"
        "对照使用 20 个进程。冷库计时含落盘，热库计时含签名和反序列化。",
        "",
        "| 开发集 | 模型 | 旧拟合 s | 冷拟合 s | 热加载 s | 拟合倍数 | 旧推理 s | 新推理 s | 推理倍数 | 概率最大误差 | 硬预测一致率 | 评测倍数 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in report["results"]:
        lines.append(
            "| {dataset} | {model} | {old_fit:.2f} | {cold_fit:.2f} | {hot_load:.2f} | "
            "{fit_speedup:.2f} | {old_predict:.2f} | {new_predict:.2f} | {predict_speedup:.2f} | "
            "{max_error:.2g} | {agreement:.6f} | {eval_speedup:.2f} |".format(**r)
        )
    lines += [
        "",
        "| 开发集 | 模型 | 旧流水线 s | 新冷流水线 s | 端到端倍数 | 热加载倍数 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for r in report["results"]:
        lines.append(
            "| {dataset} | {model} | {old_total:.2f} | {new_total:.2f} | {total_speedup:.2f} | {hot_speedup:.2f} |".format(
                **r
            )
        )
    if report["complete"]:
        best = max(report["results"], key=lambda r: r["total_speedup"])
        slow = min(report["results"], key=lambda r: r["total_speedup"])
        lines[2:2] = [
            f"冷启动端到端倍数从 {slow['total_speedup']:.2f}（{slow['dataset']} {slow['model']}）"
            f"到 {best['total_speedup']:.2f}（{best['dataset']} {best['model']}）。",
            "",
        ]
    lines += [
        "",
        "两条路径的总耗时均包含同一份数据准备与遮蔽耗时，以及各自的拟合、遮蔽推理、"
        "未遮蔽预测和评测时间。新路径包含冷缓存写盘和首次编译，热启动单独计时。"
        "Adult 使用二元 F1，CIFAR-10 使用准确率。掩码按原始特征尺度填充。",
        "",
        "验证阶段在一个开发市场的四个互斥桶上结算。Bootstrap 重采样 2,000 次，"
        "单市场测速只衡量算子运行成本。JSON 记录各阶段秒数，硬件错误摘要和实验规模。",
    ]
    if "protocol 66" in report["hardware"]["gpu_error"]:
        lines += ["", "Orion 子进程在协议 66 初始化时退出，本表记录 CPU 结果。"]
    lines += [
        "",
        "严格精度模式对 float32 拟合的 LR 和 MLP 保留 sklearn 的原精度运算顺序。"
        '融合浮点路径可通过 `dtype="float32"` 选择。',
    ]
    if report.get("verification"):
        lines += ["", "## 验收范围", "", report["verification"]["summary"]]
    with atomic_file(OUT / "SPEED_BENCHMARK_REPORT.md") as f:
        f.write(("\n".join(lines) + "\n").encode())


def development_workload(name):
    preparing = perf_counter()
    ds = GuardedDataset(name)
    x, y = ds.pool("dev_train_idx")
    v, t = ds.pool("dev_val_idx")
    v, t = v[:200], t[:200]
    sellers, _ = guarded_market(y, 202601, "quantity", dataset=name)
    schema = ds.schema
    cols = schema["continuous_indices"]
    q = np.stack(
        list(
            MaskProber(
                x,
                onehot_groups=schema["onehot_groups"],
                channel_blocks=schema.get("channel_blocks", ()),
            ).views(v, 16)
        )
    )
    common_seconds = perf_counter() - preparing
    return x, y, v, t, sellers, cols, q, common_seconds


def measure_case(name, kind, workers, workload):
    x, y, v, t, sellers, cols, q, common_seconds = workload
    print(f"{name}/{kind} ascending fit", flush=True)
    models, old_fit = timed(
        lpt_parallel_map,
        _legacy_fit,
        range(1, 256),
        workers=20,
        initializer=_legacy_init,
        initargs=(x, y, sellers, cols, kind),
    )
    print(f"{name}/{kind} LPT fit", flush=True)
    with TemporaryDirectory(dir=CACHE) as root:
        fit = partial(
            materialize_coalition_bank,
            x,
            y,
            sellers,
            kind,
            continuous_indices=cols,
            workers=workers,
            cache_dir=root,
        )
        bank, cold_fit = timed(fit)
        del bank
        bank, hot_load = timed(fit)
        assert bank.cache_hit
        (p0, h0), old_predict = timed(
            legacy_predict, models, q.reshape(-1, x.shape[1]), bank.n_classes
        )
        (v0, y0), old_unmasked = timed(legacy_predict, models, v, bank.n_classes)
        del models

        def compiled():
            engine = CompiledCoalitionBank(bank, workers=min(workers, 20))
            return engine, engine.evaluate(q)

        (engine, (p, h)), new_predict = timed(compiled)
        error = float(np.max(abs(p - p0)))
        agreement = float(np.mean(h == h0))
        preds, new_unmasked = timed(
            PredictionBank(root).get, engine, v, "dev_val_first200"
        )
        args = preds["proba"], preds["hard_pred"], t, h.reshape(255, 16, 200)
        legacy, old_eval = timed(evaluation, v0, y0, t, h0.reshape(255, 16, 200), False)
        modern, new_eval = timed(evaluation, *args, True)
        for before, after in zip(legacy, modern):
            np.testing.assert_allclose(before, after, atol=1e-9)
        row = dict(
            dataset=name,
            model=kind,
            old_fit=old_fit,
            cold_fit=cold_fit,
            hot_load=hot_load,
            fit_speedup=old_fit / cold_fit,
            hot_speedup=old_fit / hot_load,
            old_predict=old_predict,
            new_predict=new_predict,
            predict_speedup=old_predict / new_predict,
            max_error=error,
            agreement=agreement,
            old_eval=old_eval,
            new_eval=new_eval,
            eval_speedup=old_eval / new_eval,
        )
        row["old_unmasked"] = old_unmasked
        row["new_unmasked"] = new_unmasked
        row["common_seconds"] = common_seconds
        row["old_total"] = (
            common_seconds + old_fit + old_predict + old_unmasked + old_eval
        )
        row["new_total"] = (
            common_seconds + cold_fit + new_predict + new_unmasked + new_eval
        )
        row["total_speedup"] = row["old_total"] / row["new_total"]
        gpu_fp32 = any(d != "cpu" for d in engine.dispatcher.devices) and kind in (
            "LR",
            "MLP",
        )
        tol = 1e-5 if gpu_fp32 else (1e-6 if kind in ("SVM", "GBDT") else 1e-10)
        if error >= tol or agreement != 1:
            raise ArithmeticError(f"Forward parity failed: {row}")
        return row


def run():
    configure_single_thread_blas()
    hw = probe_hardware()
    workers = hw.physical_cores
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    report = dict(
        hardware=asdict(hw),
        workers=workers,
        seed=202601,
        mode="dev",
        market_kind="quantity",
        sellers=8,
        per_seller=300,
        views=16,
        validation_rows=200,
        contracts={"adult": "binary_f1", "cifar10": "accuracy"},
        mask_rate=0.15,
        bootstrap=2000,
        results=[],
        complete=False,
    )
    report["versions"] = {
        p: importlib.metadata.version(p)
        for p in ("numpy", "scipy", "scikit-learn", "torch")
    }
    # Both timed fit paths use an already-imported multiprocessing runtime.
    lpt_parallel_map(abs, [-1, -2], workers=2)
    save(report)
    for name in ("adult", "cifar10"):
        workload = development_workload(name)
        for kind in ("LR", "MLP", "SVM", "GBDT"):
            row = measure_case(name, kind, workers, workload)
            report["results"].append(row)
            save(report)
            print(row, flush=True)
    report["complete"] = True
    save(report)
