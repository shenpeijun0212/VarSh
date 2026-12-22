"""Development-only V2 pilot. Each completed bank is checkpointed to four reports."""

import argparse
import csv
import json
from collections import defaultdict
from dataclasses import asdict
from io import StringIO
from itertools import combinations, product
from pathlib import Path
from time import perf_counter

import exp_infra as infra
import numpy as np
from exp_infra import metrics_v2 as m
from exp_infra.access_guard import DEFAULT_LOG
from exp_infra.cache import atomic_file

from .estimators import (
    OTHER_ESTIMANDS,
    estimate,
    jack_residuals,
    jackknife,
    utility_table,
)
from .fast_predict import cached_hard, unmasked
from .masks import VARIANTS, fit_distance_spec, make_views, point_scores
from .splits import balanced_folds, build_dev_buckets, split_dev_ref


def packed_queries(train, x, labels, spec, buckets):
    batches, slices = [], []
    offset = 0
    for bucket_id, bucket in enumerate(buckets):
        for ids in bucket.values():
            views, anchor, weights = make_views(
                train, x[ids], labels[ids], spec, bucket_id
            )
            active = weights > 0
            start = offset
            for i, view in enumerate(views):
                rows = view[active] if i else view.reshape(-1, x.shape[-1])
                batches.append(rows)
                offset += len(rows)
            slices.append((bucket_id, ids, anchor, weights, slice(start, offset)))
    return np.concatenate(batches), slices


def unpack(hard, masked, weights):
    k, n = weights.shape
    marginal = masked[:, : k * n].reshape(len(hard), k, n).transpose(1, 0, 2)
    result = [marginal]
    active = weights > 0
    for part in np.split(masked[:, k * n :], len(VARIANTS) - 1, axis=1):
        h = np.broadcast_to(hard[:, None], (len(hard), k, n)).copy()
        h[:, active] = part
        result.append(h.transpose(1, 0, 2))
    return result


def contrasts(phi):
    i, j = np.triu_indices(phi.shape[-1], 1)
    return phi[..., i] - phi[..., j]


def reference(hard, y, folds, metric, classes):
    prior = 1 / classes if metric == "accuracy" else 0.0

    def game(idx):
        return utility_table(
            infra.hard_utility(hard[:, idx], y[idx], metric, classes), prior
        )

    full = infra.solve(game(slice(None)))
    ua, ub = map(game, folds)
    a, b = infra.solve(ua), infra.solve(ub)
    se = []
    for idx in folds:
        points = point_scores(hard[:, idx], y[idx], metric, classes)
        jack = jackknife(points, balanced_folds(y[idx], 10), metric, prior)
        se.append(np.linalg.norm(jack_residuals(contrasts(jack)), axis=0))
    return {
        "phi_ref": full,
        "phi_a": a,
        "phi_b": b,
        "u_a": ua,
        "u_b": ub,
        "se_a": se[0],
        "se_b": se[1],
        "pcc": m.pcc(a, b),
        "spearman": m.spearman(a, b),
    }


def finite_mean(values):
    values = np.asarray(values, float)
    valid = np.isfinite(values)
    return float(values[valid].mean()) if valid.any() else None


def score_draws(draws, ref, same):
    scores = m.fidelity(draws, ref["phi_ref"])
    per_draw = {k: v for k, v in scores.items() if np.ndim(v)}
    if not same:
        for k in ("mae", "centered_rmse", "mean_shift_bias2", "centered_mse", "mse"):
            per_draw.pop(k)
    decisions = []
    for phi in draws:
        costs = m.procurement(phi, ref["phi_a"], 4, ref["u_a"], ref["u_b"])
        drops = m.wmd(phi, ref["u_b"])
        decisions.append(dict(**costs, wmd=drops["full"], wmd_half=drops["half"]))
    per_draw.update({k: [v[k] for v in decisions] for k in decisions[0]})
    row = {k: finite_mean(v) for k, v in per_draw.items()}
    row.update(m.median_cv_v2(draws), degeneracy_rate=scores["degeneracy_rate"])
    if not same:
        row.update(
            mae=None,
            centered_rmse=None,
            mean_shift_bias2=None,
            centered_mse=None,
            mse=None,
        )
    return row, per_draw


def evaluate_bank(
    dataset,
    kind,
    seed,
    model,
    train,
    ytrain,
    x,
    y,
    xr,
    yr,
    schema,
    buckets,
    halves,
    spec,
    sellers,
    out,
):
    start = perf_counter()
    bank = infra.materialize_coalition_bank(
        train,
        ytrain,
        sellers,
        model,
        continuous_indices=schema["continuous_indices"],
        seed=seed,
    )
    materialize = perf_counter() - start
    start = perf_counter()
    engine = infra.CompiledCoalitionBank(bank, device="auto", workers=24)
    p, h = unmasked(engine, x, "dev_val")
    _, hr = unmasked(engine, xr, "dev_ref")
    unmasked_seconds = perf_counter() - start
    start = perf_counter()
    queries, slices = packed_queries(train, x, y, spec, buckets)
    generation = perf_counter() - start
    start = perf_counter()
    masked = cached_hard(bank, engine, queries, out / "masked_cache")
    prediction = perf_counter() - start
    del queries
    costs = {
        "cache_hit": bank.cache_hit,
        "materialize_seconds": materialize,
        "cold_materialize_seconds": None if bank.cache_hit else materialize,
        "hot_materialize_seconds": materialize if bank.cache_hit else None,
        "unmasked_seconds": unmasked_seconds,
        "mask_generation_seconds": generation,
        "masked_prediction_seconds": prediction,
        "calibration_seconds": 0.0,
    }
    metrics = ["binary_f1", "accuracy"] if dataset == "adult" else ["accuracy"]
    if dataset == "cifar10" and kind == "label":
        metrics.append("macro_f1")
    rows, refs = [], {}
    for metric in metrics:
        ref = refs[metric] = reference(hr, yr, halves, metric, bank.n_classes)
        draws, lambdas, eff = defaultdict(list), defaultdict(list), defaultdict(list)
        for _, idx, anchor, weights, block in slices:
            hard = h[:, idx]
            views = unpack(hard, masked[:, block], weights)
            start = perf_counter()
            values, lam = estimate(
                hard, p[:, idx], views, anchor, weights, y[idx], metric, bank.n_classes
            )
            costs["calibration_seconds"] += perf_counter() - start
            n = len(idx)
            for name, phi in values.items():
                draws[n, name].append(phi)
            for name, value in lam.items():
                lambdas[n, name].append(value)
            eff[n].append(np.count_nonzero(weights) / n)
        for (n, name), phi in draws.items():
            same = name not in OTHER_ESTIMANDS
            stats, per_draw = score_draws(np.stack(phi), ref, same)
            k = (
                5
                if name == VARIANTS[0]
                else finite_mean(eff[n])
                if (
                    name in VARIANTS[1:]
                    or name in ("MaskVal_EB_Cal", "MaskStruct_EB_Cal", "MaskGent15_EB_Cal")
                )
                else 0
            )
            rows.append(
                dict(
                    dataset=dataset,
                    kind=kind,
                    seed=seed,
                    model=model,
                    metric=metric,
                    budget=n,
                    method=name,
                    same_estimand=same,
                    **stats,
                    k_eff=k,
                    lam=finite_mean(lambdas[n, name]),
                    phi_draws=phi,
                    draw_metrics=per_draw,
                )
            )
    return {
        "dataset": dataset,
        "kind": kind,
        "seed": seed,
        "model": model,
        "costs": costs,
        "references": refs,
        "rows": rows,
        "bucket_class_counts": [
            {
                n: np.bincount(y[idx], minlength=bank.n_classes)
                for n, idx in bucket.items()
            }
            for bucket in buckets
        ],
    }


def reversals(banks):
    records = []
    for a, b in combinations(banks, 2):
        if any(a[k] != b[k] for k in ("dataset", "kind", "seed")):
            continue
        other = {(r["method"], r["budget"], r["metric"]): r for r in b["rows"]}
        for row in a["rows"]:
            metric = row["metric"]
            refs = [bank["references"][metric] for bank in (a, b)]

            def pair(key, refs=refs):
                return np.stack([ref[key] for ref in refs])

            right = other[row["method"], row["budget"], metric]
            results = [
                m.reversal_recovery(
                    contrasts(pair("phi_a")),
                    contrasts(pair("phi_b")),
                    pair("se_a"),
                    pair("se_b"),
                    contrasts(np.stack(draw)),
                )
                for draw in zip(row["phi_draws"], right["phi_draws"], strict=True)
            ]
            records.append(
                {
                    "dataset": a["dataset"],
                    "kind": a["kind"],
                    "seed": a["seed"],
                    "models": [a["model"], b["model"]],
                    "metric": metric,
                    "budget": row["budget"],
                    "method": row["method"],
                    "screened": results[0]["screened"],
                    "confirmed": results[0]["confirmed"],
                    "recovery": finite_mean([r["recovery"] for r in results]),
                }
            )
    return records


STATS = (
    "pcc",
    "spearman",
    "mae",
    "centered_rmse",
    "mean_shift_bias2",
    "median_cv",
    "mean_draw_rho",
    "regret",
    "delta_u",
    "overlap",
    "wmd",
    "wmd_half",
    "degeneracy_rate",
    "lam",
    "k_eff",
)


def summaries(rows, extra=()):
    keys = ("dataset", "metric", "budget", "method", *extra)
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    result = []
    for group, items in groups.items():
        by_market = defaultdict(list)
        for row in items:
            by_market[row["kind"], row["seed"]].append(row)
        averages = {
            k: finite_mean(
                [finite_mean([r[k] for r in market]) for market in by_market.values()]
            )
            for k in STATS
        }
        result.append(
            dict(
                zip(keys, group),
                banks=len(items),
                markets=len(by_market),
                independent_seeds=len({r["seed"] for r in items}),
                **averages,
            )
        )
    return result


def comparisons(rows):
    """Average repeated architectures and skew settings within each independent seed."""
    groups = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        if row["metric"] == ("binary_f1" if row["dataset"] == "adult" else "accuracy"):
            group = groups[row["dataset"], row["budget"]]
            group[row["method"]][row["seed"], row["kind"], row["model"]] = row
    records = []
    for (dataset, n), methods in groups.items():
        family = []
        for method, base in product(
            ("MaskVal_EB_Cal", "MaskStruct_EB_Cal", "MaskGent15_EB_Cal", *VARIANTS[:1], *VARIANTS[2:]),
            ("Vanilla_Hard", "Unmasked_Prob_CV", "Unmasked_Margin_CV", "Prob_EB_Cal"),
        ):
            by_seed = defaultdict(list)
            fields = (
                "pcc",
                "spearman",
                "mae",
                "centered_rmse",
                "mean_shift_bias2",
                "regret",
                "wmd",
            )
            for key, a in methods[method].items():
                b = methods[base][key]
                by_seed[key[0]].append(
                    np.stack(
                        [
                            np.subtract(a["draw_metrics"][k], b["draw_metrics"][k])
                            for k in fields
                        ],
                        -1,
                    )
                )
            diff = np.stack([np.mean(v, axis=0) for v in by_seed.values()])
            boot = m.cluster_bootstrap(diff, B=2000)
            for j, field in enumerate(fields):
                d = diff[..., j]
                tests = m.paired_tests(d)
                lo, hi = np.quantile(boot[:, j], [0.025, 0.975])
                family.append(
                    dict(
                        dataset=dataset,
                        budget=n,
                        primary=n == 100,
                        metric=field,
                        method=method,
                        comparator=base,
                        seeds=len(diff),
                        difference=d.mean(),
                        ci_low=lo,
                        ci_high=hi,
                        **tests,
                    )
                )
        for field in fields:
            items = [
                r
                for r in family
                if r["metric"] == field and np.isfinite(r["sign_flip"])
            ]
            for key in ("sign_flip", "wilcoxon"):
                for r, adjusted in zip(items, m.holm([r[key] for r in items])):
                    r[key + "_holm"] = adjusted
        records.extend(family)
    return records


def clean(value):
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, (tuple, list)):
        return [clean(v) for v in value]
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def csv_text(rows):
    stream = StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def report(banks, summaries_by_dataset, families, rev, tests):
    def cell(x):
        if x is None or (
            isinstance(x, (float, np.floating, np.ndarray)) and not np.isfinite(x)
        ):
            return "—"
        return f"{x:.4f}" if isinstance(x, (float, np.floating, np.ndarray)) else str(x)

    lines = [
        "# 开发池遮蔽评测",
        "",
        f"已完成 {len(banks)} 个联盟模型银行。每个预算使用 8 个互斥桶，主终点为 100 行。",
        "",
        "## 独立参考半折信度",
        "",
    ]

    def table(headers, rows):
        lines.extend(["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)])
        lines.extend("| " + " | ".join(map(cell, row)) + " |" for row in rows)
        lines.append("")

    table(
        ["数据集", "偏斜", "种子", "模型", "合同", "Pearson", "Spearman"],
        [
            (b["dataset"], b["kind"], b["seed"], b["model"], k, r["pcc"], r["spearman"])
            for b in banks
            for k, r in b["references"].items()
        ],
    )
    lines.extend(
        [
            "## 主合同下的基准、遮蔽与锚定校准",
            "",
            "每个桶先与全参考估值比较，再在市场内取均值。采购组合在 A 折选择，在 B 折结算。",
            "",
        ]
    )

    def primary(r):
        return r["metric"] == ("binary_f1" if r["dataset"] == "adult" else "accuracy")

    table(
        [
            "数据集",
            "预算",
            "方法",
            "Pearson ↑",
            "Spearman ↑",
            "MAE ↓",
            "中心 RMSE ↓",
            "中位 CV ↓",
            "采购买方遗憾 ↓",
            "WMD ↑",
            "平均 λ",
        ],
        [
            [
                r[k]
                for k in (
                    "dataset",
                    "budget",
                    "method",
                    "pcc",
                    "spearman",
                    "mae",
                    "centered_rmse",
                    "median_cv",
                    "regret",
                    "wmd",
                    "lam",
                )
            ]
            for r in summaries_by_dataset
            if primary(r)
        ],
    )
    lines.extend(
        [
            "## 模型家族与跨架构反转",
            "",
            "表中展示主终点。反转先通过两个参考半折的标准误筛选，再计算各桶的恢复率。",
            "",
        ]
    )
    table(
        ["数据集", "模型", "方法", "Spearman", "中心 RMSE", "中位 CV"],
        [
            [
                r[k]
                for k in (
                    "dataset",
                    "model",
                    "method",
                    "spearman",
                    "centered_rmse",
                    "median_cv",
                )
            ]
            for r in families
            if primary(r) and r["budget"] == 100
        ],
    )
    table(
        ["数据集", "偏斜", "种子", "模型对", "筛选", "确认", "硬估值恢复率"],
        [
            (
                r["dataset"],
                r["kind"],
                r["seed"],
                "/".join(r["models"]),
                r["screened"],
                r["confirmed"],
                r["recovery"],
            )
            for r in rev
            if primary(r) and r["method"] == "Vanilla_Hard" and r["budget"] == 100
        ],
    )
    primary_tests = [
        r for r in tests if r["primary"] and r["metric"] == "centered_rmse"
    ]
    if primary_tests:
        lines.extend(
            [
                "## 100 行主终点配对差异",
                "",
                "差值为遮蔽方法减对照方法的中心 RMSE。负值表示遮蔽方法误差较小。",
                "",
            ]
        )
        table(
            [
                "数据集",
                "方法",
                "对照",
                "差值",
                "95% 下限",
                "95% 上限",
                "Holm 校正置换 p",
            ],
            [
                [
                    r.get(k)
                    for k in (
                        "dataset",
                        "method",
                        "comparator",
                        "difference",
                        "ci_low",
                        "ci_high",
                        "sign_flip_holm",
                    )
                ]
                for r in primary_tests
            ],
        )
    lines.extend(["## 每个银行的耗时（秒）", ""])
    table(
        [
            "数据集",
            "偏斜",
            "种子",
            "模型",
            "冷物化",
            "热加载",
            "未遮蔽推理及缓存",
            "遮蔽生成",
            "遮蔽推理及缓存",
            "估值与校准",
        ],
        [
            [b[k] for k in ("dataset", "kind", "seed", "model")]
            + [
                b["costs"][k]
                for k in (
                    "cold_materialize_seconds",
                    "hot_materialize_seconds",
                    "unmasked_seconds",
                    "mask_generation_seconds",
                    "masked_prediction_seconds",
                    "calibration_seconds",
                )
            ]
            for b in banks
        ],
    )
    lines.append(
        "results.json 收录逐桶估值、实际类配额、按偏斜拆表及配对检验。检验以种子为单位，置信区间使用 2000 次市场与桶双层重采样。"
    )
    if any(b["dataset"] == "adult" for b in banks):
        lines.append(
            "adult 的 1600 行开发验证集含 383 个正例。200 行档有七桶各含 48 个正例，一桶含 47 个。"
        )
    if len({b["seed"] for b in banks}) == 1:
        lines.append("本次仅覆盖一个独立种子，区间只反映该市场内的桶间波动。")
    return "\n".join(lines) + "\n"


def checkpoint(out, banks, plan):
    rows = [r for bank in banks for r in bank["rows"]]
    summary = summaries(rows)
    families = summaries(rows, ("model",))
    rev = reversals(banks)
    payload = {
        "execution": asdict(plan),
        "banks": banks,
        "summary_by_dataset_budget": summary,
        "summary_by_model": families,
        "summary_by_kind": summaries(rows, ("kind",)),
        "reversal_recovery": rev,
        "comparisons": comparisons(rows),
    }
    flat = [
        {k: v for k, v in r.items() if k not in ("draw_metrics", "phi_draws")}
        | b["costs"]
        for b in banks
        for r in b["rows"]
    ]
    for name, content in (
        (
            "results.json",
            json.dumps(clean(payload), allow_nan=False, ensure_ascii=False),
        ),
        ("market_metrics.csv", csv_text(clean(flat))),
        ("summary_by_dataset_budget.csv", csv_text(clean(summary))),
        (
            "DEV_PILOT_REPORT.md",
            report(banks, summary, families, rev, payload["comparisons"]),
        ),
    ):
        with atomic_file(out / name) as f:
            f.write(content.encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag, choices in (
        ("datasets", ["adult", "cifar10"]),
        ("kinds", ["quantity", "label"]),
        ("seeds", list(range(202601, 202604))),
        ("models", ["LR", "MLP", "GBDT", "SVM"]),
        ("budgets", [50, 100, 200]),
    ):
        parser.add_argument(
            "--" + flag,
            nargs="+",
            choices=choices,
            default=choices,
            type=type(choices[0]),
        )
    parser.add_argument(
        "--out", type=Path, default=Path("results/dev_pilot_20261201")
    )
    args = parser.parse_args()
    if DEFAULT_LOG.exists():
        raise RuntimeError("Blind access audit log exists before dev run")
    infra.configure_single_thread_blas()
    infra.probe_hardware()
    plan = infra.resolve_execution_plan("auto")
    args.out.mkdir(parents=True, exist_ok=True)
    banks = []
    for dataset in dict.fromkeys(args.datasets):
        data = infra.GuardedDataset(dataset, mode="dev")
        train, ytrain = data.pool("dev_train_idx")
        x, y = data.pool("dev_val_idx")
        xr, yr = data.pool("dev_ref_idx")
        spec = fit_distance_spec(train, data.schema)
        buckets = build_dev_buckets(y, budgets=args.budgets)
        halves = split_dev_ref(yr)
        for kind, seed in product(dict.fromkeys(args.kinds), dict.fromkeys(args.seeds)):
            sellers, _ = infra.guarded_market(
                ytrain, seed, kind, mode="dev", dataset=dataset
            )
            for model in dict.fromkeys(args.models):
                print(dataset, kind, seed, model, flush=True)
                banks.append(
                    evaluate_bank(
                        dataset,
                        kind,
                        seed,
                        model,
                        train,
                        ytrain,
                        x,
                        y,
                        xr,
                        yr,
                        data.schema,
                        buckets,
                        halves,
                        spec,
                        sellers,
                        args.out,
                    )
                )
                checkpoint(args.out, banks, plan)
    if DEFAULT_LOG.exists():
        raise RuntimeError("Blind access audit log exists after dev run")


if __name__ == "__main__":
    main()
