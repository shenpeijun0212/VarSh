"""Seal the actual inventory. Incomplete inventories are explicitly marked."""

import fcntl
import json
import os
from pathlib import Path
import platform

import numpy as np
import pandas as pd
import scipy
import sklearn

from .loader import DATASETS, PROJECT, ROOT, SCENARIOS, Dataset, sha256
from .preflight_s3_gate import CSV, DOC, MARKETS, MODELS, SEEDS, signature


def seal():
    fd = os.open(DOC, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        _seal()
    finally:
        os.close(fd)


def _seal():
    source = Path(__file__).parent
    entry = {}
    for name in DATASETS:
        path = ROOT / name
        official = path / "schema.json"
        pending = path / "pending_schema.json"
        s = json.loads((official if official.exists() else pending).read_text())
        ready = (
            official.exists()
            and (path / "features.npy").exists()
            and s["representation_ready"]
        )
        if ready:
            x = np.load(path / "features.npy", mmap_mode="r")
            if list(x.shape) != s["shape"] or str(x.dtype) != "float32":
                raise ValueError(f"Feature header mismatch in {name}")
        entry[name] = dict(
            status="ready" if ready else "pending_features",
            schema=(official if ready else pending).name,
            class_counts=s["class_counts"],
            groups=s["group_count"],
            shape=s["shape"],
            sources=s["source_sha256"],
            metrics=s["metrics"],
        )
        if not ready:
            entry[name]["reason"] = "Full feature extraction pending"
    table = pd.read_csv(CSV)
    for name, group in table.groupby("dataset"):
        if not (group.signature == signature(Dataset(name))).all():
            raise ValueError(f"{name}: S3 rows require recalculation")
    keys = ["dataset", "model", "market", "seed", "metric"]
    actual = set(table[keys].itertuples(index=False, name=None))
    expected = {
        (n, m, k, s, metric)
        for n in DATASETS
        for m in MODELS
        for k in MARKETS
        for s in SEEDS
        for metric in entry[n]["metrics"]
    }
    fixtures = [
        ROOT / "dev_stress_sandbox" / n / f"{s}.npz"
        for n in SCENARIOS
        for s in range(202601, 202604)
    ]
    complete = (
        all(e["status"] == "ready" for e in entry.values())
        and table.convergence_warnings.eq(0).all()
        and table.models_evaluated.eq(255).all()
        and actual == expected
        and len(actual) == len(table)
        and all(p.exists() for p in fixtures)
    )
    sources = [
        *source.glob("*.py"),
        PROJECT / "current/tests/test_benchmark_v2.py",
        *sorted((PROJECT / "data/raw/credit_card_default").glob("*.whl")),
        CSV,
        DOC / "preflight_s3_report.md",
        PROJECT / "current/docs/dataset_and_eval_design_20261201.md",
    ]
    info = dict(
        status="complete" if complete else "incomplete",
        protocol="Locked V2 2026-12-01",
        data=entry,
        preflight_metric_rows=len(table),
        required_preflight_rows=len(expected),
        sandbox_files=sum(p.exists() for p in fixtures),
        required_sandbox_files=len(fixtures),
        provenance_sha256={
            str(p.relative_to(PROJECT)): sha256(p) for p in sorted(sources)
        },
        runtime=dict(
            python=platform.python_version(),
            numpy=np.__version__,
            pandas=pd.__version__,
            scipy=scipy.__version__,
            sklearn=sklearn.__version__,
        ),
    )
    others = [
        p
        for p in ROOT.rglob("*")
        if p.is_file()
        and p.name not in {"MANIFEST_V2.json", "SHA256SUMS.txt", "README.md"}
    ]
    if any(p.suffix == ".part" for p in others):
        raise RuntimeError("Unfinished writes present")
    info["files"] = {
        p.relative_to(ROOT).as_posix(): dict(bytes=p.stat().st_size, sha256=sha256(p))
        for p in sorted(others)
    }
    (ROOT / "MANIFEST_V2.json").write_text(
        json.dumps(info, indent=2, ensure_ascii=False) + "\n"
    )
    lines = [
        "# V2 实验数据归档",
        "",
        f"当前状态 **{info['status']}**。已生成 {sum(e['status'] == 'ready' for e in entry.values())}/7 份全量特征，{info['sandbox_files']}/18 份开发压力样本，{len(table)}/{len(expected)} 个 S3 指标单元。",
        "",
        "| 数据集 | 行 × 目标维数 | 独立组数 | 特征状态 |",
        "|---|---:|---:|---|",
    ]
    for n, e in entry.items():
        lines.append(
            f"| {n} | {e['shape'][0]:,} × {e['shape'][1]} | {e['groups']:,} | {e['status']} |"
        )
    lines.extend(
        [
            "",
            "Adult 清洗后的 5 个连续属性与 7 个类别属性完整展开共 91 维。",
            "",
            "## 加载与隔离",
            "",
            "从仓库根目录设置 `PYTHONPATH=src`。用 `Dataset(name).pool('train_pool_idx')` 获取训练池。加载器仅导入 NumPy 和标准库。用 `load_sandbox(name, seed)` 打开开发样本。源行索引从 0 开始，类别区间左闭右开，类别配额并列时按数值标签升序。",
            "",
            "先打乱特征组，按目标类配额取样。每组只交给第一次访问它的分区，剩余行留空。开发三池各自隔离，参考两半独立，各桶也独立。桶每 50 行按累计 Hamilton 配额的差值混排。宽桶验证池先串起各桶的前 200 行，再按层追加。Covertype 前四类另从主实验未用的组中独立切分。自然卖方仅来自对应训练池。",
            "",
            "归档保留全部原始行的标签与组号，特征按原行顺序存放。开发沙盒构建只访问预先导出的开发数据。Adult 沙盒使用 5 个连续属性，CIFAR 缺类压力样本使用原生 CHW 像素；旋转与共线压力样本使用受控高斯生成器。三个种子为 202601 至 202603。",
            "",
            "## 复现",
            "",
            "从仓库根目录执行以下命令。完整重建使用本机 CPU、归档的 ResNet-18 权重、本地 MiniLM 快照、UCI 原始文件和只读外部数据。三个冻结编码器任务各使用 32 个进程，每个进程 2 个线程，推理精度为 FP32。Credit 的 xlrd wheel 可直接从原始下载目录导入。",
            "",
            "```bash",
            "export PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1",
            "export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1",
            "../bigdata/.venv/bin/python -B -m benchmark_v2.prepare_all",
            ".venv/bin/python -B -m benchmark_v2.sandbox",
            ".venv/bin/python -B -m benchmark_v2.preflight_s3_gate --workers 32",
            ".venv/bin/python -B -m benchmark_v2.archive",
            ".venv/bin/python -B current/tests/test_benchmark_v2.py -q",
            "(cd data/benchmark_v2 && sha256sum -c SHA256SUMS.txt)",
            "```",
            "",
            "已生成的 CPU 表示可用 prepare_all 的 --reuse-encoder 重建切分。--metadata-only 允许显式生成待编码数据集的身份、分组与配额。S3 CSV 按数据、模型代码和环境签名断点续算。签名仅涉及训练池与两个参考半折所用的数据。",
            "",
            "SHA256SUMS.txt 覆盖本目录所有文件（校验清单自身除外）。原始下载、代码、协议与 S3 报告的哈希另见 MANIFEST_V2.json。",
        ]
    )
    (ROOT / "README.md").write_text("\n".join(lines) + "\n")
    checks = {name: item["sha256"] for name, item in info["files"].items()}
    for name in ("MANIFEST_V2.json", "README.md"):
        checks[name] = sha256(ROOT / name)
    (ROOT / "SHA256SUMS.txt").write_text(
        "".join(f"{h}  {n}\n" for n, h in sorted(checks.items()))
    )


if __name__ == "__main__":
    seal()
