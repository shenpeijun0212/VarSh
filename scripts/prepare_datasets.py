#!/usr/bin/env python3
"""Benchmark dataset download & preparation guide / verifier for VarSh.

Checks whether `data/benchmark_v2/` contains the prepared feature arrays and splits,
or downloads public UCI / torchvision / HuggingFace raw files into `data/raw/` and
invokes `python -m benchmark_v2.prepare_all`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import urllib.request
import zipfile

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "data/raw"
BENCH_DIR = REPO_ROOT / "data/benchmark_v2"

PUBLIC_UCI_URLS: dict[str, list[tuple[str, str]]] = {
    "adult": [
        ("https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data", "adult.data"),
        ("https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.test", "adult.test"),
    ],
    "bank_marketing": [
        ("https://archive.ics.uci.edu/static/public/222/bank+marketing.zip", "bank_marketing.zip"),
    ],
    "credit_card_default": [
        (
            "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip",
            "credit_card_default.zip",
        ),
    ],
    "covertype": [
        ("https://archive.ics.uci.edu/static/public/31/covertype.zip", "covertype.zip"),
    ],
}


def sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check_status() -> int:
    datasets = (
        "adult",
        "bank_marketing",
        "credit_card_default",
        "covertype",
        "cifar10",
        "civilcomments",
        "ag_news",
    )
    print(f"Benchmark data directory: {BENCH_DIR}")
    ready = 0
    for name in datasets:
        schema_p = BENCH_DIR / name / "schema.json"
        feat_p = BENCH_DIR / name / "features.npy"
        splits_p = BENCH_DIR / name / "splits.npz"
        ok = schema_p.is_file() and feat_p.is_file() and splits_p.is_file()
        ready += int(ok)
        shape = json.loads(schema_p.read_text())["shape"] if schema_p.is_file() else "?"
        status = "READY" if ok else "SCHEMA ONLY (run --download-uci / prepare_all to build arrays)"
        print(f"  - {name:<22} expected shape={str(shape):<16} status={status}")
    print(f"\nPrepared benchmark arrays ready: {ready}/{len(datasets)} (20-Newsgroups is fetched automatically via scikit-learn).")
    return 0


def download_uci_tabular() -> None:
    for ds, items in PUBLIC_UCI_URLS.items():
        target_dir = RAW_DIR / ds
        target_dir.mkdir(parents=True, exist_ok=True)
        for url, filename in items:
            dst = target_dir / filename
            if not dst.exists():
                print(f"Downloading {url} -> {dst} ...")
                urllib.request.urlretrieve(url, dst)
            else:
                print(f"Already present: {dst}")
            if filename.endswith(".zip"):
                with zipfile.ZipFile(dst) as zf:
                    zf.extractall(target_dir)
                    for inner in target_dir.glob("*.zip"):
                        if inner != dst:
                            with zipfile.ZipFile(inner) as zf2:
                                zf2.extractall(target_dir)


def run_prepare(datasets: list[str]) -> None:
    env = dict(
        **{k: v for k, v in __import__("os").environ.items()},
        PYTHONPATH=str(REPO_ROOT / "src"),
        PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    cmd = [sys.executable, "-B", "-m", "benchmark_v2.prepare_all", *datasets]
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, env=env, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect or prepare VarSh benchmark datasets.")
    parser.add_argument("--status", action="store_true", help="Check prepared dataset status")
    parser.add_argument("--download-uci", action="store_true", help="Download public UCI tabular datasets")
    parser.add_argument(
        "--prepare",
        nargs="*",
        metavar="DATASET",
        help="Run benchmark_v2.prepare_all for the specified datasets (or all 7 if empty)",
    )
    args = parser.parse_args()

    if args.download_uci:
        download_uci_tabular()
    if args.prepare is not None:
        run_prepare(args.prepare)
    if args.status or (not args.download_uci and args.prepare is None):
        check_status()


if __name__ == "__main__":
    main()
