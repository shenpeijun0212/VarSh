"""Read-only access to native V2 arrays. Index archives are opened lazily."""

import hashlib
import json
from pathlib import Path

import numpy as np

import os

PROJECT = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get("VARSH_DATA_ROOT", PROJECT / "data/benchmark_v2"))
DATASETS = (
    "adult",
    "bank_marketing",
    "credit_card_default",
    "covertype",
    "cifar10",
    "civilcomments",
    "ag_news",
)
SCENARIOS = (
    "s1_imbalance10_f1",
    "s2_missing_class_fold",
    "s3_duplicate_columns",
    "s4_collinear_continuous",
    "s5_orthogonal_rotation",
    "s6_single_class_coalition",
)


def sha256(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class Dataset:
    def __init__(self, name, root=ROOT):
        if name not in DATASETS:
            raise ValueError(name)
        self.path = Path(root) / name
        self.schema = json.loads((self.path / "schema.json").read_text())
        self.X = self.array("features")
        self.y = self.array("labels")

    def array(self, name):
        return np.load(self.path / (name + ".npy"), mmap_mode="r", allow_pickle=False)

    def indices(self, key):
        with np.load(self.path / "splits.npz", allow_pickle=False) as parts:
            return parts[key]

    def pool(self, key):
        rows = self.indices(key)
        return self.X[rows], self.y[rows]


def load_sandbox(name, seed=202601, root=ROOT):
    if name not in SCENARIOS or seed not in range(202601, 202604):
        raise ValueError((name, seed))
    with np.load(Path(root) / "dev_stress_sandbox" / name / f"{seed}.npz") as data:
        return dict(data)
