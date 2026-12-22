"""Stress fixtures built exclusively from physically exported dev rows or Gaussian draws."""

import json
import numpy as np
from .loader import ROOT, SCENARIOS


def build():
    out = ROOT / "dev_stress_sandbox"
    sources = out / "sources"
    metadata = {}
    for seed in range(202601, 202604):
        for k, name in enumerate(SCENARIOS):
            rng = np.random.default_rng(np.random.SeedSequence([seed, k]))
            base = ("adult", "cifar10", "adult", "synthetic", "synthetic", "cifar10")[k]
            source = {} if base == "synthetic" else np.load(sources / (base + ".npz"))
            data = {}
            try:
                for part, n in (("train", 300), ("val", 50), ("ref", 400)):
                    if base == "synthetic":
                        z = rng.normal(size=(n, 16 if k == 3 else 512))
                        y = (z[:, 0] + z[:, 1] + 0.3 * rng.normal(size=n) > 0).astype(
                            np.int64
                        )
                        if k == 3:
                            # Equicorrelation 0.92; distinct residuals per column.
                            x = np.sqrt(0.92) * z[:, :1] + np.sqrt(0.08) * rng.normal(
                                size=(n, 8)
                            )
                        else:
                            x = z * np.linspace(0.25, 2, z.shape[1])
                        x = x.astype(np.float32)
                    else:
                        labels = source["y_" + part]
                        if k == 0:
                            idx = np.r_[
                                rng.choice(
                                    np.flatnonzero(labels == 0),
                                    n * 9 // 10,
                                    replace=False,
                                ),
                                rng.choice(
                                    np.flatnonzero(labels == 1), n // 10, replace=False
                                ),
                            ]
                        elif k == 1:
                            eligible = (
                                np.flatnonzero(labels != 9)
                                if part == "val"
                                else np.arange(len(labels))
                            )
                            idx = rng.choice(eligible, n, replace=False)
                        elif k == 5 and part == "train":
                            idx = rng.choice(
                                np.flatnonzero(labels == seed % 10), 30, replace=False
                            )
                        else:
                            idx = rng.choice(len(labels), n, replace=False)
                        rng.shuffle(idx)
                        x, y = source["x_" + part][idx], labels[idx]
                        data["row_" + part] = source["row_" + part][idx]
                        if k == 2:
                            x = np.column_stack([x, x[:, :2]])
                    data["x_" + part], data["y_" + part] = x, y
                if k == 4:
                    q, r = np.linalg.qr(rng.normal(size=(512, 512)))
                    q *= np.sign(np.diag(r))
                    q[:, 0] *= np.linalg.slogdet(q)[0]
                    data["Q"] = q
                    for part in ("train", "val", "ref"):
                        x = data["x_" + part]
                        data["original_" + part] = x
                        data["x_" + part] = (x @ q).astype(np.float32)
                folder = out / name
                folder.mkdir(exist_ok=True)
                np.savez(folder / f"{seed}.npz", **data)
                metadata[name] = {
                    "source": base,
                    "seeds": [202601, 202602, 202603],
                    "definition": (
                        "10% positive in each partition",
                        "validation fold omits CIFAR class 9",
                        "append exact copies of adult age and education-num",
                        "Gaussian block with population correlation .92",
                        "anisotropic 512-dimensional Gaussian, proper orthogonal rotation",
                        "30 training rows from one CIFAR class",
                    )[k],
                }
            finally:
                if base != "synthetic":
                    source.close()
    metadata["source_features"] = {
        "adult": "5 retained continuous attributes",
        "cifar10": "native flattened CHW uint8 dev images, used for missing-class and single-class fixtures",
    }
    (out / "schema.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    build()
