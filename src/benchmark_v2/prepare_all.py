"""Build V2 from original sources. Run as python -m benchmark_v2.prepare_all."""

import argparse
import hashlib
import io
import json
import subprocess
import sys
import tempfile
from pathlib import Path
import urllib.request
import zipfile

import numpy as np
import pandas as pd

from .loader import DATASETS, PROJECT, ROOT, sha256
from .representations import SOURCES, encode

RAW = PROJECT / "data/raw"
SEED = 20261201
BANK_URL = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
CREDIT_URL = (
    "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"
)


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def raw_uci(name, url, member):
    folder = RAW / name
    folder.mkdir(exist_ok=True)
    archive = folder / (name + ".zip")
    if not archive.exists():
        tmp = archive.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(archive)
    expected = {
        "bank_marketing": "e0bf5f5de5b846e2f18e9d90606637267d46dfa260e0f17bb12e605db5efbeb4",
        "credit_card_default": "56c885f84457f6680f8438f02bfcdac9579323d8a94465ee5f26e32baa727602",
    }
    if sha256(archive) != expected[name]:
        raise ValueError(f"Unexpected UCI archive: {archive}")
    with zipfile.ZipFile(archive) as z:
        if name == "bank_marketing":
            with zipfile.ZipFile(io.BytesIO(z.read("bank.zip"))) as inner:
                payload = inner.read(member)
        else:
            payload = z.read(member)
    file = folder / member
    file.write_bytes(payload)
    return file, [archive, file]


def frame_matrix(frame, continuous):
    blocks = [frame[continuous].to_numpy(dtype=np.float32)]
    names = continuous.copy()
    groups = {}
    for key in frame.columns:
        if key in continuous:
            continue
        levels, codes = np.unique(frame[key].to_numpy(), return_inverse=True)
        groups[key] = [len(names), len(names) + len(levels)]
        names.extend(f"{key}={value}" for value in levels)
        blocks.append(np.eye(len(levels), dtype=np.float32)[codes])
    return np.column_stack(blocks), dict(
        continuous_indices=list(range(len(continuous))),
        onehot_groups=groups,
        feature_names=names,
    )


def tabular(name, out, metadata_only=False):
    metadata = {}
    if name == "adult":
        cols = "age workclass fnlwgt education education-num marital-status occupation relationship race sex capital-gain capital-loss hours-per-week native-country income".split()
        files = [RAW / name / f for f in ("adult.data", "adult.test")]
        frame = pd.concat(
            [
                pd.read_csv(
                    f,
                    names=cols,
                    skipinitialspace=True,
                    comment="|",
                    keep_default_na=False,
                )
                for f in files
            ],
            ignore_index=True,
        )
        y = (
            frame.pop("income")
            .str.rstrip(".")
            .map({"<=50K": 0, ">50K": 1})
            .to_numpy(np.int64)
        )
        frame = frame.drop(columns=["education", "fnlwgt"])
        x, s = frame_matrix(
            frame, "age education-num capital-gain capital-loss hours-per-week".split()
        )
        assert (len(y), y.sum(), x.shape[1]) == (48842, 11687, 91)
    elif name == "bank_marketing":
        file, files = raw_uci(name, BANK_URL, "bank-full.csv")
        frame = pd.read_csv(file, sep=";")
        y = frame.pop("y").map({"no": 0, "yes": 1}).to_numpy(np.int64)
        frame = frame.drop(columns="duration")
        x, s = frame_matrix(frame, "age balance day campaign pdays previous".split())
        assert (len(y), y.sum(), frame.shape[1]) == (45211, 5289, 15)
        np.save(out / "temporal_order.npy", np.arange(len(y)))
        metadata["source_url"] = BANK_URL
    elif name == "credit_card_default":
        file, files = raw_uci(name, CREDIT_URL, "default of credit card clients.xls")
        wheel = file.parent / "xlrd-2.0.2-py2.py3-none-any.whl"
        if wheel.exists():
            if (
                sha256(wheel)
                != "ea762c3d29f4cca48d82df517b6d89fbce4db3107f9d78713e48cd321d5c9aa9"
            ):
                raise ValueError("Unexpected xlrd wheel")
            sys.path.insert(0, str(wheel))
        frame = pd.read_excel(file, header=1, engine="xlrd")
        y = frame.pop("default payment next month").to_numpy(np.int64)
        frame = frame.drop(columns="ID")
        frame["EDUCATION"] = frame.EDUCATION.replace({0: 4, 5: 4, 6: 4})
        frame["MARRIAGE"] = frame.MARRIAGE.replace({0: 3})
        assert (len(y), y.sum(), frame.shape[1]) == (30000, 6636, 23)
        discrete = ["SEX", "EDUCATION", "MARRIAGE"]
        x, s = frame_matrix(frame, [c for c in frame if c not in discrete])
        metadata.update(
            source_url=CREDIT_URL,
            discrete_attributes=discrete,
            time_blocks={
                key: [c for c in frame if c.startswith(key)]
                for key in ["PAY_", "BILL_AMT", "PAY_AMT"]
            },
        )
        metadata["time_blocks"]["PAY_"] = [f"PAY_{i}" for i in (0, 2, 3, 4, 5, 6)]
    else:
        files = [SOURCES / "covertype/covertype.zip"]
        with zipfile.ZipFile(files[0]) as z, z.open("covtype.data.gz") as member:
            frame = pd.read_csv(member, compression="gzip", header=None, dtype=np.int32)
        raw = frame.pop(54).to_numpy(np.int64)
        x = frame.to_numpy(np.float32)
        y = (raw == 2).astype(np.int64)
        assert x.shape == (581012, 54) and set(raw) == set(range(1, 8))
        names = "Elevation Aspect Slope Horizontal_Distance_To_Hydrology Vertical_Distance_To_Hydrology Horizontal_Distance_To_Roadways Hillshade_9am Hillshade_Noon Hillshade_3pm Horizontal_Distance_To_Fire_Points".split()
        names += [f"Wilderness_{i + 1}" for i in range(4)] + [
            f"Soil_{i + 1}" for i in range(40)
        ]
        s = dict(
            feature_names=names,
            continuous_indices=list(range(10)),
            onehot_groups={"wilderness": [10, 14], "soil": [14, 54]},
            terrain_blocks=[[1, 2], [6, 7, 8]],
        )
        np.save(
            out / "domain_ids.npy", x[:, 10:14].argmax(1) * 40 + x[:, 14:].argmax(1)
        )
        np.save(out / "raw_multiclass_labels.npy", raw)
    x = np.ascontiguousarray(x, dtype="<f4")
    hashes = np.fromiter(
        (hashlib.sha256(row).digest() for row in x), dtype="V32", count=len(x)
    )
    np.save(out / "group_ids.npy", np.unique(hashes, return_inverse=True)[1])
    if name == "adult" and out == ROOT / name:
        _save_dev_source(
            name,
            x[:, :5],
            y,
            partition(name, y, np.unique(hashes, return_inverse=True)[1]),
        )
    if not metadata_only:
        np.save(out / "features.npy", x)
    np.save(out / "labels.npy", y)
    return dict(
        **s,
        **metadata,
        group_definition="SHA256 of cleaned canonical vector, little-endian float32, continuous first then complete One-Hot",
        source_sha256={str(p): sha256(p) for p in files},
    )


def hamilton(counts, n):
    counts = np.asarray(counts, dtype=np.int64)
    alloc, remainder = np.divmod(n * counts, counts.sum())
    alloc[np.argsort(-remainder, kind="stable")[: n - alloc.sum()]] += 1
    return alloc


def partition(name, y, g, seed=SEED):
    rng = np.random.default_rng(seed)
    counts = np.bincount(y)
    order = np.argsort(g, kind="stable")
    edges = np.r_[0, np.flatnonzero(np.diff(g[order])) + 1, len(g)]
    group_sequence = iter(rng.permutation(len(edges) - 1))

    def take(quota):
        # A group belongs to the first pool that visits it. Surplus rows stay unused.
        parts = [[] for _ in quota]
        remaining = quota.copy()
        while remaining.any():
            k = next(group_sequence)
            rows = order[edges[k] : edges[k + 1]]
            if len(rows) > 1:
                rows = rng.permutation(rows)
            for row in rows:
                cls = y[row]
                if remaining[cls]:
                    parts[cls].append(row)
                    remaining[cls] -= 1
        return [rng.permutation(p).astype(np.int64) for p in parts]

    def pool(size):
        return rng.permutation(np.concatenate(take(hamilton(counts, size))))

    result = {}
    for key, size in zip(("dev_train", "dev_val", "dev_ref"), (2400, 1600, 4000)):
        result[key + "_idx"] = pool(size if name in ("adult", "cifar10") else 0)
    result["dev_pool_idx"] = np.concatenate(list(result.values()))
    result["train_pool_idx"] = pool(9000 if name == "covertype" else 6000)
    size = 800 if name in ("covertype", "civilcomments", "ag_news") else 200
    buckets = []
    for _ in range(20):
        final = hamilton(counts, size)
        parts = take(final)
        start = np.zeros_like(final)
        chunks = []
        for n in range(50, size + 1, 50):
            end = hamilton(counts, n)
            assert np.all(end >= start)
            chunks.append(
                rng.permutation(
                    np.concatenate([v[a:b] for v, a, b in zip(parts, start, end)])
                )
            )
            start = end
        buckets.append(np.concatenate(chunks))
    result["val_buckets_idx"] = np.stack(buckets)
    result["val_pool_idx"] = np.concatenate(
        [result["val_buckets_idx"][:, i : i + 200].ravel() for i in range(0, size, 200)]
    )
    half = 4000 if name == "credit_card_default" else 5000
    for key in ("ref_A", "ref_B", "test"):
        result[key + "_idx"] = pool(half)
    result["ref_idx"] = np.r_[result["ref_A_idx"], result["ref_B_idx"]]
    return result


def _save_dev_source(name, x, y, splits):
    folder = ROOT / "dev_stress_sandbox" / "sources"
    folder.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for part in ("train", "val", "ref"):
        rows = splits["dev_" + part + "_idx"]
        arrays["x_" + part] = x[rows]
        arrays["y_" + part] = y[rows]
        arrays["row_" + part] = rows
    np.savez(folder / (name + ".npz"), **arrays)


def prepare(name, reuse_encoder=False, metadata_only=False):
    out = ROOT / name
    out.mkdir(parents=True, exist_ok=True)
    pending = out / "pending_schema.json"
    schema_path = pending if pending.exists() else out / "schema.json"
    if (name in ("adult", *DATASETS[4:]) and not metadata_only
            and schema_path.exists() and (out / "splits.npz").exists()):
        schema = json.loads(schema_path.read_text())
        if reuse_encoder and schema.get("representation_ready") and (out / "features.npy").exists():
            return
        with tempfile.TemporaryDirectory(dir=ROOT, prefix=f".{name}-") as temp:
            stage = Path(temp)
            if name == "adult":
                metadata = tabular(name, stage)
            else:
                encode(name, out=stage)
                metadata = json.loads((stage / "encoder.json").read_text())
            for file in stage.glob("*.npy"):
                if file.name != "features.npy" and sha256(file) != sha256(out / file.name):
                    raise ValueError(f"{name}: existing row identities differ for {file.name}")
            if metadata["source_sha256"] != schema["source_sha256"]:
                raise ValueError(f"{name}: source files changed")
            features = np.load(stage / "features.npy", mmap_mode="r")
            if list(features.shape) != schema["shape"] or features.dtype != np.float32:
                raise ValueError(f"{name}: unexpected feature header")
            schema.pop("protocol_discrepancy", None)
            schema.update(metadata, representation_ready=True)
            dump(stage / "schema.json", schema)
            for key in ("features.npy", "encoder.json", "schema.json"):
                if (stage / key).exists():
                    (stage / key).replace(out / key)
            pending.unlink(missing_ok=True)
            (out / "source.json").unlink(missing_ok=True)
        return
    if name in DATASETS[:4]:
        s = tabular(name, out, metadata_only)
    else:
        if not reuse_encoder and metadata_only:
            encode(name, True)
        elif not reuse_encoder:
            # Some vGPU driver failures terminate Python with status zero.
            # A fresh completion record certifies that all encoder batches finished.
            with tempfile.TemporaryDirectory(dir=ROOT, prefix=f".{name}-") as temp:
                stage = Path(temp)
                subprocess.run(
                    [
                        sys.executable,
                        "-B",
                        "-m",
                        "benchmark_v2.representations",
                        name,
                        "--output",
                        temp,
                    ],
                    check=True,
                )
                if (
                    not (stage / "encoder.json").is_file()
                    or not (stage / "features.npy").is_file()
                ):
                    raise RuntimeError(
                        f"{name}: encoder exited before writing its completion record"
                    )
                for asset in stage.iterdir():
                    asset.replace(out / asset.name)
        s = json.loads(
            (out / ("source.json" if metadata_only else "encoder.json")).read_text()
        )
        s.update(continuous_indices=[], onehot_groups={})
    y, g = [np.load(out / (k + ".npy")) for k in ("labels", "group_ids")]
    if metadata_only:
        width = 91 if name == "adult" else (512 if name == "cifar10" else 384)
    else:
        width = np.load(out / "features.npy", mmap_mode="r").shape[1]
    splits = partition(name, y, g)
    np.savez(out / "splits.npz", **splits)
    if name == "cifar10":
        from .representations import cifar_source

        batches, _, _, _ = cifar_source(out)
        _save_dev_source(name, np.concatenate(batches).reshape(len(y), 3072), y, splits)
    if name in ("covertype", "civilcomments"):
        domains = np.load(
            out / ("domain_ids.npy" if name == "covertype" else "publication_id.npy")
        )
        train = splits["train_pool_idx"]
        ids, counts = np.unique(
            domains if name == "civilcomments" else domains[train], return_counts=True
        )
        ranked = ids[np.argsort(-counts, kind="stable")]
        eligible = [i for i in ranked if np.sum(domains[train] == i) >= 30]
        if name == "civilcomments":
            eligible = eligible[:8]
            assert len(eligible) == 8
        sellers = {
            f"seller_{j}_idx": train[domains[train] == i]
            for j, i in enumerate(eligible)
        }
        filename = (
            "natural_domain_splits"
            if name == "covertype"
            else "natural_platform_splits"
        )
        np.savez(out / (filename + ".npz"), domain_ids=eligible, **sellers)
    if name == "covertype":
        raw = np.load(out / "raw_multiclass_labels.npy")
        top = np.argsort(-np.bincount(raw))[:4]
        main_rows = np.concatenate(
            [
                splits[key]
                for key in ("train_pool_idx", "val_pool_idx", "ref_idx", "test_idx")
            ]
        )
        chosen = np.flatnonzero(np.isin(raw, top) & ~np.isin(g, g[main_rows]))
        _, codes = np.unique(raw[chosen], return_inverse=True)
        alt = partition(name, codes, g[chosen])
        np.savez(
            out / "multiclass_top4_splits.npz",
            classes=np.unique(raw[chosen]),
            **{k: chosen[v] for k, v in alt.items()},
        )
    if name in DATASETS[4:]:
        rotations = {}
        for seed in range(202601, 202604):
            q, r = np.linalg.qr(np.random.default_rng(seed).normal(size=(width, width)))
            q *= np.sign(np.diag(r))
            q[:, 0] *= np.linalg.slogdet(q)[0]
            rotations[f"Q_{seed}"] = q
        np.savez(out / "orthogonal_rotations.npz", **rotations)
    s.update(
        dataset=name,
        shape=[len(y), width],
        dtype="float32",
        class_counts=np.bincount(y).tolist(),
        group_count=int(len(np.unique(g))),
        split_seed=SEED,
        range_convention="[start, stop)",
        metrics=["binary_f1"]
        if name in ("adult", "bank_marketing", "credit_card_default", "civilcomments")
        else (["accuracy", "macro_f1"] if name == "ag_news" else ["accuracy"]),
    )
    s["representation_ready"] = not metadata_only
    dump(out / ("pending_schema.json" if metadata_only else "schema.json"), s)
    if not metadata_only:
        for temporary in ("pending_schema.json", "source.json"):
            (out / temporary).unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="*", default=list(DATASETS))
    parser.add_argument("--reuse-encoder", action="store_true")
    parser.add_argument("--metadata-only", action="store_true")
    args = parser.parse_args()
    for name in args.names:
        if name not in DATASETS:
            parser.error(name)
        prepare(
            name,
            args.reuse_encoder,
            args.metadata_only and (name == "adult" or name in DATASETS[4:]),
        )
