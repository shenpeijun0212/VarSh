"""Frozen encoders and canonical row identities used during preparation only."""

import hashlib
import json
import os
import pickle
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .loader import PROJECT, ROOT, sha256

SOURCES = Path(os.environ.get("VARSH_RAW_DATA_DIR", PROJECT / "data/raw"))
SNAP = Path(
    os.environ.get(
        "VARSH_MINILM_SNAPSHOT",
        Path.home() / ".cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots/1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
    )
)


def text_groups(strings):
    def key(s):
        s = " ".join(unicodedata.normalize("NFKC", s).casefold().split())
        return hashlib.sha256(s.encode()).digest()

    return pd.factorize(np.array([key(s) for s in strings], dtype=object))[0]


def article_groups(frame, hashes):
    # Include missing-from-corpus parent vertices, so orphan siblings stay together.
    n = len(frame)
    parent = frame.parent_id.notna()
    ids = pd.Index(
        pd.unique(pd.concat([frame.id, frame.loc[parent, "parent_id"]]).astype("int64"))
    )
    rows = [np.flatnonzero(parent)]
    cols = [ids.get_indexer(frame.loc[parent, "parent_id"].astype("int64"))]
    for key in [hashes, frame.article_id]:
        present = pd.notna(key)
        group = pd.factorize(np.asarray(key)[present])[0]
        ix = np.flatnonzero(present)
        representative = np.empty(group.max() + 1, dtype=int)
        representative[group] = ix
        rows.append(ix)
        cols.append(representative[group])
    if not frame.id.is_unique:
        raise ValueError("Duplicate comment ID")
    a, b = np.concatenate(rows), np.concatenate(cols)
    graph = coo_matrix(
        (np.ones(len(a), dtype=bool), (a, b)), shape=(len(ids), len(ids))
    )
    return connected_components(graph, directed=False)[1][:n]


def text_source(name, out):
    os.environ.update(
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false"
    )
    if name == "ag_news":
        files = [PROJECT / f"data/raw/ag_news/{part}.csv" for part in ("train", "test")]
        frame = pd.concat(
            [pd.read_csv(p, header=None, keep_default_na=False) for p in files]
        )
        strings = (frame[1] + " " + frame[2]).tolist()
        y = frame[0].to_numpy(np.int64) - 1
        assert np.bincount(y).tolist() == [31900] * 4
        groups = text_groups(strings)
        definition = (
            "SHA256(NFKC, casefold, collapse whitespace) of title + space + body"
        )
    else:
        files = [SOURCES / "civilcomments/all_data_with_identities.csv"]
        frame = pd.read_csv(
            files[0],
            keep_default_na=False,
            na_values={"parent_id": [""], "article_id": [""]},
            usecols=[
                "id",
                "parent_id",
                "article_id",
                "publication_id",
                "comment_text",
                "toxicity",
            ],
        )
        assert frame.comment_text.notna().all() and frame.toxicity.notna().all()
        strings = frame.comment_text.tolist()
        y = (frame.toxicity.to_numpy() >= 0.5).astype(np.int64)
        assert (len(y), y.sum()) == (448000, 50794)
        groups = article_groups(frame, text_groups(strings))
        np.save(out / "publication_id.npy", frame.publication_id.to_numpy(np.int64))
        definition = "Connected components of article_id, parent links including external parents, normalized text SHA256 (NFKC, casefold, collapse whitespace)"
    metadata = dict(
        encoder=SNAP.parent.parent.name,
        snapshot=SNAP.name,
        snapshot_sha256={
            str(p.relative_to(SNAP)): sha256(p)
            for p in sorted(SNAP.rglob("*"))
            if p.is_file()
        },
        encoder_inputs=["comment_text"]
        if name == "civilcomments"
        else ["title", "body"],
        inference_dtype="float32",
        normalization="float32 L2",
        group_definition=definition,
        source_sha256={str(p): sha256(p) for p in files},
    )
    return strings, y, groups, metadata


def cifar_source(out):
    folder = (
        SOURCES / "cifar10/cifar-10-batches-py"
    )
    y, hashes, sources = [], [], {}
    names = [f"data_batch_{i}" for i in range(1, 6)] + ["test_batch"]
    batches = []
    for name in names:
        path = folder / name
        sources[str(path)] = sha256(path)
        with path.open("rb") as f:
            data = pickle.load(f, encoding="bytes")
        images = data[b"data"].reshape(10000, 3, 32, 32)
        hashes.extend(hashlib.sha256(row.tobytes()).digest() for row in images)
        y.extend(data[b"labels"])
        batches.append(images)
    assert np.bincount(y).tolist() == [6000] * 10
    np.save(
        out / "batch_image_index.npy",
        np.column_stack(np.divmod(np.arange(60000), 10000)),
    )
    return (
        batches,
        np.array(y),
        pd.factorize(np.array(hashes, dtype=object))[0],
        dict(
            source_sha256=sources,
            encoder="ResNet18_Weights.IMAGENET1K_V1",
            preprocessing="224x224 bilinear align_corners=False antialias=True, ImageNet normalization, float32 GAP",
            group_definition="SHA256 of native CHW uint8 pixels",
            batch_names=names,
            channel_blocks=[[i, i + 32] for i in range(0, 512, 32)],
        ),
    )


# The fork pool inherits read-only inputs and weights. Each shard owns its output rows.
_WORK = {}
WORKERS = 32


def _setup_worker():
    import torch

    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)


def _encode_shard(bounds):
    import torch
    import torch.nn.functional as F

    start, stop = bounds
    model, data, output = (_WORK[k] for k in ("model", "data", "output"))
    with torch.inference_mode():
        if _WORK["image"]:
            for i in range(start, stop, 16):
                tensor = torch.from_numpy(data[i:min(i + 16, stop)]).float().div_(255)
                tensor = F.interpolate(tensor, (224, 224), mode="bilinear",
                                       align_corners=False, antialias=True)
                tensor.sub_(_WORK["mean"]).div_(_WORK["std"])
                block = model(tensor.contiguous(memory_format=torch.channels_last)).numpy()
                if not (np.isfinite(block).all() and (block >= 0).all() and (block.max(1) > 0).all()):
                    raise ValueError("Invalid ResNet GAP")
                output[i:i + len(block)] = block
        else:
            tokenizer = _WORK["tokenizer"]
            encoded = tokenizer.encode_batch(data[start:stop])
            ids = [item.ids[:sum(item.attention_mask)] for item in encoded]
            order = sorted(range(len(ids)), key=lambda j: len(ids[j]))
            for offset in range(0, len(order), 32):
                rows = order[offset:offset + 32]
                padded = torch.nn.utils.rnn.pad_sequence(
                    [torch.tensor(ids[j]) for j in rows], batch_first=True)
                # Positions determine the mask even if literal [PAD] occurs in the text.
                mask = torch.arange(padded.size(1))[None, :] < torch.tensor([len(ids[j]) for j in rows])[:, None]
                block = model(padded, mask).numpy()
                np.testing.assert_allclose(np.linalg.norm(block, axis=1), 1, atol=1e-6, rtol=0)
                output[start + np.asarray(rows)] = block
    return stop - start


def parallel_encode(data, out, image):
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    import torch

    torch.set_num_threads(1)
    metadata = dict(device="CPU (Intel Xeon Gold 6342, 96 threads)", inference_dtype="float32",
                    workers=WORKERS, threads_per_worker=2)
    if image:
        from torchvision.models import resnet18

        weights = ROOT / "weights/checkpoints/resnet18-f37072fd.pth"
        digest = sha256(weights)
        if digest != "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec":
            raise ValueError("Invalid ResNet-18 weights")
        model = resnet18(weights=None)
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        model.fc = torch.nn.Identity()
        model.to(memory_format=torch.channels_last)
        metadata["weights_sha256"] = digest
        _WORK.update(mean=torch.tensor([.485,.456,.406])[None,:,None,None],
                     std=torch.tensor([.229,.224,.225])[None,:,None,None])
        data = np.concatenate(data)
    else:
        from .minilm import load_encoder
        model, tokenizer, config = load_encoder(SNAP)
        _WORK["tokenizer"] = tokenizer
        metadata.update(config)
    path = out / "features.part"
    output = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32,
                                       shape=(len(data), 512 if image else 384))
    _WORK.update(model=model.eval().requires_grad_(False), data=data, image=image, output=output)
    size = 256 if image else 512
    shards = [(i, min(i + size, len(data))) for i in range(0, len(data), size)]
    try:
        with ProcessPoolExecutor(WORKERS, mp_context=get_context("fork"), initializer=_setup_worker) as pool:
            completed = sum(pool.map(_encode_shard, shards))
        if completed != len(data):
            raise RuntimeError("Incomplete encoder output")
        output.flush()
        path.replace(out / "features.npy")
    finally:
        _WORK.clear()
    return metadata


def encode(name, metadata_only=False, out=None):
    out = ROOT / name if out is None else Path(out)
    out.mkdir(exist_ok=True, parents=True)
    data, y, g, s = cifar_source(out) if name == "cifar10" else text_source(name, out)
    np.save(out / "labels.npy", y.astype(np.int64))
    np.save(out / "group_ids.npy", g)
    if not metadata_only:
        from importlib.metadata import version

        packages = ("torch", "torchvision") if name == "cifar10" else ("torch", "tokenizers", "safetensors")
        s["encoder_packages"] = {k: version(k) for k in packages}
        metadata = parallel_encode(data, out, name == "cifar10")
        s.update(metadata)
    (out / ("source.json" if metadata_only else "encoder.json")).write_text(
        json.dumps(s, indent=2) + "\n"
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=("cifar10", "civilcomments", "ag_news"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--metadata-only", action="store_true")
    args = parser.parse_args()
    encode(args.name, args.metadata_only, args.output)
