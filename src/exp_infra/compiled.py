"""Compile immutable sklearn parameters once per shard. Query axes are flattened."""

from collections import defaultdict
from functools import cached_property
from threading import local
import numpy as np
from scipy.special import expit, softmax
from sklearn.dummy import DummyClassifier
from .hardware import resolve_execution_plan
from .tree_kernel import cpu_kernel
from .parallel import MultiGPUDispatcher, SharedMemoryArena, lpt_parallel_map

_fallback_state = local()


def _fallback_init(ref):
    global _fallback_state
    _fallback_state.data = ref.attach()


def _fallback(m):
    _, x = _fallback_state.data
    h = m.predict(x)
    if m.kind == "SVM" and m.calibrator is None and m.calibration_mode is None:
        return (h[:, None] == m.model.classes_).astype(float), h
    return m.predict_proba(x), h


def _linear_group(models):
    first = models[0]
    mlp = first.kind == "MLP"
    w = np.stack([m.model.coefs_[0] if mlp else m.model.coef_.T for m in models])
    b = np.stack(
        [m.model.intercepts_[0] if mlp else m.model.intercept_ for m in models]
    )
    fw, fb = w.astype(float), b.astype(float)
    cols = first.continuous
    if cols:
        scale = np.stack([m.scaler.scale_ for m in models])
        mean = np.stack([m.scaler.mean_ for m in models])
        fw[:, cols] /= scale[:, :, None]
        fb -= (mean[:, :, None] * fw[:, cols]).sum(1)
    return w, b, fw, fb


class _Shard:
    def __init__(self, models, device, dtype, workers):
        self.models, self.device, self.dtype, self.workers = (
            models,
            device,
            dtype,
            workers,
        )

    @cached_property
    def groups(self):
        groups = defaultdict(list)
        for i, m in enumerate(self.models):
            groups[(m.kind, len(m.model.classes_))].append(i)
        return groups

    @cached_property
    def linear(self):
        return {
            key: _linear_group([self.models[i] for i in ids])
            for key, ids in self.groups.items()
            if key[0] in ("LR", "MLP") and key[1] > 1
        }

    @cached_property
    def scalers(self):
        return {
            key: (
                np.stack([self.models[i].scaler.mean_ for i in ids]),
                np.stack([self.models[i].scaler.scale_ for i in ids]),
            )
            for key, ids in self.groups.items()
            if key in self.linear and self.models[ids[0]].continuous
        }

    @cached_property
    def packed_lr(self):
        if any(m.kind != "LR" for m in self.models):
            return None
        fitted = [m for m in self.models if len(m.model.classes_) > 1]
        if not fitted or (
            self.dtype == "float64"
            and any(m.model.coef_.dtype == np.float32 or m.continuous for m in fitted)
        ):
            return None
        d = fitted[0].model.coef_.shape[1]
        c = max(int(m.model.classes_[-1]) for m in self.models) + 1
        w = np.zeros((d, len(self.models), c), self.dtype)
        b = np.full((len(self.models), c), -np.inf, self.dtype)
        for key, ids in self.groups.items():
            if key[1] == 1:
                for i in ids:
                    b[i, self.models[i].model.classes_[0]] = 0.0
                continue
            _, _, folded, bias = self.linear[key]
            for j, i in enumerate(ids):
                classes = self.models[i].model.classes_
                if len(classes) == 2:
                    b[i, classes[0]] = 0.0
                    classes = classes[1:]
                w[:, i][:, classes] = folded[j]
                b[i, classes] = bias[j]
        matrix = w.reshape(d, -1)
        if self.device != "cpu":
            return self.tensor(matrix), self.tensor(b)
        return matrix, b

    def fused_lr(self, x):
        w, b = self.packed_lr
        q = np.asarray(x, dtype=self.dtype)
        if self.device == "cpu":
            raw = (q @ w).reshape(len(x), *b.shape) + b
            prob = softmax(raw, axis=-1).transpose(1, 0, 2)
            hard = raw.argmax(-1).T
        else:
            raw = (self.tensor(q) @ w).reshape(len(x), *b.shape) + b
            prob = raw.softmax(-1).transpose(0, 1).cpu().numpy()
            hard = raw.argmax(-1).T.cpu().numpy()
        return [(p[:, m.model.classes_], h) for p, h, m in zip(prob, hard, self.models)]

    @cached_property
    def gpu_linears(self):
        packs = {}
        for key, (raw_w, _, w, b) in self.linear.items():
            dt = np.float32 if raw_w.dtype == np.float32 else self.dtype
            ids = self.groups[key]
            layers = []
            if key[0] == "MLP":
                models = [self.models[i].model for i in ids]
                for j in range(1, len(models[0].coefs_)):
                    layers.append(
                        (
                            self.tensor(
                                np.stack([m.coefs_[j] for m in models]).astype(dt)
                            ),
                            self.tensor(
                                np.stack([m.intercepts_[j] for m in models]).astype(dt)
                            ),
                        )
                    )
            w = w.transpose(1, 0, 2).reshape(w.shape[1], -1)
            packs[key] = (
                dt,
                self.tensor(w.astype(dt)),
                self.tensor(b.astype(dt)),
                layers,
            )
        return packs

    def tensor(self, x):
        import torch

        return torch.as_tensor(x, device=self.device)

    def mm(self, x, w):
        if self.device == "cpu":
            return x @ w
        return (self.tensor(x) @ self.tensor(w)).cpu().numpy()

    def evaluate_linear(self, key, models, x):
        w, b, fw, fb = self.linear[key]
        count, d, outputs = w.shape
        mlp = key[0] == "MLP"
        exact = self.dtype == "float64"
        # sklearn's float32 MLP uses a dtype-specific GEMM and activation kernel.
        # Replay native precision when rounding would exceed the exact-mode tolerance.
        if w.dtype == np.float32 and exact and self.device == "cpu":
            cols = models[0].continuous
            if cols:
                z = np.broadcast_to(x, (count, *x.shape)).astype(
                    np.float32, order="C", copy=True
                )
                center, scale = self.scalers[key]
                subset = z[:, :, cols]
                subset -= center.astype(subset.dtype)[:, None]
                subset /= scale.astype(subset.dtype)[:, None]
                z[:, :, cols] = subset
            else:
                z = x.astype(np.float32, copy=False)[None]
            scores = z @ w + b[:, None]
            if not mlp:
                if outputs > 1:
                    return softmax(scores, axis=-1)
                pos = expit(scores[..., 0])
                return np.stack([1 - pos, pos], axis=-1)
            h = scores
            for j in range(1, len(models[0].model.coefs_)):
                h = np.maximum(h, 0)
                h = (
                    h @ np.stack([m.model.coefs_[j] for m in models])
                    + np.stack([m.model.intercepts_[j] for m in models])[:, None]
                )
            if models[0].model.out_activation_ == "softmax":
                return softmax(h, axis=-1)
            pos = expit(h[..., 0])
            return np.stack([1 - pos, pos], axis=-1)
        xbase = x.astype(np.float32) if models[0].continuous else x
        if self.device != "cpu":
            import torch

            dt, matrix, bias, layers = self.gpu_linears[key]
            h = (self.tensor(xbase.astype(dt)) @ matrix).reshape(
                len(x), count, outputs
            )
            h = h.transpose(0, 1) + bias[:, None]
            if exact and models[0].continuous:
                cols = models[0].continuous
                v = xbase[:, cols]
                for i, m in enumerate(models):
                    residual = (
                        m.scaler.transform(v)
                        - ((v - m.scaler.mean_) / m.scaler.scale_).astype(dt)
                    )
                    h[i] += self.tensor(residual.astype(dt)) @ self.tensor(
                        w[i, cols].astype(dt)
                    )
            for weight, intercept in layers:
                h = torch.bmm(h.relu(), weight) + intercept[:, None]
            logistic = (
                models[0].model.out_activation_ == "logistic" if mlp else outputs == 1
            )
            if logistic:
                positive = torch.sigmoid(h[..., 0])
                h = torch.stack([1 - positive, positive], dim=-1)
            else:
                h = h.softmax(-1)
            return h.cpu().numpy()
        h = self.mm(
            xbase.astype(self.dtype),
            fw.transpose(1, 0, 2).reshape(d, -1).astype(self.dtype),
        )
        h = (
            h.reshape(len(x), count, outputs).transpose(1, 0, 2)
            + fb.astype(self.dtype)[:, None]
        )
        cols = models[0].continuous
        if cols and exact:
            # Correct intermediate float32 rounding after the fused real-valued affine map.
            for i, m in enumerate(models):
                v = xbase[:, cols]
                raw = (v - m.scaler.mean_) / m.scaler.scale_
                h[i] += (m.scaler.transform(v) - raw) @ w[i, cols]
        if mlp:
            for j in range(1, len(models[0].model.coefs_)):
                h = np.maximum(h, 0)
                weights = np.stack([m.model.coefs_[j] for m in models]).astype(
                    self.dtype
                )
                import torch

                h = torch.bmm(self.tensor(h), self.tensor(weights)).cpu().numpy()
                h += np.stack([m.model.intercepts_[j] for m in models])[:, None]
        logistic = (
            models[0].model.out_activation_ == "logistic" if mlp else outputs == 1
        )
        if logistic:
            pos = expit(h[..., 0])
            return np.stack([1 - pos, pos], axis=-1)
        return softmax(h, axis=-1)

    @cached_property
    def trees(self):
        packs = {}
        for i, m in enumerate(self.models):
            if m.kind != "GBDT" or isinstance(m.model, DummyClassifier):
                continue
            es = m.model.estimators_
            trees = [e.tree_ for e in es.flat]
            depth = max(t.max_depth for t in trees)
            if depth > 10:
                continue
            shape = (len(trees), max(t.node_count for t in trees))
            states = [t.__getstate__() for t in trees]
            nodes = np.zeros(shape, dtype=states[0]["nodes"].dtype)
            value = np.zeros(shape)
            for j, state in enumerate(states):
                n = len(state["nodes"])
                nodes[j, :n] = state["nodes"]
                value[j, :n] = state["values"][:, 0, 0]
            f = np.maximum(nodes["feature"], 0).astype(np.int64)
            pos = np.arange(shape[1])
            l = np.where(nodes["left_child"] < 0, pos, nodes["left_child"]).astype(
                np.int64
            )
            r = np.where(nodes["right_child"] < 0, pos, nodes["right_child"]).astype(
                np.int64
            )
            threshold = np.ascontiguousarray(nodes["threshold"])
            packs[i] = (
                depth,
                es.shape,
                [
                    self.tensor(a) if self.device != "cpu" else a
                    for a in (f, l, r, threshold, value)
                ],
            )
        return packs

    def tree(self, i, x):
        m = self.models[i]
        depth, shape, (feat, left, right, threshold, value) = self.trees[i]
        z = np.ascontiguousarray(m.transform(x), dtype=np.float32)
        prior = m.model._raw_predict_init(z[:1])[0]
        kernel = cpu_kernel() if self.device == "cpu" else None
        if kernel is not None:
            logits = np.tile(prior, (len(z), 1)).astype(np.float64)
            kernel(
                z,
                feat,
                left,
                right,
                threshold,
                value,
                logits,
                *z.shape,
                *feat.shape,
                shape[1],
                depth,
                m.model.learning_rate,
            )
            return self.tree_predictions(logits)
        z = z.astype(float)
        trees = np.arange(len(feat))[:, None]
        rows = np.arange(len(x))[None, :]
        node = np.zeros((len(feat), len(x)), dtype=int)
        where = np.where
        if self.device != "cpu":
            import torch

            trees, rows, node, z = map(self.tensor, (trees, rows, node, z))
            where = torch.where
        for _ in range(depth):
            ix = (trees, node)
            node = where(z[rows, feat[ix]] <= threshold[ix], left[ix], right[ix])
        vals = value[trees, node]
        if self.device != "cpu":
            vals = vals.cpu().numpy()
        logits = vals.reshape(*shape, len(x)).sum(0).T * m.model.learning_rate + prior
        return self.tree_predictions(logits)

    @staticmethod
    def tree_predictions(logits):
        if logits.shape[1] == 1:
            p = expit(logits[:, 0])
            return np.column_stack([1 - p, p]), (logits[:, 0] >= 0).astype(int)
        return softmax(logits, axis=1), logits.argmax(axis=1)

    @cached_property
    def svm_params(self):
        result = {}
        for m in self.models:
            if m.kind != "SVM" or len(m.model.classes_) != 2:
                continue
            classifiers = [m.model]
            if m.calibrator is not None:
                classifiers.append(
                    m.calibrator.calibrated_classifiers_[0].estimator.steps[-1][1]
                )
            for svc in classifiers:
                sv = svc.support_vectors_
                values = (sv.T, np.einsum("ij,ij->i", sv, sv), svc.dual_coef_[0])
                result[id(svc)] = (
                    tuple(self.tensor(v) for v in values)
                    if self.device != "cpu"
                    else values
                )
        return result

    def svm(self, m, x):
        def decision(svc, z):
            sv, norm, dual = self.svm_params[id(svc)]
            z = z.astype(float)
            if self.device != "cpu":
                query = self.tensor(z)
                k = (
                    (query @ sv)
                    .mul_(-2)
                    .add_(query.square().sum(1)[:, None])
                    .add_(norm)
                )
                k.clamp_min_(0).mul_(-svc._gamma).exp_()
                return ((k @ dual) + svc.intercept_[0]).cpu().numpy()
            k = z @ sv
            k *= -2
            k += np.sum(z * z, axis=1)[:, None]
            k += norm
            np.exp(-svc._gamma * np.maximum(k, 0), out=k)
            return (k @ dual) + svc.intercept_[0]

        raw = decision(m.model, m.transform(x))
        hard = m.model.classes_[(raw >= 0).astype(int)]
        boundary = abs(raw) < 1e-10
        if boundary.any():
            hard[boundary] = m.predict(x[boundary])
        if m.calibrator is None:
            if m.calibration_mode == "symmetric sigmoid":
                pos = expit(raw)
            else:
                # calibrate_svm=False: probabilities are uncalibrated; populate deterministic hard indicator
                pos = (hard == m.model.classes_[1]).astype(float)
        else:
            cc = m.calibrator.calibrated_classifiers_[0]
            transform, svc = [step for _, step in cc.estimator.steps]
            score = decision(svc, transform.transform(x))
            platt = cc.calibrators[0]
            pos = expit(-(platt.a_ * score + platt.b_))
        return np.column_stack([1 - pos, pos]), hard

    def evaluate(self, x):
        if self.packed_lr is not None:
            return self.fused_lr(x)
        results = [None] * len(self.models)
        fallback = []
        for key, ids in self.groups.items():
            kind, classes = key
            models = [self.models[i] for i in ids]
            if classes == 1:
                for i, m in zip(ids, models):
                    results[i] = (
                        np.ones((len(x), 1)),
                        np.full(len(x), m.model.classes_[0]),
                    )
            elif kind in ("LR", "MLP"):
                for i, m, p in zip(ids, models, self.evaluate_linear(key, models, x)):
                    labels = m.model.classes_[np.argmax(p, axis=1)]
                    ties = (p == p.max(axis=1, keepdims=True)).sum(1) > 1
                    if ties.any():
                        labels[ties] = m.predict(x)[ties]
                    results[i] = p, labels
            elif kind == "SVM" and classes == 2:
                for i, m in zip(ids, models):
                    results[i] = self.svm(m, x)
            elif kind == "GBDT":
                for i in ids:
                    if i not in self.trees:
                        fallback.append(i)
                    else:
                        p, indices = self.tree(i, x)
                        results[i] = p, self.models[i].model.classes_[indices]
            else:
                fallback.extend(ids)
        if fallback:
            with SharedMemoryArena() as arena:
                vals = lpt_parallel_map(
                    _fallback,
                    [self.models[i] for i in fallback],
                    workers=self.workers,
                    cost_fn=lambda m: m.model.support_.size if m.kind == "SVM" else 1,
                    initializer=_fallback_init,
                    initargs=(arena.put(x),),
                )
                if hasattr(_fallback_state, "data"):
                    del _fallback_state.data
            for i, pair in zip(fallback, vals):
                results[i] = pair
        return results


class CompiledCoalitionBank:
    def __init__(self, bank, device="auto", dtype="float64", workers=8):
        if dtype not in ("float32", "float64"):
            raise ValueError(dtype)
        self.bank, self.dtype, self.signature = bank, dtype, bank.signature
        devices = resolve_execution_plan(device, workers).devices

        # Shard memory-heavy compiled CPU kernels across BLAS-limited threads.
        def generic_model(m):
            if isinstance(m.model, DummyClassifier):
                return False
            if m.kind == "GBDT" and (
                m.model.max_depth is None or m.model.max_depth > 10
            ):
                return any(t.tree_.max_depth > 10 for t in m.model.estimators_.flat)
            return m.kind == "KNN" or (m.kind == "SVM" and len(m.model.classes_) > 2)

        generic = any(generic_model(m) for m in bank.models)
        if generic and all(
            generic_model(m) or isinstance(m.model, DummyClassifier)
            for m in bank.models
        ):
            devices = ["cpu"]
        fused = bank.models[0].kind == "LR" and (
            dtype == "float32"
            or all(
                isinstance(m.model, DummyClassifier)
                or (m.model.coef_.dtype == np.float64 and not m.continuous)
                for m in bank.models
            )
        )
        if devices == ["cpu"] and not generic and not fused:
            devices = devices * min(workers, len(bank.models))
        # Initialize once before starting simultaneous CPU shards. Package lookup and
        # the cross-process compiler lock must not contend across inference threads.
        if "cpu" in devices and bank.models[0].kind == "GBDT":
            cpu_kernel()
        if any(str(d).startswith("cuda") for d in devices):
            import torch

            torch.backends.cuda.matmul.allow_tf32 = False
        self.dispatcher = MultiGPUDispatcher(devices)
        self.shards = {}
        self.workers = workers

    def evaluate(self, x, chunk_size=512):
        x = np.asarray(x)
        x = x.reshape(-1, x.shape[-1])
        b, n, c = len(self.bank.models), len(x), self.bank.n_classes
        proba, hard = np.zeros((b, n, c), dtype=self.dtype), np.empty((b, n), int)

        def compute(device, ids):
            key = (device, tuple(ids))
            if key not in self.shards:
                self.shards[key] = _Shard(
                    [self.bank.models[i] for i in ids],
                    device,
                    self.dtype,
                    max(1, self.workers // len(self.dispatcher.devices)),
                )
            shard = self.shards[key]
            # Generic estimators handle the whole query in one shared-memory pool.
            native_linear = self.dtype == "float64" and shard.models[0].kind in (
                "LR",
                "MLP",
            )
            generic = all(
                m.kind == "KNN" or (m.kind == "SVM" and len(m.model.classes_) != 2)
                for m in shard.models
            )
            # Changing the row count can select a different float32 BLAS microkernel.
            native_tree = (
                device == "cpu"
                and shard.models[0].kind == "GBDT"
                and cpu_kernel() is not None
            )
            size = max(1, n) if native_linear or native_tree or generic else chunk_size
            for start in range(0, n, size):
                sl = slice(start, start + size)
                for i, (p, h) in zip(ids, shard.evaluate(x[sl])):
                    proba[i, sl][:, self.bank.models[i].model.classes_] = p
                    hard[i, sl] = h
            return ids

        ids = list(range(b))
        if len(self.dispatcher.devices) == 1:
            compute(self.dispatcher.devices[0], ids)
        else:
            self.dispatcher.map_shards(
                compute, ids, lambda i: max(1, self.bank.masks[i].bit_count())
            )
        return proba, hard

    def predict(self, x):
        return self.evaluate(x)[1]

    def predict_proba(self, x):
        if any(
            m.kind == "SVM"
            and len(m.model.classes_) > 1
            and m.calibrator is None
            and m.calibration_mode is None
            for m in self.bank.models
        ):
            raise ValueError(
                "SVM bank was fitted with calibrate_svm=False; set calibrate_svm=True for probabilities"
            )
        return self.evaluate(x)[0]
