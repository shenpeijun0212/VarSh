"""Exploration trainers. All reductions over samples respect coalition membership."""

import numpy as np
from .hardware import resolve_execution_plan
from .parallel import MultiGPUDispatcher


class BatchedTorchLR:
    trainer = "torch_batched"
    hidden = 0

    def __init__(self, device="auto", epochs=80, lr=0.03, seed=202601, batch_models=16):
        self.devices = resolve_execution_plan(device).devices
        self.epochs, self.lr, self.seed, self.batch_models = (
            epochs,
            lr,
            seed,
            batch_models,
        )

    def fit(self, x, y, sellers, masks, continuous_indices=(), n_classes=None):
        import torch

        if any(str(d).startswith("cuda") for d in self.devices):
            torch.backends.cuda.matmul.allow_tf32 = False
        masks = tuple(map(int, masks))
        self.n_classes = int(max(y)) + 1 if n_classes is None else n_classes
        cols = list(continuous_indices)

        def train(device, ids):
            features = torch.as_tensor(x, dtype=torch.float64, device=device)
            labels = torch.as_tensor(y, dtype=torch.long, device=device)
            results = []
            for start in range(0, len(ids), self.batch_models):
                group = ids[start : start + self.batch_models]
                membership = np.zeros((len(group), len(y)), bool)
                for j, i in enumerate(group):
                    for s, rows in enumerate(sellers):
                        if masks[i] & (1 << s):
                            membership[j, rows] = True
                valid = torch.as_tensor(membership, device=device)
                count = valid.sum(1, keepdim=True)
                if (count == 0).any():
                    raise ValueError("Empty coalition")
                mean = torch.zeros(
                    (len(group), features.shape[1]), device=device, dtype=features.dtype
                )
                scale = torch.ones_like(mean)
                if cols:
                    f_cols = torch.where(
                        valid[:, :, None], features[None, :, cols], 0.0
                    )
                    mean[:, cols] = f_cols.sum(1) / count
                    delta = torch.where(
                        valid[:, :, None], f_cols - mean[:, None, cols], 0.0
                    )
                    variance = delta.square().sum(1) / count
                    eps_n = count * torch.finfo(features.dtype).eps
                    constant = (
                        variance <= eps_n * variance + (eps_n * mean[:, cols]).square()
                    )
                    scale[:, cols] = torch.where(constant, 1.0, variance.sqrt())
                raw_z = torch.where(valid[:, :, None], features[None], 0.0)
                z = torch.where(
                    valid[:, :, None], (raw_z - mean[:, None]) / scale[:, None], 0.0
                ).float()
                dims = (
                    [z.shape[2]]
                    + ([self.hidden] if self.hidden else [])
                    + [self.n_classes]
                )
                weights, biases = [], []
                for layer, (a, b) in enumerate(zip(dims, dims[1:])):
                    w = np.stack(
                        [
                            np.random.default_rng([self.seed, masks[i], layer]).normal(
                                0, 1 / np.sqrt(a), (a, b)
                            )
                            for i in group
                        ]
                    ).astype("float32")
                    weights.append(torch.tensor(w, device=device))
                    biases.append(torch.zeros((len(group), 1, b), device=device))
                params = weights + biases
                first = [torch.zeros_like(p) for p in params]
                second = [torch.zeros_like(p) for p in params]
                targets = torch.nn.functional.one_hot(labels, self.n_classes).float()
                observed = valid.float() @ targets > 0
                for step in range(1, self.epochs + 1):
                    activations = []
                    h = z
                    for j, (w, bias) in enumerate(zip(weights, biases)):
                        activations.append(h)
                        h = torch.bmm(h, w) + bias
                        if j + 1 < len(weights):
                            h = h.relu()
                    h = h.masked_fill(~observed[:, None], -1e30)
                    # Explicit softmax and ReLU gradients keep CPU training independent
                    # of autograd engine initialization on Orion-equipped hosts.
                    grad = (
                        (h.softmax(2) - targets) * valid[:, :, None] / count[:, :, None]
                    )
                    gw, gb = [None] * len(weights), [None] * len(weights)
                    for j in reversed(range(len(weights))):
                        gw[j] = activations[j].transpose(1, 2) @ grad
                        gb[j] = grad.sum(1, keepdim=True)
                        if j:
                            grad = (grad @ weights[j].transpose(1, 2)) * (
                                activations[j] > 0
                            )
                    for param, mom, vel, g in zip(params, first, second, gw + gb):
                        mom.lerp_(g, 0.1)
                        vel.mul_(0.999).addcmul_(g, g, value=0.001)
                        param.addcdiv_(
                            mom / (1 - 0.9**step),
                            (vel / (1 - 0.999**step)).sqrt() + 1e-8,
                            value=-self.lr,
                        )
                for j in range(len(group)):
                    results.append(
                        (
                            mean[j],
                            scale[j],
                            observed[j],
                            [
                                (w[j].detach(), b[j].detach())
                                for w, b in zip(weights, biases)
                            ],
                        )
                    )
            return results

        self.models = MultiGPUDispatcher(self.devices).map_shards(
            train, range(len(masks)), lambda i: masks[i].bit_count()
        )
        self.means_ = np.stack([m[0].cpu().numpy() for m in self.models])
        self.scales_ = np.stack([m[1].cpu().numpy() for m in self.models])
        return self

    def predict_proba(self, x):
        import torch

        def forward(device, ids):
            outputs = []
            query = torch.as_tensor(x, device=device, dtype=torch.float64)
            for start in range(0, len(ids), self.batch_models):
                models = [
                    self.models[i] for i in ids[start : start + self.batch_models]
                ]
                mean, scale, observed = (
                    torch.stack([m[j] for m in models]) for j in range(3)
                )
                h = ((query[None] - mean[:, None]) / scale[:, None]).float()
                for j in range(len(models[0][3])):
                    w, b = (torch.stack([m[3][j][k] for m in models]) for k in (0, 1))
                    h = torch.bmm(h, w) + b
                    if j + 1 < len(models[0][3]):
                        h = h.relu()
                outputs.extend(
                    h.masked_fill(~observed[:, None], -1e30).softmax(-1).cpu().numpy()
                )
            return outputs

        # Keep model tensors on the device selected during fit.
        from concurrent.futures import ThreadPoolExecutor

        groups = {}
        for i, m in enumerate(self.models):
            groups.setdefault(str(m[0].device), []).append(i)
        result = [None] * len(self.models)
        with ThreadPoolExecutor(len(groups)) as pool:
            jobs = [(ids, pool.submit(forward, d, ids)) for d, ids in groups.items()]
            for ids, job in jobs:
                for i, p in zip(ids, job.result()):
                    result[i] = p
        return np.stack(result)

    def predict(self, x):
        return self.predict_proba(x).argmax(-1)


class BatchedTorchMLP(BatchedTorchLR):
    hidden = 32
