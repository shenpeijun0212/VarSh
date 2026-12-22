"""Pure sample-wise & coalition-invariant semantic masking operators for Protocol V3.

Every operator in this module strictly satisfies:
  - Axiom 1 (Sample-Wise Buyer Purity): masked views of validation sample `x_i` depend ONLY on
    `x_i`, static `DatasetSpecV3` metadata, and a fixed seller-pool anchor (zero cross-sample
    `D_val` feature borrowing, zero `y_val` label conditioning, and zero batch-order sensitivity).
  - Axiom 2 (Genuine Modality Semantics): refuses coordinate masking on precomputed frozen dense
    embeddings unless explicitly flagged `negative_control=True`, and enforces backbone re-encoding
    cost accounting on Vision/Text Track I (`encode_masked_views` / `encode_masked_texts`).
  - Null-Player Invariance (Blind-Audit Red Line 3): the masking anchor is computed ONCE at the
    market level (`FixedPoolAnchorStats.from_seller_pool`) and held strictly constant across all
    `2^M` coalitions `S` so null sellers cannot induce spurious test covariate shift.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import time
from typing import Callable, Sequence
import numpy as np

from .fairness_guard import verify_modality_mask_legitimacy
from .metrics_v3 import CostLedgerV3
from .schema_v3 import DatasetSpecV3


@dataclass(frozen=True)
class FixedPoolAnchorStats:
    """Market-fixed baseline fill vector computed from seller pool `X_train_pool` + static schema.

    Held strictly invariant across all `2^M` coalitions `S` in a valuation game to preserve the
    Shapley Null-Player Axiom while remaining 100% independent of buyer validation samples `D_val`.
    """

    fill_vector: np.ndarray
    source: str
    is_market_fixed: bool = True

    def __post_init__(self) -> None:
        fv = np.asarray(self.fill_vector, dtype=np.float32)
        if fv.ndim != 1 or len(fv) == 0:
            raise ValueError(
                f"FixedPoolAnchorStats.fill_vector must be a non-empty 1D array, got shape={fv.shape}"
            )
        if not np.all(np.isfinite(fv)):
            raise ValueError("FixedPoolAnchorStats.fill_vector contains NaN or Inf values")
        object.__setattr__(self, "fill_vector", fv)

    @classmethod
    def from_seller_pool(
        cls,
        X_pool: np.ndarray,
        spec: DatasetSpecV3,
        *,
        cont_fill: str = "pool_median",
        cat_fill: str = "pool_prior",
        negative_control: bool = False,
        is_market_fixed: bool = True,
    ) -> "FixedPoolAnchorStats":
        verify_modality_mask_legitimacy(
            spec,
            "input_feature_mask",
            negative_control=negative_control,
        )
        if spec.dim is None:
            raise ValueError(f"{spec.name}: FixedPoolAnchorStats requires numeric feature dim")
        arr = np.asarray(X_pool, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != spec.dim or len(arr) == 0:
            raise ValueError(
                f"{spec.name}: expected non-empty X_pool of shape (N_pool, {spec.dim}), got {arr.shape}"
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{spec.name}: X_pool contains NaN or Inf values")

        norm_cont = cont_fill.replace("coalition_", "pool_")
        norm_cat = cat_fill.replace("coalition_", "pool_")

        if spec.feature_space == "raw_pixels_chw" and spec.dim == 3072:
            if norm_cont in ("rgb_channel_mean", "pool_mean", "auto_zero_inflated"):
                chw = arr.reshape(len(arr), 3, 1024)
                ch_means = chw.mean(axis=(0, 2), dtype=np.float64).astype(np.float32)
                fill = np.repeat(ch_means, 1024)
                return cls(fill_vector=fill, source="pool_rgb_channel_mean", is_market_fixed=is_market_fixed)
            if norm_cont == "rgb_channel_median" or norm_cont == "pool_median":
                chw = arr.reshape(len(arr), 3, 1024)
                ch_meds = np.median(chw, axis=(0, 2)).astype(np.float32)
                fill = np.repeat(ch_meds, 1024)
                return cls(fill_vector=fill, source="pool_rgb_channel_median", is_market_fixed=is_market_fixed)
            if norm_cont == "per_pixel_mean":
                return cls(
                    fill_vector=arr.mean(axis=0, dtype=np.float64).astype(np.float32),
                    source="pool_per_pixel_mean",
                    is_market_fixed=is_market_fixed,
                )
            if norm_cont == "zeros":
                return cls(
                    fill_vector=np.zeros(spec.dim, dtype=np.float32),
                    source="zeros",
                    is_market_fixed=is_market_fixed,
                )
            raise ValueError(f"Unsupported pixel cont_fill={cont_fill!r}")

        # Negative-control frozen dense embeddings (`semantic_units == ()`)
        if not spec.semantic_units:
            if norm_cont in ("pool_mean", "auto_zero_inflated"):
                fill = arr.mean(axis=0, dtype=np.float64).astype(np.float32)
            elif norm_cont == "pool_median":
                fill = np.median(arr, axis=0).astype(np.float32)
            elif norm_cont == "zeros":
                fill = np.zeros(spec.dim, dtype=np.float32)
            else:
                raise ValueError(f"Unknown cont_fill={cont_fill!r} for negative-control embedding")
            return cls(
                fill_vector=fill,
                source=f"negative_control_{norm_cont}",
                is_market_fixed=is_market_fixed,
            )

        fill = np.zeros(spec.dim, dtype=np.float32)
        cont_set = set(spec.continuous_indices)

        for unit in spec.semantic_units:
            u_cont = [i for i in unit.indices if i in cont_set]
            u_cat = [i for i in unit.indices if i not in cont_set]

            if u_cont:
                if norm_cont == "pool_mean" or (
                    norm_cont == "auto_zero_inflated" and not unit.zero_inflated
                ):
                    fill[u_cont] = arr[:, u_cont].mean(axis=0, dtype=np.float64).astype(np.float32)
                elif norm_cont == "pool_median" or (
                    norm_cont == "auto_zero_inflated" and unit.zero_inflated
                ):
                    fill[u_cont] = np.median(arr[:, u_cont], axis=0).astype(np.float32)
                elif norm_cont == "zeros":
                    fill[u_cont] = 0.0
                else:
                    raise ValueError(f"Unknown cont_fill={cont_fill!r}")

            if u_cat:
                if norm_cat == "pool_prior":
                    fill[u_cat] = arr[:, u_cat].mean(axis=0, dtype=np.float64).astype(np.float32)
                elif norm_cat == "uniform_prior":
                    if spec.onehot_groups:
                        u_cat_set = set(u_cat)
                        for s, e in spec.onehot_groups:
                            grp_cols = [c for c in range(s, e) if c in u_cat_set]
                            if grp_cols:
                                fill[grp_cols] = np.float32(1.0 / float(e - s))
                    else:
                        fill[u_cat] = np.float32(1.0 / float(len(u_cat)))
                elif norm_cat == "zeros":
                    fill[u_cat] = 0.0
                else:
                    raise ValueError(f"Unknown cat_fill={cat_fill!r}")

        return cls(
            fill_vector=fill,
            source=f"{norm_cont}+{norm_cat}",
            is_market_fixed=is_market_fixed,
        )

    @classmethod
    def from_coalition(
        cls,
        X_S: np.ndarray,
        spec: DatasetSpecV3,
        *,
        cont_fill: str = "pool_median",
        cat_fill: str = "pool_prior",
        negative_control: bool = False,
        is_market_fixed: bool = True,
    ) -> "FixedPoolAnchorStats":
        """Compatibility alias for `from_seller_pool` (in Shapley games, pass full market pool `X_pool`)."""
        return cls.from_seller_pool(
            X_S,
            spec,
            cont_fill=cont_fill,
            cat_fill=cat_fill,
            negative_control=negative_control,
            is_market_fixed=is_market_fixed,
        )

    @classmethod
    def neutral_schema_only(
        cls,
        spec: DatasetSpecV3,
        *,
        cat_fill: str = "uniform_prior",
        allow_zero_continuous_fill: bool = False,
        negative_control: bool = False,
    ) -> "FixedPoolAnchorStats":
        """Data-free neutral fill vector (`1/K` per One-Hot simplex; `0.0` continuous ONLY if opted in)."""
        verify_modality_mask_legitimacy(
            spec,
            "input_feature_mask",
            negative_control=negative_control,
        )
        if spec.dim is None:
            raise ValueError(f"{spec.name}: neutral_schema_only requires numeric feature dim")
        has_cont = bool(spec.continuous_indices) or (not spec.semantic_units and negative_control)
        if has_cont and not allow_zero_continuous_fill:
            raise ValueError(
                f"{spec.name}: raw continuous features cannot default to 0.0 OOD fills without "
                "an explicit seller-pool anchor (`FixedPoolAnchorStats.from_seller_pool(X_pool, spec)`). "
                "Pass `allow_zero_continuous_fill=True` only if inputs are already pre-standardized."
            )

        fill = np.zeros(spec.dim, dtype=np.float32)
        if spec.semantic_units:
            cont_set = set(spec.continuous_indices)
            for unit in spec.semantic_units:
                u_cat = [i for i in unit.indices if i not in cont_set]
                if u_cat:
                    if cat_fill == "uniform_prior":
                        if spec.onehot_groups:
                            u_cat_set = set(u_cat)
                            for s, e in spec.onehot_groups:
                                grp_cols = [c for c in range(s, e) if c in u_cat_set]
                                if grp_cols:
                                    fill[grp_cols] = np.float32(1.0 / float(e - s))
                        else:
                            fill[u_cat] = np.float32(1.0 / float(len(u_cat)))
                    elif cat_fill == "zeros":
                        fill[u_cat] = 0.0
                    else:
                        raise ValueError(f"Unknown schema-only cat_fill={cat_fill!r}")
        return cls(fill_vector=fill, source=f"schema_zeros+{cat_fill}", is_market_fixed=True)


# Backwards-compatible export alias
CoalitionAnchorStats = FixedPoolAnchorStats


def _row_seed(base_seed: int, row: np.ndarray) -> int:
    """Canonicalize IEEE-754 `-0.0` to `+0.0` before Blake2b hashing so numerically equal rows match."""
    canonical = np.ascontiguousarray(row, dtype="<f4").copy()
    canonical[canonical == 0.0] = np.float32(0.0)
    digest = hashlib.blake2b(
        canonical.tobytes(),
        key=int(base_seed).to_bytes(8, byteorder="little", signed=False),
        digest_size=8,
    ).digest()
    return int.from_bytes(digest, byteorder="little", signed=False)


class SemanticUnitMasker:
    """Pure sample-wise & coalition-invariant masker operating strictly on static `SemanticUnit` groups.

    Modes:
      - `"louo"` (Leave-One-Unit-Out): deterministically masks each semantic unit once
        (`K = len(spec.semantic_units)`). Zero hyperparameters, zero Monte Carlo noise.
      - `"random_units"`: masks `max(1, round(drop_rate * U))` semantic units per view across
        `n_masks` views, either sharing the unit-subset design `(K, U)` across samples
        (`shared_across_samples=True`) or seeding per sample via canonical row hash
        (`shared_across_samples=False`). Both modes are 100% invariant to batch size,
        row permutation, and corruption of other validation rows.
    """

    def __init__(
        self,
        spec: DatasetSpecV3,
        anchor: FixedPoolAnchorStats | None = None,
        *,
        mode: str = "louo",
        drop_rate: float = 0.25,
        n_masks: int = 8,
        seed: int = 20261202,
        shared_across_samples: bool = True,
        negative_control: bool = False,
        allow_zero_continuous_fill: bool = False,
        sample_rgb_channel_mean: bool = False,
    ) -> None:
        verify_modality_mask_legitimacy(
            spec,
            "input_feature_mask",
            negative_control=negative_control,
        )
        if spec.dim is None:
            raise ValueError(f"{spec.name}: SemanticUnitMasker requires numeric feature matrix")
        if not spec.semantic_units:
            if not negative_control:
                raise ValueError(f"{spec.name}: has no semantic_units defined")
            from .schema_v3 import SemanticUnit

            units = tuple(SemanticUnit(f"coord_{j}", (j,), "continuous") for j in range(spec.dim))
        else:
            units = spec.semantic_units

        if mode not in ("louo", "kfold", "random_units"):
            raise ValueError(f"Unknown mask mode={mode!r}; expected 'louo', 'kfold', or 'random_units'")
        if mode == "kfold" and not (2 <= int(n_masks) <= len(units)):
            raise ValueError(f"kfold requires 2 <= n_masks <= len(units) ({len(units)}), got {n_masks}")
        if mode == "random_units" and (not (0.0 < drop_rate < 1.0) or n_masks < 1):
            raise ValueError("random_units requires 0 < drop_rate < 1 and n_masks >= 1")
        if sample_rgb_channel_mean and not (spec.feature_space == "raw_pixels_chw" and spec.dim == 3072):
            raise ValueError("sample_rgb_channel_mean=True is only valid for 32x32x3 CHW raw_pixels_chw")

        self.spec = spec
        self.units = units
        self.sample_rgb_channel_mean = bool(sample_rgb_channel_mean)

        if anchor is not None:
            if not anchor.is_market_fixed:
                raise ValueError(
                    "Anchor is marked is_market_fixed=False; Protocol V3 requires a market-fixed "
                    "anchor shared across all 2^M coalitions to preserve the Null-Player Axiom."
                )
            self.anchor = anchor
        elif self.sample_rgb_channel_mean:
            self.anchor = FixedPoolAnchorStats(
                fill_vector=np.zeros(spec.dim, dtype=np.float32),
                source="sample_rgb_channel_mean",
                is_market_fixed=True,
            )
        else:
            self.anchor = FixedPoolAnchorStats.neutral_schema_only(
                spec,
                allow_zero_continuous_fill=allow_zero_continuous_fill,
                negative_control=negative_control,
            )

        if self.anchor.fill_vector.shape != (spec.dim,):
            raise ValueError("Anchor fill_vector dimension mismatch")
        self.mode = mode
        self.drop_rate = float(drop_rate)
        self.n_masks = len(units) if mode == "louo" else int(n_masks)
        self.seed = int(seed)
        self.shared_across_samples = bool(shared_across_samples)

        # Prebuild boolean feature-drop mask table `(K, D)` for deterministic / shared modes
        u_count = len(units)
        unit_to_cols = np.zeros((u_count, spec.dim), dtype=bool)
        for u_idx, unit in enumerate(units):
            unit_to_cols[u_idx, list(unit.indices)] = True
        self._unit_to_cols = unit_to_cols

        if mode == "louo":
            self._shared_col_drop: np.ndarray | None = unit_to_cols.copy()
        elif mode == "kfold":
            rng = np.random.default_rng(self.seed)
            perm_u = rng.permutation(u_count)
            unit_drop = np.zeros((self.n_masks, u_count), dtype=bool)
            for pos, u_idx in enumerate(perm_u):
                unit_drop[pos % self.n_masks, int(u_idx)] = True
            self._shared_col_drop = unit_drop @ unit_to_cols
        elif shared_across_samples:
            n_drop = max(1, min(u_count - 1, int(round(self.drop_rate * u_count))))
            rng = np.random.default_rng(self.seed)
            unit_drop = np.zeros((self.n_masks, u_count), dtype=bool)
            for k in range(self.n_masks):
                chosen = rng.choice(u_count, size=n_drop, replace=False)
                unit_drop[k, chosen] = True
            self._shared_col_drop = unit_drop @ unit_to_cols
        else:
            self._shared_col_drop = None

    def _fill_matrix_for(self, X: np.ndarray) -> np.ndarray:
        """Return `(1, D)` or `(N, D)` fill values depending solely on `self.anchor` or `X[i]` itself."""
        if self.sample_rgb_channel_mean:
            chw = X.reshape(len(X), 3, 1024)
            ch_means = chw.mean(axis=2, dtype=np.float64).astype(np.float32)  # (N, 3), sample-internal!
            return np.repeat(ch_means, 1024, axis=1)
        return self.anchor.fill_vector[None, :]

    def __call__(self, X_val: np.ndarray) -> np.ndarray:
        X = np.asarray(X_val, dtype=np.float32)
        if X.ndim != 2 or X.shape[1] != self.spec.dim:
            raise ValueError(f"Expected (N, {self.spec.dim}) array, got {X.shape}")
        if not np.all(np.isfinite(X)):
            raise ValueError("X_val contains NaN or Inf values")
        n = len(X)
        fill_2d = self._fill_matrix_for(X)  # (1, D) or (N, D)

        if self._shared_col_drop is not None:
            drop_mask = self._shared_col_drop[:, None, :]
            return np.where(drop_mask, fill_2d[None, :, :], X[None, :, :]).astype(
                np.float32, copy=False
            )

        u_count = len(self.units)
        n_drop = max(1, min(u_count - 1, int(round(self.drop_rate * u_count))))
        views = np.broadcast_to(X[None, :, :], (self.n_masks, n, self.spec.dim)).copy()
        for i in range(n):
            row_fill = fill_2d[0] if len(fill_2d) == 1 else fill_2d[i]
            rng = np.random.default_rng(_row_seed(self.seed, X[i]))
            for k in range(self.n_masks):
                chosen_units = rng.choice(u_count, size=n_drop, replace=False)
                col_mask = self._unit_to_cols[chosen_units].any(axis=0)
                views[k, i, col_mask] = row_fill[col_mask]
        return views

    def encode_masked_views(
        self,
        X_val: np.ndarray,
        encode_fn: Callable[[np.ndarray], np.ndarray],
        ledger: CostLedgerV3,
    ) -> np.ndarray:
        """Vision/Tabular Track I helper: mask raw inputs, run backbone `encode_fn`, and bill `ledger`."""
        views = self(X_val)  # (K, N, D_raw)
        k_views, n_samples, d_raw = views.shape
        flat = views.reshape(k_views * n_samples, d_raw)
        t0 = time.perf_counter()
        encoded_flat = np.asarray(encode_fn(flat), dtype=np.float32)
        elapsed = max(1e-9, time.perf_counter() - t0)
        if encoded_flat.ndim != 2 or len(encoded_flat) != k_views * n_samples:
            raise ValueError(
                f"Expected encode_fn to return ({k_views * n_samples}, D_emb), got {encoded_flat.shape}"
            )
        ledger.record_encoding(elapsed_sec=elapsed, n_inputs=len(flat))
        return encoded_flat.reshape(k_views, n_samples, encoded_flat.shape[1])


class SpatialBlurPatchMasker:
    """Sample-internal spatial-patch reflect-blur masker for Vision Track I (`32x32x3` CHW).

    Satisfies:
      - Axiom 1: each image `x_i` is blurred strictly across its own spatial `(H, W)` coordinates
        (`size=(1, 1, blur_kernel, blur_kernel)`), zero cross-sample or seller-pool dependency.
      - Axiom 2: operates on raw `32x32x3` spatial patches and enforces `CostLedgerV3` re-encoding
        accounting via `encode_masked_views`.
      - Zero tunable drop rate in `"louo"` (`K = len(spec.semantic_units)`) or `"kfold"` (`K = n_masks`).
    """

    def __init__(
        self,
        spec: DatasetSpecV3,
        *,
        mode: str = "louo",
        n_masks: int = 8,
        blur_kernel: int = 7,
        seed: int = 20261202,
    ) -> None:
        verify_modality_mask_legitimacy(spec, "input_feature_mask")
        if spec.feature_space != "raw_pixels_chw" or spec.dim != 3072:
            raise ValueError(f"{spec.name}: SpatialBlurPatchMasker requires 32x32x3 raw_pixels_chw (dim=3072)")
        if mode not in ("louo", "kfold"):
            raise ValueError(f"mode must be 'louo' or 'kfold', got {mode!r}")
        u_count = len(spec.semantic_units)
        if mode == "kfold" and not (2 <= int(n_masks) <= u_count):
            raise ValueError(f"kfold requires 2 <= n_masks <= {u_count}, got {n_masks}")
        if blur_kernel < 3 or blur_kernel % 2 == 0:
            raise ValueError(f"blur_kernel must be an odd integer >= 3, got {blur_kernel}")

        self.spec = spec
        self.mode = mode
        self.blur_kernel = int(blur_kernel)
        self.seed = int(seed)
        self.n_masks = u_count if mode == "louo" else int(n_masks)

        col_drop = np.zeros((self.n_masks, 3072), dtype=bool)
        if mode == "louo":
            for u_idx, unit in enumerate(spec.semantic_units):
                col_drop[u_idx, list(unit.indices)] = True
        else:
            rng = np.random.default_rng(self.seed)
            perm = rng.permutation(u_count)
            for pos, u_idx in enumerate(perm):
                col_drop[pos % self.n_masks, list(spec.semantic_units[int(u_idx)].indices)] = True
        self._col_drop = col_drop

    def __call__(self, X_val: np.ndarray) -> np.ndarray:
        from scipy.ndimage import uniform_filter

        X = np.asarray(X_val, dtype=np.float32)
        if X.ndim != 2 or X.shape[1] != 3072:
            raise ValueError(f"Expected (N, 3072) raw CHW array, got {X.shape}")
        if not np.all(np.isfinite(X)):
            raise ValueError("X_val contains NaN or Inf values")
        chw = X.reshape(len(X), 3, 32, 32)
        blurred = uniform_filter(
            chw, size=(1, 1, self.blur_kernel, self.blur_kernel), mode="reflect"
        ).reshape(len(X), 3072)
        return np.where(self._col_drop[:, None, :], blurred[None, :, :], X[None, :, :]).astype(
            np.float32, copy=False
        )

    def encode_masked_views(
        self,
        X_val: np.ndarray,
        encode_fn: Callable[[np.ndarray], np.ndarray],
        ledger: CostLedgerV3,
    ) -> np.ndarray:
        views = self(X_val)
        k_views, n_samples, d_raw = views.shape
        flat = views.reshape(k_views * n_samples, d_raw)
        t0 = time.perf_counter()
        encoded_flat = np.asarray(encode_fn(flat), dtype=np.float32)
        elapsed = max(1e-9, time.perf_counter() - t0)
        if encoded_flat.ndim != 2 or len(encoded_flat) != k_views * n_samples:
            raise ValueError(
                f"Expected encode_fn to return ({k_views * n_samples}, D_emb), got {encoded_flat.shape}"
            )
        ledger.record_encoding(elapsed_sec=elapsed, n_inputs=len(flat))
        return encoded_flat.reshape(k_views, n_samples, encoded_flat.shape[1])


class RawTextSpanMasker:
    """Sample-wise raw token/word `[MASK]` operator with mandatory re-encoding cost accounting."""

    def __init__(
        self,
        *,
        mode: str = "random",
        drop_rate: float = 0.20,
        n_masks: int = 4,
        mask_token: str = "[MASK]",
        seed: int = 20261202,
    ) -> None:
        if mode not in ("random", "kfold"):
            raise ValueError(f"mode must be 'random' or 'kfold', got {mode!r}")
        if mode == "random" and (not (0.0 < drop_rate < 1.0) or n_masks < 1):
            raise ValueError("Require 0 < drop_rate < 1 and n_masks >= 1")
        if mode == "kfold" and n_masks < 2:
            raise ValueError("kfold mode requires n_masks >= 2")
        self.mode = mode
        self.drop_rate = (1.0 / float(n_masks)) if mode == "kfold" else float(drop_rate)
        self.n_masks = int(n_masks)
        self.mask_token = mask_token
        self.seed = int(seed)

    def mask_texts(self, texts: Sequence[str]) -> list[list[str]]:
        """Return `K` lists of `N` masked texts; each text `i` depends solely on `texts[i]`."""
        out: list[list[str]] = [[] for _ in range(self.n_masks)]
        for text in texts:
            digest = hashlib.blake2b(
                text.encode("utf-8"),
                key=self.seed.to_bytes(8, byteorder="little", signed=False),
                digest_size=8,
            ).digest()
            rng = np.random.default_rng(int.from_bytes(digest, byteorder="little", signed=False))
            tokens = text.split()
            if not tokens:
                for k in range(self.n_masks):
                    out[k].append(self.mask_token)
                continue
            if self.mode == "kfold":
                if len(tokens) == 1:
                    for k in range(self.n_masks):
                        out[k].append(self.mask_token)
                    continue
                perm = rng.permutation(len(tokens))
                if len(tokens) >= self.n_masks:
                    for k in range(self.n_masks):
                        chosen = {int(perm[pos]) for pos in range(k, len(tokens), self.n_masks)}
                        masked = [self.mask_token if j in chosen else tok for j, tok in enumerate(tokens)]
                        out[k].append(" ".join(masked))
                else:
                    # Short multi-word text (2 <= L < K): cycle Leave-One-Word-Out so >=1 word stays unmasked
                    for k in range(self.n_masks):
                        drop_j = int(perm[k % len(tokens)])
                        masked = [self.mask_token if j == drop_j else tok for j, tok in enumerate(tokens)]
                        out[k].append(" ".join(masked))
                continue

            n_drop = max(1, int(round(self.drop_rate * len(tokens))))
            # Preserve at least 1 unmasked word whenever len(tokens) >= 2
            max_allowed = len(tokens) - 1 if len(tokens) >= 2 else 1
            n_drop = min(max_allowed, n_drop)
            for k in range(self.n_masks):
                chosen = set(int(j) for j in rng.choice(len(tokens), size=n_drop, replace=False))
                masked = [self.mask_token if j in chosen else tok for j, tok in enumerate(tokens)]
                out[k].append(" ".join(masked))
        return out

    def encode_masked_texts(
        self,
        texts: Sequence[str],
        encode_fn: Callable[[list[str]], np.ndarray],
        ledger: CostLedgerV3,
    ) -> np.ndarray:
        """Mask raw texts, pass all `K * N` views through `encode_fn`, and bill `ledger`."""
        masked_views = self.mask_texts(texts)
        n = len(texts)
        flat = [item for view in masked_views for item in view]
        t0 = time.perf_counter()
        encoded_flat = np.asarray(encode_fn(flat), dtype=np.float32)
        elapsed = max(1e-9, time.perf_counter() - t0)
        if encoded_flat.ndim != 2 or len(encoded_flat) != len(flat):
            raise ValueError(
                f"Expected encode_fn to return ({len(flat)}, D_emb), got {encoded_flat.shape}"
            )
        ledger.record_encoding(elapsed_sec=elapsed, n_inputs=len(flat))
        return encoded_flat.reshape(self.n_masks, n, -1)
