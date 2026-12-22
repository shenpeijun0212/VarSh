"""Static domain-grounded dataset & semantic masking unit registry for Protocol V3.

All semantic masking units, categorical One-Hot simplices, and global class counts are defined
a priori from domain metadata and raw modality structure before observing any buyer validation
samples (`D_val`).
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


COVERTYPE_TOP4_CLASSES: tuple[int, ...] = (1, 2, 3, 7)
CREDIT_STATUS_CODES: tuple[int, ...] = (-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8)


@dataclass(frozen=True)
class SemanticUnit:
    """An atomic domain-meaningful feature unit that must be masked/kept together."""

    name: str
    indices: tuple[int, ...]
    kind: str  # "continuous" | "onehot" | "coupled_mixed" | "ordinal_seq" | "collinear_seq" | "spatial_patch"
    zero_inflated: bool = False
    note: str = ""

    def __post_init__(self) -> None:
        if not self.indices:
            raise ValueError(f"SemanticUnit {self.name!r} must have non-empty indices")
        if len(set(self.indices)) != len(self.indices):
            raise ValueError(f"SemanticUnit {self.name!r} contains duplicate indices")


@dataclass(frozen=True)
class DatasetSpecV3:
    """Protocol V3 specification for a dataset representation and fair masking rules."""

    name: str
    modality: str  # "tabular" | "vision" | "text"
    feature_space: str  # "raw_attributes" | "raw_pixels_chw" | "raw_text_or_lexical" | "frozen_dense_embedding"
    dim: int | None
    n_classes: int
    semantic_units: tuple[SemanticUnit, ...]
    continuous_indices: tuple[int, ...]
    allow_coordinate_feature_masking: bool
    allow_predictor_internal_probing: bool
    requires_encoder_cost_accounting: bool
    primary_metrics: tuple[str, ...]
    onehot_groups: tuple[tuple[int, int], ...] = ()
    role: str = "primary"
    supports_chronological_split: bool = False
    supports_multiclass_top4: bool = False

    def __post_init__(self) -> None:
        if self.n_classes < 2:
            raise ValueError(f"{self.name}: n_classes must be >= 2, got {self.n_classes}")
        if self.dim is not None and self.semantic_units:
            covered: list[int] = []
            for unit in self.semantic_units:
                covered.extend(unit.indices)
            if sorted(covered) != list(range(self.dim)):
                raise ValueError(
                    f"{self.name}: semantic_units do not form an exact disjoint partition "
                    f"of 0..{self.dim - 1} (got {len(covered)} indices, unique={len(set(covered))})"
                )

            cont_set = set(self.continuous_indices)
            if len(cont_set) != len(self.continuous_indices):
                raise ValueError(f"{self.name}: duplicate indices in continuous_indices")
            cat_cols: list[int] = []
            for s, e in self.onehot_groups:
                if not (0 <= s < e <= self.dim):
                    raise ValueError(f"{self.name}: invalid One-Hot group bounds {(s, e)} for dim={self.dim}")
                cat_cols.extend(range(s, e))
            if len(set(cat_cols)) != len(cat_cols):
                raise ValueError(f"{self.name}: overlapping intervals in onehot_groups")
            if cont_set & set(cat_cols):
                raise ValueError(f"{self.name}: continuous_indices overlap with onehot_groups")
            if cont_set | set(cat_cols) != set(range(self.dim)):
                raise ValueError(
                    f"{self.name}: continuous_indices and onehot_groups must partition 0..{self.dim - 1}"
                )

        if self.feature_space == "frozen_dense_embedding" and self.allow_coordinate_feature_masking:
            raise ValueError(
                f"{self.name}: frozen_dense_embedding cannot enable coordinate feature masking in V3"
            )


def _range_tuple(start: int, stop: int) -> tuple[int, ...]:
    return tuple(range(start, stop))


def make_cifar_patch_spec(patch_size: int = 4, *, with_frozen_backbone: bool = False) -> DatasetSpecV3:
    """Build raw 32x32x3 CHW CIFAR-10 spatial grid patch specification."""
    if 32 % patch_size != 0 or patch_size not in (4, 8, 16):
        raise ValueError(f"Unsupported CIFAR-10 spatial patch_size={patch_size}")
    units: list[SemanticUnit] = []
    for r0 in range(0, 32, patch_size):
        for c0 in range(0, 32, patch_size):
            idx = tuple(
                ch * 1024 + r * 32 + c
                for ch in range(3)
                for r in range(r0, r0 + patch_size)
                for c in range(c0, c0 + patch_size)
            )
            units.append(
                SemanticUnit(
                    name=f"patch_r{r0}_{r0 + patch_size}_c{c0}_{c0 + patch_size}",
                    indices=idx,
                    kind="spatial_patch",
                )
            )
    return DatasetSpecV3(
        name=f"cifar10_raw_patch{patch_size}" + ("_reencoded" if with_frozen_backbone else ""),
        modality="vision",
        feature_space="raw_pixels_chw",
        dim=3072,
        n_classes=10,
        semantic_units=tuple(units),
        continuous_indices=_range_tuple(0, 3072),
        onehot_groups=(),
        allow_coordinate_feature_masking=True,
        allow_predictor_internal_probing=True,
        requires_encoder_cost_accounting=bool(with_frozen_backbone),
        primary_metrics=("accuracy", "macro_f1"),
        role="primary_vision_input_space",
    )


def expand_credit_pay_status_onehot(
    X: np.ndarray,
    status_codes: tuple[int, ...] = CREDIT_STATUS_CODES,
    *,
    int_tol: float = 1e-5,
) -> np.ndarray:
    """Convert raw Credit-Card PAY_0..PAY_6 (cols 2..8) integer codes into clean One-Hot blocks.

    Layout of returned (N, 95) float32 array when using default 11 status codes (+1 'other' bucket):
      - [0:2]   continuous: LIMIT_BAL, AGE
      - [2:14]  continuous: BILL_AMT1..6 (6) + PAY_AMT1..6 (6)
      - [14:86] categorical One-Hot: PAY_0..PAY_6 (6 months x 12 status buckets = 72)
      - [86:95] categorical One-Hot: SEX (2) + EDUCATION (4) + MARRIAGE (3)
    Pure row-wise deterministic encoding (zero cross-sample statistics). Rejects non-finite or
    already-standardized fractional inputs on `PAY_0..PAY_6`.
    """
    arr = np.asarray(X, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != 29:
        raise ValueError(f"Expected Credit-Card (N, 29) array, got shape={arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Credit-Card input array contains NaN or Inf values")

    pay_raw = arr[:, 2:8]
    rounded_f = np.rint(pay_raw)
    if len(arr) > 0 and float(np.max(np.abs(pay_raw - rounded_f))) > int_tol:
        raise ValueError(
            "expand_credit_pay_status_onehot requires raw integer-valued PAY_0..PAY_6 status codes "
            "in columns 2..8; received fractional (likely pre-standardized) values."
        )

    n = arr.shape[0]
    k_codes = len(status_codes) + 1  # last slot is unseen/other status code
    pay_blocks = np.zeros((n, 6 * k_codes), dtype=np.float32)
    rounded = rounded_f.astype(np.int64)
    code_to_pos = {code: pos for pos, code in enumerate(status_codes)}
    for m in range(6):
        col = rounded[:, m]
        slot = np.full(n, len(status_codes), dtype=np.int64)
        for code, pos in code_to_pos.items():
            slot[col == code] = pos
        pay_blocks[np.arange(n), m * k_codes + slot] = 1.0
    return np.concatenate(
        [arr[:, 0:2], arr[:, 8:20], pay_blocks, arr[:, 20:29]],
        axis=1,
    ).astype(np.float32, copy=False)


def remap_covertype_top4(
    raw_labels: np.ndarray,
    top_classes: tuple[int, ...] = COVERTYPE_TOP4_CLASSES,
) -> tuple[np.ndarray, np.ndarray]:
    """Filter Covertype raw 1..7 labels to the Top-4 tree species and map to contiguous `0..3`.

    Returns `(keep_mask, y_remapped)` where `keep_mask` has shape `(N,)` bool and `y_remapped`
    has shape `(keep_mask.sum(),)` int64 with values in `{0, ..., len(top_classes) - 1}`.
    """
    raw = np.asarray(raw_labels)
    if raw.ndim != 1 or len(raw) == 0:
        raise ValueError(f"Expected non-empty 1D raw_labels array, got shape={raw.shape}")
    if not np.all(np.isfinite(raw)):
        raise ValueError("raw_labels contains non-finite entries")
    raw_int = np.rint(raw).astype(np.int64)
    if np.max(np.abs(raw - raw_int)) > 1e-6:
        raise ValueError("raw_labels must contain integer class IDs")
    if len(top_classes) < 2 or len(set(top_classes)) != len(top_classes):
        raise ValueError(f"top_classes must contain >= 2 unique class IDs, got {top_classes}")

    keep_mask = np.isin(raw_int, np.asarray(top_classes, dtype=np.int64))
    filtered = raw_int[keep_mask]
    remapped = np.empty(len(filtered), dtype=np.int64)
    for new_id, orig_cls in enumerate(top_classes):
        remapped[filtered == orig_cls] = new_id
    return keep_mask, remapped


def _build_registry() -> dict[str, DatasetSpecV3]:
    adult = DatasetSpecV3(
        name="adult",
        modality="tabular",
        feature_space="raw_attributes",
        dim=91,
        n_classes=2,
        semantic_units=(
            SemanticUnit("age", (0,), "continuous"),
            SemanticUnit("education-num", (1,), "continuous"),
            SemanticUnit("capital-gain", (2,), "continuous", zero_inflated=True),
            SemanticUnit("capital-loss", (3,), "continuous", zero_inflated=True),
            SemanticUnit("hours-per-week", (4,), "continuous"),
            SemanticUnit("workclass", _range_tuple(5, 14), "onehot"),
            SemanticUnit("marital-status", _range_tuple(14, 21), "onehot"),
            SemanticUnit("occupation", _range_tuple(21, 36), "onehot"),
            SemanticUnit("relationship", _range_tuple(36, 42), "onehot"),
            SemanticUnit("race", _range_tuple(42, 47), "onehot"),
            SemanticUnit("sex", _range_tuple(47, 49), "onehot"),
            SemanticUnit("native-country", _range_tuple(49, 91), "onehot"),
        ),
        continuous_indices=(0, 1, 2, 3, 4),
        onehot_groups=((5, 14), (14, 21), (21, 36), (36, 42), (42, 47), (47, 49), (49, 91)),
        allow_coordinate_feature_masking=True,
        allow_predictor_internal_probing=True,
        requires_encoder_cost_accounting=False,
        primary_metrics=("binary_f1", "accuracy"),
    )

    bank = DatasetSpecV3(
        name="bank_marketing",
        modality="tabular",
        feature_space="raw_attributes",
        dim=50,
        n_classes=2,
        semantic_units=(
            SemanticUnit("age", (0,), "continuous"),
            SemanticUnit("balance", (1,), "continuous"),
            SemanticUnit("day", (2,), "continuous"),
            SemanticUnit("campaign", (3,), "continuous"),
            SemanticUnit(
                "prior_campaign_history",
                (4, 5, 46, 47, 48, 49),
                "coupled_mixed",
                note="Couples pdays, previous, and poutcome One-Hot to avoid impossible states.",
            ),
            SemanticUnit("job", _range_tuple(6, 18), "onehot"),
            SemanticUnit("marital", _range_tuple(18, 21), "onehot"),
            SemanticUnit("education", _range_tuple(21, 25), "onehot"),
            SemanticUnit("default", _range_tuple(25, 27), "onehot"),
            SemanticUnit("housing", _range_tuple(27, 29), "onehot"),
            SemanticUnit("loan", _range_tuple(29, 31), "onehot"),
            SemanticUnit("contact", _range_tuple(31, 34), "onehot"),
            SemanticUnit("month", _range_tuple(34, 46), "onehot"),
        ),
        continuous_indices=(0, 1, 2, 3, 4, 5),
        onehot_groups=(
            (6, 18),
            (18, 21),
            (21, 25),
            (25, 27),
            (27, 29),
            (29, 31),
            (31, 34),
            (34, 46),
            (46, 50),
        ),
        allow_coordinate_feature_masking=True,
        allow_predictor_internal_probing=True,
        requires_encoder_cost_accounting=False,
        primary_metrics=("binary_f1",),
        supports_chronological_split=True,
    )

    credit = DatasetSpecV3(
        name="credit_card_default",
        modality="tabular",
        feature_space="raw_attributes",
        dim=29,
        n_classes=2,
        semantic_units=(
            SemanticUnit("LIMIT_BAL", (0,), "continuous"),
            SemanticUnit("AGE", (1,), "continuous"),
            SemanticUnit(
                "repayment_status_seq",
                _range_tuple(2, 8),
                "ordinal_seq",
                note="6-month repayment status codes PAY_0..PAY_6.",
            ),
            SemanticUnit(
                "bill_amt_seq",
                _range_tuple(8, 14),
                "collinear_seq",
                note="6-month collinear statement balances BILL_AMT1..6.",
            ),
            SemanticUnit(
                "pay_amt_seq",
                _range_tuple(14, 20),
                "collinear_seq",
                note="6-month payment amounts PAY_AMT1..6.",
            ),
            SemanticUnit("SEX", _range_tuple(20, 22), "onehot"),
            SemanticUnit("EDUCATION", _range_tuple(22, 26), "onehot"),
            SemanticUnit("MARRIAGE", _range_tuple(26, 29), "onehot"),
        ),
        continuous_indices=_range_tuple(0, 20),
        onehot_groups=((20, 22), (22, 26), (26, 29)),
        allow_coordinate_feature_masking=True,
        allow_predictor_internal_probing=True,
        requires_encoder_cost_accounting=False,
        primary_metrics=("binary_f1", "accuracy"),
    )

    credit_pay_onehot_groups = tuple((14 + 12 * m, 14 + 12 * (m + 1)) for m in range(6)) + (
        (86, 88),
        (88, 92),
        (92, 95),
    )
    credit_cat_pay = DatasetSpecV3(
        name="credit_card_default_cat_pay",
        modality="tabular",
        feature_space="raw_attributes",
        dim=95,
        n_classes=2,
        semantic_units=(
            SemanticUnit("LIMIT_BAL", (0,), "continuous"),
            SemanticUnit("AGE", (1,), "continuous"),
            SemanticUnit("bill_amt_seq", _range_tuple(2, 8), "collinear_seq"),
            SemanticUnit("pay_amt_seq", _range_tuple(8, 14), "collinear_seq"),
            SemanticUnit("repayment_status_seq_onehot", _range_tuple(14, 86), "onehot"),
            SemanticUnit("SEX", _range_tuple(86, 88), "onehot"),
            SemanticUnit("EDUCATION", _range_tuple(88, 92), "onehot"),
            SemanticUnit("MARRIAGE", _range_tuple(92, 95), "onehot"),
        ),
        continuous_indices=_range_tuple(0, 14),
        onehot_groups=credit_pay_onehot_groups,
        allow_coordinate_feature_masking=True,
        allow_predictor_internal_probing=True,
        requires_encoder_cost_accounting=False,
        primary_metrics=("binary_f1", "accuracy"),
    )

    cov_units = (
        SemanticUnit("Elevation", (0,), "continuous"),
        SemanticUnit(
            "terrain_solar_geometry",
            (1, 2, 6, 7, 8),
            "coupled_mixed",
            note="Geometrically coupled Aspect, Slope, and Hillshade_9am/Noon/3pm.",
        ),
        SemanticUnit("Horizontal_Distance_To_Hydrology", (3,), "continuous"),
        SemanticUnit("Vertical_Distance_To_Hydrology", (4,), "continuous"),
        SemanticUnit("Horizontal_Distance_To_Roadways", (5,), "continuous"),
        SemanticUnit("Horizontal_Distance_To_Fire_Points", (9,), "continuous"),
        SemanticUnit("wilderness", _range_tuple(10, 14), "onehot"),
        SemanticUnit("soil", _range_tuple(14, 54), "onehot"),
    )
    covertype = DatasetSpecV3(
        name="covertype",
        modality="tabular",
        feature_space="raw_attributes",
        dim=54,
        n_classes=4,
        semantic_units=cov_units,
        continuous_indices=_range_tuple(0, 10),
        onehot_groups=((10, 14), (14, 54)),
        allow_coordinate_feature_masking=True,
        allow_predictor_internal_probing=True,
        requires_encoder_cost_accounting=False,
        primary_metrics=("macro_f1", "accuracy"),
        supports_multiclass_top4=True,
    )
    covertype_binary = DatasetSpecV3(
        name="covertype_binary",
        modality="tabular",
        feature_space="raw_attributes",
        dim=54,
        n_classes=2,
        semantic_units=cov_units,
        continuous_indices=_range_tuple(0, 10),
        onehot_groups=((10, 14), (14, 54)),
        allow_coordinate_feature_masking=True,
        allow_predictor_internal_probing=True,
        requires_encoder_cost_accounting=False,
        primary_metrics=("accuracy",),
        role="compatibility_binary_track",
        supports_multiclass_top4=False,
    )

    cifar_frozen = DatasetSpecV3(
        name="cifar10",
        modality="vision",
        feature_space="frozen_dense_embedding",
        dim=512,
        n_classes=10,
        semantic_units=(),
        continuous_indices=(),
        onehot_groups=(),
        allow_coordinate_feature_masking=False,
        allow_predictor_internal_probing=True,
        requires_encoder_cost_accounting=False,
        primary_metrics=("accuracy", "macro_f1"),
        role="model_space_only_frozen_gap",
    )

    ag_news_frozen = DatasetSpecV3(
        name="ag_news",
        modality="text",
        feature_space="frozen_dense_embedding",
        dim=384,
        n_classes=4,
        semantic_units=(),
        continuous_indices=(),
        onehot_groups=(),
        allow_coordinate_feature_masking=False,
        allow_predictor_internal_probing=True,
        requires_encoder_cost_accounting=False,
        primary_metrics=("accuracy", "macro_f1"),
        role="primary_text_model_space_only",
    )

    ag_news_raw = DatasetSpecV3(
        name="ag_news_raw_text",
        modality="text",
        feature_space="raw_text_or_lexical",
        dim=None,
        n_classes=4,
        semantic_units=(),
        continuous_indices=(),
        onehot_groups=(),
        allow_coordinate_feature_masking=True,
        allow_predictor_internal_probing=True,
        requires_encoder_cost_accounting=True,
        primary_metrics=("accuracy", "macro_f1"),
        role="primary_text_input_space",
    )

    civil_frozen = DatasetSpecV3(
        name="civilcomments",
        modality="text",
        feature_space="frozen_dense_embedding",
        dim=384,
        n_classes=2,
        semantic_units=(),
        continuous_indices=(),
        onehot_groups=(),
        allow_coordinate_feature_masking=False,
        allow_predictor_internal_probing=True,
        requires_encoder_cost_accounting=False,
        primary_metrics=("binary_f1",),
        role="stress_platform_text_model_space_only",
    )

    civil_raw = DatasetSpecV3(
        name="civilcomments_raw_text",
        modality="text",
        feature_space="raw_text_or_lexical",
        dim=None,
        n_classes=2,
        semantic_units=(),
        continuous_indices=(),
        onehot_groups=(),
        allow_coordinate_feature_masking=True,
        allow_predictor_internal_probing=True,
        requires_encoder_cost_accounting=True,
        primary_metrics=("binary_f1",),
        role="stress_platform_text_input_space",
    )

    return {
        "adult": adult,
        "bank_marketing": bank,
        "credit_card_default": credit,
        "credit_card_default_cat_pay": credit_cat_pay,
        "covertype": covertype,
        "covertype_binary": covertype_binary,
        "cifar10": cifar_frozen,
        "cifar10_raw_pixels": make_cifar_patch_spec(8, with_frozen_backbone=False),
        "cifar10_raw_patch8": make_cifar_patch_spec(8, with_frozen_backbone=False),
        "cifar10_raw_patch4": make_cifar_patch_spec(4, with_frozen_backbone=False),
        "cifar10_raw_patch8_reencoded": make_cifar_patch_spec(8, with_frozen_backbone=True),
        "cifar10_raw_patch4_reencoded": make_cifar_patch_spec(4, with_frozen_backbone=True),
        "ag_news": ag_news_frozen,
        "ag_news_raw_text": ag_news_raw,
        "civilcomments": civil_frozen,
        "civilcomments_raw_text": civil_raw,
    }


REGISTRY_V3: dict[str, DatasetSpecV3] = _build_registry()


def get_v3_spec(name: str) -> DatasetSpecV3:
    """Return the locked Protocol V3 specification for `name`."""
    if name not in REGISTRY_V3:
        raise KeyError(f"Unknown V3 dataset spec {name!r}; available={sorted(REGISTRY_V3)}")
    return REGISTRY_V3[name]
