"""Programmatic fairness, sample-wise purity, coalition-invariance & modality guards for V3."""

from __future__ import annotations

import copy
import functools
import inspect
import types
from typing import Any, Callable, Mapping, Sequence
import numpy as np

from .schema_v3 import DatasetSpecV3


class PurityViolationError(ValueError):
    """Raised when a masking or probing operator leaks cross-sample D_val features or labels."""


class CoalitionInvarianceError(ValueError):
    """Raised when a masking operator T_S varies across coalitions S (violating Null-Player)."""


class ModalityMaskViolationError(ValueError):
    """Raised when dense frozen embedding coordinate jitter is used as an input feature mask."""


class CostAccountingError(ValueError):
    """Raised when input-space masking requires backbone re-encoding without recording encoder cost."""


def _clone_value(val: Any, _memo: dict[int, Any] | None = None) -> Any:
    """Recursively deep-clone values (with cycle memo), including nested closures, partials & wrappers."""
    if isinstance(val, (int, float, bool, str, bytes, type(None), slice, range)):
        return val
    if isinstance(val, (types.ModuleType, type, types.BuiltinFunctionType, types.BuiltinMethodType)):
        return val
    if _memo is None:
        _memo = {}
    obj_id = id(val)
    if obj_id in _memo:
        return _memo[obj_id]
    if isinstance(val, np.ndarray):
        cloned_arr = val.copy()
        _memo[obj_id] = cloned_arr
        return cloned_arr
    if isinstance(val, (types.FunctionType, types.MethodType, functools.partial)):
        return _clone_callable(val, _memo)
    if isinstance(val, dict):
        cloned_dict: dict[Any, Any] = {}
        _memo[obj_id] = cloned_dict
        for k, v in val.items():
            cloned_dict[k] = _clone_value(v, _memo)
        return cloned_dict
    if isinstance(val, list):
        cloned_list: list[Any] = []
        _memo[obj_id] = cloned_list
        cloned_list.extend(_clone_value(v, _memo) for v in val)
        return cloned_list
    if isinstance(val, tuple):
        cloned_tup = tuple(_clone_value(v, _memo) for v in val)
        _memo[obj_id] = cloned_tup
        return cloned_tup
    if isinstance(val, set):
        cloned_set = {_clone_value(v, _memo) for v in val}
        _memo[obj_id] = cloned_set
        return cloned_set
    if callable(val):
        return _clone_callable(val, _memo)
    try:
        return copy.deepcopy(val, _memo)
    except Exception:
        return val


def _clone_callable(fn: Callable[..., Any], _memo: dict[int, Any] | None = None) -> Callable[..., Any]:
    """Deep-clone functions, closures (including self-referential), partials, methods & instances."""
    if _memo is None:
        _memo = {}
    fn_id = id(fn)
    if fn_id in _memo:
        return _memo[fn_id]

    if isinstance(fn, functools.partial):
        cloned_func = _clone_callable(fn.func, _memo)
        cloned_args = tuple(_clone_value(a, _memo) for a in fn.args)
        cloned_kw = {k: _clone_value(v, _memo) for k, v in (fn.keywords or {}).items()}
        cloned_p = functools.partial(cloned_func, *cloned_args, **cloned_kw)
        _memo[fn_id] = cloned_p
        return cloned_p

    if isinstance(fn, types.FunctionType):
        cloned_closure = None
        empty_cells: list[types.CellType] = []
        if fn.__closure__ is not None:
            empty_cells = [types.CellType() for _ in fn.__closure__]
            cloned_closure = tuple(empty_cells)
        cloned = types.FunctionType(
            fn.__code__,
            fn.__globals__,
            fn.__name__,
            None,
            cloned_closure,
        )
        _memo[fn_id] = cloned
        cloned.__defaults__ = _clone_value(fn.__defaults__, _memo)
        cloned.__kwdefaults__ = _clone_value(fn.__kwdefaults__, _memo)
        if fn.__closure__ is not None:
            for dst_cell, src_cell in zip(empty_cells, fn.__closure__):
                try:
                    dst_cell.cell_contents = _clone_value(src_cell.cell_contents, _memo)
                except ValueError:
                    pass
        cloned.__dict__.update(_clone_value(fn.__dict__, _memo))
        return cloned

    if isinstance(fn, types.MethodType) and fn.__self__ is not None:
        cloned_self = _clone_value(fn.__self__, _memo)
        cloned_m = types.MethodType(fn.__func__, cloned_self)
        _memo[fn_id] = cloned_m
        return cloned_m

    if isinstance(fn, (types.BuiltinFunctionType, types.BuiltinMethodType, type)):
        return fn

    cls = type(fn)
    try:
        clone_obj = cls.__new__(cls)
        _memo[fn_id] = clone_obj
        if hasattr(fn, "__dict__"):
            for k, v in fn.__dict__.items():
                object.__setattr__(clone_obj, k, _clone_value(v, _memo))
        if hasattr(cls, "__slots__"):
            slots = [cls.__slots__] if isinstance(cls.__slots__, str) else cls.__slots__
            for s in slots:
                if s != "__dict__" and hasattr(fn, s):
                    object.__setattr__(clone_obj, s, _clone_value(getattr(fn, s), _memo))
        return clone_obj
    except Exception:
        try:
            return copy.deepcopy(fn, _memo)
        except Exception:
            return fn


def _snapshot_class_attrs(fn: Callable[..., Any]) -> tuple[type | None, dict[str, Any]]:
    """Snapshot user-defined mutable class attributes on custom callable instances."""
    target = fn.__self__ if isinstance(fn, types.MethodType) and fn.__self__ is not None else fn
    if isinstance(target, (types.FunctionType, functools.partial, types.BuiltinFunctionType, type)):
        return (None, {})
    cls = type(target)
    if cls.__module__ == "builtins":
        return (None, {})
    snap: dict[str, Any] = {}
    for k, v in cls.__dict__.items():
        if k.startswith("__") or inspect.isroutine(v) or isinstance(v, (property, classmethod, staticmethod)):
            continue
        snap[k] = _clone_value(v)
    return (cls, snap)


def _restore_class_attrs(cls: type | None, snap: dict[str, Any]) -> None:
    if cls is None:
        return
    for k, v in snap.items():
        try:
            setattr(cls, k, _clone_value(v))
        except Exception:
            pass


_EXPLICIT_LABEL_NAMES: frozenset[str] = frozenset(
    {"y", "y_val", "labels", "label", "target", "targets", "cls", "classes"}
)


def _is_explicit_label_param(name: str) -> bool:
    low = name.lower()
    return (
        low in _EXPLICIT_LABEL_NAMES
        or low.startswith(("y_", "label_", "target_", "cls_"))
        or low.endswith(("_y", "_labels", "_label", "_targets", "_target", "_cls"))
    )


def _collect_label_strategies(
    fn: Callable[..., Any],
) -> list[tuple[bool, Callable[[Callable[..., Any], Any, np.ndarray], Any]]]:
    """Build label-injection call strategies across ALL parameters without breaking scalar defaults.

    Raises `PurityViolationError` immediately if `fn` has > 1 mandatory parameter.
    Returns `(is_explicit_label_param, call_fn)` pairs so non-label scalar optional parameters
    (`def pure(X, scale: float = 0.5)`) can cleanly raise `TypeError`/`ValueError` and be skipped,
    while any parameter (at any position or keyword) that accepts `y_probe` and alters outputs is caught.
    """
    sig = inspect.signature(fn)
    params = list(sig.parameters.values())

    required_non_var = [
        p
        for p in params
        if p.kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        )
        and p.default is inspect.Parameter.empty
    ]
    if len(required_non_var) > 1:
        raise PurityViolationError(
            f"Axiom 1 violated: mask_fn requires mandatory extra parameter(s) "
            f"{[p.name for p in required_non_var[1:]]}; "
            "a pure input masker must operate on X_val alone without requiring validation labels."
        )

    strategies: list[tuple[bool, Callable[[Callable[..., Any], Any, np.ndarray], Any]]] = []
    pos_only_defaults: list[Any] = []

    for idx, p in enumerate(params):
        if idx == 0 and p.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            continue

        if p.kind == inspect.Parameter.POSITIONAL_ONLY:
            prefix = tuple(pos_only_defaults)
            explicit = _is_explicit_label_param(p.name)
            strategies.append(
                (
                    explicit,
                    lambda callee, x_in, lbl, pre=prefix: callee(x_in, *pre, lbl),
                )
            )
            pos_only_defaults.append(p.default)
        elif p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY):
            kw = p.name
            explicit = _is_explicit_label_param(kw)
            strategies.append(
                (
                    explicit,
                    lambda callee, x_in, lbl, k=kw: callee(x_in, **{k: lbl}),
                )
            )
        elif p.kind == inspect.Parameter.VAR_POSITIONAL:
            prefix = tuple(pos_only_defaults)
            strategies.append(
                (
                    False,
                    lambda callee, x_in, lbl, pre=prefix: callee(x_in, *pre, lbl),
                )
            )
        elif p.kind == inspect.Parameter.VAR_KEYWORD:
            # Probe all standard label kwargs jointly AND individually (in case unknown kwargs raise)
            strategies.append(
                (
                    False,
                    lambda callee, x_in, lbl: callee(
                        x_in,
                        y=lbl,
                        y_val=lbl,
                        labels=lbl,
                        label=lbl,
                        target=lbl,
                        targets=lbl,
                        cls=lbl,
                    ),
                )
            )
            for kw_cand in ("y", "y_val", "labels", "label", "target", "targets", "cls"):
                strategies.append(
                    (
                        False,
                        lambda callee, x_in, lbl, k=kw_cand: callee(x_in, **{k: lbl}),
                    )
                )

    return strategies


def verify_sample_wise_purity(
    mask_fn: Callable[..., np.ndarray],
    X_val: np.ndarray,
    y_val: np.ndarray | None = None,
    *,
    n_check: int | None = None,
    seed: int = 20261202,
    atol: float = 1e-12,
) -> dict[str, float | int | bool]:
    """Verify Axiom 1 (Sample-Wise Buyer Purity) via adversarial single-row & state-isolation tests.

    Defeats:
      1. Positional, multi-kwonly (`*, tag=None, y=None`), 3rd-arg (`X, drop=0.0, y=None`), `*args`,
         `**kwargs['target']`, and unmarked optional array label leaks — WITHOUT false-positive
         crashes on pure maskers with optional scalar parameters (`def pure(X, scale: float = 0.5)`);
      2. Prevalence/histogram leaks (`y.mean()`) via all-zeros, all-ones, inverted, permuted, and
         class-shifted label adversarial probes;
      3. `functools.partial(closure)`, wrapper-held closures, class-attribute lazy caches,
         `if len(X) > 1` batch-lazy caches, and pre-warmed row-byte memoization dictionaries;
      4. Rare/quantile-triggered cross-sample smoothers by checking ALL rows whenever `len(X) <= 200`.
    """
    X = np.asarray(X_val, dtype=np.float32)
    if X.ndim != 2 or len(X) < 2:
        raise ValueError("X_val must be a 2D array with at least 2 samples to test cross-row purity")
    if not np.all(np.isfinite(X)):
        raise ValueError("X_val must contain finite values")

    strategies = _collect_label_strategies(mask_fn)
    cls_ref, cls_snap = _snapshot_class_attrs(mask_fn)
    virgin_template = _clone_callable(mask_fn)

    def _fresh_fn() -> Callable[..., Any]:
        _restore_class_attrs(cls_ref, cls_snap)
        return _clone_callable(virgin_template)

    def _validate_out(out: Any, expected_n: int) -> np.ndarray:
        out_arr = np.asarray(out)
        if out_arr.ndim != 3 or out_arr.shape[1:] != (expected_n, X.shape[1]):
            raise PurityViolationError(
                f"Expected mask_fn output shape (K, {expected_n}, {X.shape[1]}), got {out_arr.shape}"
            )
        if not np.all(np.isfinite(out_arr)):
            raise PurityViolationError("mask_fn produced non-finite (NaN/Inf) masked values")
        return out_arr

    def _invoke_clean(callee: Callable[..., Any], arr: np.ndarray) -> np.ndarray:
        return _validate_out(callee(arr), len(arr))

    rng = np.random.default_rng(seed)

    # 1. Singleton-first, repeat idempotence, AND immediate corrupt-neighbor priming on `mask_fn`
    # Evaluating `X_corrupt_prime` BEFORE `mask_fn` ever sees `X[1:]` traps even uncloneable
    # module-global / class-attribute `if len(X) > 1 and mu is None` caches!
    s0_first = _invoke_clean(mask_fn, X[0:1])
    s0_second = _invoke_clean(mask_fn, X[0:1])
    repeat_diff = float(np.max(np.abs(s0_first - s0_second)))
    if repeat_diff > atol:
        raise PurityViolationError(
            f"Axiom 1 violated: mask_fn is stateful / non-deterministic across repeated calls on identical input "
            f"(max diff={repeat_diff:.3e})"
        )

    X_corrupt_prime = rng.normal(loc=100.0, scale=50.0, size=X.shape).astype(np.float32)
    X_corrupt_prime[0] = X[0]
    c0_prime = _invoke_clean(mask_fn, X_corrupt_prime)
    prime_diff = float(np.max(np.abs(c0_prime[:, 0, :] - s0_first[:, 0, :])))
    if not np.isfinite(prime_diff) or prime_diff > atol:
        _restore_class_attrs(cls_ref, cls_snap)
        raise PurityViolationError(
            f"Axiom 1 violated at priming check: row 0 changed when evaluated alongside corrupted "
            f"neighbor rows before seeing X_val (max diff={prime_diff:.3e})"
        )

    # 2. Multi-parameter label-independence check across prevalence-changing adversarial y probes
    clean_ref = _invoke_clean(_fresh_fn(), X)
    max_label_diff = 0.0
    if strategies:
        n = len(X)
        y_base = (
            np.asarray(y_val, dtype=np.int64)
            if y_val is not None
            else (np.arange(n, dtype=np.int64) % 2)
        )
        if y_base.shape != (n,):
            raise ValueError(f"y_val shape {y_base.shape} must match len(X_val)={n}")
        max_cls = max(1, int(np.max(y_base)))
        adversarial_ys = [
            y_base,
            np.zeros(n, dtype=np.int64),
            np.ones(n, dtype=np.int64),
            max_cls - y_base,
            rng.permutation(y_base),
            (y_base + 1) % (max_cls + 3),
        ]
        for is_explicit, strat in strategies:
            for y_probe in adversarial_ys:
                callee = _fresh_fn()
                try:
                    raw_probe = strat(callee, X, y_probe)
                except PurityViolationError:
                    _restore_class_attrs(cls_ref, cls_snap)
                    raise
                except (TypeError, ValueError, KeyError, IndexError) as exc:
                    if is_explicit:
                        _restore_class_attrs(cls_ref, cls_snap)
                        raise PurityViolationError(
                            f"Explicit label parameter rejected valid label probe: {exc}"
                        ) from exc
                    # Innocent non-label scalar/typed optional argument rejected ndarray; skip strategy
                    break
                probe_views = _validate_out(raw_probe, n)
                l_diff = float(np.max(np.abs(probe_views - clean_ref)))
                if not np.isfinite(l_diff) or l_diff > atol:
                    _restore_class_attrs(cls_ref, cls_snap)
                    raise PurityViolationError(
                        f"Axiom 1 violated: mask_fn depends on validation labels (max diff={l_diff:.3e})"
                    )
                max_label_diff = max(max_label_diff, l_diff)

    # 3. Compare primed `mask_fn` (which saw X[0:1] & X_corrupt_prime first) against virgin `clean_ref`
    base_views = _invoke_clean(mask_fn, X)
    state_order_diff = float(np.max(np.abs(base_views - clean_ref)))
    if state_order_diff > atol:
        _restore_class_attrs(cls_ref, cls_snap)
        raise PurityViolationError(
            f"Axiom 1 violated: mask_fn caches cross-sample batch state across calls "
            f"(primed vs virgin max diff={state_order_diff:.3e})"
        )

    # 4. Batch row-permutation invariance
    perm = rng.permutation(len(X))
    perm_views = _invoke_clean(_fresh_fn(), X[perm])
    perm_diff = float(np.max(np.abs(perm_views - clean_ref[:, perm, :])))
    if not np.isfinite(perm_diff) or perm_diff > atol:
        _restore_class_attrs(cls_ref, cls_snap)
        raise PurityViolationError(
            f"Axiom 1 violated: mask_fn depends on batch row order / cross-sample index (max diff={perm_diff:.3e})"
        )

    # 5. First-call isolated singleton vs corrupted-context check across rows
    if n_check is None:
        target_count = len(X) if len(X) <= 200 else min(32, len(X))
    else:
        target_count = min(int(n_check), len(X))
    if target_count <= 0:
        raise ValueError("n_check must be >= 1")
    check_rows = (
        np.arange(len(X), dtype=np.int64)
        if target_count == len(X)
        else rng.choice(len(X), size=target_count, replace=False)
    )

    max_corrupt_diff = prime_diff
    max_singleton_diff = 0.0
    for idx in check_rows:
        i = int(idx)
        single_views = _invoke_clean(_fresh_fn(), X[i : i + 1])
        s_diff = float(np.max(np.abs(single_views[:, 0, :] - clean_ref[:, i, :])))
        if not np.isfinite(s_diff) or s_diff > atol:
            _restore_class_attrs(cls_ref, cls_snap)
            raise PurityViolationError(
                f"Axiom 1 violated at row {i}: singleton batch output differs from full batch "
                f"(max diff={s_diff:.3e})"
            )
        max_singleton_diff = max(max_singleton_diff, s_diff)

        X_corrupt = rng.normal(loc=100.0, scale=50.0, size=X.shape).astype(np.float32)
        X_corrupt[i] = X[i]
        corrupt_views = _invoke_clean(_fresh_fn(), X_corrupt)
        c_diff = float(np.max(np.abs(corrupt_views[:, i, :] - single_views[:, 0, :])))
        if not np.isfinite(c_diff) or c_diff > atol:
            _restore_class_attrs(cls_ref, cls_snap)
            raise PurityViolationError(
                f"Axiom 1 violated at row {i}: masked view changed when other D_val rows j != i "
                f"were modified (max diff={c_diff:.3e})"
            )
        max_corrupt_diff = max(max_corrupt_diff, c_diff)

    # 6. Fresh unseen-row probe (catches even pre-warmed row-byte memoization dictionaries)
    x_unseen = X[0:1].copy()
    x_unseen[0, 0] = np.float32(float(x_unseen[0, 0]) + 1.234567e-3)
    unseen_single = _invoke_clean(_fresh_fn(), x_unseen)
    X_unseen_corrupt = rng.normal(loc=100.0, scale=50.0, size=X.shape).astype(np.float32)
    X_unseen_corrupt[0] = x_unseen[0]
    unseen_corrupt = _invoke_clean(_fresh_fn(), X_unseen_corrupt)
    unseen_diff = float(np.max(np.abs(unseen_corrupt[:, 0, :] - unseen_single[:, 0, :])))
    if not np.isfinite(unseen_diff) or unseen_diff > atol:
        _restore_class_attrs(cls_ref, cls_snap)
        raise PurityViolationError(
            f"Axiom 1 violated on unseen probe row: pre-warmed or memoized cross-sample dependency "
            f"detected (max diff={unseen_diff:.3e})"
        )
    max_corrupt_diff = max(max_corrupt_diff, unseen_diff)
    _restore_class_attrs(cls_ref, cls_snap)

    return {
        "passed": True,
        "checked_rows": int(len(check_rows)),
        "max_label_diff": max_label_diff,
        "max_permutation_diff": perm_diff,
        "max_corruption_diff": max_corrupt_diff,
        "max_singleton_diff": max_singleton_diff,
    }


def verify_text_sample_wise_purity(
    mask_texts_fn: Callable[..., list[list[str]]],
    texts: Sequence[str],
    y_val: np.ndarray | None = None,
    *,
    seed: int = 20261202,
) -> dict[str, int | bool]:
    """Verify Axiom 1 (Sample-Wise Buyer Purity) for raw text masking operators."""
    text_list = [str(t) for t in texts]
    if len(text_list) < 2:
        raise ValueError("texts must contain at least 2 documents to verify cross-sample purity")

    fn = mask_texts_fn.mask_texts if hasattr(mask_texts_fn, "mask_texts") else mask_texts_fn
    strategies = _collect_label_strategies(fn)
    cls_ref, cls_snap = _snapshot_class_attrs(fn)
    virgin_text_fn = _clone_callable(fn)

    def _fresh_text_fn() -> Callable[..., Any]:
        _restore_class_attrs(cls_ref, cls_snap)
        return _clone_callable(virgin_text_fn)

    def _validate_docs(out: Any, expected_n: int) -> list[list[str]]:
        if not isinstance(out, list) or not out or any(len(v) != expected_n for v in out):
            raise PurityViolationError("Text masker must return K lists each of length len(texts)")
        return out

    def _invoke_clean(callee: Callable[..., Any], docs: list[str]) -> list[list[str]]:
        return _validate_docs(callee(docs), len(docs))

    # 1. Singleton-first idempotence & immediate corrupt-neighbor priming BEFORE seeing `text_list[1:]`
    s0_a = _invoke_clean(fn, [text_list[0]])
    s0_b = _invoke_clean(fn, [text_list[0]])
    if s0_a != s0_b:
        _restore_class_attrs(cls_ref, cls_snap)
        raise PurityViolationError("Axiom 1 violated: text masker is stateful across repeated calls")

    prime_corrupt_docs = [f"prime_adversarial_doc_{j}_{seed}" for j in range(len(text_list))]
    prime_corrupt_docs[0] = text_list[0]
    c0_prime = _invoke_clean(fn, prime_corrupt_docs)
    for k in range(len(s0_a)):
        if c0_prime[k][0] != s0_a[k][0]:
            _restore_class_attrs(cls_ref, cls_snap)
            raise PurityViolationError(
                "Axiom 1 violated at priming check: masked text depends on neighbor documents"
            )

    clean_base = _invoke_clean(_fresh_text_fn(), text_list)
    primed_base = _invoke_clean(fn, text_list)
    if primed_base != clean_base:
        _restore_class_attrs(cls_ref, cls_snap)
        raise PurityViolationError("Axiom 1 violated: text masker caches cross-sample batch state")

    k_views = len(clean_base)
    rng = np.random.default_rng(seed)

    # 2. Multi-parameter label independence
    if strategies:
        n = len(text_list)
        y_base = (
            np.asarray(y_val, dtype=np.int64)
            if y_val is not None
            else (np.arange(n, dtype=np.int64) % 2)
        )
        for is_explicit, strat in strategies:
            for y_probe in (np.zeros(n, dtype=np.int64), np.ones(n, dtype=np.int64), rng.permutation(y_base)):
                callee = _fresh_text_fn()
                try:
                    raw_alt = strat(callee, text_list, y_probe)
                except PurityViolationError:
                    _restore_class_attrs(cls_ref, cls_snap)
                    raise
                except (TypeError, ValueError, KeyError, IndexError) as exc:
                    if is_explicit:
                        _restore_class_attrs(cls_ref, cls_snap)
                        raise PurityViolationError(
                            f"Explicit label parameter rejected valid label probe: {exc}"
                        ) from exc
                    break
                alt = _validate_docs(raw_alt, n)
                if alt != clean_base:
                    _restore_class_attrs(cls_ref, cls_snap)
                    raise PurityViolationError("Axiom 1 violated: text masker depends on y_val")

    # 3. Permutation invariance
    perm = rng.permutation(len(text_list)).tolist()
    perm_docs = [text_list[j] for j in perm]
    perm_out = _invoke_clean(_fresh_text_fn(), perm_docs)
    for k in range(k_views):
        if perm_out[k] != [clean_base[k][j] for j in perm]:
            _restore_class_attrs(cls_ref, cls_snap)
            raise PurityViolationError("Axiom 1 violated: text masker depends on document batch order")

    # 4. Isolated singleton vs corrupted neighbors across documents
    indices = range(len(text_list)) if len(text_list) <= 200 else rng.choice(len(text_list), size=32, replace=False)
    for idx in indices:
        i = int(idx)
        single = _invoke_clean(_fresh_text_fn(), [text_list[i]])
        corrupt_docs = [f"adversarial_noise_doc_{j}_{seed}" for j in range(len(text_list))]
        corrupt_docs[i] = text_list[i]
        corrupt = _invoke_clean(_fresh_text_fn(), corrupt_docs)
        for k in range(k_views):
            if single[k][0] != clean_base[k][i] or corrupt[k][i] != single[k][0]:
                _restore_class_attrs(cls_ref, cls_snap)
                raise PurityViolationError(
                    f"Axiom 1 violated at document {i}: masked text depends on other validation documents"
                )

    # 5. Fresh unseen-document probe (catches pre-warmed text memoization dictionaries)
    unseen_doc = f"{text_list[0]} __unseen_probe_token_{seed}__"
    unseen_single = _invoke_clean(_fresh_text_fn(), [unseen_doc])
    unseen_corrupt_batch = [f"unseen_neighbor_noise_{j}_{seed}" for j in range(len(text_list))]
    unseen_corrupt_batch[0] = unseen_doc
    unseen_corrupt = _invoke_clean(_fresh_text_fn(), unseen_corrupt_batch)
    for k in range(k_views):
        if unseen_corrupt[k][0] != unseen_single[k][0]:
            _restore_class_attrs(cls_ref, cls_snap)
            raise PurityViolationError(
                "Axiom 1 violated on unseen probe document: pre-warmed or memoized cross-document dependency detected"
            )

    _restore_class_attrs(cls_ref, cls_snap)
    return {"passed": True, "checked_docs": int(len(indices)), "n_views": k_views}


def verify_coalition_invariant_masker(
    maskers_or_views: Mapping[Any, Any] | Sequence[Any],
    X_val: np.ndarray | None = None,
    *,
    atol: float = 1e-12,
) -> dict[str, float | int | bool]:
    """Enforce Null-Player Axiom Red Line: masking operator `T` MUST be identical across all coalitions `S`.

    If `T_S` varies with coalition `S` (e.g., recomputing fill mean `mu_S` per coalition), a null
    seller whose data never changes `f_S` (`f_{S union {m*}} == f_S`) still shifts `T_S` and gets
    non-zero valuation `u(f_S o T_{S union {m*}}) - u(f_S o T_S) != 0`.
    """
    items = list(maskers_or_views.values()) if isinstance(maskers_or_views, Mapping) else list(maskers_or_views)
    if len(items) < 2:
        raise ValueError("Provide at least 2 coalition maskers or masked view arrays to verify invariance")

    def _to_views(item: Any) -> np.ndarray:
        if callable(item):
            if X_val is None:
                raise ValueError("X_val is required when verifying callable maskers across coalitions")
            return np.asarray(item(X_val), dtype=np.float64)
        return np.asarray(item, dtype=np.float64)

    ref_views = _to_views(items[0])
    max_diff = 0.0
    for idx, item in enumerate(items[1:], start=1):
        cur_views = _to_views(item)
        if cur_views.shape != ref_views.shape:
            raise CoalitionInvarianceError(
                f"Coalition {idx} masked view shape {cur_views.shape} != reference shape {ref_views.shape}"
            )
        diff = float(np.max(np.abs(cur_views - ref_views)))
        if not np.isfinite(diff) or diff > atol:
            raise CoalitionInvarianceError(
                f"Null-Player Axiom violated: masking operator varies across coalitions "
                f"(coalition {idx} max view diff={diff:.3e} > {atol:.1e}). "
                "Use a single market-fixed anchor (e.g., FixedPoolAnchorStats.from_seller_pool) for all 2^M coalitions."
            )
        max_diff = max(max_diff, diff)
    return {"passed": True, "n_coalitions_checked": len(items), "max_coalition_view_diff": max_diff}


def verify_modality_mask_legitimacy(
    spec: DatasetSpecV3,
    mode: str = "input_feature_mask",
    *,
    negative_control: bool = False,
) -> None:
    """Enforce Axiom 2 (Genuine Modality & Schema Semantics).

    Blocks coordinate zeroing on frozen dense embeddings (`512d ResNet-18 GAP` or `384d MiniLM`)
    unless explicitly isolated as `negative_control=True`, while allowing `predictor_internal_probe`
    or `unmasked`.
    """
    valid_modes = ("unmasked", "input_feature_mask", "predictor_internal_probe")
    if mode not in valid_modes:
        raise ValueError(f"Unknown probing mode {mode!r}; expected one of {valid_modes}")
    if mode == "input_feature_mask" and not spec.allow_coordinate_feature_masking and not negative_control:
        raise ModalityMaskViolationError(
            f"Axiom 2 violated on {spec.name!r} (feature_space={spec.feature_space!r}): "
            "coordinate masking on precomputed frozen dense embeddings is prohibited as a "
            "primary feature-masking method in Protocol V3. Use raw spatial patch / raw token "
            "masking (with encoder cost accounted) or predictor_internal_probe."
        )
    if mode == "predictor_internal_probe" and not spec.allow_predictor_internal_probing:
        raise ModalityMaskViolationError(
            f"Predictor-internal probing is not enabled for dataset spec {spec.name!r}."
        )


def guarded_dev_dataset(name: str):
    """Open a dataset strictly in `mode='dev'` via `exp_infra.GuardedDataset` (zero blind access)."""
    from exp_infra import GuardedDataset

    return GuardedDataset(name, mode="dev")
