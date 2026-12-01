"""Domain-independent numerical correctness criteria and sentinel checks."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
import math
import sys
from typing import Any, Callable, Mapping, Sequence

import numpy as np

# PyTorch assert_close defaults (rtol, atol), extended with IEEE/OCP FP8 machine epsilons.
DTYPE_TOLERANCES: dict[str, tuple[float, float]] = {
    "float64": (1e-7, 1e-7),
    "float32": (1.3e-6, 1e-5),
    "float16": (1e-3, 1e-5),
    "bfloat16": (1.6e-2, 1e-5),
    "float8_e4m3fn": (0.125, 1e-3),
    "float8_e4m3fnuz": (0.125, 1e-3),
    "float8_e5m2": (0.25, 1e-4),
    "float8_e5m2fnuz": (0.25, 1e-4),
}

_LOW_PRECISION_FLOATS = frozenset({
    "float16",
    "bfloat16",
    "float8_e4m3fn",
    "float8_e4m3fnuz",
    "float8_e5m2",
    "float8_e5m2fnuz",
})

_SENTINEL_BITS: dict[str, int] = {
    "float64": 0x7FF5A5A55A5A5A5A,
    "float32": 0x7FF5A5A5,
    "float16": 0x7EA5,
    "bfloat16": 0x7FA5,
    "float8_e4m3fn": 0x7F,
    "float8_e4m3fnuz": 0x80,
    "float8_e5m2": 0x7D,
    "float8_e5m2fnuz": 0x80,
    "int8": -91,
    "uint8": 0xA5,
    "int16": -23131,
    "uint16": 0xA55A,
    "int32": -2147483643,
    "uint32": 0xA5A55A5A,
    "int64": -9223372036854775803,
    "uint64": 0xA5A55A5A5A5AA5A5,
    "bool": 1,
}


@dataclass(frozen=True)
class ToleranceOverride:
    """Explicit per-case tolerance override with mandatory justification."""

    atol: float
    rtol: float = 0.0
    reason: str = ""
    citation: str = ""
    allow_same_fallback: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.reason, str) or not self.reason.strip():
            raise ValueError("ToleranceOverride requires a non-empty reason")
        if (
            not isinstance(self.atol, (int, float))
            or not isinstance(self.rtol, (int, float))
            or isinstance(self.atol, bool)
            or isinstance(self.rtol, bool)
            or not math.isfinite(self.atol)
            or not math.isfinite(self.rtol)
            or self.atol < 0.0
            or self.rtol < 0.0
        ):
            raise ValueError("ToleranceOverride requires finite nonnegative atol and rtol")


@dataclass(frozen=True)
class ProbeSpec:
    """Bit-exact semantic probe detecting a specific forbidden transformation."""

    forbidden_transform: str
    check_signed_zero: bool = True
    check_nan_payload: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.forbidden_transform, str) or not self.forbidden_transform.strip():
            raise ValueError("ProbeSpec requires a non-empty forbidden_transform")


@dataclass(frozen=True)
class IndexLookupSpec:
    """Verify tie-tolerant indices by bounds, uniqueness, and gathered source values."""

    source_values: Any
    axis: int = -1
    unique: bool = True
    fp64_source_values: Any = None
    override: ToleranceOverride | None = None


LeafSpec = ToleranceOverride | ProbeSpec | IndexLookupSpec | None


@dataclass(frozen=True)
class FailurePoint:
    flat_index: int
    coordinates: tuple[int, ...]
    compiled: float | int | bool
    reference: float | int | bool
    fp64: float | int | bool


def _json_safe(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        if math.isnan(value):
            return "nan"
        return "inf" if value > 0 else "-inf"
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


@dataclass
class LeafVerdict:
    path: str
    dtype: str
    shape: tuple[int, ...]
    passed: bool
    criterion: str
    tolerance_source: str
    rtol: float
    atol: float
    k_multiplier: float | None = None
    fp64_rms: float | None = None
    compiled_rmse: float | None = None
    reference_rmse: float | None = None
    rmse_ratio: float | None = None
    compiled_max_abs: float | None = None
    reference_max_abs: float | None = None
    max_abs_ratio: float | None = None
    max_diff_vs_reference: float | None = None
    bit_exact_vs_reference: bool | None = None
    first_failure: FailurePoint | None = None
    next_action: str | None = None
    message: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out = _json_safe(asdict(self))
        out["shape"] = list(self.shape)
        if self.first_failure is not None:
            out["first_failure"]["coordinates"] = list(self.first_failure.coordinates)
        return out


@dataclass
class NumericalVerdict:
    passed: bool
    criterion: str
    permissions: dict[str, Any] = field(default_factory=dict)
    reference_source: str = "oracle"
    leaves: list[LeafVerdict] = field(default_factory=list)
    unwritten_checked: int = 0
    next_action: str | None = None
    summary: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "criterion": self.criterion,
            "reference_source": self.reference_source,
            "permissions": _json_safe(dict(self.permissions)),
            "unwritten_checked": self.unwritten_checked,
            "next_action": self.next_action,
            "summary": self.summary,
            "leaves": [leaf.to_dict() for leaf in self.leaves],
        }


class NumericalFailure(AssertionError):
    """Assertion failure carrying the full structured NumericalVerdict."""

    def __init__(self, verdict: NumericalVerdict) -> None:
        self.verdict = verdict
        super().__init__(verdict.summary)


@dataclass
class _DecodedLeaf:
    dtype: str
    kind: str  # "float", "int", "uint", "bool"
    shape: tuple[int, ...]
    values: np.ndarray  # float64 for float, int64 for int, uint64 for uint, bool_ for bool
    bits: np.ndarray  # unsigned integer bit pattern of exact storage width


def _ml_dtype_name(dt: np.dtype) -> str:
    name = dt.name
    if name in DTYPE_TOLERANCES or name in _SENTINEL_BITS:
        return name
    return str(dt)


def _decode_leaf(value: Any) -> _DecodedLeaf:
    torch = sys.modules.get("torch")
    if torch is not None and isinstance(value, torch.Tensor):
        if value.is_complex() or getattr(value, "is_quantized", False):
            raise TypeError(f"unsupported torch.Tensor dtype {value.dtype} for numerical verification")
        t = value.detach().cpu().contiguous()
        dtype_name = str(t.dtype).removeprefix("torch.")
        shape = tuple(int(d) for d in t.shape)
        width = t.element_size()
        int_views = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}
        if width not in int_views:
            raise TypeError(
                f"unsupported torch.Tensor dtype {t.dtype} (element_size={width}) for numerical verification"
            )
        bits = t.view(int_views[width]).numpy().view(f"u{width}").reshape(shape).copy()
        if t.dtype == torch.bool:
            return _DecodedLeaf("bool", "bool", shape, t.numpy().copy(), bits)
        if t.is_floating_point():
            if dtype_name not in DTYPE_TOLERANCES:
                raise TypeError(f"unsupported floating-point dtype {t.dtype} for numerical verification")
            return _DecodedLeaf(dtype_name, "float", shape, t.to(torch.float64).numpy().copy(), bits)
        if dtype_name in {"uint8", "uint16", "uint32", "uint64"}:
            u64 = bits.copy() if width == 8 else bits.astype(np.uint64)
            return _DecodedLeaf(dtype_name, "uint", shape, u64, bits)
        if dtype_name in {"int8", "int16", "int32", "int64"}:
            i64 = bits.view(f"i{width}").astype(np.int64, copy=True)
            return _DecodedLeaf(dtype_name, "int", shape, i64, bits)
        raise TypeError(f"unsupported torch.Tensor dtype {t.dtype} for numerical verification")

    if isinstance(value, (bool, np.bool_)):
        arr = np.asarray(value, dtype=np.bool_)
        return _DecodedLeaf("bool", "bool", (), arr, arr.view(np.uint8))
    if isinstance(value, (int, np.integer)):
        arr = np.asarray(value)
        name = _ml_dtype_name(arr.dtype)
        width = arr.dtype.itemsize
        bits = arr.view(f"u{width}").copy()
        if arr.dtype.kind == "u":
            return _DecodedLeaf(name, "uint", (), arr.astype(np.uint64), bits)
        return _DecodedLeaf(name, "int", (), arr.astype(np.int64), bits)
    if isinstance(value, (float, np.floating)):
        arr = np.asarray(value)
        name = _ml_dtype_name(arr.dtype)
        if name not in DTYPE_TOLERANCES:
            raise TypeError(f"unsupported floating-point dtype {arr.dtype!r} for numerical verification")
        width = arr.dtype.itemsize
        bits = np.ascontiguousarray(arr).view(f"u{width}").copy()
        return _DecodedLeaf(name, "float", (), arr.astype(np.float64), bits)

    if isinstance(value, np.ndarray):
        arr = np.ascontiguousarray(value)
        name = _ml_dtype_name(arr.dtype)
        shape = tuple(int(d) for d in arr.shape)
        width = arr.dtype.itemsize
        if width not in (1, 2, 4, 8) or arr.dtype.kind in {"c", "O", "S", "U", "M", "m"}:
            raise TypeError(f"unsupported numpy array dtype {arr.dtype!r} for numerical verification")
        bits = arr.view(f"u{width}").reshape(shape).copy()
        if arr.dtype == np.bool_:
            return _DecodedLeaf("bool", "bool", shape, arr.copy(), bits)
        if arr.dtype.kind == "f" or name in DTYPE_TOLERANCES:
            if name not in DTYPE_TOLERANCES:
                raise TypeError(f"unsupported floating-point dtype {arr.dtype!r} for numerical verification")
            if name in {"bfloat16", "float8_e4m3fn", "float8_e4m3fnuz", "float8_e5m2", "float8_e5m2fnuz"}:
                if arr.dtype.kind == "V" or arr.dtype == np.uint16 or arr.dtype == np.uint8:
                    import torch as th

                    t_dt = getattr(th, name, None)
                    if isinstance(t_dt, th.dtype):
                        f64 = th.from_numpy(bits).view(t_dt).to(th.float64).numpy().copy()
                    else:
                        try:
                            import ml_dtypes

                            ml_dt = np.dtype(getattr(ml_dtypes, name))
                        except (ImportError, AttributeError) as exc:
                            raise TypeError(
                                f"dtype {name!r} is not supported by installed torch ({th.__version__}) or ml_dtypes"
                            ) from exc
                        f64 = bits.view(ml_dt).astype(np.float64)
                else:
                    f64 = arr.astype(np.float64)
            else:
                f64 = arr.astype(np.float64)
            return _DecodedLeaf(name, "float", shape, f64, bits)
        if arr.dtype.kind == "u":
            return _DecodedLeaf(name, "uint", shape, arr.astype(np.uint64), bits)
        if arr.dtype.kind == "i":
            return _DecodedLeaf(name, "int", shape, arr.astype(np.int64), bits)
        raise TypeError(f"unsupported numpy array dtype {arr.dtype!r} for numerical verification")

    raise TypeError(f"unsupported output leaf type: {type(value).__name__}")


def _round_fp64_to_dtype(fp64_values: np.ndarray, dtype_name: str) -> np.ndarray:
    if dtype_name == "float64":
        return fp64_values
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        if dtype_name == "float32":
            return fp64_values.astype(np.float32).astype(np.float64)
        if dtype_name == "float16":
            return fp64_values.astype(np.float16).astype(np.float64)
    import torch

    t_dt = getattr(torch, dtype_name, None)
    if isinstance(t_dt, torch.dtype):
        t64 = torch.from_numpy(np.ascontiguousarray(fp64_values, dtype=np.float64))
        return t64.to(t_dt).to(torch.float64).numpy()
    try:
        import ml_dtypes

        ml_dt = np.dtype(getattr(ml_dtypes, dtype_name))
    except (ImportError, AttributeError) as exc:
        raise TypeError(
            f"dtype {dtype_name!r} is not supported by installed torch ({torch.__version__}) or ml_dtypes"
        ) from exc
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        return fp64_values.astype(ml_dt).astype(np.float64)


def _nonfinite_class(arr: np.ndarray) -> np.ndarray:
    """0=finite, 1=NaN, 2=+Inf, 3=-Inf."""
    cls = np.zeros(arr.shape, dtype=np.uint8)
    cls[np.isnan(arr)] = 1
    cls[np.isposinf(arr)] = 2
    cls[np.isneginf(arr)] = 3
    return cls


def _dynamo_k_multiplier(dtype_name: str, shape: tuple[int, ...]) -> float:
    numel = math.prod(shape) if shape else 1
    k = 3.0 if dtype_name in _LOW_PRECISION_FLOATS else 2.0
    if numel <= 10:
        return 10.0
    if numel <= 500:
        return 8.0
    if numel < 1000 or (len(shape) == 4 and shape[-1] == 1 and shape[-2] == 1):
        return max(k, 3.0)
    return k


def _coords(flat_index: int, shape: tuple[int, ...]) -> tuple[int, ...]:
    if not shape:
        return ()
    return tuple(int(c) for c in np.unravel_index(flat_index, shape))


def _has_active_approx_permissions(permissions: Mapping[str, Any]) -> bool:
    if not permissions:
        return False
    fastmath = str(permissions.get("fastmath", "none"))
    if fastmath not in ("", "none", "None"):
        return True
    denorm = str(permissions.get("denormal_mode", "ieee,ieee"))
    if denorm not in ("", "ieee", "ieee,ieee", "None"):
        return True
    for dev in permissions.get("deviations") or ():
        eff = dev.get("effective", "") if isinstance(dev, Mapping) else str(dev)
        if eff not in ("", "ieee", "ieee,ieee", "none", "source", "strict", "unspecified"):
            return True
    if permissions.get("approximate_ops") or permissions.get("ir_permissions"):
        return True
    numerics = str(permissions.get("numerics", "source"))
    if numerics not in ("", "source", "strict", "None"):
        return True
    if permissions.get("allow_subnormal_ftz"):
        return True
    return False


def _diagnose_float_failure(
    *,
    rmse_ok: bool,
    max_abs_ok: bool,
    compiled_rmse: float,
    reference_rmse: float,
    k: float,
    slack: float,
    permissions: Mapping[str, Any],
) -> str:
    if rmse_ok and not max_abs_ok:
        return (
            "outlier_element: RMSE passed k-factor check but max_abs exceeded 10x reference; "
            "inspect boundary/tail mask, branch threshold, or local afn/arcp/ftz permission"
        )
    if _has_active_approx_permissions(permissions):
        return (
            "numerical_permission: check active permissions in inspect against reference contract; "
            "if authorized, derive ULP error bound and register ToleranceOverride with citation"
        )
    bound = k * reference_rmse + slack
    if bound > 0.0 and compiled_rmse <= 8.0 * bound:
        return (
            "reduction_order_or_precision: check accumulation dtype, evaluation order "
            "(I.fold vs I.ordered), or missing widening cast"
        )
    return (
        "bug_candidate: error exceeds reference noise without active approximate permission; "
        "compare IR boundaries via compilerinfra-dev compare"
    )


def seed_sentinel(buffer: Any) -> None:
    """Fill a writable tensor or array in-place with its dtype sentinel pattern."""
    torch = sys.modules.get("torch")
    if torch is not None and isinstance(buffer, torch.Tensor):
        if buffer.numel() == 0:
            return
        dtype_name = str(buffer.dtype).removeprefix("torch.")
        pattern = _SENTINEL_BITS.get(dtype_name)
        if pattern is None:
            return
        width = buffer.element_size()
        if buffer.dtype == torch.bool:
            buffer.fill_(True)
            return
        int_dtype = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[width]
        masked = pattern & ((1 << (8 * width)) - 1)
        if width > 1 and masked >= (1 << (8 * width - 1)):
            masked -= 1 << (8 * width)
        buffer.view(int_dtype).fill_(masked)
        return
    if isinstance(buffer, np.ndarray) and buffer.size > 0:
        dtype_name = _ml_dtype_name(buffer.dtype)
        pattern = _SENTINEL_BITS.get(dtype_name)
        if pattern is None:
            return
        width = buffer.dtype.itemsize
        masked = pattern & ((1 << (8 * width)) - 1)
        buffer.view(f"u{width}").fill(masked)


class SentinelGuard:
    """Allocate padded sentinel guard zones around prebound output buffers."""

    GUARD_BYTES = 256

    def __init__(self) -> None:
        self._entries: list[tuple[str, Any, Any, Any, bytes]] = []
        self._unwritten_checks: list[Callable[[], tuple[int, str | None]]] = []

    def allocate_torch(self, shape: Sequence[int], dtype_name: str, device: Any, *, label: str = "output") -> Any:
        import torch

        t_names = {
            "f16": "float16",
            "bf16": "bfloat16",
            "f32": "float32",
            "f64": "float64",
            "f8e4m3fn": "float8_e4m3fn",
            "f8e4m3fnuz": "float8_e4m3fnuz",
            "f8e5m2": "float8_e5m2",
            "f8e5m2fnuz": "float8_e5m2fnuz",
            "i8": "int8",
            "u8": "uint8",
            "i16": "int16",
            "u16": "uint16",
            "i32": "int32",
            "u32": "uint32",
            "i64": "int64",
            "u64": "uint64",
            "bool": "bool",
        }
        attr = t_names.get(dtype_name, dtype_name)
        dtype = getattr(torch, attr, None)
        if not isinstance(dtype, torch.dtype):
            raise TypeError(
                f"SentinelGuard.allocate_torch: dtype {dtype_name!r} (torch.{attr}) is not supported by torch {torch.__version__}"
            )
        width = torch.empty((), dtype=dtype).element_size()
        numel = math.prod(shape)
        guard_elems = max(1, self.GUARD_BYTES // width)
        raw = torch.empty(((2 * guard_elems + numel) * width,), dtype=torch.uint8, device=device)
        raw.fill_(0xA5)
        typed = raw.view(dtype)
        pre = typed[:guard_elems]
        active = typed[guard_elems : guard_elems + numel].reshape(tuple(shape))
        post = typed[guard_elems + numel :]
        seed_sentinel(active)
        expected = bytes([0xA5]) * (guard_elems * width)
        self._entries.append((label, pre, post, active, expected))
        return active

    def allocate_numpy(self, shape: Sequence[int], dtype_name: str, *, label: str = "output") -> np.ndarray:
        np_map = {
            "f16": np.dtype("float16"),
            "f32": np.dtype("float32"),
            "f64": np.dtype("float64"),
            "i8": np.dtype("int8"),
            "u8": np.dtype("uint8"),
            "i16": np.dtype("int16"),
            "i32": np.dtype("int32"),
            "i64": np.dtype("int64"),
            "bool": np.dtype("bool"),
        }
        if dtype_name in np_map:
            dtype = np_map[dtype_name]
        else:
            import ml_dtypes

            dtype = np.dtype(getattr(ml_dtypes, {"bf16": "bfloat16", "f8e4m3fn": "float8_e4m3fn"}.get(dtype_name, dtype_name)))
        width = dtype.itemsize
        numel = math.prod(shape)
        guard_elems = max(1, self.GUARD_BYTES // width)
        raw = np.full((2 * guard_elems + numel) * width, 0xA5, dtype=np.uint8)
        typed = raw.view(dtype)
        pre = typed[:guard_elems]
        active = typed[guard_elems : guard_elems + numel].reshape(tuple(shape))
        post = typed[guard_elems + numel :]
        seed_sentinel(active)
        expected = bytes([0xA5]) * (guard_elems * width)
        self._entries.append((label, pre, post, active, expected))
        return active

    def reset(self) -> None:
        torch = sys.modules.get("torch")
        for _, pre, post, active, _ in self._entries:
            if torch is not None and isinstance(pre, torch.Tensor):
                pre.view(torch.uint8).fill_(0xA5)
                post.view(torch.uint8).fill_(0xA5)
            else:
                pre.view(np.uint8).fill(0xA5)
                post.view(np.uint8).fill(0xA5)
            seed_sentinel(active)

    def expect_unwritten(self, buffer: Any, unwritten_mask: Any, expected_value: Any, *, label: str = "inactive") -> None:
        def _check() -> tuple[int, str | None]:
            dec_buf = _decode_leaf(buffer)
            dec_mask = _decode_leaf(unwritten_mask)
            mask = dec_mask.values.astype(bool)
            count = int(mask.sum())
            if count == 0:
                return 0, None
            dec_exp = _decode_leaf(expected_value)
            exp_vals = np.broadcast_to(dec_exp.values, dec_buf.shape)[mask]
            act_vals = dec_buf.values[mask]
            if not np.array_equal(act_vals, exp_vals, equal_nan=True):
                bad = int(np.flatnonzero(~(act_vals == exp_vals))[0])
                pos = int(np.flatnonzero(mask.reshape(-1))[bad])
                return count, (
                    f"unwritten region modified in {label} at flat_index={pos} "
                    f"coords={_coords(pos, dec_buf.shape)}: got {act_vals.reshape(-1)[bad]!r}, "
                    f"expected preserved {exp_vals.reshape(-1)[bad]!r}"
                )
            return count, None

        self._unwritten_checks.append(_check)

    def verify(self) -> tuple[int, str | None]:
        checked = 0
        torch = sys.modules.get("torch")
        for label, pre, post, _, expected in self._entries:
            if torch is not None and isinstance(pre, torch.Tensor):
                pre_bytes = pre.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
                post_bytes = post.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
            else:
                pre_bytes = np.ascontiguousarray(pre).view(np.uint8).tobytes()
                post_bytes = np.ascontiguousarray(post).view(np.uint8).tobytes()
            checked += 2
            if pre_bytes != expected:
                return checked, f"pre-buffer sentinel guard overwritten before {label}"
            if post_bytes != expected:
                return checked, f"post-buffer sentinel guard overwritten past {label}"
        for check in self._unwritten_checks:
            n, err = check()
            checked += n
            if err is not None:
                return checked, err
        return checked, None


def verify_indexed_values(
    source_values: Any,
    actual_indices: Any,
    reference_indices: Any,
    *,
    axis: int = -1,
    unique: bool = True,
    fp64_source_values: Any = None,
    override: ToleranceOverride | None = None,
    path: str = "indices",
    permissions: Mapping[str, Any] | None = None,
) -> LeafVerdict:
    """Verify tie-tolerant indices by checking bounds, uniqueness, and gathered values."""
    act_idx = _decode_leaf(actual_indices)
    ref_idx = _decode_leaf(reference_indices)
    if act_idx.shape != ref_idx.shape or act_idx.dtype != ref_idx.dtype:
        fp = FailurePoint(0, (), 0, 0, 0)
        return LeafVerdict(
            path=path,
            dtype=act_idx.dtype,
            shape=act_idx.shape,
            passed=False,
            criterion="index_lookup",
            tolerance_source="exact_metadata",
            rtol=0.0,
            atol=0.0,
            first_failure=fp,
            next_action="hard_check_bug: index shape or dtype differs",
            message=f"{path}: index shape/dtype mismatch ({act_idx.shape}/{act_idx.dtype} vs {ref_idx.shape}/{ref_idx.dtype})",
        )
    if act_idx.kind not in ("int", "uint"):
        raise TypeError(f"{path}: IndexLookupSpec requires integer index outputs, got {act_idx.dtype}")

    src_dec = _decode_leaf(source_values)
    fp64_src_dec = _decode_leaf(fp64_source_values) if fp64_source_values is not None else src_dec
    ndim = len(src_dec.shape)
    norm_axis = axis if axis >= 0 else ndim + axis
    extent = src_dec.shape[norm_axis]
    idx_arr = act_idx.values
    ref_arr = ref_idx.values

    oob = (idx_arr < 0) | (idx_arr >= extent)
    if np.any(oob):
        pos = int(np.flatnonzero(oob.reshape(-1))[0])
        c = _coords(pos, act_idx.shape)
        return LeafVerdict(
            path=path,
            dtype=act_idx.dtype,
            shape=act_idx.shape,
            passed=False,
            criterion="index_lookup",
            tolerance_source="index_bounds",
            rtol=0.0,
            atol=0.0,
            first_failure=FailurePoint(pos, c, int(idx_arr.reshape(-1)[pos]), int(ref_arr.reshape(-1)[pos]), int(ref_arr.reshape(-1)[pos])),
            next_action=f"hard_check_bug: index out of bounds [0, {extent})",
            message=f"{path}: index out of bounds [0, {extent}) at {c}",
        )

    if unique and act_idx.shape and act_idx.shape[norm_axis] > 1:
        sorted_idx = np.sort(idx_arr, axis=norm_axis)
        dup = np.diff(sorted_idx, axis=norm_axis) == 0
        if np.any(dup):
            dup_pos = int(np.flatnonzero(dup.reshape(-1))[0])
            c = _coords(dup_pos, dup.shape)
            return LeafVerdict(
                path=path,
                dtype=act_idx.dtype,
                shape=act_idx.shape,
                passed=False,
                criterion="index_lookup",
                tolerance_source="index_unique",
                rtol=0.0,
                atol=0.0,
                first_failure=FailurePoint(dup_pos, c, int(sorted_idx[c]), int(ref_arr[c]), int(ref_arr[c])),
                next_action="hard_check_bug: duplicate index in tie-broken selection",
                message=f"{path}: duplicate index selected at {c}",
            )

    act_picked = np.take_along_axis(src_dec.values, idx_arr.astype(np.intp), axis=norm_axis)
    ref_picked = np.take_along_axis(src_dec.values, ref_arr.astype(np.intp), axis=norm_axis)
    fp64_picked = np.take_along_axis(fp64_src_dec.values, ref_arr.astype(np.intp), axis=norm_axis)
    width = {"float16": 2, "bfloat16": 2, "float32": 4, "float64": 8}.get(src_dec.dtype, 8)
    dummy_bits = np.zeros(act_picked.shape, dtype=f"u{width}")
    picked_verdict = _evaluate_float_leaf(
        _DecodedLeaf(src_dec.dtype, "float", act_idx.shape, act_picked, dummy_bits),
        _DecodedLeaf(src_dec.dtype, "float", act_idx.shape, ref_picked, dummy_bits),
        _DecodedLeaf("float64", "float", act_idx.shape, fp64_picked, np.zeros(act_picked.shape, dtype=np.uint64)),
        override=override,
        path=f"{path}@values",
        permissions=permissions or {},
    )
    return LeafVerdict(
        path=path,
        dtype=act_idx.dtype,
        shape=act_idx.shape,
        passed=picked_verdict.passed,
        criterion=f"index_lookup({picked_verdict.criterion})",
        tolerance_source=picked_verdict.tolerance_source,
        rtol=picked_verdict.rtol,
        atol=picked_verdict.atol,
        k_multiplier=picked_verdict.k_multiplier,
        fp64_rms=picked_verdict.fp64_rms,
        compiled_rmse=picked_verdict.compiled_rmse,
        reference_rmse=picked_verdict.reference_rmse,
        rmse_ratio=picked_verdict.rmse_ratio,
        compiled_max_abs=picked_verdict.compiled_max_abs,
        reference_max_abs=picked_verdict.reference_max_abs,
        max_abs_ratio=picked_verdict.max_abs_ratio,
        first_failure=picked_verdict.first_failure,
        next_action=picked_verdict.next_action,
        message=picked_verdict.message,
    )


def _evaluate_probe_leaf(
    actual: _DecodedLeaf,
    reference: _DecodedLeaf,
    fp64: _DecodedLeaf,
    probe: ProbeSpec,
    path: str,
) -> LeafVerdict:
    if actual.kind == "float":
        act_bits = actual.bits.copy()
        ref_bits = reference.bits.copy()
        if not probe.check_signed_zero:
            zero_act = actual.values == 0.0
            zero_ref = reference.values == 0.0
            act_bits[zero_act] = 0
            ref_bits[zero_ref] = 0
        if not probe.check_nan_payload:
            nan_both = np.isnan(actual.values) & np.isnan(reference.values)
            act_bits[nan_both] = ref_bits[nan_both]
        equal_mask = act_bits == ref_bits
    else:
        equal_mask = actual.values == reference.values

    if np.all(equal_mask):
        return LeafVerdict(
            path=path,
            dtype=actual.dtype,
            shape=actual.shape,
            passed=True,
            criterion="probe",
            tolerance_source=f"probe({probe.forbidden_transform})",
            rtol=0.0,
            atol=0.0,
            compiled_rmse=0.0,
            reference_rmse=0.0,
            rmse_ratio=1.0,
            compiled_max_abs=0.0,
            reference_max_abs=0.0,
            max_abs_ratio=1.0,
        )
    pos = int(np.flatnonzero(~equal_mask.reshape(-1))[0])
    c = _coords(pos, actual.shape)
    av = float(actual.values.reshape(-1)[pos]) if actual.kind == "float" else int(actual.values.reshape(-1)[pos])
    rv = float(reference.values.reshape(-1)[pos]) if reference.kind == "float" else int(reference.values.reshape(-1)[pos])
    fv = float(fp64.values.reshape(-1)[pos]) if fp64.kind == "float" else rv
    action = f"forbidden_transform: {probe.forbidden_transform}"
    return LeafVerdict(
        path=path,
        dtype=actual.dtype,
        shape=actual.shape,
        passed=False,
        criterion="probe",
        tolerance_source=f"probe({probe.forbidden_transform})",
        rtol=0.0,
        atol=0.0,
        first_failure=FailurePoint(pos, c, av, rv, fv),
        next_action=action,
        message=(
            f"{path}: semantic probe failed ({probe.forbidden_transform}) at {c}: "
            f"compiled={av!r} (bits={int(actual.bits.reshape(-1)[pos]):#x}), "
            f"reference={rv!r} (bits={int(reference.bits.reshape(-1)[pos]):#x})"
        ),
    )


def _evaluate_exact_leaf(
    actual: _DecodedLeaf,
    reference: _DecodedLeaf,
    override: ToleranceOverride | None,
    path: str,
) -> LeafVerdict:
    act = actual.values
    ref = reference.values
    if override is not None and actual.kind in ("int", "uint"):
        if actual.kind == "uint":
            diff = np.where(act >= ref, act - ref, ref - act)
        else:
            diff = np.abs(act.astype(np.int64) - ref.astype(np.int64))
        max_abs = int(diff.max()) if diff.size else 0
        limit = int(override.atol)
        if max_abs <= limit:
            return LeafVerdict(
                path=path,
                dtype=actual.dtype,
                shape=actual.shape,
                passed=True,
                criterion="override_integer",
                tolerance_source=f"override ({override.reason})",
                rtol=0.0,
                atol=float(limit),
                compiled_max_abs=float(max_abs),
                reference_max_abs=0.0,
            )
        pos = int(np.flatnonzero((diff > limit).reshape(-1))[0])
        c = _coords(pos, actual.shape)
        av, rv = int(act.reshape(-1)[pos]), int(ref.reshape(-1)[pos])
        return LeafVerdict(
            path=path,
            dtype=actual.dtype,
            shape=actual.shape,
            passed=False,
            criterion="override_integer",
            tolerance_source=f"override ({override.reason})",
            rtol=0.0,
            atol=float(limit),
            compiled_max_abs=float(max_abs),
            reference_max_abs=0.0,
            first_failure=FailurePoint(pos, c, av, rv, rv),
            next_action="hard_check_bug: integer output exceeded override bound",
            message=f"{path}: integer diff {max_abs} > {limit} at {c} (compiled={av}, reference={rv})",
        )

    eq = act == ref
    if np.all(eq):
        return LeafVerdict(
            path=path,
            dtype=actual.dtype,
            shape=actual.shape,
            passed=True,
            criterion="exact_integer",
            tolerance_source="exact",
            rtol=0.0,
            atol=0.0,
            compiled_max_abs=0.0,
            reference_max_abs=0.0,
        )
    pos = int(np.flatnonzero(~eq.reshape(-1))[0])
    c = _coords(pos, actual.shape)
    conv = bool if actual.kind == "bool" else int
    av, rv = conv(act.reshape(-1)[pos]), conv(ref.reshape(-1)[pos])
    return LeafVerdict(
        path=path,
        dtype=actual.dtype,
        shape=actual.shape,
        passed=False,
        criterion="exact_integer",
        tolerance_source="exact",
        rtol=0.0,
        atol=0.0,
        first_failure=FailurePoint(pos, c, av, rv, rv),
        next_action=f"hard_check_bug: exact {actual.dtype} output differs (this is a bug)",
        message=f"{path}: exact {actual.dtype} mismatch at {c}: compiled={av!r}, reference={rv!r}",
    )


def _evaluate_float_leaf(
    actual: _DecodedLeaf,
    reference: _DecodedLeaf,
    fp64: _DecodedLeaf,
    *,
    override: ToleranceOverride | None,
    path: str,
    permissions: Mapping[str, Any],
    check_signed_zero: bool = False,
) -> LeafVerdict:
    act = actual.values
    ref = reference.values
    f64 = fp64.values
    if f64.shape != act.shape:
        f64 = np.broadcast_to(f64, act.shape)

    # 1. Hard check: NaN positions and Inf positions/signs vs FP64 rounded to output dtype
    #    (if reference and rounded FP64 disagree, matching either is valid).
    f64_rounded = _round_fp64_to_dtype(f64, actual.dtype)
    act_nf = _nonfinite_class(act)
    ref_nf = _nonfinite_class(ref)
    f64_nf = _nonfinite_class(f64_rounded)
    nf_ok = (act_nf == f64_nf) | (act_nf == ref_nf)
    if not np.all(nf_ok):
        pos = int(np.flatnonzero(~nf_ok.reshape(-1))[0])
        c = _coords(pos, actual.shape)
        av = float(act.reshape(-1)[pos])
        rv = float(ref.reshape(-1)[pos])
        fv = float(f64.reshape(-1)[pos])
        return LeafVerdict(
            path=path,
            dtype=actual.dtype,
            shape=actual.shape,
            passed=False,
            criterion="hard_nan_inf",
            tolerance_source="hard_nan_inf",
            rtol=0.0,
            atol=0.0,
            first_failure=FailurePoint(pos, c, av, rv, fv),
            next_action="hard_check_bug: NaN/Inf position or Inf sign mismatch (this is a bug)",
            message=(
                f"{path}: NaN/Inf mismatch at {c}: compiled={av!r}, "
                f"reference={rv!r}, fp64={fv!r} (fp64_as_{actual.dtype}={float(f64_rounded.reshape(-1)[pos])!r})"
            ),
        )

    if check_signed_zero:
        zero_mask = (act == 0.0) & ((f64_rounded == 0.0) | (ref == 0.0))
        if np.any(zero_mask):
            act_sb = np.signbit(act[zero_mask])
            f64_sb = np.signbit(f64_rounded[zero_mask])
            ref_sb = np.signbit(ref[zero_mask])
            sb_ok = (act_sb == f64_sb) | (act_sb == ref_sb)
            if not np.all(sb_ok):
                bad = int(np.flatnonzero(~sb_ok)[0])
                pos = int(np.flatnonzero(zero_mask.reshape(-1))[bad])
                c = _coords(pos, actual.shape)
                av, rv, fv = float(act.reshape(-1)[pos]), float(ref.reshape(-1)[pos]), float(f64.reshape(-1)[pos])
                return LeafVerdict(
                    path=path,
                    dtype=actual.dtype,
                    shape=actual.shape,
                    passed=False,
                    criterion="hard_signed_zero",
                    tolerance_source="hard_signed_zero",
                    rtol=0.0,
                    atol=0.0,
                    first_failure=FailurePoint(pos, c, av, rv, fv),
                    next_action="hard_check_bug: signed zero mismatch on sign-sensitive operation",
                    message=f"{path}: signed zero mismatch at {c}: compiled={av!r}, reference={rv!r}, fp64={fv!r}",
                )

    # 2. Compute FP64 RMS and error statistics on finite elements.
    finite_all = np.isfinite(act) & np.isfinite(ref) & np.isfinite(f64)
    finite_f64_act = np.isfinite(act) & np.isfinite(f64)
    if np.any(finite_f64_act):
        f64_fin = f64[finite_f64_act]
        fp64_rms = float(np.sqrt(np.mean(f64_fin * f64_fin)))
    else:
        fp64_rms = 0.0

    if np.any(finite_all):
        err_comp = np.abs(act[finite_all] - f64[finite_all])
        err_ref = np.abs(ref[finite_all] - f64[finite_all])
        compiled_rmse = float(np.sqrt(np.mean(err_comp * err_comp)))
        reference_rmse = float(np.sqrt(np.mean(err_ref * err_ref)))
        compiled_max_abs = float(err_comp.max())
        reference_max_abs = float(err_ref.max())
    elif np.any(finite_f64_act):
        # Reference overflowed while actual and fp64 stayed finite.
        err_comp = np.abs(act[finite_f64_act] - f64[finite_f64_act])
        compiled_rmse = float(np.sqrt(np.mean(err_comp * err_comp)))
        reference_rmse = float("inf")
        compiled_max_abs = float(err_comp.max())
        reference_max_abs = float("inf")
    else:
        compiled_rmse = reference_rmse = compiled_max_abs = reference_max_abs = 0.0

    rmse_ratio = (
        1.0
        if compiled_rmse == 0.0 and reference_rmse == 0.0
        else (compiled_rmse / reference_rmse if reference_rmse > 0.0 else float("inf"))
    )
    max_abs_ratio = (
        1.0
        if compiled_max_abs == 0.0 and reference_max_abs == 0.0
        else (compiled_max_abs / reference_max_abs if reference_max_abs > 0.0 else float("inf"))
    )

    if override is not None:
        rtol = float(override.rtol)
        atol = float(override.atol)
        tol_source = f"override ({override.reason})" + (f" [{override.citation}]" if override.citation else "")
    else:
        if actual.dtype not in DTYPE_TOLERANCES:
            raise KeyError(f"no default floating tolerance registered for dtype {actual.dtype!r}")
        rtol, base_atol = DTYPE_TOLERANCES[actual.dtype]
        atol = base_atol * fp64_rms
        tol_source = f"dtype_default({actual.dtype}, atol={base_atol:g}*rms)"

    # 3. Step 1: assert_close against case-dtype reference (or against fp64 when override is looser or reference overflowed).
    pair_finite = np.isfinite(act) & np.isfinite(ref)
    close_ok = True
    fail_mask = np.zeros(act.shape, dtype=bool)
    max_diff_ref = 0.0
    bit_exact_ref = bool(np.array_equal(actual.bits, reference.bits))
    if np.any(pair_finite):
        diff_pair = np.abs(act[pair_finite] - ref[pair_finite])
        max_diff_ref = float(diff_pair.max())
        limit_pair = atol + rtol * np.abs(ref[pair_finite])
        bad_pair = diff_pair > limit_pair
        if override is not None and np.any(bad_pair) and np.all(np.isfinite(f64[pair_finite])):
            diff_f64_override = np.abs(act[pair_finite] - f64[pair_finite])
            limit_f64_override = atol + rtol * np.abs(f64[pair_finite])
            bad_pair = bad_pair & (diff_f64_override > limit_f64_override)
        if np.any(bad_pair):
            close_ok = False
            fail_mask[pair_finite] = bad_pair
    only_f64_finite = np.isfinite(act) & ~np.isfinite(ref) & np.isfinite(f64)
    if np.any(only_f64_finite):
        diff_f64 = np.abs(act[only_f64_finite] - f64[only_f64_finite])
        limit_f64 = atol + rtol * np.abs(f64[only_f64_finite])
        bad_f64 = diff_f64 > limit_f64
        if np.any(bad_f64):
            close_ok = False
            fail_mask[only_f64_finite] = bad_f64

    k = _dynamo_k_multiplier(actual.dtype, actual.shape)
    if close_ok:
        return LeafVerdict(
            path=path,
            dtype=actual.dtype,
            shape=actual.shape,
            passed=True,
            criterion="override_assert_close" if override is not None else "dtype_assert_close",
            tolerance_source=tol_source,
            rtol=rtol,
            atol=atol,
            k_multiplier=k,
            fp64_rms=fp64_rms,
            compiled_rmse=compiled_rmse,
            reference_rmse=reference_rmse,
            rmse_ratio=rmse_ratio,
            compiled_max_abs=compiled_max_abs,
            reference_max_abs=reference_max_abs,
            max_abs_ratio=max_abs_ratio,
            max_diff_vs_reference=max_diff_ref,
            bit_exact_vs_reference=bit_exact_ref,
        )

    # 4. Step 2: PyTorch Dynamo same() k-factor RMSE + 10x max_abs outlier guard relative to FP64.
    #    Skip fallback if caller supplied a stricter override (e.g. exact 0 tolerance).
    default_rtol = DTYPE_TOLERANCES.get(actual.dtype, (0.0, 0.0))[0]
    can_fallback_same = override is None or (
        override.allow_same_fallback and (override.atol > 0.0 or override.rtol > 0.0) and override.rtol >= default_rtol
    )
    slack = 1e-5 * fp64_rms
    rmse_ok = can_fallback_same and (compiled_rmse <= k * reference_rmse + slack)
    max_abs_ok = can_fallback_same and (compiled_max_abs <= 10.0 * reference_max_abs + slack)
    if rmse_ok and max_abs_ok:
        return LeafVerdict(
            path=path,
            dtype=actual.dtype,
            shape=actual.shape,
            passed=True,
            criterion=f"dynamo_same(k={k:g}, max_k=10)",
            tolerance_source=tol_source,
            rtol=rtol,
            atol=atol,
            k_multiplier=k,
            fp64_rms=fp64_rms,
            compiled_rmse=compiled_rmse,
            reference_rmse=reference_rmse,
            rmse_ratio=rmse_ratio,
            compiled_max_abs=compiled_max_abs,
            reference_max_abs=reference_max_abs,
            max_abs_ratio=max_abs_ratio,
            max_diff_vs_reference=max_diff_ref,
            bit_exact_vs_reference=bit_exact_ref,
        )

    # 5. Failure report with first out-of-bounds point and next-step diagnosis.
    if not rmse_ok or np.any(fail_mask):
        # Prefer first outlier exceeding 10x ref error + slack if RMSE passed; else first assert_close failure.
        if rmse_ok and not max_abs_ok and np.any(finite_all):
            point_err = np.zeros(act.shape, dtype=np.float64)
            point_err[finite_all] = np.abs(act[finite_all] - f64[finite_all])
            outlier_mask = point_err > (10.0 * reference_max_abs + slack)
            if np.any(outlier_mask):
                fail_mask = outlier_mask
    pos = int(np.flatnonzero(fail_mask.reshape(-1))[0]) if np.any(fail_mask) else 0
    c = _coords(pos, actual.shape)
    av = float(act.reshape(-1)[pos])
    rv = float(ref.reshape(-1)[pos])
    fv = float(f64.reshape(-1)[pos])
    action = _diagnose_float_failure(
        rmse_ok=rmse_ok,
        max_abs_ok=max_abs_ok,
        compiled_rmse=compiled_rmse,
        reference_rmse=reference_rmse,
        k=k,
        slack=slack,
        permissions=permissions,
    )
    msg = (
        f"{path} ({actual.dtype} {list(actual.shape)}): failed [{tol_source}, rtol={rtol:.3g}, atol={atol:.3g}, k={k:g}]; "
        f"RMSE compiled={compiled_rmse:.4g} vs ref={reference_rmse:.4g} (ratio={rmse_ratio:.3g}), "
        f"max_abs compiled={compiled_max_abs:.4g} vs ref={reference_max_abs:.4g} (ratio={max_abs_ratio:.3g}); "
        f"first_failure={c} (flat={pos}): compiled={av:.8g}, reference={rv:.8g}, fp64={fv:.12g}; "
        f"next: {action}"
    )
    return LeafVerdict(
        path=path,
        dtype=actual.dtype,
        shape=actual.shape,
        passed=False,
        criterion="failed",
        tolerance_source=tol_source,
        rtol=rtol,
        atol=atol,
        k_multiplier=k,
        fp64_rms=fp64_rms,
        compiled_rmse=compiled_rmse,
        reference_rmse=reference_rmse,
        rmse_ratio=rmse_ratio,
        compiled_max_abs=compiled_max_abs,
        reference_max_abs=reference_max_abs,
        max_abs_ratio=max_abs_ratio,
        max_diff_vs_reference=max_diff_ref,
        bit_exact_vs_reference=bit_exact_ref,
        first_failure=FailurePoint(pos, c, av, rv, fv),
        next_action=action,
        message=msg,
    )


def _flatten_trees(
    actual: Any,
    reference: Any,
    fp64: Any,
    spec: Any,
    path: str = "output",
) -> list[tuple[str, Any, Any, Any, LeafSpec]]:
    if isinstance(reference, dict):
        if not isinstance(actual, dict) or set(actual.keys()) != set(reference.keys()):
            raise AssertionError(f"{path}: output dict keys differ ({list(actual) if isinstance(actual, dict) else type(actual).__name__} vs {list(reference)})")
        fp64_dict = fp64 if isinstance(fp64, dict) else reference
        spec_dict = spec if isinstance(spec, dict) else {}
        items: list[tuple[str, Any, Any, Any, LeafSpec]] = []
        for k in reference:
            sub_spec = spec_dict.get(k) if isinstance(spec, dict) else spec
            items.extend(_flatten_trees(actual[k], reference[k], fp64_dict.get(k, reference[k]), sub_spec, f"{path}.{k}"))
        return items
    if isinstance(reference, (tuple, list)):
        if not isinstance(actual, (tuple, list)) or len(actual) != len(reference):
            raise AssertionError(
                f"{path}: output sequence length/type differs "
                f"({len(actual) if isinstance(actual, (tuple, list)) else type(actual).__name__} vs {len(reference)})"
            )
        fp64_seq = fp64 if isinstance(fp64, (tuple, list)) and len(fp64) == len(reference) else reference
        if isinstance(spec, (tuple, list)):
            if len(spec) != len(reference):
                raise ValueError(f"{path}: leaf spec count {len(spec)} != output count {len(reference)}")
            sub_specs = spec
        else:
            sub_specs = [spec] * len(reference)
        items = []
        for idx, (a, r, f, s) in enumerate(zip(actual, reference, fp64_seq, sub_specs, strict=True)):
            items.extend(_flatten_trees(a, r, f, s, f"{path}[{idx}]"))
        return items
    return [(path, actual, reference, reference if fp64 is None else fp64, spec)]


def evaluate_outputs(
    actual: Any,
    reference: Any,
    fp64_reference: Any = None,
    *,
    spec: Any = None,
    permissions: Mapping[str, Any] | None = None,
    reference_source: str = "oracle",
    sentinel_guard: SentinelGuard | None = None,
    check_signed_zero: bool = False,
) -> NumericalVerdict:
    """Evaluate compiled outputs against case-dtype and FP64 references."""
    perms = dict(permissions or {})
    unwritten_checked = 0
    if sentinel_guard is not None:
        unwritten_checked, guard_err = sentinel_guard.verify()
        if guard_err is not None:
            action = f"hard_check_bug: {guard_err} (this is a bug)"
            verdict = NumericalVerdict(
                passed=False,
                criterion="hard_unwritten_sentinel",
                permissions=perms,
                reference_source=reference_source,
                leaves=[],
                unwritten_checked=unwritten_checked,
                next_action=action,
                summary=f"Numerical check failed [hard_unwritten_sentinel]: {guard_err}; next: {action}",
            )
            return verdict

    try:
        flat = _flatten_trees(actual, reference, fp64_reference, spec)
    except AssertionError as struct_err:
        action = f"hard_check_bug: {struct_err} (this is a bug)"
        return NumericalVerdict(
            passed=False,
            criterion="hard_structure",
            permissions=perms,
            reference_source=reference_source,
            leaves=[],
            unwritten_checked=unwritten_checked,
            next_action=action,
            summary=f"Numerical check failed [hard_structure]: {struct_err}; next: {action}",
        )

    leaf_verdicts: list[LeafVerdict] = []
    for path, a_raw, r_raw, f_raw, leaf_spec in flat:
        if isinstance(leaf_spec, IndexLookupSpec):
            lv = verify_indexed_values(
                leaf_spec.source_values,
                a_raw,
                r_raw,
                axis=leaf_spec.axis,
                unique=leaf_spec.unique,
                fp64_source_values=leaf_spec.fp64_source_values,
                override=leaf_spec.override,
                path=path,
                permissions=perms,
            )
            leaf_verdicts.append(lv)
            continue

        dec_a = _decode_leaf(a_raw)
        dec_r = _decode_leaf(r_raw)
        dec_f = _decode_leaf(f_raw)
        if dec_a.shape != dec_r.shape or dec_a.dtype != dec_r.dtype:
            action = f"hard_check_bug: output shape/dtype mismatch ({dec_a.shape}/{dec_a.dtype} vs {dec_r.shape}/{dec_r.dtype})"
            lv = LeafVerdict(
                path=path,
                dtype=dec_a.dtype,
                shape=dec_a.shape,
                passed=False,
                criterion="hard_metadata",
                tolerance_source="exact_metadata",
                rtol=0.0,
                atol=0.0,
                next_action=action,
                message=f"{path}: {action}",
            )
            leaf_verdicts.append(lv)
            continue

        if isinstance(leaf_spec, ProbeSpec):
            leaf_verdicts.append(_evaluate_probe_leaf(dec_a, dec_r, dec_f, leaf_spec, path))
        elif dec_a.kind in ("int", "uint", "bool"):
            override = leaf_spec if isinstance(leaf_spec, ToleranceOverride) else None
            leaf_verdicts.append(_evaluate_exact_leaf(dec_a, dec_r, override, path))
        else:
            override = leaf_spec if isinstance(leaf_spec, ToleranceOverride) else None
            leaf_verdicts.append(
                _evaluate_float_leaf(
                    dec_a,
                    dec_r,
                    dec_f,
                    override=override,
                    path=path,
                    permissions=perms,
                    check_signed_zero=check_signed_zero,
                )
            )

    passed = all(lv.passed for lv in leaf_verdicts)
    if passed:
        criteria = list(dict.fromkeys(lv.criterion for lv in leaf_verdicts))
        criterion = criteria[0] if len(criteria) == 1 else "+".join(criteria)
        float_parts = [
            f"{lv.path}: {lv.criterion} (k={lv.k_multiplier:g}, RMSE={lv.compiled_rmse:.3g}/{lv.reference_rmse:.3g} [{lv.rmse_ratio:.3g}x])"
            for lv in leaf_verdicts
            if lv.compiled_rmse is not None and lv.k_multiplier is not None
        ]
        summary = f"Passed via {criterion}" + (f" — {'; '.join(float_parts)}" if float_parts else "")
        return NumericalVerdict(
            passed=True,
            criterion=criterion,
            permissions=perms,
            reference_source=reference_source,
            leaves=leaf_verdicts,
            unwritten_checked=unwritten_checked,
            next_action=None,
            summary=summary,
        )

    first_bad = next(lv for lv in leaf_verdicts if not lv.passed)
    return NumericalVerdict(
        passed=False,
        criterion=first_bad.criterion,
        permissions=perms,
        reference_source=reference_source,
        leaves=leaf_verdicts,
        unwritten_checked=unwritten_checked,
        next_action=first_bad.next_action,
        summary=first_bad.message or f"{first_bad.path}: numerical check failed",
    )


def assert_verdict(
    actual: Any,
    reference: Any,
    fp64_reference: Any = None,
    *,
    spec: Any = None,
    permissions: Mapping[str, Any] | None = None,
    reference_source: str = "oracle",
    sentinel_guard: SentinelGuard | None = None,
    check_signed_zero: bool = False,
) -> NumericalVerdict:
    verdict = evaluate_outputs(
        actual,
        reference,
        fp64_reference,
        spec=spec,
        permissions=permissions,
        reference_source=reference_source,
        sentinel_guard=sentinel_guard,
        check_signed_zero=check_signed_zero,
    )
    if not verdict.passed:
        raise NumericalFailure(verdict)
    return verdict


def promote_fp64(value: Any, *, preserve_narrow_inputs: bool = False, _memo: dict[int, Any] | None = None) -> Any:
    """Promote quantized storage inputs to FP64 while preserving shared views and integer/packed buffers."""
    memo = {} if _memo is None else _memo
    if id(value) in memo:
        return memo[id(value)]
    torch = sys.modules.get("torch")
    if torch is not None and isinstance(value, torch.Tensor):
        if value.is_floating_point():
            if preserve_narrow_inputs and str(value.dtype).removeprefix("torch.") in _LOW_PRECISION_FLOATS:
                return value.clone()
            res = value.to(torch.float64)
            memo[id(value)] = res
            return res
        res = value.clone()
        memo[id(value)] = res
        return res
    if isinstance(value, np.ndarray):
        name = _ml_dtype_name(value.dtype)
        if value.dtype.kind == "f" or name in DTYPE_TOLERANCES:
            if preserve_narrow_inputs and name in _LOW_PRECISION_FLOATS:
                res = value.copy()
            else:
                res = _decode_leaf(value).values
            memo[id(value)] = res
            return res
        res = value.copy()
        memo[id(value)] = res
        return res
    if isinstance(value, tuple):
        res = tuple(promote_fp64(v, preserve_narrow_inputs=preserve_narrow_inputs, _memo=memo) for v in value)
        memo[id(value)] = res
        return res
    if isinstance(value, list):
        res = [promote_fp64(v, preserve_narrow_inputs=preserve_narrow_inputs, _memo=memo) for v in value]
        memo[id(value)] = res
        return res
    if isinstance(value, dict):
        res = {k: promote_fp64(v, preserve_narrow_inputs=preserve_narrow_inputs, _memo=memo) for k, v in value.items()}
        memo[id(value)] = res
        return res
    if hasattr(value, "__dataclass_fields__") and not isinstance(value, type):
        try:
            res = type(value)(
                **{
                    k: promote_fp64(getattr(value, k), preserve_narrow_inputs=preserve_narrow_inputs, _memo=memo)
                    for k in value.__dataclass_fields__
                }
            )
        except (ValueError, TypeError):
            import copy

            res = copy.deepcopy(value)
        memo[id(value)] = res
        return res
    return value


def _tensor_fp64_unwrapped(t: Any) -> Any:
    pre = getattr(t, "_fp64_pre_cast", None)
    if pre is not None:
        return pre
    base = t._base if t._base is not None else t
    shadow = getattr(base, "_fp64_shadow", None)
    if shadow is not None:
        return shadow.as_strided(t.shape, t.stride(), t.storage_offset())
    return None


def _unwrap_fp64(value: Any) -> Any:
    torch = sys.modules.get("torch")
    if torch is not None and isinstance(value, torch.Tensor):
        unwrapped = _tensor_fp64_unwrapped(value)
        return unwrapped if unwrapped is not None else value
    if isinstance(value, tuple):
        return tuple(_unwrap_fp64(v) for v in value)
    if isinstance(value, list):
        return [_unwrap_fp64(v) for v in value]
    if isinstance(value, dict):
        return {k: _unwrap_fp64(v) for k, v in value.items()}
    return value


@contextmanager
def fp64_execution():
    """Execute PyTorch floating-point working precision in FP64 while preserving explicit narrowings."""
    torch = sys.modules.get("torch")
    if torch is None:
        yield
        return

    from torch.overrides import TorchFunctionMode

    narrow_dtypes = {
        dt
        for name in ("float16", "bfloat16", "float8_e4m3fn", "float8_e4m3fnuz", "float8_e5m2", "float8_e5m2fnuz")
        if (dt := getattr(torch, name, None)) is not None
    }
    shape_ops = {
        torch.Tensor.reshape,
        torch.Tensor.squeeze,
        torch.Tensor.unsqueeze,
        torch.Tensor.transpose,
        torch.Tensor.permute,
        torch.Tensor.contiguous,
        torch.Tensor.detach,
        torch.Tensor.clone,
        torch.reshape,
        torch.squeeze,
        torch.unsqueeze,
        torch.transpose,
        torch.permute,
    }
    no_upcast_ops = {
        torch.Tensor.__getitem__,
        torch.Tensor.size,
        torch.Tensor.dim,
        torch.Tensor.numel,
        torch.Tensor.element_size,
        torch.Tensor.is_contiguous,
        torch.Tensor.is_floating_point,
        torch.Tensor.stride,
        torch.Tensor.storage_offset,
        torch.Tensor.cpu,
        torch.Tensor.numpy,
        torch.Tensor.item,
        torch.Tensor.tolist,
        torch.Tensor.unbind,
        torch.Tensor.split,
        torch.Tensor.chunk,
        torch.Tensor.flatten,
        torch.Tensor.repeat_interleave,
        torch.Tensor.expand,
        torch.Tensor.narrow,
        torch.Tensor.select,
        torch.Tensor.index_select,
        torch.Tensor.gather,
        torch.Tensor.masked_fill,
        torch.Tensor.masked_fill_,
        torch.isnan,
        torch.isinf,
        torch.isposinf,
        torch.isneginf,
        torch.isfinite,
        torch.signbit,
    }
    if hasattr(torch.Tensor, "unflatten"):
        no_upcast_ops.add(torch.Tensor.unflatten)
    sdpa_fn = getattr(torch.nn.functional, "scaled_dot_product_attention", None)

    def _as_fp64(t: Any) -> Any:
        unwrapped = _tensor_fp64_unwrapped(t)
        src = unwrapped if unwrapped is not None else t
        if src.dtype == torch.float64 and src.device == t.device:
            return src
        return src.to(device=t.device, dtype=torch.float64)

    class _Fp64Mode(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            kwargs = {} if kwargs is None else dict(kwargs)

            if getattr(func, "__name__", "") == "__get__":
                res = func(*args, **kwargs)
                if isinstance(res, torch.Tensor) and args and isinstance(args[0], torch.Tensor):
                    pre = _tensor_fp64_unwrapped(args[0])
                    if pre is not None:
                        try:
                            res._fp64_pre_cast = func(pre, *args[1:], **kwargs)
                        except Exception:
                            pass
                return res

            if func is torch.Tensor.float or func is torch.Tensor.double:
                self_t = args[0]
                return _as_fp64(self_t)

            if func in (torch.frombuffer, torch.from_numpy):
                res = func(*args, **kwargs)
                if isinstance(res, torch.Tensor) and res.dtype == torch.float32:
                    return res.to(torch.float64)
                return res

            if func in (torch.Tensor.half, torch.Tensor.bfloat16):
                self_t = args[0]
                res = func(*args, **kwargs)
                if self_t.dtype == torch.float64 or _tensor_fp64_unwrapped(self_t) is not None:
                    res._fp64_pre_cast = _as_fp64(self_t).to(device=res.device)
                return res

            if func is torch.Tensor.to:
                self_t = args[0]
                rest = args[1:]
                target_dtype = kwargs.get("dtype")
                if target_dtype is None and rest:
                    if isinstance(rest[0], torch.dtype):
                        target_dtype = rest[0]
                    elif len(rest) >= 2 and isinstance(rest[1], torch.dtype):
                        target_dtype = rest[1]
                    elif isinstance(rest[0], torch.Tensor):
                        target_dtype = rest[0].dtype
                if target_dtype in (torch.float32, torch.float64):
                    base64 = _as_fp64(self_t)
                    if kwargs.get("dtype") is torch.float32:
                        kwargs["dtype"] = torch.float64
                    elif rest:
                        if isinstance(rest[0], torch.dtype):
                            rest = (torch.float64, *rest[1:])
                        elif len(rest) >= 2 and isinstance(rest[1], torch.dtype):
                            rest = (rest[0], torch.float64, *rest[2:])
                        elif isinstance(rest[0], torch.Tensor) and rest[0].dtype != torch.float64:
                            rest = (rest[0].to(dtype=torch.float64), *rest[1:])
                    return func(base64, *rest, **kwargs)
                res = func(*args, **kwargs)
                if target_dtype in narrow_dtypes and (
                    self_t.dtype == torch.float64 or _tensor_fp64_unwrapped(self_t) is not None
                ):
                    res._fp64_pre_cast = _as_fp64(self_t).to(device=res.device)
                elif target_dtype is None or target_dtype == self_t.dtype:
                    pre = _tensor_fp64_unwrapped(self_t)
                    if pre is not None:
                        res._fp64_pre_cast = pre.to(device=res.device, dtype=torch.float64)
                return res

            if func is torch.Tensor.view:
                self_t = args[0]
                if len(args) == 2 and isinstance(args[1], torch.dtype):
                    return func(*args, **kwargs)
                res = func(*args, **kwargs)
                pre = _tensor_fp64_unwrapped(self_t)
                if pre is not None and pre.shape != res.shape and pre.numel() == res.numel():
                    res._fp64_pre_cast = pre.reshape(res.shape)
                return res

            if func is torch.Tensor.reshape_as:
                self_t, other = args[0], args[1]
                res = func(self_t, other)
                pre = _tensor_fp64_unwrapped(self_t)
                if pre is not None:
                    res._fp64_pre_cast = pre.reshape(other.shape)
                return res

            if func is torch.Tensor.__getitem__:
                self_t = args[0]
                res = func(*args, **kwargs)
                pre = _tensor_fp64_unwrapped(self_t)
                if pre is not None and isinstance(res, torch.Tensor):
                    try:
                        res._fp64_pre_cast = pre[args[1]]
                    except Exception:
                        pass
                return res

            if func is torch.Tensor.masked_fill:
                self_t = args[0]
                res = func(*args, **kwargs)
                pre = _tensor_fp64_unwrapped(self_t)
                if pre is not None and isinstance(res, torch.Tensor):
                    val = args[2]
                    val64 = float(val) if isinstance(val, (int, float)) else val
                    res._fp64_pre_cast = pre.masked_fill(args[1], val64)
                return res

            if func in shape_ops or func is torch.Tensor.cpu:
                self_t = args[0]
                res = func(*args, **kwargs)
                pre = _tensor_fp64_unwrapped(self_t)
                if pre is not None and isinstance(res, torch.Tensor):
                    try:
                        res._fp64_pre_cast = func(pre, *args[1:], **kwargs)
                    except Exception:
                        pass
                return res

            if func in (torch.stack, torch.cat):
                seq = args[0]
                res = func(*args, **kwargs)
                if seq and all(
                    isinstance(x, torch.Tensor) and (x.dtype == torch.float64 or _tensor_fp64_unwrapped(x) is not None)
                    for x in seq
                ):
                    unwrapped = [(u if (u := _tensor_fp64_unwrapped(x)) is not None else x).to(torch.float64) for x in seq]
                    res._fp64_pre_cast = func(unwrapped, *args[1:], **kwargs)
                return res

            if func is torch.Tensor.copy_:
                dst, src = args[0], args[1]
                src64 = (u if (u := _tensor_fp64_unwrapped(src)) is not None else src) if isinstance(src, torch.Tensor) else src
                if isinstance(dst, torch.Tensor) and isinstance(src64, torch.Tensor) and src64.dtype == torch.float64:
                    if dst.dtype == torch.float64:
                        return func(dst, src64, *args[2:], **kwargs)
                    if dst.dtype in narrow_dtypes:
                        owner = dst._base if dst._base is not None else dst
                        shadow = getattr(owner, "_fp64_shadow", None)
                        if shadow is None:
                            shadow = owner.detach().to(torch.float64)
                            owner._fp64_shadow = shadow
                        shadow_view = shadow.as_strided(dst.shape, dst.stride(), dst.storage_offset())
                        shadow_view.copy_(src64)
                return func(*args, **kwargs)

            if func is torch.Tensor.__setitem__:
                dst, idx, val = args[0], args[1], args[2]
                val64 = (u if (u := _tensor_fp64_unwrapped(val)) is not None else val) if isinstance(val, torch.Tensor) else val
                if isinstance(dst, torch.Tensor) and isinstance(val64, torch.Tensor) and val64.dtype == torch.float64:
                    if dst.dtype == torch.float64:
                        return func(dst, idx, val64, *args[3:], **kwargs)
                    if dst.dtype in narrow_dtypes:
                        owner = dst._base if dst._base is not None else dst
                        shadow = getattr(owner, "_fp64_shadow", None)
                        if shadow is None:
                            shadow = owner.detach().to(torch.float64)
                            owner._fp64_shadow = shadow
                        shadow_view = shadow.as_strided(dst.shape, dst.stride(), dst.storage_offset())
                        shadow_view[idx] = val64
                return func(*args, **kwargs)

            if sdpa_fn is not None and func is sdpa_fn:
                up_args = tuple(
                    _as_fp64(a) if isinstance(a, torch.Tensor) and a.is_floating_point() else a
                    for a in args
                )
                up_kwargs = {
                    k: (_as_fp64(v) if isinstance(v, torch.Tensor) and v.is_floating_point() else v)
                    for k, v in kwargs.items()
                }
                q_t = up_args[0]
                if q_t.device.type != "cpu":
                    try:
                        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
                            return func(*up_args, **up_kwargs)
                    except Exception:
                        cpu_args = tuple(a.cpu() if isinstance(a, torch.Tensor) else a for a in up_args)
                        cpu_kwargs = {k: (v.cpu() if isinstance(v, torch.Tensor) else v) for k, v in up_kwargs.items()}
                        return func(*cpu_args, **cpu_kwargs).to(q_t.device)
                return func(*up_args, **up_kwargs)

            if func is torch.Tensor.new_tensor:
                self_t = args[0]
                res = func(*args, **kwargs)
                if isinstance(res, torch.Tensor) and res.dtype == torch.float32:
                    return res.to(torch.float64)
                return res

            if func in (torch.Tensor.new_empty, torch.Tensor.new_zeros, torch.Tensor.new_ones, torch.Tensor.new_full):
                self_t = args[0]
                if "dtype" not in kwargs or kwargs["dtype"] is None:
                    if isinstance(self_t, torch.Tensor) and self_t.dtype in narrow_dtypes:
                        return func(*args, **kwargs)
                    if isinstance(self_t, torch.Tensor) and self_t.dtype == torch.float32:
                        kwargs["dtype"] = torch.float64
                        return func(*args, **kwargs)
                elif kwargs["dtype"] is torch.float32:
                    kwargs["dtype"] = torch.float64
                return func(*args, **kwargs)

            if kwargs.get("dtype") is torch.float32:
                kwargs["dtype"] = torch.float64

            if func in no_upcast_ops:
                return func(*args, **kwargs)

            # Do not upcast in-place mutations on narrow tensors (e.g., output.add_(partial_f16)),
            # while maintaining the un-truncated FP64 shadow buffer for narrow accumulations.
            func_name = getattr(func, "__name__", "")
            if func_name.endswith("_") and args and isinstance(args[0], torch.Tensor) and args[0].dtype in narrow_dtypes:
                if (
                    func is torch.Tensor.add_
                    and len(args) >= 2
                    and isinstance(args[1], torch.Tensor)
                    and (args[1].dtype == torch.float64 or _tensor_fp64_unwrapped(args[1]) is not None)
                ):
                    dst = args[0]
                    val64 = _as_fp64(args[1])
                    owner = dst._base if dst._base is not None else dst
                    shadow = getattr(owner, "_fp64_shadow", None)
                    if shadow is None:
                        shadow = owner.detach().to(torch.float64)
                        owner._fp64_shadow = shadow
                    shadow_view = shadow.as_strided(dst.shape, dst.stride(), dst.storage_offset())
                    shadow_view.add_(val64, *args[2:], **kwargs)
                    return func(dst, args[1].to(dst.dtype), *args[2:], **kwargs)
                return func(*args, **kwargs)

            def _up(x: Any) -> Any:
                if isinstance(x, torch.Tensor) and x.is_floating_point():
                    return _as_fp64(x)
                if isinstance(x, tuple):
                    return tuple(_up(i) for i in x)
                if isinstance(x, list):
                    return [_up(i) for i in x]
                return x

            # Do not change explicit out= buffers' dtypes unless out is float32.
            if "out" in kwargs and kwargs["out"] is not None:
                out_arg = kwargs["out"]
                if isinstance(out_arg, torch.Tensor) and out_arg.dtype in narrow_dtypes:
                    return func(*args, **kwargs)
            up_args = tuple(_up(a) for a in args)
            return func(*up_args, **kwargs)

    orig_frombuffer = torch.frombuffer
    orig_from_numpy = torch.from_numpy

    def _fp64_frombuffer(*args: Any, **kwargs: Any) -> Any:
        res = orig_frombuffer(*args, **kwargs)
        if isinstance(res, torch.Tensor) and res.dtype == torch.float32:
            return res.to(torch.float64)
        return res

    def _fp64_from_numpy(ndarray: Any) -> Any:
        res = orig_from_numpy(ndarray)
        if isinstance(res, torch.Tensor) and res.dtype == torch.float32:
            return res.to(torch.float64)
        return res

    torch.frombuffer = _fp64_frombuffer
    torch.from_numpy = _fp64_from_numpy
    try:
        with _Fp64Mode():
            yield
    finally:
        torch.frombuffer = orig_frombuffer
        torch.from_numpy = orig_from_numpy


def _contains_torch_tensor(value: Any) -> bool:
    torch = sys.modules.get("torch")
    if torch is None:
        return False
    if isinstance(value, torch.Tensor):
        return True
    if isinstance(value, (tuple, list)):
        return any(_contains_torch_tensor(v) for v in value)
    if isinstance(value, dict):
        return any(_contains_torch_tensor(v) for v in value.values())
    if hasattr(value, "__dataclass_fields__"):
        return any(_contains_torch_tensor(getattr(value, k)) for k in value.__dataclass_fields__)
    return False


def run_dual_oracle(
    oracle_fn: Callable[[Any], Any],
    inputs: Any,
    *,
    clone_fn: Callable[[Any], Any],
    fp64_oracle_fn: Callable[[Any], Any] | None = None,
) -> tuple[Any, Any]:
    """Run an oracle in case dtype and in FP64 (preserving storage quantization and explicit narrowings)."""
    reference = oracle_fn(clone_fn(inputs))
    if fp64_oracle_fn is not None:
        fp64_ref = fp64_oracle_fn(clone_fn(inputs))
        return reference, _unwrap_fp64(fp64_ref)
    has_torch = _contains_torch_tensor(inputs)
    try:
        promoted = promote_fp64(clone_fn(inputs), preserve_narrow_inputs=has_torch)
        with fp64_execution():
            raw_fp64 = oracle_fn(promoted)
        return reference, _unwrap_fp64(raw_fp64)
    except Exception:
        full_fp64 = promote_fp64(clone_fn(inputs), preserve_narrow_inputs=False)
        with fp64_execution():
            raw_fp64 = oracle_fn(full_fp64)
        return reference, _unwrap_fp64(raw_fp64)


def summarize_size_scaling(records: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Summarize compiled/reference RMSE ratios across sizes of a multi-case workload."""
    grouped: dict[tuple[str, str], list[tuple[int, str, float]]] = {}
    for rec in records:
        impl = rec.get("implementation")
        verdict = rec.get("verdict")
        case_name = rec.get("case")
        if not impl or not case_name or not isinstance(verdict, Mapping) or not verdict.get("leaves"):
            continue
        leaves = [
            lv
            for lv in verdict["leaves"]
            if isinstance(lv.get("rmse_ratio"), (int, float)) and math.isfinite(lv["rmse_ratio"])
        ]
        if not leaves:
            continue
        dtypes = ",".join(lv["dtype"] for lv in leaves)
        numel = sum(math.prod(lv["shape"]) if lv["shape"] else 1 for lv in leaves)
        max_ratio = max(float(lv["rmse_ratio"]) for lv in leaves)
        grouped.setdefault((str(impl), dtypes), []).append((numel, str(case_name), max_ratio))

    summaries: dict[str, dict[str, Any]] = {}
    for (impl, dtypes), entries in grouped.items():
        if len(entries) < 2:
            continue
        ordered = sorted(entries, key=lambda item: item[0])
        if ordered[0][0] == ordered[-1][0]:
            continue
        ratios = [{"case": name, "elements": n, "rmse_ratio": ratio} for n, name, ratio in ordered]
        first_r = max(ordered[0][2], 1e-12)
        last_r = ordered[-1][2]
        growth = last_r / first_r
        flagged = bool(last_r > 1.5 and growth > 2.0)
        summaries[f"{impl}:{dtypes}"] = {
            "implementation": impl,
            "dtype": dtypes,
            "sizes": ratios,
            "growth_factor": growth,
            "flagged": flagged,
            "note": (
                "compiled/reference RMSE ratio grew significantly with problem size; inspect accumulation order or precision"
                if flagged
                else "stable across sizes"
            ),
        }
    return summaries
