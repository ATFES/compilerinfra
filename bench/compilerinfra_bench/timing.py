"""Device-neutral synchronous timing, cold/warm stage separation, IQR noise rules, and calibration harness."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, replace
import fcntl
import json
import math
from pathlib import Path
import re
import statistics
import time
from typing import Any, Callable, Mapping, Sequence


class DeviceBusyError(RuntimeError):
    """Raised when a non-blocking flock indicates another process owns the target device."""


@dataclass(frozen=True)
class LatencyComparison:
    classification: str
    ratio_low: float
    ratio_high: float


def compare_latency(
    rounds: Sequence[tuple[Sequence[float], Sequence[float]]],
    *,
    margin: float = 0.05,
    resolution: float = 0.0,
    short_limit: float = 0.0,
) -> LatencyComparison | None:
    """Envelope of within-round middle halves (Q1..Q3) in candidate/reference order."""
    if not 0 <= margin < 1 or resolution < 0 or short_limit < 0:
        raise ValueError("invalid comparison margins")
    bounds: list[tuple[float, float]] = []
    votes: list[str] = []
    for candidate, reference in rounds:
        if min(len(candidate), len(reference)) < 3:
            return None
        if not all(
            math.isfinite(x) and x > 0
            for group in (candidate, reference)
            for x in group
        ):
            raise ValueError("comparison requires finite positive latencies")
        clo, _, chi = statistics.quantiles(candidate, n=4, method="inclusive")
        rlo, _, rhi = statistics.quantiles(reference, n=4, method="inclusive")
        lo, hi = clo / rhi, chi / rlo
        bounds.append((lo, hi))
        floor = (
            resolution
            if min(statistics.median(candidate), statistics.median(reference)) < short_limit
            else 0.0
        )
        if hi < 1 - margin and rlo - chi > floor:
            votes.append("faster")
        elif lo > 1 + margin and clo - rhi > floor:
            votes.append("slower")
        else:
            votes.append("tie")
    if not bounds:
        return None
    outcome = votes[0] if len(set(votes)) == 1 else "tie"
    return LatencyComparison(
        outcome,
        min(x for x, _ in bounds),
        max(y for _, y in bounds),
    )


def budget_counts(settings: Any, estimate_ms: float) -> tuple[int, int]:
    """Bound sample/warmup counts from pilot latency; explicit counts remain exact."""
    estimate_ms = max(estimate_ms, 0.001)
    warmup = (
        settings.warmup
        if settings.warmup is not None
        else min(10000, max(1, math.ceil(settings.warmup_ms / estimate_ms)))
    )
    samples = (
        settings.samples
        if settings.samples is not None
        else min(10000, max(3, math.ceil(settings.rep_ms / estimate_ms)))
    )
    return warmup, samples


def reset_call(call: Any) -> None:
    if call.reset is not None:
        call.reset()


def synchronize_call(call: Any) -> None:
    if call.synchronize:
        call.synchronize()
        return
    from .devices import find_device_adapter

    adapter = find_device_adapter(call.device)
    if adapter is not None:
        adapter.synchronize(call)


@contextmanager
def device_window(
    device: str,
    *,
    lock_dir: Path | str,
    busy_error: type[Exception] = DeviceBusyError,
):
    from .devices import find_device_adapter

    root = Path(lock_dir)
    root.mkdir(parents=True, exist_ok=True)
    name = re.sub(r"[^a-zA-Z0-9_.-]", "_", device)
    adapter = find_device_adapter(device)
    with (root / (name + ".lock")).open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise busy_error(f"another Bench invocation owns device {device}") from None
        if adapter is not None:
            with adapter.enter_window(device):
                yield
        else:
            yield


def method_for(call: Any, settings: Any) -> str:
    from .devices import find_device_adapter

    if settings.method != "auto":
        return settings.method
    if settings.scope == "host_call":
        return "host"
    if call.native_measure is not None:
        return "native"
    adapter = find_device_adapter(call.device)
    if adapter is not None and adapter.default_operator_method is not None:
        return adapter.default_operator_method
    raise NotImplementedError(
        f"{call.device} operator measurement requires a native timer; "
        "use --scope host_call explicitly to measure a Python entry"
    )


def _measure_python(
    call: Any,
    settings: Any,
    flush: Callable[[], None],
    batch_override: Callable[[int, Callable[[], None]], list[float]] | None = None,
) -> list[float]:
    def before() -> None:
        reset_call(call)
        flush()

    if batch_override is not None:
        batch = lambda count: batch_override(count, before)
    else:

        def batch(count: int) -> list[float]:
            values = []
            for _ in range(count):
                before()
                synchronize_call(call)
                start = time.perf_counter_ns()
                call.launch()
                synchronize_call(call)
                values.append((time.perf_counter_ns() - start) / 1e6)
            return values

    estimate = 1.0
    if settings.samples is None or settings.warmup is None:
        before()
        call.launch()
        synchronize_call(call)
        started = time.perf_counter_ns()
        batch(5)
        estimate = (time.perf_counter_ns() - started) / 5e6
    warmup, samples = budget_counts(settings, estimate)
    for _ in range(warmup):
        before()
        call.launch()
    synchronize_call(call)
    call.metadata.update(warmup_iterations=warmup, sample_count=samples)
    return batch(samples)


def measure_call(call: Any, settings: Any) -> tuple[list[float], str]:
    from .devices import adapter_for_method, find_device_adapter

    method = method_for(call, settings)
    if method == "host" and settings.scope != "host_call":
        raise ValueError("Python wall-clock timing requires --scope host_call")
    owner = adapter_for_method(method)
    if owner is not None:
        actual = find_device_adapter(call.device)
        if actual is None or actual.kind != owner.kind:
            raise ValueError(f"{method} requires a {owner.kind.upper()} implementation")
    if method == "native":
        if call.native_measure is None:
            raise ValueError("implementation does not supply native timing")
        estimate = 1.0
        if settings.samples is None or settings.warmup is None:
            first = list(call.native_measure(replace(settings, samples=1, warmup=0)))
            if len(first) != 1 or not math.isfinite(first[0]) or first[0] <= 0:
                raise ValueError("native calibration requires finite positive latency samples")
            estimate = first[0]
            if estimate < max(settings.warmup_ms, settings.rep_ms):
                started = time.perf_counter_ns()
                calibration = list(call.native_measure(replace(settings, samples=5, warmup=1)))
                elapsed_ms = (time.perf_counter_ns() - started) / 1e6
                if len(calibration) != 5 or any(
                    not math.isfinite(x) or x <= 0 for x in calibration
                ):
                    raise ValueError("native calibration requires finite positive latency samples")
                estimate = max(statistics.median(calibration), elapsed_ms / len(calibration))
            call.metadata["sampling_cycle_ms"] = estimate
        warmup, samples = budget_counts(settings, estimate)
        call.metadata.setdefault("cache_policy", "native_default")
        call.metadata.update(warmup_iterations=warmup, sample_count=samples)
        return (
            list(call.native_measure(replace(settings, samples=samples, warmup=warmup))),
            call.timing or "native",
        )
    adapter = find_device_adapter(call.device)
    if adapter is not None and adapter.handles_python_method(method):
        return adapter.measure_call(call, settings, method)
    call.metadata["cache_policy"] = "warm"
    return _measure_python(call, replace(settings, method=method), lambda: None), method


@contextmanager
def execute_timed_stages(
    call: Any,
    settings: Any,
    *,
    lock_dir: Path | str,
    busy_error: type[Exception] = DeviceBusyError,
    on_stage: Callable[[str], None] | None = None,
):
    """Separate native_compile, cold first_call, and steady-state measurement inside the device window."""
    stages_seconds: dict[str, float] = {}
    if on_stage:
        on_stage("native_compile")
    started = time.perf_counter()
    if call.compile is not None:
        call.compile()
        stages_seconds["native_compile"] = time.perf_counter() - started
    elif "native_compile_seconds" in call.metadata:
        stages_seconds["native_compile"] = call.metadata["native_compile_seconds"]

    with device_window(call.device, lock_dir=lock_dir, busy_error=busy_error):
        if on_stage:
            on_stage("first_call")
        reset_call(call)
        started = time.perf_counter()
        call.launch()
        synchronize_call(call)
        stages_seconds["first_call"] = time.perf_counter() - started

        samples_ms: list[float] = []
        method_name = ""
        if settings.enabled:
            if on_stage:
                on_stage("measurement")
            samples_ms, method_name = measure_call(call, settings)
            if not samples_ms or any(not math.isfinite(x) or x <= 0 for x in samples_ms):
                raise ValueError("timer must return nonempty finite positive samples in milliseconds")
        yield stages_seconds, samples_ms, method_name


def summarize_calibration_samples(samples: Sequence[float]) -> tuple[float, str]:
    """Summarize calibration samples (discarding initial cold sample when len > 1)."""
    measured = list(samples[1:]) if len(samples) > 1 else list(samples)
    if not measured:
        raise ValueError("calibration requires nonempty samples")
    return (
        float(statistics.median(measured)),
        f"range [{min(measured):.6g}, {max(measured):.6g}], n={len(measured)}",
    )


def fit_linear_transfer(
    bytes_per_transfer: Sequence[float],
    samples_by_size: Sequence[Sequence[float]],
    *,
    launch_ns: Sequence[float] | None = None,
    transfers_per_call: float = 1.0,
) -> tuple[list[float], list[float], list[float]]:
    """Fit per-round linear model time = intercept + slope * bytes -> (rates_B_per_ns, latencies_ns, rmse_ns)."""
    xs = [float(x) for x in bytes_per_transfer]
    xm = statistics.mean(xs)
    denom = sum((x - xm) ** 2 for x in xs)
    if denom <= 0:
        raise ValueError("linear transfer fit requires distinct transfer sizes")
    n_rounds = len(samples_by_size[0])
    starts = list(launch_ns) if launch_ns is not None else [0.0] * n_rounds
    rates: list[float] = []
    latencies: list[float] = []
    errors: list[float] = []
    for start, *times in zip(starts, *samples_by_size):
        ys = [(t - start) / transfers_per_call for t in times]
        ym = statistics.mean(ys)
        slope = sum((x - xm) * (y - ym) for x, y in zip(xs, ys)) / denom
        if slope <= 0:
            raise ValueError("transfer slope unresolved")
        intercept = max(0.0, ym - slope * xm)
        rates.append(1.0 / slope)
        latencies.append(intercept)
        errors.append((sum((y - intercept - slope * x) ** 2 for x, y in zip(xs, ys)) / len(xs)) ** 0.5)
    return rates, latencies, errors


def write_calibration_profile(
    output_dir: Path | str,
    profile: str,
    samples_by_metric: Mapping[str, Sequence[float]],
    *,
    device: str,
    isa: str,
    toolchain: str,
    conditions: str,
    benchmark_prefix: str,
    unit_for: Callable[[str], str] | None = None,
) -> Path:
    """Write samples.json and version-3 <profile>.calibration.json."""
    root = Path(output_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    default_unit = unit_for or (
        lambda k: (
            "B/ns"
            if k.startswith(("read_", "write_")) or k.endswith("_bw")
            else "lane/ns"
            if k == "compute"
            else "FLOP/ns"
            if k == "vector"
            else "ns"
        )
    )
    facts = {}
    serializable = {}
    for k, raw in samples_by_metric.items():
        vals = [float(v) for v in raw]
        serializable[k] = vals
        val, error = summarize_calibration_samples(vals)
        facts[k] = dict(
            value=val,
            unit=default_unit(k),
            source=dict(
                device=device,
                isa=isa,
                toolchain=toolchain,
                conditions=conditions,
                benchmark=f"{benchmark_prefix}/{k}",
                error=error,
            ),
        )
    (root / "samples.json").write_text(json.dumps(serializable, indent=2) + "\n", encoding="utf-8")
    target = root / f"{profile}.calibration.json"
    target.write_text(json.dumps({"version": "3", "facts": facts}, indent=2) + "\n", encoding="utf-8")
    return target
