"""CUDA device timing adapter: CUDA Graph event nodes, batched stream events, and L2 cache flush."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
import gc
from pathlib import Path
import time
from typing import Any, Callable

import numpy as np

from ..timing import _measure_python, budget_counts, reset_call, synchronize_call
from . import DeviceAdapter


def cuda_event_batch(
    call: Any,
    count: int,
    before: Callable[[], None],
    torch_mod: Any,
) -> list[float]:
    starts = [torch_mod.cuda.Event(enable_timing=True) for _ in range(count)]
    ends = [torch_mod.cuda.Event(enable_timing=True) for _ in range(count)]
    for begin, end in zip(starts, ends):
        before()
        begin.record()
        call.launch()
        end.record()
    synchronize_call(call)
    return [begin.elapsed_time(end) for begin, end in zip(starts, ends)]


def _cuda_flush(torch_mod: Any, call: Any, settings: Any) -> Callable[[], Any]:
    if settings.cache == "warm":
        call.metadata["cache_policy"] = "warm"
        return lambda: None
    properties = torch_mod.cuda.get_device_properties(call.device)
    size = max(256 * 1024 * 1024, 2 * getattr(properties, "L2_cache_size", 0))
    cache = torch_mod.empty((size + 3) // 4, dtype=torch_mod.int32, device=call.device)
    call.metadata.update(cache_policy="flush_l2", cache_bytes=cache.numel() * 4)
    return cache.zero_


def _measure_graph(call: Any, settings: Any, flush: Callable[[], Any], torch_mod: Any) -> list[float]:
    stream = torch_mod.cuda.Stream(device=call.device)
    stream.wait_stream(torch_mod.cuda.current_stream(call.device))
    with torch_mod.cuda.stream(stream):
        reset_call(call)
        call.launch()
    stream.synchronize()
    begin = torch_mod.cuda.Event(enable_timing=True, external=True)
    end = torch_mod.cuda.Event(enable_timing=True, external=True)
    graph = torch_mod.cuda.CUDAGraph()
    try:
        with torch_mod.cuda.stream(stream):
            reset_call(call)
        stream.synchronize()
        with torch_mod.cuda.graph(graph, stream=stream):
            begin.record()
            call.launch()
            end.record()
    except Exception as error:
        raise RuntimeError(
            "CUDA Graph capture failed; use a capture-compatible prepared operator, "
            "or explicitly select --timing cuda_event for stream-event timing. "
            f"{type(error).__name__}: {error}"
        ) from error

    call.metadata.update(timing_boundary="graph_event_nodes", graph_calls_per_replay=1)

    def replay() -> None:
        reset_call(call)
        flush()
        graph.replay()
        end.synchronize()

    replay()
    estimate = 1.0
    if settings.samples is None or settings.warmup is None:
        started = time.perf_counter_ns()
        for _ in range(5):
            replay()
        estimate = (time.perf_counter_ns() - started) / 5e6
    warmup, samples = budget_counts(settings, estimate)
    for _ in range(warmup):
        replay()
    values = []
    for _ in range(samples):
        replay()
        values.append(begin.elapsed_time(end))
    call.metadata.update(warmup_iterations=warmup, sample_count=samples)
    return values


class CudaDeviceAdapter(DeviceAdapter):
    kind = "cuda"
    exclusive_methods = ("cuda_graph", "cuda_event")
    default_operator_method = "cuda_graph"

    @contextmanager
    def enter_window(self, device: str):
        collecting = gc.isenabled()
        if collecting:
            gc.collect()
            gc.disable()
        try:
            yield
        finally:
            if collecting:
                gc.enable()

    def synchronize(self, call: Any) -> None:
        import torch

        torch.cuda.synchronize(call.device)

    def handles_python_method(self, method: str) -> bool:
        return method in ("cuda_graph", "cuda_event", "host")

    def measure_call(self, call: Any, settings: Any, method: str) -> tuple[list[float], str]:
        import torch

        with torch.cuda.device(call.device):
            flush = _cuda_flush(torch, call, settings)
            if method == "cuda_graph":
                values = _measure_graph(call, settings, flush, torch)
            elif method == "cuda_event":
                call.metadata["timing_boundary"] = "stream_events"
                values = _measure_python(
                    call,
                    replace(settings, method=method),
                    flush,
                    batch_override=lambda count, before: cuda_event_batch(call, count, before, torch),
                )
            else:
                call.metadata["timing_boundary"] = "python_entry_to_completion"
                values = _measure_python(call, replace(settings, method=method), flush)
        return values, method

    def describe_device(self, device: str) -> dict[str, Any]:
        import torch

        props = torch.cuda.get_device_properties(device)
        return {
            "device_name": props.name,
            "compute_capability": [props.major, props.minor],
            "torch_version": torch.__version__,
        }

    def runtime_provenance(self, device: str) -> dict[str, dict[str, Any]]:
        import torch

        out: dict[str, dict[str, Any]] = {
            "torch": {
                "version": str(torch.__version__),
                "cuda_version": str(getattr(torch.version, "cuda", "") or ""),
                "path": str(Path(torch.__file__).resolve()),
            }
        }
        try:
            rt_ver = torch.cuda.cudart().cudaRuntimeGetVersion()
            out["cuda_runtime"] = {"version": str(rt_ver)}
        except Exception:
            pass
        return out

    def transfer_to_device(self, value: Any, device: str) -> Any:
        import torch

        if isinstance(value, np.ndarray):
            return torch.from_numpy(value).to(device)
        if hasattr(value, "to"):
            return value.to(device)
        return value

    def transfer_to_host(self, value: Any, *, to_numpy: bool = False) -> Any:
        if hasattr(value, "detach") and hasattr(value, "cpu"):
            cpu_val = value.detach().cpu()
            return cpu_val.numpy() if to_numpy else cpu_val
        return value

    def time_microbenchmark(
        self,
        fn: Callable[[], Any],
        *,
        device: str = "cuda:0",
        warmup: int = 1,
        samples: int = 9,
    ) -> list[float]:
        import torch

        with torch.cuda.device(device):
            for _ in range(warmup):
                fn()
            torch.cuda.synchronize()
            stream = torch.cuda.Stream()
            start = torch.cuda.Event(enable_timing=True, external=True)
            stop = torch.cuda.Event(enable_timing=True, external=True)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                start.record()
                fn()
                stop.record()
            ns = []
            for _ in range(samples):
                graph.replay()
                torch.cuda.synchronize()
                ns.append(start.elapsed_time(stop) * 1e6)
            return ns


ADAPTER = CudaDeviceAdapter()
