"""Cambricon MLU device timing adapter: CNRT notifier intervals, stream sync, and tensor transfer."""

from __future__ import annotations

import ctypes as C
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import numpy as np

from . import DeviceAdapter, _UNSET, map_leaves


def _load_cnrt() -> C.CDLL:
    neuware = os.environ.get("NEUWARE_HOME")
    if neuware:
        candidate = os.path.join(neuware, "lib64", "libcnrt.so")
        if os.path.isfile(candidate):
            return C.CDLL(candidate)
    return C.CDLL("libcnrt.so")


def cnrt_timer(
    launch: Callable[[], Any],
    stream: Any,
    settings: Any,
    reset: Callable[[], None] | None = None,
) -> list[float]:
    lib = _load_cnrt()
    raw_handle = getattr(stream, "mlu_stream", getattr(stream, "handle", stream))
    stream_ptr = raw_handle if isinstance(raw_handle, C.c_void_p) else C.c_void_p(raw_handle)

    def invoke(name: str, *args: Any) -> None:
        status = getattr(lib, name)(*args)
        if status:
            raise RuntimeError(f"{name}: CNRT status {status}")

    marks = []
    try:
        for _ in range(2):
            ev = C.c_void_p()
            invoke("cnrtNotifierCreate", C.byref(ev))
            marks.append(ev)
        for _ in range(settings.warmup):
            if reset is not None:
                reset()
            launch()
        samples = []
        for _ in range(settings.samples):
            if reset is not None:
                reset()
            invoke("cnrtPlaceNotifier", marks[0], stream_ptr)
            launch()
            invoke("cnrtPlaceNotifier", marks[1], stream_ptr)
            stream.synchronize()
            us = C.c_float()
            invoke("cnrtNotifierDuration", *marks, C.byref(us))
            samples.append(us.value / 1000.0)
        return samples
    finally:
        for mark in marks:
            invoke("cnrtNotifierDestroy", mark)


class MluDeviceAdapter(DeviceAdapter):
    kind = "mlu"
    exclusive_methods = ()
    default_operator_method = None

    def supports_prebound_dtype(self, dtype: str) -> bool:
        return dtype != "f8e4m3fn"

    def runtime_provenance(self, device: str) -> dict[str, dict[str, Any]]:
        import torch
        import torch_mlu

        out: dict[str, dict[str, Any]] = {
            "torch": {
                "version": str(torch.__version__),
                "path": str(Path(torch.__file__).resolve()),
            },
            "torch_mlu": {
                "version": str(getattr(torch_mlu, "__version__", "loaded")),
                "path": str(Path(torch_mlu.__file__).resolve()),
            },
        }
        try:
            lib = _load_cnrt()
            cnrt_info: dict[str, Any] = {"available": True}
            if getattr(lib, "_name", None) and os.path.isfile(lib._name):
                resolved = Path(lib._name).resolve()
                cnrt_info["path"] = str(resolved)
                cnrt_info["mtime_ns"] = int(resolved.stat().st_mtime_ns)
            out["cnrt"] = cnrt_info
        except Exception as exc:
            out["cnrt"] = {"available": False, "error": str(exc)}
        return out

    def synchronize(self, call: Any) -> None:
        import torch
        import torch_mlu  # noqa: F401

        torch.mlu.synchronize(call.device)

    def attach_call(
        self,
        call: Any,
        *,
        native_source: Any = None,
        work_dir: Path | str | None = None,
        reset: Any = _UNSET,
    ) -> Any:
        import torch
        import torch_mlu  # noqa: F401

        stream = torch.mlu.current_stream(call.device)
        if call.synchronize is None:
            call.synchronize = stream.synchronize
        if call.native_measure is None:
            restore = call.reset if reset is _UNSET else reset
            call.native_measure = lambda settings: cnrt_timer(
                call.launch, stream, settings, reset=restore
            )
            call.timing = "cnrt_notifier"
        orig_res = call.result
        call.result = lambda: map_leaves(
            orig_res(), lambda v: v.cpu() if hasattr(v, "cpu") else v
        )
        return call

    def transfer_to_device(self, value: Any, device: str) -> Any:
        import torch
        import torch_mlu  # noqa: F401

        if isinstance(value, np.ndarray):
            return torch.from_numpy(value).to(device)
        if isinstance(value, torch.Tensor):
            if value.dtype == getattr(torch, "float8_e4m3fn", None):
                return value.view(torch.uint8).to(device).view(torch.float8_e4m3fn)
            return value.to(device)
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
        device: str = "mlu:0",
        warmup: int = 3,
        samples: int = 9,
    ) -> list[float]:
        import torch
        import torch_mlu  # noqa: F401

        stream = torch.mlu.current_stream(device)
        ms_samples = cnrt_timer(fn, stream, SimpleNamespace(warmup=warmup, samples=samples))
        return [v * 1e6 for v in ms_samples]


ADAPTER = MluDeviceAdapter()
