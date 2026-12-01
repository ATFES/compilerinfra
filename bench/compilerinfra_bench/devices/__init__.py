"""Pluggable device timing, synchronization, and buffer-transfer adapters.

Adding a new device kind requires adding only `devices/<kind>.py` exporting `ADAPTER`.
"""

from __future__ import annotations

from contextlib import contextmanager
import fcntl
from functools import cache
import importlib
import os
from pathlib import Path
import pkgutil
import re
import threading
import time
from typing import Any, Callable


_UNSET = object()
DEFAULT_LOCK_DIR = Path("/tmp")
_THREAD_LOCKS_GUARD = threading.Lock()
_THREAD_LOCKS: dict[Path, threading.RLock] = {}


def _thread_lock_for(path: Path) -> threading.RLock:
    resolved = path.resolve(strict=False)
    with _THREAD_LOCKS_GUARD:
        lock = _THREAD_LOCKS.get(resolved)
        if lock is None:
            lock = threading.RLock()
            _THREAD_LOCKS[resolved] = lock
        return lock


def _pid_holds_flock(pid_dir: str, target_id: tuple[int, int]) -> bool:
    fd_dir = f"{pid_dir}/fd"
    fdinfo_dir = f"{pid_dir}/fdinfo"
    try:
        entries = os.listdir(fd_dir)
    except OSError:
        return False
    for fd_name in entries:
        if not fd_name.isdigit():
            continue
        try:
            st = os.stat(f"{fd_dir}/{fd_name}")
            if (st.st_dev, st.st_ino) != target_id:
                continue
            with open(f"{fdinfo_dir}/{fd_name}", "r", encoding="utf-8", errors="replace") as f:
                for line in f:
                    if line.startswith("lock:") and "FLOCK" in line:
                        return True
        except OSError:
            continue
    return False


def _parent_pid(pid: int) -> int:
    try:
        with open(f"/proc/{pid}/status", "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if line.startswith("PPid:"):
                    return int(line.split()[1])
    except Exception:
        return 0
    return 0


def _process_holds_flock(path: Path) -> bool:
    """Return True if this process or an ancestor (e.g. outer `flock` across `close_fds=True`) holds `path`."""
    if not (os.path.isdir("/proc/self/fd") and os.path.isdir("/proc/self/fdinfo")):
        return False
    try:
        target = path.stat()
    except OSError:
        return False
    target_id = (target.st_dev, target.st_ino)
    if _pid_holds_flock("/proc/self", target_id):
        return True
    seen: set[int] = {os.getpid()}
    pid = _parent_pid(os.getpid())
    while pid > 1 and pid not in seen:
        seen.add(pid)
        if _pid_holds_flock(f"/proc/{pid}", target_id):
            return True
        pid = _parent_pid(pid)
    return False


def _open_lock_fd(path: Path) -> int:
    """Open or create a world-readable lock file safely under sticky `/tmp` (`fs.protected_regular=2`)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        return os.open(path, os.O_RDONLY)
    except FileNotFoundError:
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_RDONLY, 0o644)
            try:
                os.fchmod(fd, 0o644)
            except OSError:
                pass
            return fd
        except FileExistsError:
            return os.open(path, os.O_RDONLY)


def _sanitize_lock_token(raw: str, *, fallback: str = "device") -> str:
    local = raw.rsplit("/", 1)[-1].replace(":", "-")
    cleaned = re.sub(r"[^a-zA-Z0-9_.-]+", "-", local).strip("-")
    return cleaned or fallback


def _resolve_lock_dir(lock_dir: Path | str | None = None) -> Path:
    if lock_dir is not None:
        return Path(lock_dir)
    configured = os.environ.get("COMPILERINFRA_BENCH_LOCK_DIR", "").strip()
    return Path(configured) if configured else DEFAULT_LOCK_DIR


def map_leaves(value: Any, fn: Callable[[Any], Any]) -> Any:
    if isinstance(value, tuple):
        return tuple(map_leaves(item, fn) for item in value)
    if isinstance(value, list):
        return [map_leaves(item, fn) for item in value]
    if isinstance(value, dict):
        return {k: map_leaves(v, fn) for k, v in value.items()}
    return fn(value)


class DeviceAdapter:
    """Per-device-kind timing, synchronization, locking, and transfer contract."""

    kind: str = ""
    exclusive_methods: tuple[str, ...] = ()
    default_operator_method: str | None = None

    def lock_identity(self, device: str) -> str:
        return _sanitize_lock_token(device, fallback=self.kind or "device")

    def lock_path(self, device: str, *, lock_dir: Path | str | None = None) -> Path:
        return _resolve_lock_dir(lock_dir) / f"compilerinfra-{self.lock_identity(device)}.lock"

    @contextmanager
    def acquire_lock(
        self,
        device: str,
        *,
        lock_dir: Path | str | None = None,
        busy_error: type[Exception] = RuntimeError,
        wait: bool = True,
    ):
        lpath = self.lock_path(device, lock_dir=lock_dir)
        with _thread_lock_for(lpath):
            if _process_holds_flock(lpath):
                yield lpath
                return
            fd = _open_lock_fd(lpath)
            try:
                flags = fcntl.LOCK_EX if wait else (fcntl.LOCK_EX | fcntl.LOCK_NB)
                try:
                    fcntl.flock(fd, flags)
                except BlockingIOError:
                    raise busy_error(f"another Bench invocation owns device {device} ({lpath})") from None
                yield lpath
            finally:
                os.close(fd)

    @contextmanager
    def enter_window(self, device: str):
        yield

    def quiesce_before_timing(self, device: str) -> None:
        pass

    def begin_occupancy_probe(self, device: str) -> dict[str, Any] | None:
        return None

    def end_occupancy_probe(self, device: str, snapshot: dict[str, Any] | None) -> dict[str, Any]:
        return {"warn": False}

    def synchronize(self, call: Any) -> None:
        pass

    def handles_python_method(self, method: str) -> bool:
        return False

    def measure_call(self, call: Any, settings: Any, method: str) -> tuple[list[float], str]:
        raise NotImplementedError(f"{self.kind} does not implement Python timing method {method!r}")

    def describe_device(self, device: str) -> dict[str, Any]:
        return {}

    def timer_floor_us(self, device: str, method: str) -> float | None:
        if method == "host":
            return time.get_clock_info("perf_counter").resolution * 1e6
        if method == "cpu_native_monotonic":
            return time.clock_getres(time.CLOCK_MONOTONIC) * 1e6
        return None

    def runtime_provenance(self, device: str) -> dict[str, dict[str, Any]]:
        return {}

    def supports_prebound_dtype(self, dtype: str) -> bool:
        return True

    def attach_call(
        self,
        call: Any,
        *,
        native_source: Any = None,
        work_dir: Path | str | None = None,
        reset: Any = _UNSET,
    ) -> Any:
        return call

    def transfer_to_device(self, value: Any, device: str) -> Any:
        return value

    def transfer_to_host(self, value: Any, *, to_numpy: bool = False) -> Any:
        return value

    def time_microbenchmark(
        self,
        fn: Callable[[], Any],
        *,
        device: str,
        warmup: int = 1,
        samples: int = 9,
    ) -> list[float]:
        raise NotImplementedError(f"{self.kind} does not implement microbenchmark calibration timing")


@cache
def device_adapters() -> dict[str, DeviceAdapter]:
    found: dict[str, DeviceAdapter] = {}
    for mod_info in sorted(pkgutil.iter_modules(__path__), key=lambda m: m.name):
        if mod_info.name.startswith("_"):
            continue
        mod = importlib.import_module(f"{__name__}.{mod_info.name}")
        adapter = getattr(mod, "ADAPTER", None)
        if isinstance(adapter, DeviceAdapter) and adapter.kind:
            found[adapter.kind] = adapter
    return found


def device_kind_of(device: str) -> str:
    # Strip optional remote prefix 'host/cuda:0' -> 'cuda'
    local = device.rsplit("/", 1)[-1]
    return local.split(":", 1)[0]


def find_device_adapter(device_or_kind: str) -> DeviceAdapter | None:
    return device_adapters().get(device_kind_of(device_or_kind))


def get_device_adapter(device_or_kind: str) -> DeviceAdapter:
    adapter = find_device_adapter(device_or_kind)
    if adapter is None:
        raise NotImplementedError(f"no DeviceAdapter registered for {device_or_kind!r}")
    return adapter


def registered_timing_methods() -> frozenset[str]:
    methods = {"auto", "host", "native"}
    for adapter in device_adapters().values():
        methods.update(adapter.exclusive_methods)
    return frozenset(methods)


def adapter_for_method(method: str) -> DeviceAdapter | None:
    for adapter in device_adapters().values():
        if method in adapter.exclusive_methods:
            return adapter
    return None


def attach_device_call(
    call: Any,
    *,
    native_source: Any = None,
    work_dir: Path | str | None = None,
    reset: Any = _UNSET,
) -> Any:
    adapter = find_device_adapter(call.device)
    if adapter is None:
        return call
    return adapter.attach_call(call, native_source=native_source, work_dir=work_dir, reset=reset)


def transfer_to_device(value: Any, device: str) -> Any:
    adapter = find_device_adapter(device)
    if adapter is None:
        return value
    return map_leaves(value, lambda leaf: adapter.transfer_to_device(leaf, device))


def transfer_to_host(value: Any, device: str, *, to_numpy: bool = False) -> Any:
    adapter = find_device_adapter(device)
    if adapter is None:
        return value
    return map_leaves(value, lambda leaf: adapter.transfer_to_host(leaf, to_numpy=to_numpy))


def collect_device_provenance(device: str) -> dict[str, dict[str, Any]]:
    adapter = find_device_adapter(device)
    if adapter is None:
        return {}
    return adapter.runtime_provenance(device)


def device_lock_path(device: str, *, lock_dir: Path | str | None = None) -> Path:
    adapter = find_device_adapter(device)
    if adapter is not None:
        return adapter.lock_path(device, lock_dir=lock_dir)
    return _resolve_lock_dir(lock_dir) / f"compilerinfra-{_sanitize_lock_token(device)}.lock"


@contextmanager
def acquire_device_lock(
    device: str,
    *,
    lock_dir: Path | str | None = None,
    busy_error: type[Exception] = RuntimeError,
    wait: bool = True,
):
    adapter = find_device_adapter(device)
    if adapter is not None:
        with adapter.acquire_lock(device, lock_dir=lock_dir, busy_error=busy_error, wait=wait) as lpath:
            yield lpath
        return
    lpath = device_lock_path(device, lock_dir=lock_dir)
    with _thread_lock_for(lpath):
        if _process_holds_flock(lpath):
            yield lpath
            return
        fd = _open_lock_fd(lpath)
        try:
            flags = fcntl.LOCK_EX if wait else (fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                fcntl.flock(fd, flags)
            except BlockingIOError:
                raise busy_error(f"another Bench invocation owns device {device} ({lpath})") from None
            yield lpath
        finally:
            os.close(fd)
