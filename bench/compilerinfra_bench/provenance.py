"""Lightweight package, checkout, and external compiler version helpers."""

from __future__ import annotations

from functools import lru_cache
from importlib.metadata import PackageNotFoundError, distribution
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any, Mapping


@lru_cache(maxsize=64)
def distribution_provenance(dist_name: str) -> dict[str, Any]:
    """Read installed Python package version and optional VCS revision."""
    try:
        dist = distribution(dist_name)
    except PackageNotFoundError:
        return {}
    out: dict[str, Any] = {"version": dist.version}
    m_rev = re.search(r"(?:\+|\.)\d+\.g([0-9a-f]{7,40})(?:\.|$)", dist.version or "")
    if m_rev and ".d" not in (dist.version or "").partition("+")[2]:
        out["revision"] = m_rev.group(1)
    raw = dist.read_text("direct_url.json")
    if raw:
        try:
            info = json.loads(raw)
        except json.JSONDecodeError:
            info = {}
        if info.get("url"):
            out["origin_url"] = str(info["url"])
        vcs = info.get("vcs_info") or {}
        if vcs.get("commit_id"):
            out["revision"] = str(vcs["commit_id"])
    return out


def git_checkout_provenance(
    root: str | os.PathLike[str],
    *,
    subpath: str | None = None,
) -> dict[str, Any]:
    """Read HEAD commit revision from a Git checkout if present."""
    del subpath
    path = Path(root).resolve()
    if not path.exists():
        return {}
    try:
        top = subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "--show-toplevel"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        if not top:
            return {}
        rev = subprocess.check_output(
            ["git", "-C", top, "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        return {"path": top, "revision": rev}
    except Exception:
        return {}


@lru_cache(maxsize=64)
def _cached_command_version(real_path: str, args: tuple[str, ...]) -> str:
    try:
        out = subprocess.check_output(
            [real_path, *args],
            stderr=subprocess.STDOUT,
            text=True,
            timeout=5,
        )
        for line in out.splitlines():
            stripped = line.strip()
            if stripped:
                return stripped
    except Exception as exc:
        return f"error: {exc}"
    return "unknown"


def command_version(binary: str, args: tuple[str, ...] = ("--version",)) -> dict[str, Any]:
    """Probe an external compiler executable's resolved path and version string."""
    resolved_str = binary if os.path.isabs(binary) and os.path.isfile(binary) else shutil.which(binary)
    if not resolved_str:
        return {"available": False, "binary": binary}
    resolved = str(Path(resolved_str).resolve())
    return {
        "available": True,
        "path": resolved,
        "version": _cached_command_version(resolved, tuple(args)),
    }


def collect_provenance(
    call_provenance: Mapping[str, Any] | None = None,
    *,
    sdk_provenance: Mapping[str, Any] | None = None,
    device_provenance: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Record lightweight component version metadata without hash or mtime gating."""
    call_prov = dict(call_provenance or {})
    components: dict[str, dict[str, Any]] = {}
    if sdk_provenance:
        components["compilerinfra"] = {"role": "sdk", **dict(sdk_provenance)}
    elif isinstance(call_prov.get("compilerinfra"), Mapping):
        components["compilerinfra"] = {"role": "sdk", **dict(call_prov["compilerinfra"])}
    if isinstance(call_prov.get("product"), Mapping):
        components["product"] = {"role": "product", **dict(call_prov["product"])}
    for tc_name, tc_info in (call_prov.get("downstream_toolchains") or {}).items():
        if isinstance(tc_info, Mapping):
            components[str(tc_name)] = {"role": "downstream_compiler", **dict(tc_info)}
    for extra_name, extra_info in (call_prov.get("components") or {}).items():
        if isinstance(extra_info, Mapping):
            merged = dict(components.get(str(extra_name), {}))
            merged.update(extra_info)
            merged.setdefault("role", "component")
            components[str(extra_name)] = merged
    for dev_name, dev_info in (device_provenance or {}).items():
        if isinstance(dev_info, Mapping) and str(dev_name) not in components:
            components[str(dev_name)] = {"role": "device_runtime", **dict(dev_info)}
    out: dict[str, Any] = {"components": components}
    if isinstance(call_prov.get("artifact"), Mapping):
        out["artifact"] = dict(call_prov["artifact"])
    return out
