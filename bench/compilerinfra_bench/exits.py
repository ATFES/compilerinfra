"""Zero-SDK product exit discovery and device-kind resolution."""

from __future__ import annotations

from dataclasses import dataclass
import importlib.util
import json
import os
from pathlib import Path
import sys
from typing import Any, Mapping


@dataclass(frozen=True)
class ExitSpec:
    name: str
    device_kind: str
    at: str = ""
    description: str = ""
    valid: bool = True


def parse_exits_mapping(raw: Any, *, origin: str = "layout") -> dict[str, ExitSpec]:
    entries: dict[str, Mapping[str, Any]] = {}
    if isinstance(raw, Mapping):
        for k, v in raw.items():
            if isinstance(v, Mapping):
                entries[str(k)] = v
    elif isinstance(raw, list):
        for item in raw:
            if isinstance(item, Mapping) and "name" in item:
                entries[str(item["name"])] = item
    result: dict[str, ExitSpec] = {}
    for name, item in entries.items():
        device_kind = str(item.get("device_kind") or "").strip()
        if not device_kind:
            raise ValueError(f"exit {name!r} in {origin} does not declare device_kind")
        result[name] = ExitSpec(
            name=name,
            device_kind=device_kind,
            at=str(item.get("at") or ""),
            description=str(item.get("description") or ""),
            valid=bool(item.get("valid", True)),
        )
    return result


def discover_product_exits(
    package_name: str,
    *,
    library: str | Path | None = None,
    library_env: str | None = None,
    configuration: Mapping[str, Any] | None = None,
) -> dict[str, ExitSpec]:
    """Enumerate exits declared by an installed product without importing product or device SDKs."""
    explicit_lib = Path(library).resolve(strict=True) if library else None
    if explicit_lib is None and library_env:
        env_val = os.environ.get(library_env, "").strip()
        if env_val:
            explicit_lib = Path(env_val).resolve(strict=True)

    so_candidates: list[Path] = []
    json_candidates: list[Path] = []
    if explicit_lib is not None:
        so_candidates.append(explicit_lib)
    else:
        spec = importlib.util.find_spec(package_name)
        if spec is None or spec.origin is None:
            return {}
        pkg_dir = Path(spec.origin).resolve().parent
        lib_name = f"lib{package_name}.so"
        so_candidates.extend(
            [
                pkg_dir / "_bundled" / "lib" / lib_name,
                pkg_dir.parents[2] / lib_name,
                Path(sys.prefix) / "lib" / lib_name,
            ]
        )
        json_candidates.extend(
            [
                pkg_dir / "_bundled" / "product.json",
                pkg_dir.parents[2] / "product.json",
            ]
        )

    for so_path in so_candidates:
        if so_path.is_file():
            from compilerinfra import Compiler

            with Compiler(so_path, dict(configuration) if configuration is not None else None) as compiler:
                desc = compiler.describe()
            return parse_exits_mapping(desc.get("exits", {}), origin=str(so_path))

    if configuration is not None or explicit_lib is not None:
        raise FileNotFoundError(f"compiled library for {package_name!r} not found")

    for json_path in json_candidates:
        if json_path.is_file():
            decl = json.loads(json_path.read_text(encoding="utf-8"))
            return parse_exits_mapping(decl.get("exits", []), origin=str(json_path))

    return {}


def resolve_device_for_kind(
    requested_device: str,
    device_kind: str,
    *,
    label: str = "",
) -> tuple[str, str | None]:
    """Resolve 'auto' or validate an explicit device string against a declared device_kind."""
    owner = label or device_kind
    if device_kind == "cpu":
        device = "cpu" if requested_device == "auto" else requested_device
        if device != "cpu":
            return device, f"{owner} requires a CPU execution environment"
        return device, None
    device = f"{device_kind}:0" if requested_device == "auto" else requested_device
    if device != device_kind and not device.startswith(device_kind + ":"):
        return device, f"{owner} requires a {device_kind.upper()} execution environment"
    return device, None
