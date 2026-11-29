"""Declarative benchmark suite registry with zero-SDK registration, exit joining, and ReferenceProviders."""

from __future__ import annotations

from dataclasses import dataclass, field
import importlib
from pathlib import Path
import sys
from typing import Any, Callable, Iterator, Mapping, Sequence

from .exits import ExitSpec
from .providers import ProviderRegistry


def _default_loader(spec: str) -> Callable[[Any], Any]:
    module_name, sep, attr = spec.partition(":")
    if not sep or not module_name or not attr:
        raise ValueError(f"expected 'module:callable' factory specification, got {spec!r}")
    mod = importlib.import_module(module_name)
    return getattr(mod, attr)


@dataclass(frozen=True)
class WorkloadDeclaration:
    name: str
    family: str
    factory: str
    argument: str
    implementations: tuple[str, ...]
    source_file: str
    source_line: int
    tags: tuple[str, ...] = ()
    oracle: str = ""
    default_baseline: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    _loader: Callable[[str], Callable[[Any], Any]] = field(default=_default_loader, repr=False, compare=False)

    def build(self) -> Any:
        return self._loader(self.factory)(self.argument)


class SuiteRegistry:
    """Purely declarative workload registry populated without importing compiler or device SDKs."""

    def __init__(
        self,
        *,
        loader: Callable[[str], Callable[[Any], Any]] = _default_loader,
        providers: ProviderRegistry | None = None,
    ) -> None:
        self._entries: dict[str, WorkloadDeclaration] = {}
        self._loader = loader
        self._providers = providers

    @property
    def providers(self) -> ProviderRegistry | None:
        return self._providers

    def register(
        self,
        *,
        name: str,
        family: str,
        factory: str,
        argument: str,
        implementations: Sequence[str] = (),
        tags: Sequence[str] = (),
        oracle: str = "",
        default_baseline: str | None = None,
        source_file: str | None = None,
        source_line: int | None = None,
        extra_metadata: Mapping[str, Any] | None = None,
    ) -> WorkloadDeclaration:
        if name in self._entries:
            raise ValueError(f"duplicate workload registration: {name}")
        if source_file is None or source_line is None:
            frame = sys._getframe(1)
            if source_file is None:
                source_file = str(Path(frame.f_code.co_filename).resolve())
            if source_line is None:
                source_line = int(frame.f_lineno)
        else:
            source_file = str(Path(source_file).resolve())
            source_line = int(source_line)

        tag_tuple = tuple(dict.fromkeys(str(t) for t in tags if t))
        provider_impls = (
            self._providers.implementations_for(tag_tuple)
            if self._providers is not None and tag_tuple
            else []
        )
        dedup_impls = tuple(dict.fromkeys([*provider_impls, *(str(x) for x in implementations)]))
        meta: dict[str, Any] = {
            "name": name,
            "family": family,
            "implementations": list(dedup_impls),
        }
        if self._providers is not None and tag_tuple:
            prov_descs = self._providers.implementation_descriptions_for(tag_tuple)
            if prov_descs:
                meta["implementation_descriptions"] = dict(prov_descs)
        if extra_metadata:
            for k, v in extra_metadata.items():
                if k in ("name", "family", "implementations"):
                    continue
                if k == "implementation_descriptions" and isinstance(v, Mapping):
                    merged = dict(meta.get("implementation_descriptions", {}))
                    merged.update(v)
                    meta["implementation_descriptions"] = merged
                else:
                    meta[k] = v

        decl = WorkloadDeclaration(
            name=name,
            family=family,
            factory=factory,
            argument=argument,
            implementations=dedup_impls,
            source_file=source_file,
            source_line=source_line,
            tags=tag_tuple,
            oracle=oracle,
            default_baseline=default_baseline,
            metadata=meta,
            _loader=self._loader,
        )
        self._entries[name] = decl
        return decl

    def __getitem__(self, key: str) -> WorkloadDeclaration:
        return self._entries[key]

    def get(self, key: str, default: Any = None) -> WorkloadDeclaration | Any:
        return self._entries.get(key, default)

    def __contains__(self, key: object) -> bool:
        return key in self._entries

    def __len__(self) -> int:
        return len(self._entries)

    def __iter__(self) -> Iterator[str]:
        return iter(self._entries)

    def keys(self):
        return self._entries.keys()

    def values(self):
        return self._entries.values()

    def items(self):
        return self._entries.items()

    def describe_entry(
        self,
        name: str,
        *,
        exits: Mapping[str, ExitSpec],
        exit_prefix: str = "intent-v2:",
        compiler_prefixes: Sequence[str] = ("intent-v2:", "intent:"),
    ) -> dict[str, Any]:
        """Join a declared workload with the product's exits, device kinds, and ReferenceProviders."""
        if name not in self._entries:
            raise KeyError(f"unknown workload: {name}")
        decl = self._entries[name]
        impl_set = set(decl.implementations)

        covered_exits: list[dict[str, Any]] = []
        device_kinds: set[str] = set()
        for ex_name, spec in exits.items():
            impl_id = f"{exit_prefix}{ex_name}"
            if impl_id in impl_set:
                covered_exits.append(
                    {
                        "exit": ex_name,
                        "implementation": impl_id,
                        "device_kind": spec.device_kind,
                        "at": spec.at,
                        "valid": spec.valid,
                    }
                )
                device_kinds.add(spec.device_kind)

        references: list[str] = []
        for impl in decl.implementations:
            if any(impl.startswith(pref) for pref in compiler_prefixes):
                if impl.startswith("intent:"):
                    tgt = impl.partition(":")[2]
                    if tgt in exits:
                        device_kinds.add(exits[tgt].device_kind)
                    elif self._providers is not None:
                        device_kinds.update(self._providers.device_kinds_for_implementation(tgt))
                continue
            references.append(impl)
            if self._providers is not None:
                device_kinds.update(
                    self._providers.device_kinds_for_implementation(impl, tags=decl.tags)
                )

        row: dict[str, Any] = {
            "name": decl.name,
            "family": decl.family,
            "tags": list(decl.tags),
            "source_location": {"file": decl.source_file, "line": decl.source_line},
            "factory": decl.factory,
            "exits": covered_exits,
            "device_kinds": sorted(device_kinds),
            "oracle": decl.oracle,
            "reference_implementations": references,
            "default_baseline": decl.default_baseline,
            "implementations": list(decl.implementations),
        }
        if self._providers is not None and decl.tags:
            tiers = self._providers.semantic_tiers_for(decl.tags)
            if tiers:
                row["semantic_comparisons"] = tiers
        return row

    def list_entries(
        self,
        *,
        exits: Mapping[str, ExitSpec],
        family: str | None = None,
        exit_filter: str | None = None,
        device_kind: str | None = None,
        exit_prefix: str = "intent-v2:",
        compiler_prefixes: Sequence[str] = ("intent-v2:", "intent:"),
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for name in self._entries:
            row = self.describe_entry(
                name,
                exits=exits,
                exit_prefix=exit_prefix,
                compiler_prefixes=compiler_prefixes,
            )
            if family is not None and row["family"] != family and not row["family"].startswith(family + "/"):
                continue
            if exit_filter is not None and not any(e["exit"] == exit_filter for e in row["exits"]):
                continue
            if device_kind is not None and device_kind not in row["device_kinds"]:
                continue
            rows.append(row)
        return rows
