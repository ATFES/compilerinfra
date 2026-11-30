"""Declarative ReferenceProvider protocol with opaque tag matching and semantic comparison tiers."""

from __future__ import annotations

from dataclasses import dataclass, field
import importlib
import pkgutil
from typing import Any, Callable, Mapping, Sequence


def _normalize_tags(tags: Sequence[str] | str) -> tuple[str, ...]:
    if isinstance(tags, str):
        return (tags,)
    return tuple(dict.fromkeys(str(t) for t in tags if t))


@dataclass(frozen=True)
class SemanticTier:
    """Declarative same-semantics comparison row (default contract vs authorized contract)."""

    tier: str
    implementation: str
    device_kinds: tuple[str, ...] = ()
    compiler_options: Mapping[str, Any] = field(default_factory=dict)
    case: str | None = None
    scoreboard_primary: bool = True
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        row: dict[str, Any] = {
            "tier": self.tier,
            "implementation": self.implementation,
            "device_kinds": list(self.device_kinds),
            "scoreboard_primary": self.scoreboard_primary,
        }
        if self.compiler_options:
            row["compiler_options"] = dict(self.compiler_options)
        if self.case is not None:
            row["case"] = self.case
        if self.note:
            row["note"] = self.note
        return row


@dataclass(frozen=True)
class ProviderClaim:
    """One provider's declaration that it serves workload `tag` on `device_kinds`."""

    tag: str
    implementation: str
    device_kinds: tuple[str, ...]
    prepare: Callable[[Any, Any, Any], Any]
    description: str = ""
    semantic_tiers: tuple[SemanticTier, ...] = ()
    category: str | None = None


@dataclass(frozen=True)
class ReferenceProvider:
    """A reference library provider (e.g. torch/ATen, CNNL, Inductor, GGML, NumPy)."""

    name: str
    description: str
    claims: tuple[ProviderClaim, ...]
    implementation_descriptions: Mapping[str, str] = field(default_factory=dict)
    category: str = "library"


class ProviderRegistry:
    """Registry of ReferenceProviders indexed by opaque workload tags."""

    def __init__(self, providers: Sequence[ReferenceProvider] = ()) -> None:
        self._providers: list[ReferenceProvider] = []
        self._claims_by_tag: dict[str, list[tuple[ReferenceProvider, ProviderClaim]]] = {}
        self._impl_device_kinds: dict[str, list[str]] = {}
        self._impl_descriptions: dict[str, str] = {}
        self._impl_providers: dict[str, str] = {}
        self._impl_categories: dict[str, str] = {}
        for provider in providers:
            self.add(provider)

    def add(self, provider: ReferenceProvider) -> None:
        self._providers.append(provider)
        for impl_name, desc in provider.implementation_descriptions.items():
            self._impl_descriptions.setdefault(impl_name, desc)
            self._impl_providers.setdefault(impl_name, provider.name)
            self._impl_categories.setdefault(impl_name, provider.category)
        for claim in provider.claims:
            self._claims_by_tag.setdefault(claim.tag, []).append((provider, claim))
            self._impl_providers.setdefault(claim.implementation, provider.name)
            eff_cat = claim.category or provider.category
            self._impl_categories[claim.implementation] = eff_cat
            if claim.description and claim.implementation not in self._impl_descriptions:
                self._impl_descriptions[claim.implementation] = claim.description
            kinds = self._impl_device_kinds.setdefault(claim.implementation, [])
            for k in claim.device_kinds:
                if k not in kinds:
                    kinds.append(k)

    @property
    def providers(self) -> tuple[ReferenceProvider, ...]:
        return tuple(self._providers)

    def claims_for(self, tags: Sequence[str] | str) -> list[tuple[ReferenceProvider, ProviderClaim]]:
        out: list[tuple[ReferenceProvider, ProviderClaim]] = []
        for tag in _normalize_tags(tags):
            out.extend(self._claims_by_tag.get(tag, ()))
        return out

    def implementations_for(self, tags: Sequence[str] | str) -> list[str]:
        return list(dict.fromkeys(claim.implementation for _, claim in self.claims_for(tags)))

    def implementation_descriptions_for(self, tags: Sequence[str] | str) -> dict[str, str]:
        result: dict[str, str] = {}
        for provider, claim in self.claims_for(tags):
            desc = claim.description or provider.implementation_descriptions.get(
                claim.implementation, provider.description
            )
            if desc:
                result[claim.implementation] = desc
        return result

    def device_kinds_for_implementation(
        self,
        impl_name: str,
        *,
        tags: Sequence[str] | str = (),
    ) -> tuple[str, ...]:
        norm_tags = _normalize_tags(tags)
        if norm_tags:
            scoped: list[str] = []
            for _, claim in self.claims_for(norm_tags):
                if claim.implementation == impl_name:
                    for k in claim.device_kinds:
                        if k not in scoped:
                            scoped.append(k)
            if scoped:
                return tuple(scoped)
        return tuple(self._impl_device_kinds.get(impl_name, ()))

    def describe_implementation(self, impl_name: str) -> dict[str, Any] | None:
        if impl_name not in self._impl_providers:
            return None
        kinds = self.device_kinds_for_implementation(impl_name)
        desc = self._impl_descriptions.get(impl_name) or f"Reference implementation from {self._impl_providers[impl_name]}."
        cat = self._impl_categories.get(impl_name, "library")
        return {
            "name": impl_name,
            "kind": "library",
            "category": cat,
            "provider": self._impl_providers[impl_name],
            "device_kinds": list(kinds),
            "description": desc,
        }

    def reference_candidates_for(
        self,
        tags: Sequence[str] | str,
        *,
        device_kind: str,
        tier: str | None = None,
        case_name: str | None = None,
    ) -> list[dict[str, Any]]:
        """Enumerate declared same-device mature references eligible for `(device_kind, tier, case_name)`."""
        active_tier = tier or "default"
        found: dict[str, dict[str, Any]] = {}
        for provider, claim in self.claims_for(tags):
            if device_kind not in claim.device_kinds:
                continue
            scoped_tiers = tuple(
                st
                for st in claim.semantic_tiers
                if not st.device_kinds or device_kind in st.device_kinds
            )
            if scoped_tiers:
                matched = [
                    st
                    for st in scoped_tiers
                    if st.scoreboard_primary
                    and (st.case is None or case_name is None or st.case == case_name)
                    and st.tier == active_tier
                ]
                if not matched:
                    continue
            cat = claim.category or provider.category
            desc = claim.description or provider.implementation_descriptions.get(
                claim.implementation, provider.description
            )
            entry = found.get(claim.implementation)
            if entry is None:
                found[claim.implementation] = {
                    "implementation": claim.implementation,
                    "provider": provider.name,
                    "category": cat,
                    "description": desc,
                }
            elif entry["category"] == "eager" and cat != "eager":
                entry["category"] = cat
        return list(found.values())

    def semantic_tiers_for(self, tags: Sequence[str] | str) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for provider, claim in self.claims_for(tags):
            for tier in claim.semantic_tiers:
                row = tier.to_dict()
                row["provider"] = provider.name
                rows.append(row)
        return rows

    def resolve_semantic_tier(
        self,
        tags: Sequence[str] | str,
        *,
        tier: str | None = None,
        reference_numerics: str | None = None,
        case_name: str | None = None,
        device_kind: str | None = None,
    ) -> SemanticTier | None:
        for _, claim in self.claims_for(tags):
            for st in claim.semantic_tiers:
                if tier is not None and st.tier != tier:
                    continue
                if reference_numerics is not None and st.compiler_options.get("reference_numerics") != reference_numerics:
                    continue
                if case_name is not None and st.case is not None and st.case != case_name:
                    continue
                if tier is None and reference_numerics is None:
                    if st.case is None or st.case != case_name:
                        continue
                if device_kind is not None and st.device_kinds and device_kind not in st.device_kinds:
                    continue
                return st
        return None


def discover_providers(package_name: str, search_paths: Sequence[str]) -> ProviderRegistry:
    """Auto-discover `PROVIDER` instances from modules inside `package_name`."""
    registry = ProviderRegistry()
    for mod_info in sorted(pkgutil.iter_modules(search_paths), key=lambda m: m.name):
        if mod_info.name.startswith("_"):
            continue
        mod = importlib.import_module(f"{package_name}.{mod_info.name}")
        provider = getattr(mod, "PROVIDER", None)
        if isinstance(provider, ReferenceProvider):
            registry.add(provider)
    return registry
