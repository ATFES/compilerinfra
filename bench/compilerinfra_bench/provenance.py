"""Generic toolchain and artifact provenance recording and mismatch detection.

This module contains zero product, exit, or operator special cases. Exits declare
their downstream compilers in one place (their runtime target), and device kinds
declare their runtime libraries in one place (`DeviceAdapter.runtime_provenance`).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
from importlib.metadata import PackageNotFoundError, distribution
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any, Mapping


@dataclass(frozen=True)
class ProvenanceMismatch:
    component: str
    kind: str
    actual: str
    expected: str
    detail: str

    def to_dict(self) -> dict[str, str]:
        return {
            "component": self.component,
            "kind": self.kind,
            "actual": self.actual,
            "expected": self.expected,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class ProvenanceReport:
    passed: bool
    summary: str
    artifact: dict[str, Any]
    components: dict[str, dict[str, Any]]
    mismatches: tuple[ProvenanceMismatch, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "summary": self.summary,
            "artifact": dict(self.artifact),
            "components": {k: dict(v) for k, v in self.components.items()},
            "mismatches": [m.to_dict() for m in self.mismatches],
        }


@lru_cache(maxsize=128)
def _cached_sha256(real_path: str, size: int, mtime_ns: int) -> str:
    digest = hashlib.sha256()
    with open(real_path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def file_provenance(path: str | os.PathLike[str], *, compute_sha256: bool = True) -> dict[str, Any]:
    """Return resolved path, size, mtime_ns, and optional cached sha256 for a file."""
    resolved = Path(path).resolve(strict=True)
    st = resolved.stat()
    info: dict[str, Any] = {
        "path": str(resolved),
        "size": int(st.st_size),
        "mtime_ns": int(st.st_mtime_ns),
    }
    if compute_sha256 and resolved.is_file():
        info["sha256"] = _cached_sha256(str(resolved), int(st.st_size), int(st.st_mtime_ns))
    return info


@lru_cache(maxsize=64)
def python_tree_sha256(directory: str) -> tuple[str, int]:
    """Return `(content_sha256, max_mtime_ns)` over all `.py` files under `directory`."""
    root = Path(directory).resolve(strict=True)
    digest = hashlib.sha256()
    max_mtime = 0
    for item in sorted(root.rglob("*.py")):
        if "__pycache__" in item.parts or not item.is_file():
            continue
        st = item.stat()
        max_mtime = max(max_mtime, int(st.st_mtime_ns))
        rel = item.relative_to(root).as_posix().encode("utf-8")
        digest.update(rel + b"\0")
        digest.update(item.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest(), max_mtime


@lru_cache(maxsize=64)
def distribution_provenance(dist_name: str) -> dict[str, Any]:
    """Read installed Python package version and PEP 610 `direct_url.json` provenance."""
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
        hashes = (info.get("archive_info") or {}).get("hashes") or {}
        if hashes.get("sha256"):
            out["archive_sha256"] = str(hashes["sha256"])
    return out


def git_checkout_provenance(
    root: str | os.PathLike[str],
    *,
    subpath: str | None = None,
) -> dict[str, Any]:
    """Read HEAD commit revision and commit timestamp from a Git checkout if present."""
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
        cmd = ["git", "-C", top, "log", "-1", "--format=%ct", "HEAD"]
        if subpath:
            cmd.extend(("--", subpath))
        ts_raw = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, text=True, timeout=5).strip()
        out: dict[str, Any] = {"path": top, "revision": rev}
        if ts_raw.isdigit():
            out["mtime_ns"] = int(ts_raw) * 1_000_000_000
        return out
    except Exception:
        return {}


@lru_cache(maxsize=64)
def _cached_command_version(real_path: str, mtime_ns: int, args: tuple[str, ...]) -> str:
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
    """Probe an external compiler executable's path, mtime_ns, and version string."""
    resolved_str = binary if os.path.isabs(binary) and os.path.isfile(binary) else shutil.which(binary)
    if not resolved_str:
        return {"available": False, "binary": binary}
    resolved = str(Path(resolved_str).resolve())
    mtime_ns = int(os.stat(resolved).st_mtime_ns)
    return {
        "available": True,
        "path": resolved,
        "mtime_ns": mtime_ns,
        "version": _cached_command_version(resolved, mtime_ns, tuple(args)),
    }


def _revisions_match(actual: str, expected: str) -> bool:
    a, b = actual.strip(), expected.strip()
    if not a or not b:
        return True
    if a.startswith("sdist-") or b.startswith("sdist-"):
        return True
    if a == "unborn" or b == "unborn":
        return a == b
    return a == b or (len(a) >= 7 and len(b) >= 7 and (a.startswith(b) or b.startswith(a)))


def _versions_match(actual: str, expected: str) -> bool:
    a, b = actual.strip(), expected.strip()
    if not a or not b or a == b:
        return True
    if "+" not in b and "+" in a:
        return a.partition("+")[0] == b
    return False


def _digests_match(actual: str, expected: str) -> bool:
    a, b = actual.strip(), expected.strip()
    if not a or not b:
        return True
    return a == b or (len(a) >= 12 and len(b) >= 12 and (a.startswith(b) or b.startswith(a)))


def _format_ns(ns: int) -> str:
    return datetime.fromtimestamp(ns / 1e9, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _apply_expectation(comp: dict[str, Any], exp: Mapping[str, Any]) -> None:
    if "revision" in exp and "expected_revision" not in exp:
        comp["expected_revision"] = exp["revision"]
    if "expected_revision" in exp:
        comp["expected_revision"] = exp["expected_revision"]
    if "version" in exp and "expected_version" not in exp:
        comp["expected_version"] = exp["version"]
    if "expected_version" in exp:
        comp["expected_version"] = exp["expected_version"]
    if "sha256" in exp and "expected_sha256" not in exp:
        comp["expected_sha256"] = exp["sha256"]
    if "expected_sha256" in exp:
        comp["expected_sha256"] = exp["expected_sha256"]
    if "min_mtime_ns" in exp:
        comp["min_mtime_ns"] = exp["min_mtime_ns"]
    if "source_mtime_ns" in exp:
        comp["source_mtime_ns"] = exp["source_mtime_ns"]


def evaluate_provenance(
    call_provenance: Mapping[str, Any] | None = None,
    *,
    sdk_provenance: Mapping[str, Any] | None = None,
    device_provenance: Mapping[str, Mapping[str, Any]] | None = None,
    expected: Mapping[str, Mapping[str, Any]] | None = None,
) -> ProvenanceReport:
    """Merge component provenance records and flag any version, commit, digest, or staleness mismatch."""
    call_prov = dict(call_provenance or {})
    artifact = dict(call_prov.get("artifact") or {})
    components: dict[str, dict[str, Any]] = {}

    art_ci = dict(call_prov.get("compilerinfra") or {})
    if sdk_provenance or art_ci:
        ci_entry: dict[str, Any] = {"role": "sdk"}
        if sdk_provenance:
            ci_entry.update(sdk_provenance)
            ci_entry.setdefault("source", "loaded_sdk")
        if art_ci:
            ci_entry["artifact_source"] = art_ci.get("source", "artifact")
            if art_ci.get("version"):
                ci_entry["artifact_version"] = art_ci["version"]
                if sdk_provenance and sdk_provenance.get("version"):
                    ci_entry.setdefault("expected_version", art_ci["version"])
                else:
                    ci_entry.setdefault("version", art_ci["version"])
            if art_ci.get("revision"):
                ci_entry["artifact_revision"] = art_ci["revision"]
                if sdk_provenance and sdk_provenance.get("revision"):
                    ci_entry.setdefault("expected_revision", art_ci["revision"])
                else:
                    ci_entry.setdefault("revision", art_ci["revision"])
            if art_ci.get("changes"):
                ci_entry["artifact_changes"] = art_ci["changes"]
        components["compilerinfra"] = ci_entry

    prod = dict(call_prov.get("product") or {})
    if prod:
        prod_entry = {"role": "product", **prod}
        components["product"] = prod_entry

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

    if expected:
        for comp_key, comp in components.items():
            if comp_key in expected and isinstance(expected[comp_key], Mapping):
                _apply_expectation(comp, expected[comp_key])
            alias = comp.get("name")
            if isinstance(alias, str) and alias in expected and isinstance(expected[alias], Mapping):
                _apply_expectation(comp, expected[alias])
        for exp_key, exp_val in expected.items():
            if exp_key not in components and isinstance(exp_val, Mapping):
                if not any(c.get("name") == exp_key for c in components.values()):
                    missing_comp: dict[str, Any] = {"role": "expected_component", "missing": True}
                    _apply_expectation(missing_comp, exp_val)
                    components[str(exp_key)] = missing_comp

    mismatches: list[ProvenanceMismatch] = []
    for comp_name, comp in components.items():
        label = str(comp.get("name") or comp_name)
        if comp.get("missing"):
            exp_desc = str(
                comp.get("expected_revision")
                or comp.get("expected_version")
                or comp.get("expected_sha256")
                or "present"
            )
            mismatches.append(
                ProvenanceMismatch(
                    component=label,
                    kind="missing_component",
                    actual="missing",
                    expected=exp_desc,
                    detail=f"{label}: required component not loaded (expected {exp_desc})",
                )
            )
            continue

        inconsistent = comp.get("inconsistent_revisions")
        if isinstance(inconsistent, (list, tuple)) and len(inconsistent) > 1:
            joined = ", ".join(str(r)[:12] for r in inconsistent)
            mismatches.append(
                ProvenanceMismatch(
                    component=label,
                    kind="revision_mismatch",
                    actual=joined,
                    expected=str(inconsistent[0])[:12],
                    detail=f"{label}: multi-step artifact combines inconsistent revisions ({joined})",
                )
            )

        actual_rev = comp.get("revision")
        exp_rev = comp.get("expected_revision") or comp.get("source_revision")
        if isinstance(actual_rev, str) and isinstance(exp_rev, str) and not _revisions_match(actual_rev, exp_rev):
            mismatches.append(
                ProvenanceMismatch(
                    component=label,
                    kind="revision_mismatch",
                    actual=actual_rev,
                    expected=exp_rev,
                    detail=f"{label}: built/loaded revision {actual_rev[:12]} != expected {exp_rev[:12]}",
                )
            )

        actual_ver = comp.get("version")
        exp_ver = comp.get("expected_version")
        if isinstance(actual_ver, str) and isinstance(exp_ver, str) and not _versions_match(actual_ver, exp_ver):
            mismatches.append(
                ProvenanceMismatch(
                    component=label,
                    kind="version_mismatch",
                    actual=actual_ver,
                    expected=exp_ver,
                    detail=f"{label}: loaded version {actual_ver} != expected {exp_ver}",
                )
            )

        actual_sha = comp.get("content_sha256") or comp.get("sha256")
        exp_sha = comp.get("expected_sha256") or comp.get("source_sha256")
        if isinstance(actual_sha, str) and isinstance(exp_sha, str) and not _digests_match(actual_sha, exp_sha):
            mismatches.append(
                ProvenanceMismatch(
                    component=label,
                    kind="digest_mismatch",
                    actual=actual_sha[:16],
                    expected=exp_sha[:16],
                    detail=f"{label}: loaded digest {actual_sha[:12]} != expected {exp_sha[:12]}",
                )
            )

        mtime_ns = comp.get("mtime_ns")
        min_mtime_ns = comp.get("min_mtime_ns") or comp.get("source_mtime_ns")
        if isinstance(mtime_ns, int) and isinstance(min_mtime_ns, int) and mtime_ns > 0 and min_mtime_ns > 0:
            if mtime_ns < min_mtime_ns:
                actual_ts = _format_ns(mtime_ns)
                exp_ts = _format_ns(min_mtime_ns)
                mismatches.append(
                    ProvenanceMismatch(
                        component=label,
                        kind="stale_artifact",
                        actual=actual_ts,
                        expected=f">= {exp_ts}",
                        detail=f"{label}: loaded artifact ({actual_ts}) is older than source ({exp_ts})",
                    )
                )

    if mismatches:
        summary = "provenance_mismatch: " + "; ".join(m.detail for m in mismatches)
        return ProvenanceReport(
            passed=False,
            summary=summary,
            artifact=artifact,
            components=components,
            mismatches=tuple(mismatches),
        )
    return ProvenanceReport(
        passed=True,
        summary="ok",
        artifact=artifact,
        components=components,
        mismatches=(),
    )
