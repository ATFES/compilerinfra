"""CompilerInfra domain-independent benchmark harness and numerical verdict package."""

from .exits import ExitSpec, discover_product_exits, parse_exits_mapping, resolve_device_for_kind
from .numerics import (
    IndexLookupSpec,
    ProbeSpec,
    SentinelGuard,
    ToleranceOverride,
    assert_verdict,
    evaluate_outputs,
    fp64_execution,
    promote_fp64,
    run_dual_oracle,
    seed_sentinel,
    summarize_size_scaling,
)
from .registry import SuiteRegistry, WorkloadDeclaration

__version__ = "0.6.0"

__all__ = [
    "ExitSpec",
    "IndexLookupSpec",
    "ProbeSpec",
    "SentinelGuard",
    "SuiteRegistry",
    "ToleranceOverride",
    "WorkloadDeclaration",
    "assert_verdict",
    "discover_product_exits",
    "evaluate_outputs",
    "fp64_execution",
    "parse_exits_mapping",
    "promote_fp64",
    "resolve_device_for_kind",
    "run_dual_oracle",
    "seed_sentinel",
    "summarize_size_scaling",
]
