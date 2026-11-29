"""CompilerInfra domain-independent benchmark harness and numerical verdict package."""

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

__version__ = "0.6.0"

__all__ = [
    "IndexLookupSpec",
    "ProbeSpec",
    "SentinelGuard",
    "ToleranceOverride",
    "assert_verdict",
    "evaluate_outputs",
    "fp64_execution",
    "promote_fp64",
    "run_dual_oracle",
    "seed_sentinel",
    "summarize_size_scaling",
]
