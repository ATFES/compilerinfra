"""CompilerInfra domain-independent benchmark harness and numerical verdict package."""

from .devices import (
    DeviceAdapter,
    attach_device_call,
    find_device_adapter,
    get_device_adapter,
    map_leaves,
    registered_timing_methods,
    transfer_to_device,
    transfer_to_host,
)
from .devices.cpu import NativeSequence, sample_native_call, sample_timer
from .devices.cuda import cuda_event_batch
from .devices.mlu import cnrt_timer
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
from .providers import (
    ProviderClaim,
    ProviderRegistry,
    ReferenceProvider,
    SemanticTier,
    discover_providers,
)
from .registry import SuiteRegistry, WorkloadDeclaration
from .timing import (
    DeviceBusyError,
    LatencyComparison,
    compare_latency,
    device_window,
    execute_timed_stages,
    fit_linear_transfer,
    measure_call,
    reset_call,
    synchronize_call,
    write_calibration_profile,
)

__version__ = "0.6.0"

__all__ = [
    "DeviceAdapter",
    "DeviceBusyError",
    "ExitSpec",
    "IndexLookupSpec",
    "LatencyComparison",
    "NativeSequence",
    "ProbeSpec",
    "ProviderClaim",
    "ProviderRegistry",
    "ReferenceProvider",
    "SemanticTier",
    "SentinelGuard",
    "SuiteRegistry",
    "ToleranceOverride",
    "WorkloadDeclaration",
    "assert_verdict",
    "attach_device_call",
    "cnrt_timer",
    "compare_latency",
    "cuda_event_batch",
    "device_window",
    "discover_product_exits",
    "discover_providers",
    "evaluate_outputs",
    "execute_timed_stages",
    "find_device_adapter",
    "fit_linear_transfer",
    "fp64_execution",
    "get_device_adapter",
    "map_leaves",
    "measure_call",
    "parse_exits_mapping",
    "promote_fp64",
    "registered_timing_methods",
    "reset_call",
    "resolve_device_for_kind",
    "run_dual_oracle",
    "sample_native_call",
    "sample_timer",
    "seed_sentinel",
    "summarize_size_scaling",
    "synchronize_call",
    "transfer_to_device",
    "transfer_to_host",
    "write_calibration_profile",
]
