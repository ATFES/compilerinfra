"""Domain-independent scoreboard baseline selection: fastest same-device mature reference + auxiliary eager."""

from __future__ import annotations

from dataclasses import dataclass
import math
import statistics
from typing import Any, Sequence

from .timing import compare_latency, evaluate_round_dispersion


@dataclass(frozen=True)
class CandidateMeasurement:
    """Measured latency rounds (in microseconds) and verification status for one reference candidate."""

    implementation: str
    category: str = "library"
    status: str = "passed"
    rounds_us: tuple[tuple[float, ...], ...] = ()
    error: str = ""
    timer_floor_us: float = 0.0

    @classmethod
    def from_results(cls, rows, *, category="library"):
        """Read repeated runs of one implementation from Bench results.json."""
        rows = tuple(rows)
        if not rows:
            raise ValueError("a measurement needs at least one run")
        impl = rows[0]["implementation"]
        if any(row["implementation"] != impl for row in rows):
            raise ValueError("rounds must belong to one implementation")
        for row in rows:
            if row["status"] != "passed":
                return cls(impl, category, row["status"], error=row.get("error") or "")
        rounds = tuple(tuple(ms * 1000 for ms in row["samples_ms"]) for row in rows)
        floor = max(row["metadata"].get("timer_floor_us", 0.0) for row in rows)
        return cls(impl, category, rounds_us=rounds, timer_floor_us=floor)


@dataclass(frozen=True)
class StrongestReferenceSelection:
    """Result of selecting the fastest valid same-device mature implementation as primary baseline."""

    reference: str
    reference_category: str
    reference_rounds_us: tuple[tuple[float, ...], ...]
    reference_us: float | None
    v2_us: float
    ratio: float | None
    classification: str  # "faster" | "tie" | "slower" | "unpaired"
    ratio_low: float | None
    ratio_high: float | None
    v2_iqr_us: float
    reference_iqr_us: float | None
    v2_round_quartiles_us: list[list[float]]
    reference_round_quartiles_us: list[list[float]]
    eager_reference: str
    eager_us: float | None
    compiled_status: str  # "selected" | "slower_than_winner" | "failed" | "not_declared"
    compiled_us: float | None
    compiled_note: str
    rejected: tuple[dict[str, str], ...]
    warnings: tuple[str, ...] = ()

    @property
    def classification_zh(self) -> str:
        return {
            "faster": "快",
            "tie": "平",
            "slower": "慢",
            "unpaired": "",
        }[self.classification]


def _quartiles_us(samples_us: Sequence[float]) -> list[float]:
    vals = [float(x) for x in samples_us]
    if len(vals) >= 2:
        return [round(q, 6) for q in statistics.quantiles(vals, n=4, method="inclusive")]
    if len(vals) == 1:
        v = round(vals[0], 6)
        return [v, v, v]
    raise ValueError("quartiles require non-empty samples")


def _overall_median_us(rounds_us: Sequence[Sequence[float]]) -> float:
    return float(statistics.median(statistics.median(r) for r in rounds_us))


def select_strongest_reference(
    v2_rounds_us: Sequence[Sequence[float]],
    candidates: Sequence[CandidateMeasurement],
    *,
    margin: float = 0.05,
    short_limit: float | None = None,
    resolution: float = 0.0,
    check_round_dispersion: bool = True,
) -> StrongestReferenceSelection:
    """Pick the fastest passing same-device reference as primary, keeping fastest eager as auxiliary."""
    if not v2_rounds_us or any(
        not r or any(not math.isfinite(x) or x <= 0 for x in r) for r in v2_rounds_us
    ):
        raise ValueError("v2_rounds_us must contain non-empty finite positive samples")
    warnings: list[str] = []
    if check_round_dispersion:
        v2_disp = evaluate_round_dispersion([[x / 1000.0 for x in r] for r in v2_rounds_us])
        if v2_disp["warn"]:
            warnings.append(f"candidate: {v2_disp['reason']}")

    valid: list[tuple[float, CandidateMeasurement]] = []
    rejected: list[dict[str, str]] = []
    has_compiled_decl = False

    for cand in candidates:
        if cand.category == "compiled":
            has_compiled_decl = True
        if cand.status != "passed" or not cand.rounds_us:
            rejected.append(
                {
                    "implementation": cand.implementation,
                    "category": cand.category,
                    "status": cand.status,
                    "reason": cand.error or cand.status,
                }
            )
            continue
        if any(not r or any(not math.isfinite(x) or x <= 0 for x in r) for r in cand.rounds_us):
            rejected.append(
                {
                    "implementation": cand.implementation,
                    "category": cand.category,
                    "status": "invalid_samples",
                    "reason": cand.error or "non-positive or non-finite latency samples",
                }
            )
            continue
        if check_round_dispersion and len(cand.rounds_us) >= 2:
            c_disp = evaluate_round_dispersion([[x / 1000.0 for x in r] for r in cand.rounds_us])
            if c_disp["warn"]:
                warnings.append(f"{cand.implementation}: {c_disp['reason']}")
        valid.append((_overall_median_us(cand.rounds_us), cand))

    valid.sort(key=lambda pair: pair[0])

    # Audit compiled (Inductor) candidates explicitly so failures are never silently skipped.
    valid_compiled = [(med, c) for med, c in valid if c.category == "compiled"]
    rejected_compiled = [r for r in rejected if r["category"] == "compiled"]

    # Auxiliary eager reference: fastest valid candidate in "eager" category.
    valid_eager = [(med, c) for med, c in valid if c.category == "eager"]
    eager_ref = valid_eager[0][1].implementation if valid_eager else ""
    eager_us = round(valid_eager[0][0], 5) if valid_eager else None

    v2_quarts = [_quartiles_us(r) for r in v2_rounds_us]
    if not valid:
        mid_v2_idx = sorted(range(len(v2_quarts)), key=lambda i: v2_quarts[i][1])[len(v2_quarts) // 2]
        v2_med = round(v2_quarts[mid_v2_idx][1], 5)
        v2_iqr = round(v2_quarts[mid_v2_idx][2] - v2_quarts[mid_v2_idx][0], 5)
        comp_status = "failed" if rejected_compiled else ("not_declared" if not has_compiled_decl else "failed")
        comp_note = "; ".join(
            f"{r['implementation']}: {r['reason']}" for r in rejected_compiled
        )
        return StrongestReferenceSelection(
            reference="",
            reference_category="",
            reference_rounds_us=(),
            reference_us=None,
            v2_us=v2_med,
            ratio=None,
            classification="unpaired",
            ratio_low=None,
            ratio_high=None,
            v2_iqr_us=v2_iqr,
            reference_iqr_us=None,
            v2_round_quartiles_us=v2_quarts,
            reference_round_quartiles_us=[],
            eager_reference=eager_ref,
            eager_us=eager_us,
            compiled_status=comp_status,
            compiled_us=None,
            compiled_note=comp_note,
            rejected=tuple(rejected),
            warnings=tuple(warnings),
        )

    winner_med, winner = valid[0]
    if valid_compiled:
        best_comp_med, best_comp = valid_compiled[0]
        if best_comp.implementation == winner.implementation:
            comp_status = "selected"
            comp_us = round(best_comp_med, 5)
            comp_note = ""
        else:
            comp_status = "slower_than_winner"
            comp_us = round(best_comp_med, 5)
            comp_note = f"{best_comp.implementation}={comp_us}us > {winner.implementation}={round(winner_med, 5)}us"
    elif rejected_compiled:
        comp_status = "failed"
        comp_us = None
        comp_note = "; ".join(
            f"{r['implementation']}: {r['reason']}" for r in rejected_compiled
        )
    else:
        comp_status = "not_declared"
        comp_us = None
        comp_note = ""

    ref_rounds = winner.rounds_us
    ref_quarts = [_quartiles_us(r) for r in ref_rounds]
    n_pairs = min(len(v2_rounds_us), len(ref_rounds))
    paired_rounds = list(zip(v2_rounds_us[:n_pairs], ref_rounds[:n_pairs]))
    ratios = [v2_quarts[i][1] / ref_quarts[i][1] for i in range(n_pairs)]
    mid_idx = sorted(range(n_pairs), key=lambda i: ratios[i])[n_pairs // 2]
    v2_med = round(v2_quarts[mid_idx][1], 5)
    ref_med = round(ref_quarts[mid_idx][1], 5)
    ratio = round(v2_med / ref_med, 5)
    v2_iqr = round(v2_quarts[mid_idx][2] - v2_quarts[mid_idx][0], 5)
    ref_iqr = round(ref_quarts[mid_idx][2] - ref_quarts[mid_idx][0], 5)

    cmp = compare_latency(
        paired_rounds,
        margin=margin,
        short_limit=short_limit,
        resolution=max(resolution, winner.timer_floor_us),
    )
    if cmp is not None:
        cls_en = cmp.classification
        r_lo = round(cmp.ratio_low, 5)
        r_hi = round(cmp.ratio_high, 5)
    else:
        cls_en = "faster" if ratio < (1.0 - margin) else ("slower" if ratio > (1.0 + margin) else "tie")
        r_lo = round(min(ratios), 5)
        r_hi = round(max(ratios), 5)

    return StrongestReferenceSelection(
        reference=winner.implementation,
        reference_category=winner.category,
        reference_rounds_us=tuple(tuple(float(x) for x in r) for r in ref_rounds),
        reference_us=ref_med,
        v2_us=v2_med,
        ratio=ratio,
        classification=cls_en,
        ratio_low=r_lo,
        ratio_high=r_hi,
        v2_iqr_us=v2_iqr,
        reference_iqr_us=ref_iqr,
        v2_round_quartiles_us=v2_quarts,
        reference_round_quartiles_us=ref_quarts,
        eager_reference=eager_ref,
        eager_us=eager_us,
        compiled_status=comp_status,
        compiled_us=comp_us,
        compiled_note=comp_note,
        rejected=tuple(rejected),
        warnings=tuple(warnings),
    )
