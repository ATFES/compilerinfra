"""Cost-model prediction accuracy evaluation over measured candidate rows."""

from collections import defaultdict
from itertools import combinations
from math import isfinite
from numbers import Real
from statistics import mean, median


def _number(value, positive=False):
    return (
        isinstance(value, Real)
        and not isinstance(value, bool)
        and isfinite(value)
        and (value > 0 if positive else value >= 0)
    )


def _top_k(values, k):
    """Fractional membership for a tie crossing the kth position."""
    if not values:
        return {}
    cutoff = sorted(values.values())[min(k, len(values)) - 1]
    before = sum(value < cutoff for value in values.values())
    tied = sum(value == cutoff for value in values.values())
    share = min(1, (k - before) / tied)
    return {
        key: (1 if value < cutoff else share if value == cutoff else 0)
        for key, value in values.items()
    }


def measurement_rows(batch, split, family, receipts):
    """Select the automatic run and the forced runs of all other rows."""
    grouped = defaultdict(list)
    for rec in receipts:
        grouped[rec["runtime_identity"]["structures"][family]].append(rec)
    rows = []
    for structure, runs in grouped.items():
        automatic = [r for r in runs if r["runtime_identity"]["row_selection"] == "automatic"]
        if len(automatic) != 1:
            raise ValueError(f"{structure}: expected one automatic run")
        winner = automatic[0]["runtime_identity"]["row_id"]
        for rec in runs:
            identity = rec["runtime_identity"]
            if identity["row_selection"] == "forced" and identity["row_id"] == winner:
                continue
            rows.append(
                dict(
                    batch=batch,
                    split=split,
                    candidate=structure,
                    compilation_id=identity.get("compilation_id", ""),
                    compiler_candidate=identity.get("compiler_candidate", ""),
                    row_id=identity["row_id"],
                    samples_ms=list(rec.get("samples_ms") or ()),
                    runtime_identity=dict(identity),
                )
            )
    return rows


def _join_batch(compilations, measured):
    """Join compiler candidate predictions with measured latencies."""
    default = compilations[0]["default_prediction"]
    family = compilations[0]["family"]

    def choices(report):
        return [
            e["details"]
            for e in report["events"]
            if e["action"] == "candidate"
            and e["family"] == family
            and e["details"]["selected"]
        ]

    picked = choices(default)
    if default.get("product_default") is not True or len(picked) != 1:
        raise ValueError("batch requires an observed default compilation for this decision")
    default_structure = picked[0]["candidate"]
    legal = {
        e["details"]["candidate"]
        for e in default["events"]
        if e["action"] == "candidate"
        and e["family"] == family
        and not e["details"]["eliminated"]
    }
    expected = {}
    for entry in compilations:
        if entry["family"] != family or entry["default_prediction"] != default:
            raise ValueError("inconsistent default observation or family")
        p = entry["prediction"]
        selected_choices = [
            event["details"]
            for event in p["events"]
            if event["action"] == "candidate"
            and event["family"] == entry["family"]
            and event["details"]["selected"]
        ]
        if len(selected_choices) != 1 or not selected_choices[0]["rows"]:
            raise ValueError("expected one realized candidate and its prediction row domain")
        choice = selected_choices[0]
        for key, prediction in choice["rows"].items():
            ident = (choice["candidate"], str(key))
            if ident in expected:
                raise ValueError(f"duplicate prediction {ident}")
            expected[ident] = (p, prediction, choice["predicted_ns"])
    if {structure for structure, _ in expected} != legal:
        raise ValueError("missing or extra structure in measured candidate set")
    seen = set()
    joined = []
    for row in measured:
        ident = (row["candidate"], str(row["row_id"]))
        if ident in seen or ident not in expected:
            raise ValueError(f"unexpected or repeated measured row {ident}")
        seen.add(ident)
        _, pred, ns = expected[ident]
        run = row.get("measurement_receipt") if isinstance(row.get("measurement_receipt"), dict) else row
        samples = row.get("samples_ms") or run.get("samples_ms")
        measured_ns = row.get("measured_ns")
        if measured_ns is None:
            if not isinstance(samples, list) or not samples or not all(_number(x, positive=True) for x in samples):
                raise ValueError(f"{ident}: invalid latency samples")
            measured_ns = median(samples) * 1e6
        receipt = run.get("runtime_identity") or row.get("runtime_identity") or {}
        mode = receipt.get("row_selection")
        winner = row["winner"] if "winner" in row else (mode == "automatic")
        selected = ident[0] == default_structure
        joined.append(
            dict(
                row,
                winner=bool(winner),
                measured_ns=measured_ns,
                selected=selected,
                terms=pred["terms"],
                predicted_ns=pred["predicted_ns"],
                structure_ns=ns,
            )
        )
    if expected.keys() - seen:
        raise ValueError(f"missing measured rows {sorted(expected.keys() - seen)}")
    return joined


def accuracy(document, k=1):
    """Score complete batches paired with compiler prediction reports."""
    if type(k) is not int or k <= 0:
        raise ValueError("k must be positive")
    grouped = defaultdict(list)
    predictions = defaultdict(list)
    for e in document.get("compilations", ()):
        predictions[e["batch"]].append(e)
    for row in document.get("rows", ()):
        grouped[row["batch"]].append(row)
    accepted, excluded = [], []
    for batch in sorted(predictions.keys() | grouped.keys()):
        try:
            if not predictions[batch] or not grouped[batch]:
                raise ValueError("batch lacks predictions or measurements")
            rows = _join_batch(predictions[batch], grouped[batch])
            _score(rows, k)
            accepted.extend(rows)
        except (ValueError, TypeError, KeyError) as error:
            excluded.append({"batch": batch, "reason": str(error)})
    return dict(_score(accepted, k), excluded=excluded)


def _score(measurements, k):
    batches = defaultdict(lambda: defaultdict(dict))
    batch_splits = {}
    for row in measurements:
        batch, split, candidate, row_id = (
            row[n] for n in ("batch", "split", "candidate", "row_id")
        )
        if split not in ("calibration", "holdout") or any(
            not isinstance(v, str) or not v for v in (batch, candidate)
        ):
            raise ValueError("incomplete batch, candidate, or split")
        if batch_splits.setdefault(batch, split) != split:
            raise ValueError(
                f"{batch}: batch overlaps the calibration and holdout sets"
            )
        if type(row_id) not in (str, int):
            raise ValueError(f"{batch}: invalid row ID")
        if type(row["winner"]) is not bool or type(row["selected"]) is not bool:
            raise ValueError(f"{batch}: expected boolean winner and selected flags")
        if not _number(row["measured_ns"], True) or (
            row["predicted_ns"] is not None and not _number(row["predicted_ns"])
        ):
            raise ValueError(f"{batch}: invalid latency")
        terms = row["terms"]
        if not isinstance(terms, dict) or any(
            not item.get("unit") or not _number(item["value"])
            for item in terms.values()
        ):
            raise ValueError(f"{batch}: invalid unitful prediction components")
        entries = batches[batch][candidate]
        if row_id in entries:
            raise ValueError(f"{batch}/{candidate}: duplicate row {row_id}")
        entries[row_id] = row

    def summarize(split):
        correct = pairs = 0
        recalls, ratios = [], []
        unknown = 0
        details = []
        for batch, candidates in batches.items():
            if batch_splits[batch] != split:
                continue
            structures = []
            for name, rows in candidates.items():
                winners = [r for r in rows.values() if r["winner"]]
                if (
                    len(winners) != 1
                    or len({r["selected"] for r in rows.values()}) != 1
                ):
                    raise ValueError(
                        f"{batch}/{name}: inconsistent selection or runtime winner"
                    )
                predictions = [r["predicted_ns"] for r in rows.values()]
                predicted = (
                    min(predictions)
                    if all(p is not None for p in predictions)
                    else None
                )
                totals = {r.get("structure_ns") for r in rows.values()}
                if len(totals) != 1:
                    raise ValueError(
                        f"{batch}/{name}: inconsistent structural estimate"
                    )
                total = totals.pop()
                if total is not None:
                    if not _number(total):
                        raise ValueError(f"{batch}/{name}: invalid structural estimate")
                    predicted = total
                structures.append(
                    (name, predicted, winners[0]["measured_ns"], winners[0]["selected"])
                )
            selected = [s for s in structures if s[3]]
            if len(selected) != 1:
                raise ValueError(f"{batch}: expected one compiler-selected structure")
            best = min(s[2] for s in structures)
            ratio = selected[0][2] / best
            ratios.append(ratio)
            known = sorted(
                (s for s in structures if s[1] is not None), key=lambda s: s[1]
            )
            unknown += len(structures) - len(known)
            for a, b in combinations(known, 2):
                if a[2] == b[2]:
                    continue
                pairs += 1
                correct += 0.5 if a[1] == b[1] else int((a[1] < b[1]) == (a[2] < b[2]))
            predicted_set = _top_k({s[0]: s[1] for s in known}, k)
            measured_set = _top_k({s[0]: s[2] for s in structures}, k)
            recall = sum(
                min(predicted_set.get(key, 0), membership)
                for key, membership in measured_set.items()
            ) / min(k, len(structures))
            recalls.append(recall)
            details.append(
                {
                    "batch": batch,
                    "selected": selected[0][0],
                    "selected_over_best": ratio,
                    "top_k_recall": recall,
                }
            )
        return {
            "pairs": pairs,
            "pairwise_accuracy": correct / pairs if pairs else None,
            "top_k_recall": mean(recalls) if recalls else None,
            "unknown_predictions": unknown,
            "selected_over_best": mean(ratios) if ratios else None,
            "batches": details,
        }

    return {split: summarize(split) for split in ("calibration", "holdout")}
