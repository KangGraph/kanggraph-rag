from collections import Counter

from kanggraph_rag.eval.schemas import Sample, Usage
from kanggraph_rag.eval.scoring import accuracy_f1


def page_recall(sample: Sample, retrieved, ks, pipeline_failed=False, supports_retrieval=True):
    reason = None
    if sample.is_unanswerable:
        reason = "unanswerable"
    elif sample.evidence_status != "valid":
        reason = sample.evidence_status
    elif not supports_retrieval or (retrieved is None and not pipeline_failed):
        reason = "unsupported"
    if reason:
        return {str(k): None for k in ks}, reason
    gold = {p.key() for p in sample.gold_pages}
    ranking = list(dict.fromkeys(p.key() for p in (retrieved or [])))
    return {str(k): len(gold.intersection(ranking[:k])) / len(gold) for k in ks}, None


def quantiles(values):
    if not values:
        return {"n": 0, "mean": None, "p50": None, "p95": None}
    values = sorted(values)

    def percentile(p):
        position = (len(values) - 1) * p
        lower = int(position)
        upper = min(lower + 1, len(values) - 1)
        return values[lower] + (values[upper] - values[lower]) * (position - lower)

    return {
        "n": len(values),
        "mean": sum(values) / len(values),
        "p50": percentile(0.5),
        "p95": percentile(0.95),
    }


def usage_cost(usage: Usage, pricing):
    if usage.status == "synthetic":
        return None
    if usage.cost_usd is not None:
        return usage.cost_usd
    if usage.model is None:
        return None
    rate = pricing.get(f"{usage.provider}/{usage.model}")
    if not rate and usage.model_requested:
        # This router reports the same requested model under several upstream aliases, so a
        # reported id can miss; fall back to the requested id the run actually asked for.
        rate = pricing.get(f"{usage.provider}/{usage.model_requested}")
    if (
        not rate
        or not rate.get("as_of")
        or usage.input_tokens is None
        or usage.output_tokens is None
    ):
        return None
    if usage.cached_input_tokens and "cached_input_per_million" not in rate:
        return None
    if (
        usage.cached_input_tokens is None
        and rate.get("cached_input_per_million", rate["input_per_million"])
        != rate["input_per_million"]
    ):
        return None
    cached = usage.cached_input_tokens or 0
    return (
        (usage.input_tokens - cached) * rate["input_per_million"]
        + cached * rate.get("cached_input_per_million", 0)
        + usage.output_tokens * rate["output_per_million"]
    ) / 1_000_000


def costs(events, pricing, mode):
    calls = {}
    for event in events:
        for raw in event["data"].get("usage", []):
            usage = Usage.model_validate(raw)
            previous = calls.get(usage.call_id)
            if previous and previous != usage:
                raise ValueError("conflicting usage for the same call_id")
            calls[usage.call_id] = usage
    stages = {}
    for stage in ("preparation", "retrieval", "generation", "extraction"):
        values = [usage_cost(u, pricing) for u in calls.values() if u.stage == stage]
        known = [x for x in values if x is not None]
        stages[stage] = {
            "known_cost_usd": sum(known),
            "calls": len(values),
            "unknown_calls": len(values) - len(known),
        }
    unknown_events = [e for e in events if e["event"] == "attempt_outcome_unknown"]
    finished = {
        (e["event"].rsplit("_", 1)[0], e["data"].get("attempt_id"))
        for e in events
        if e["event"].endswith(("_done", "_failed"))
    }
    finished |= {(e["data"].get("stage"), e["data"].get("attempt_id")) for e in unknown_events}
    unresolved = {
        (e["event"].rsplit("_", 1)[0], e["data"].get("attempt_id"))
        for e in events
        if e["event"].endswith("_started")
    } - finished
    uncertain = len(unknown_events) + len(unresolved)
    complete = (
        mode != "fixture"
        and bool(calls)
        and not uncertain
        and all(s["unknown_calls"] == 0 for s in stages.values())
    )
    total = sum(s["known_cost_usd"] for s in stages.values())
    return {
        "total_cost_usd": total if complete else None,
        "known_cost_usd": total,
        "status": "synthetic" if mode == "fixture" else "complete" if complete else "incomplete",
        "unknown_attempts": uncertain,
        "usd_currency_assumed": any(u.cost_basis == "provider_usd_assumed" for u in calls.values()),
        "cost_basis_counts": dict(Counter(u.cost_basis or "unspecified" for u in calls.values())),
        "models": [
            {"provider": provider, "requested": requested, "reported": model}
            for provider, requested, model in dict.fromkeys(
                (u.provider, u.model_requested, u.model) for u in calls.values()
            )
        ],
        "by_stage": stages,
        "pipeline_cost_usd": sum(stages[s]["known_cost_usd"] for s in ("retrieval", "generation"))
        if complete
        else None,
        "evaluation_cost_usd": stages["extraction"]["known_cost_usd"] if complete else None,
        "preparation_cost_usd": stages["preparation"]["known_cost_usd"] if complete else None,
    }


def summarize(samples, results, ks):
    by_id = {s.sample_id: s for s in samples}
    rows = [r for r in results if r.sample_id in by_id]
    result: dict = accuracy_f1(
        [(r.score, by_id[r.sample_id].is_unanswerable, r.prediction) for r in rows]
    )
    result.update(
        planned=len(samples),
        completed=len(rows),
        failures=sum(r.status == "failed" for r in rows),
        partial=len(rows) != len(samples),
    )
    result["page_recall"] = {}
    for k in ks:
        values = [r.page_recall[str(k)] for r in rows if r.page_recall[str(k)] is not None]
        result["page_recall"][str(k)] = {
            "value": sum(values) / len(values) if values else None,
            "n_scored": len(values),
            "n_eligible": sum(
                not s.is_unanswerable and s.evidence_status == "valid" for s in samples
            ),
        }
    result["recall_exclusions"] = dict(Counter(r.recall_reason for r in rows if r.recall_reason))
    result["latency_ms"] = {
        key: quantiles([getattr(r, key) for r in rows])
        for key in ("pipeline_ms", "extraction_ms", "total_ms")
    }
    return result
