import csv
import json
from pathlib import Path

from kanggraph_rag.eval.io import write_json, write_jsonl
from kanggraph_rag.eval.metrics import costs, summarize
from kanggraph_rag.eval.schemas import Dataset, EvaluationResult
from kanggraph_rag.eval.tracker import Tracker


def export(events, directory: Path):
    header = events[0]["data"]
    fixture = header["mode"] == "fixture"
    dataset = Dataset.model_validate(header["manifest"]["dataset"])
    config = header["config"]
    results = {}
    for event in events:
        if event["event"] == "result":
            result = EvaluationResult.model_validate(event["data"]["result"])
            if result.sample_id != event["sample_id"]:
                raise ValueError("tracker result identity mismatch")
            results[result.sample_id] = result
    if not set(results) <= {s.sample_id for s in dataset.samples}:
        raise ValueError("tracker contains results outside the manifest")
    ordered = [results[s.sample_id] for s in dataset.samples if s.sample_id in results]
    overall = summarize(dataset.samples, ordered, config["recall_k"])
    groups = {}
    for label in ("text", "table", "chart", "image", "layout", "unknown"):
        groups[f"evidence:{label}"] = [
            s for s in dataset.samples if label in (s.evidence_types or ["unknown"])
        ]
    for scope in ("single", "cross", "unknown", "unanswerable"):
        groups[f"scope:{scope}"] = [s for s in dataset.samples if s.page_scope == scope]
    for value in (False, True):
        groups[f"answerability:{'unanswerable' if value else 'answerable'}"] = [
            s for s in dataset.samples if s.is_unanswerable == value
        ]
    breakdown = {
        name: summarize(samples, ordered, config["recall_k"]) for name, samples in groups.items()
    }
    overall["cost"] = costs(events, config["pricing"], header["mode"])
    for name, samples in groups.items():
        member_ids = {s.sample_id for s in samples}
        breakdown[name]["cost"] = costs(
            [e for e in events if e["sample_id"] in member_ids], config["pricing"], header["mode"]
        )
        breakdown[name]["cost"]["note"] = "Shared preparation excluded; evidence groups overlap."
    metrics = {
        "run_id": header["run_id"],
        "mode": header["mode"],
        "strategy": header.get("strategy"),
        "comparison_hash": header.get("comparison_hash"),
        "pipeline_metadata": header.get("pipeline_metadata", {}),
        "extractor_metadata": header.get("extractor_metadata", {}),
        "manifest_hash": header["manifest"]["manifest_hash"],
        "dataset_revision": dataset.revision,
        "fingerprint": header["fingerprint"],
        "status": "partial"
        if overall["partial"]
        else "complete_with_failures"
        if overall["failures"]
        else "complete",
        "overall": overall,
        "breakdown": breakdown,
        "cost": overall["cost"],
        "active_wall_ms": sum(
            e["data"]["elapsed_ms"] for e in events if e["event"] == "invocation_end"
        ),
        "notes": [
            "Fixture scores do not measure a real model. Latencies describe synthetic execution."
            if fixture
            else "Live scores use configured extraction and benchmark rules; calibrate extraction.",
            "Multilabel groups overlap; do not sum group counts or costs.",
            "Recall@k uses the first k unique retrieved pages, not citations; top_k limits chunks.",
            "Costs cover recorded calls; prior cache construction and local hardware are excluded.",
        ],
    }
    write_json(directory / "metrics.json", metrics)
    write_jsonl(directory / "results.jsonl", [r.model_dump() for r in ordered])
    with (directory / "breakdown.csv").open("w", newline="", encoding="utf-8") as stream:
        fields = ["group", "planned", "completed", "failures", "accuracy", "f1", "partial"]
        fields += [f"recall@{k}" for k in config["recall_k"]]
        fields += ["pipeline_mean_ms", "pipeline_p95_ms", "cost_usd", "cost_status"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for name, values in {"overall": overall, **breakdown}.items():
            row = {f: values[f] for f in fields if f in values}
            row.update(
                group=name,
                pipeline_mean_ms=values["latency_ms"]["pipeline_ms"]["mean"],
                pipeline_p95_ms=values["latency_ms"]["pipeline_ms"]["p95"],
                cost_usd=values["cost"]["total_cost_usd"],
                cost_status=values["cost"]["status"],
            )
            row.update(
                {f"recall@{k}": values["page_recall"][str(k)]["value"] for k in config["recall_k"]}
            )
            writer.writerow(row)
    lines = [
        f"# Evaluation {header['run_id']}",
        "",
        f"Mode: **{header['mode']}**. Status: {metrics['status']}.",
        "",
        "Synthetic fixture verification only; these are not model benchmark results."
        if fixture
        else "Live evaluation; review coverage, failures and missing costs before comparing runs.",
        "",
        f"Dataset: `{dataset.dataset_id}` at `{dataset.revision}`.",
        f"Manifest: `{metrics['manifest_hash']}`.",
        f"Strategy: `{metrics['strategy']}`. Comparison hash: `{metrics['comparison_hash']}`.",
        f"Completed: {overall['completed']}/{overall['planned']}; failed: {overall['failures']}.",
        "",
        f"Rule accuracy: {overall['accuracy']}; benchmark F1: {overall['f1']}.",
        "",
        "Page recall (with denominators):",
        "",
        "```json",
        json.dumps(overall["page_recall"], indent=2),
        "```",
        "",
        "Provider cost: N/A (synthetic)."
        if fixture
        else (
            f"Provider cost: {overall['cost']['total_cost_usd']} USD; {overall['cost']['status']}."
        ),
        "See metrics.json for known/unknown costs, stage details and latency distributions.",
        "Currency: USD assumed by configuration; not verified with the provider."
        if overall["cost"]["usd_currency_assumed"]
        else "",
        "Models (requested and provider-reported):",
        "```json",
        json.dumps(overall["cost"]["models"], indent=2),
        "```",
        "",
    ]
    (directory / "report.md").write_text("\n".join(lines), encoding="utf-8")
    return metrics


def regenerate(directory: Path):
    if not (directory / "tracker.jsonl").is_file():
        raise ValueError("run tracker does not exist")
    with Tracker(directory / "tracker.jsonl") as tracker:
        if not tracker.events or tracker.events[0]["event"] != "header":
            raise ValueError("missing run header")
        return export(tracker.events, directory)
