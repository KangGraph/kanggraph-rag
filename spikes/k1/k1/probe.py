from __future__ import annotations

import json
import resource
import statistics
import sys
import time
from pathlib import Path

from rdflib import Literal, URIRef

from . import queries as q
from .stores import make_store

BY_NAME = {query.name: query for query in [*q.ALL, q.CROSS_DOC_UNBOUNDED]}


def peak_rss_mib() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes, Linux reports KiB.
    return peak / (1024 * 1024) if sys.platform == "darwin" else peak / 1024


def decode(value: dict) -> URIRef | Literal:
    return URIRef(value["iri"]) if "iri" in value else Literal(value["lit"])


def main() -> None:
    """Load Turtle files into one store, run queries, print timings and peak RSS as JSON.

    Runs in its own process so the RSS high-water mark belongs to one store and one load.
    The spec comes on stdin.
    """
    spec = json.load(sys.stdin)
    store = make_store(spec["store"])
    base = peak_rss_mib()

    started = time.perf_counter()
    for graph, path in spec["files"]:
        store.load_turtle(Path(path), graph)
    load_s = time.perf_counter() - started
    after_load = peak_rss_mib()

    results = {}
    for run in spec["runs"]:
        query = BY_NAME[run["query"]]
        params = {k: decode(v) for k, v in run["params"].items()}
        style = run.get("style", "values")
        timings, rows = [], 0
        for _ in range(spec.get("repeats", 5)):
            t0 = time.perf_counter()
            rows = len(q.run(store, query, run["graphs"], None, style, **params))
            timings.append(time.perf_counter() - t0)
        label = run.get("label", query.name)
        results[label] = {"median_ms": statistics.median(timings) * 1000, "rows": rows}

    print(
        json.dumps(
            {
                "store": store.name,
                "triples": store.triple_count(),
                "load_s": load_s,
                "rss_before_load_mib": base,
                "rss_after_load_mib": after_load,
                "rss_peak_mib": peak_rss_mib(),
                "queries": results,
            }
        )
    )


if __name__ == "__main__":
    main()
