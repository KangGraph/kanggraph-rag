"""Benchmark a small synthetic in-process Oxigraph graph."""

from __future__ import annotations

import importlib.metadata
import json
import platform
import resource
import sys
import time
from pathlib import Path

from pyoxigraph import NamedNode, QuerySolutions, RdfFormat, Store, Variable

ASSETS = 5_000
TRIPLES_PER_ASSET = 10
EXPECTED_TRIPLES = ASSETS * TRIPLES_PER_ASSET
EX = "https://example.invalid/synthetic-graph#"
RDF_TYPE = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type"
XSD_INTEGER = "http://www.w3.org/2001/XMLSchema#integer"
OUTPUT = Path(__file__).parents[1] / "runs/managed-service-probes/oxigraph.json"


def serialize_graph() -> bytes:
    lines: list[str] = []
    for index in range(ASSETS):
        asset = f"{EX}asset-{index:05}"
        evidence = f"{EX}evidence-{index:05}"
        page = 1 + index // 50
        kind = "Figure" if index % 2 == 0 else "Table"
        entity = "TargetBlue" if index == 42 else f"Entity-{index % 1_000}"
        relation = "DEPICTS" if kind == "Figure" else "EXPLAINS"
        snippet = f"synthetic evidence for asset {index} on page {page}"
        lines.extend(
            (
                f"<{asset}> <{RDF_TYPE}> <{EX}Asset> .",
                f"<{asset}> <{EX}document> <{EX}document-{index // 1_000}> .",
                f'<{asset}> <{EX}page> "{page}"^^<{XSD_INTEGER}> .',
                f"<{asset}> <{EX}kind> <{EX}{kind}> .",
                f"<{asset}> <{EX}entity> <{EX}{entity}> .",
                f"<{asset}> <{EX}relation> <{EX}{relation}> .",
                f"<{asset}> <{EX}evidence> <{evidence}> .",
                f"<{evidence}> <{RDF_TYPE}> <{EX}Evidence> .",
                f'<{evidence}> <{EX}snippet> "{snippet}" .',
                f'<{asset}> <{EX}bbox> "0,0,10,10" .',
            )
        )
    return ("\n".join(lines) + "\n").encode()


def run() -> dict[str, object]:
    serialized = serialize_graph()
    store = Store()
    started = time.perf_counter()
    store.bulk_load(input=serialized, format=RdfFormat.N_TRIPLES)
    load_seconds = time.perf_counter() - started

    actual_triples = len(store)
    if actual_triples != EXPECTED_TRIPLES:
        raise RuntimeError(f"Expected {EXPECTED_TRIPLES} triples, got {actual_triples}")

    started = time.perf_counter()
    solutions = store.query(
        """
        PREFIX ex: <https://example.invalid/synthetic-graph#>
        PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
        SELECT ?target ?page ?snippet ?bbox WHERE {
          ?asset rdf:type ex:Asset ;
                 ex:entity ?target ;
                 ex:kind ex:Figure ;
                 ex:page ?page ;
                 ex:evidence ?evidence ;
                 ex:bbox ?bbox .
          ?evidence rdf:type ex:Evidence ;
                    ex:snippet ?snippet .
        }
        """,
        substitutions={
            Variable("target"): NamedNode("https://example.invalid/synthetic-graph#TargetBlue")
        },
    )
    if not isinstance(solutions, QuerySolutions):
        raise RuntimeError("SPARQL query did not return SELECT solutions")
    rows = list(solutions)
    query_seconds = time.perf_counter() - started
    result = [
        {
            "page": row["page"].value,
            "snippet": row["snippet"].value,
            "bbox": row["bbox"].value,
        }
        for row in rows
    ]
    expected_result = [
        {"page": "1", "snippet": "synthetic evidence for asset 42 on page 1", "bbox": "0,0,10,10"}
    ]
    if result != expected_result:
        raise RuntimeError(f"Unexpected SPARQL result: {result}")

    peak_rss_mib = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    evidence = {
        "status": "passed",
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "pyoxigraph_version": importlib.metadata.version("pyoxigraph"),
        "configured": {"synthetic_assets": ASSETS, "triples_per_asset": TRIPLES_PER_ASSET},
        "observed": {
            "triple_count": actual_triples,
            "serialized_ntriples_bytes": len(serialized),
            "load_seconds": round(load_seconds, 6),
            "query_seconds": round(query_seconds, 6),
            "peak_process_rss_mib": peak_rss_mib,
            "rss_metric": (
                "resource.getrusage(RUSAGE_SELF).ru_maxrss / 1024; Linux KiB to MiB "
                "process high-water mark"
            ),
            "query_rows": result,
        },
        "limits": {
            "size": "No service quota inferred; measured exactly 50,000 triples.",
            "rate": "Not applicable to this in-process library benchmark; no rate test performed.",
            "timeout": "No timeout configured; this run only records elapsed timings.",
        },
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    return evidence


def main() -> None:
    print(json.dumps(run(), indent=2))


if __name__ == "__main__":
    main()
