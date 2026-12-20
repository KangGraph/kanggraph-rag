from __future__ import annotations

import argparse
from pathlib import Path

from rdflib import Literal

from . import queries as q
from .build import (
    asset_iri,
    block_iri,
    build_document_graph,
    doc_iri,
    entity_iri,
    graph_iri,
    section_iri,
)
from .sample import sample_corpus
from .stores import GraphStore, Row, make_store

SPIKE_DIR = Path(__file__).resolve().parent.parent


def write_sample_turtle(out_dir: Path) -> list[tuple[str, Path]]:
    """Write one Turtle file per sample document. Returns (graph IRI, path) pairs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for inventory, semantic in sample_corpus():
        path = out_dir / f"{inventory.filename.removesuffix('.pdf')}.ttl"
        build_document_graph(inventory, semantic).serialize(path, format="turtle")
        written.append((str(graph_iri(inventory.doc_id)), path))
    return written


def demo_runs(graphs: list[str]) -> list[tuple[q.Query, list[str], dict]]:
    """Every query with parameters that hit the sample corpus, and the graphs it may see."""
    solar, battery = (inventory.doc_id for inventory, _ in sample_corpus())
    solar_only = [g for g in graphs if g.endswith(solar)]
    return [
        (q.ASSETS_ON_PAGE, solar_only, {"doc": doc_iri(solar), "pageNumber": 1}),
        (q.TEXT_REFERRING_TO, solar_only, {"doc": doc_iri(solar), "label": "Figure 2"}),
        (q.SECTION_ITEMS, solar_only, {"section": section_iri(solar, 2)}),
        (q.SECTION_TRAIL, solar_only, {"item": asset_iri(solar, "asset-0003")}),
        (q.DEPICTS_OR_EXPLAINS, graphs, {"concept": entity_iri(solar, "efficiency")}),
        (q.CO_OCCURRING, graphs, {"concept": entity_iri(solar, "efficiency")}),
        (
            q.CROSS_DOC_PATH,
            graphs,
            {"concept": entity_iri(solar, "temperature"), "minConfidence": Literal(0.8)},
        ),
        (
            q.EVIDENCE_FOR,
            solar_only,
            {"s": block_iri(solar, "p2-1"), "o": asset_iri(solar, "asset-0002")},
        ),
    ]


def shorten(value: str | None) -> str:
    if value is None:
        return ""
    for prefix, short in (
        ("https://kanggraph.example/ns#", "kg:"),
        ("https://kanggraph.example/id/doc/", ""),
    ):
        if value.startswith(prefix):
            return short + value[len(prefix) :]
    return value.replace("\n", " ").replace("|", "/")[:60]


def markdown_table(rows: list[Row]) -> str:
    if not rows:
        return "_no rows_"
    names = list(rows[0])
    lines = ["| " + " | ".join(names) + " |", "|" + "---|" * len(names)]
    lines += ["| " + " | ".join(shorten(r[n]) for n in names) + " |" for r in rows]
    return "\n".join(lines)


def run(store: GraphStore, files: list[tuple[str, Path]]) -> str:
    for graph, path in files:
        store.load_turtle(path, graph)
    graphs = [graph for graph, _ in files]
    parts = [
        f"Store: {store.name}, {store.triple_count()} triples in {len(files)} named graphs, "
        "loaded from the Turtle files in examples/."
    ]
    for query, visible, params in demo_runs(graphs):
        rows = q.run(store, query, visible, **params)
        parts.append(f"### {query.name}\n\n{query.question}\n\n{markdown_table(rows)}")
    return "\n\n".join(parts) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Build, save, reload and query the samples.")
    parser.add_argument("--store", default="oxigraph", choices=["rdflib", "oxigraph"])
    parser.add_argument("--out", type=Path, default=None, help="also write the output here")
    args = parser.parse_args()

    files = write_sample_turtle(SPIKE_DIR / "examples")
    output = run(make_store(args.store), files)
    print(output, end="")
    if args.out:
        args.out.write_text(output)


if __name__ == "__main__":
    main()
