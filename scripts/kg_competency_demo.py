"""Offline replay of the KAN-17 competency queries on the real cached corpus.

Reads, without writing anything:

- ``<artifacts>/<sha>/parsers/*/inventory.json`` and each document's ``graph.ttl``;
- ``<cache>/*.json``, the warm extraction payloads.

Same-owner ``kg:sameAs`` links are materialised in memory with the existing
``semantic.owner_entity_index``/``link_same_as`` functions from those cached payloads, because
the frozen ``graph.ttl`` artifacts predate the links. No extraction call, no paid fallback, no
network, no secret and no cache write happens here.

    uv run python scripts/kg_competency_demo.py \
      --artifacts <docs/eval> --cache <graph-extraction>

The exact real artifact paths are in ``eval/docs/competency-queries.md``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from pyoxigraph import Store

from kanggraph_rag.config import load_config
from kanggraph_rag.graph import competency as cq
from kanggraph_rag.graph import ontology as kg
from kanggraph_rag.graph.build import build_turtle, document_iri
from kanggraph_rag.graph.extract import ExtractionCache, extraction_key
from kanggraph_rag.graph.query import load_document_graph
from kanggraph_rag.graph.semantic import link_same_as, owner_entity_index, semantic_payload
from kanggraph_rag.types import DocumentInventory


def _short(value: str | None) -> str:
    if not value:
        return "-"
    if "https://kanggraph.example/id/doc/" in value:
        rest = value.split("https://kanggraph.example/id/doc/", 1)[1]
        doc, _, tail = rest.partition("/")
        return f"{doc}:{tail}" if tail else doc
    if value.startswith(kg.KG):
        return "kg:" + value[len(kg.KG) :]
    return value


def load_artifacts(artifacts: Path, cache_dir: Path, owner: str) -> tuple[Store, list[str], int]:
    inventories: dict[str, DocumentInventory] = {}
    config = load_config(Path(__file__).resolve().parents[1] / "eval/configs/config-c-eval.toml")
    for doc_dir in sorted(artifacts.iterdir()):
        inventory_path = next(doc_dir.glob("parsers/*/inventory.json"), None)
        graph_path = doc_dir / "graph.ttl"
        if inventory_path is None or not graph_path.is_file():
            continue
        wrapper = json.loads(inventory_path.read_text(encoding="utf-8"))
        inventory = DocumentInventory.model_validate(wrapper["inventory"])
        graph = graph_path.read_text(encoding="utf-8")
        if inventory.sha256 != doc_dir.name or inventory.doc_id in inventories:
            raise SystemExit("mismatched or duplicate inventory")
        original = Store()
        load_document_graph(original, document_iri(inventory.doc_id), graph)
        cq.verify_scope(original, owner_id=owner, documents=[inventory.doc_id])
        inventories[inventory.doc_id] = inventory

    cache = ExtractionCache(cache_dir)
    store = Store()
    graphs: dict[str, str] = {}
    same_as = 0
    for doc_id in sorted(inventories):
        inventory = inventories[doc_id]
        extraction = cache.load(extraction_key(inventory, config))
        if extraction is None or extraction.doc_id != doc_id:
            raise SystemExit(f"no cached extraction for {doc_id}; no paid fallback is used")
        payload = semantic_payload(inventory, extraction)
        payload = link_same_as(payload, owner_entity_index(graphs, owner))
        same_as += sum(1 for edge in payload.edges if edge.predicate == kg.SAME_AS)
        turtle = build_turtle(inventory, owner, payload)
        iri = document_iri(doc_id)
        graphs[iri] = turtle
        load_document_graph(store, iri, turtle)
    return store, sorted(inventories), same_as


def run_examples(store: Store, docs: list[str], owner: str, limit: int) -> None:
    required = {"7cb9c5f18f75", "396a0fadeb4c"}
    if not required.issubset(docs):
        raise SystemExit(f"expected real documents are missing: {sorted(required - set(docs))}")

    print("\nCQ1 visual elements depicting/explaining an entity")
    rows = cq.cq1_visual_elements(
        store, owner_id=owner, documents=["7cb9c5f18f75"], entity="knowledge graph"
    )
    print(f"input: doc=7cb9c5f18f75 entity='knowledge graph' -> {len(rows)} row(s)")
    for row in rows[:limit]:
        print(
            f"  asset={row['assetId']} type={_short(row['assetType'])} "
            f"relation={row['relation']} page={row['page']} chunk={row['chunkId']}"
        )

    print("\nCQ2 section text linked to a table/figure by refersToTable/Figure")
    rows = cq.cq2_section_references(
        store, owner_id=owner, documents=["7cb9c5f18f75"], entity="llama"
    )
    relations = sorted({row["relation"] for row in rows})
    print(f"input: doc=7cb9c5f18f75 entity='llama' -> {len(rows)} row(s), relations={relations}")
    for relation in relations:
        row = next(item for item in rows if item["relation"] == relation)
        print(
            f"  section={_short(row['section'])} block={_short(row['block'])} "
            f"relation={row['relation']} asset={row['assetId']} page={row['page']}"
        )

    print("\nCQ3 co-occurring entities in text and visual contexts")
    rows = cq.cq3_co_occurring_entities(
        store, owner_id=owner, documents=["396a0fadeb4c"], entity="RAG", max_rows=200
    )
    counts = {
        context: sum(1 for row in rows if row["context"] == context)
        for context in ("text", "visual")
    }
    print(f"input: doc=396a0fadeb4c entity='RAG' -> {len(rows)} row(s), contexts={counts}")
    for context in ("text", "visual"):
        row = next((item for item in rows if item["context"] == context), None)
        if row is not None:
            print(
                f"  context={row['context']} other={row['otherNormalizedName']} "
                f"unit={_short(row['unit'])} page={row['page']}"
            )

    print("\nCQ4 cross-document sameAs path to visual/table evidence")
    rows = cq.cq4_cross_document_evidence(
        store,
        owner_id=owner,
        source_document="396a0fadeb4c",
        target_document="7cb9c5f18f75",
        entity="llm",
    )
    print(f"input: source=396a0fadeb4c target=7cb9c5f18f75 entity='llm' -> {len(rows)} row(s)")
    for row in rows[:limit]:
        print(
            f"  source={_short(row['sourceUnit'])} concept={row['normalizedName']} "
            f"target={_short(row['targetEntity'])} "
            f"evidence={row['evidenceId']} role={row['evidenceRole']} "
            f"type={_short(row['evidenceType'])} page={row['page']}"
        )

    print("\nCQ5 grounded multimodal subgraph for a complex question")
    question = "Which text and figure evidence explains how RAG connects LLM and retrieval?"
    rows = cq.cq5_multimodal_subgraph(
        store,
        owner_id=owner,
        documents=["396a0fadeb4c", "7cb9c5f18f75"],
        question=question,
        max_nodes=limit,
    )
    print(f"input: docs=[396a0fadeb4c, 7cb9c5f18f75] question={question!r}")
    print(f"  -> {len(rows)} node(s)")
    for row in rows:
        print(
            f"  concept={row['normalizedName']} node={_short(row['node'])} "
            f"relation={row['relation']} method={row['method']} "
            f"confidence={row['confidence']} page={row['page']}"
        )


def check_paths(store: Store, owner: str, cases: Path) -> None:
    """Check the curated evidence paths, never using reference answers as query inputs."""
    lines = cases.read_text(encoding="utf-8").splitlines()
    if not lines:
        raise SystemExit("empty CQ4 case file")
    for number, line in enumerate(lines, 1):
        case = json.loads(line)
        rows = cq.cq4_cross_document_evidence(
            store,
            owner_id=owner,
            source_document=case["source_doc"],
            target_document=case["target_doc"],
            entity=case["entity"],
            max_rows=1000,
        )
        if not any(
            row["sourceUnit"] == f"{document_iri(case['source_doc'])}page/{case['source_page']}"
            and row["sourcePage"] == str(case["source_page"])
            and row["page"] == str(case["target_page"])
            and row["evidenceId"] == case["target_asset"]
            and row["evidenceRole"] == "depicts_or_explains"
            for row in rows
        ):
            raise SystemExit(f"missing evidence path for CQ4 case {number}")
    print(f"CQ4: {len(lines)}/{len(lines)} expected evidence paths found (not answer scores)")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", required=True, type=Path)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--owner", default="eval")
    parser.add_argument("--cases", type=Path, help="optional CQ4 JSONL evidence checks")
    parser.add_argument("--limit", type=int, default=6)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.limit < 1:
        print("--limit must be positive", file=sys.stderr)
        return 1
    store, docs, same_as = load_artifacts(args.artifacts, args.cache, args.owner)
    print(
        f"loaded {len(docs)} documents, {len(store)} triples, "
        f"{same_as} same-owner kg:sameAs links materialised in memory"
    )
    run_examples(store, docs, args.owner, args.limit)
    if args.cases:
        check_paths(store, args.owner, args.cases)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
