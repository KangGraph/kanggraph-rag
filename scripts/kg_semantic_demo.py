"""Reproducible synthetic demo of the KAN-15 semantic layer, with real extraction calls.

This machine has no corpus, so the documents are built here with reportlab and each figure crop is
rasterised from the drawing on the page: every page, caption and chart below is **synthetic**, and
a real-corpus check is still owed by a human. The extraction calls are real and paid, and the
numbers this prints - calls, cost, load time, query time, peak RSS - are measured, not estimated.

    cp .env /path/to/worktree/.env          # AI_API_KEY for the router
    uv run --env-file .env python scripts/kg_semantic_demo.py [output-dir]
"""

from __future__ import annotations

import hashlib
import io
import json
import sys
import time
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pypdfium2
from pyoxigraph import RdfFormat, Store, parse
from reportlab.lib.pagesizes import letter
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen.canvas import Canvas

from kanggraph_rag.config import ExtractionConfig, PathsConfig, Pricing, load_config
from kanggraph_rag.graph import ontology as kg
from kanggraph_rag.graph.build import build_turtle, document_iri
from kanggraph_rag.graph.extract import (
    DocumentExtraction,
    ExtractionCache,
    extract_semantics,
)
from kanggraph_rag.graph.query import (
    CO_OCCURRING,
    DEPICTS_OR_EXPLAINS,
    EVIDENCE_FOR,
    load_document_graph,
    run_query,
)
from kanggraph_rag.graph.semantic import (
    SemanticPayload,
    link_same_as,
    owner_entity_index,
    semantic_payload,
)
from kanggraph_rag.tracker import Tracker
from kanggraph_rag.types import (
    DocumentAsset,
    DocumentInventory,
    InventoryBBox,
    InventoryPage,
    InventorySection,
    InventoryTextBlock,
)

OWNER = "demo-owner"
OTHER_OWNER = "demo-other-owner"
WORKER_PROFILE = Path(__file__).parents[1] / "kanggraph-rag.worker-glm-5.3-flash.toml"
EXTRACTION_MODEL = "z-ai/glm-5.3-flash"
EXPIRY = datetime(2030, 1, 1, tzinfo=UTC)
OUTPUT = Path("demo-out")

MAIN_PAGES = 28
SECONDARY_PAGES = 10
FOREIGN_PAGES = 3
PROSE = (
    "Section {page}. The KangGraph Router routes each question over the Adaptive Retrieval layer, "
    "which re-scores the top documents with a BGE-M3 embedding before GLM-5.3-Flash writes the "
    "answer. Recall@5 on MMLongBench-Doc improved from 0.61 to 0.74 after the router change, and "
    "the median answer latency stayed under nine seconds on the synthetic benchmark."
)
SECONDARY_PROSE = (
    "Section {page}. The KangGraph Router keeps a Quarterly SLO of 9 seconds at p95 for Adaptive "
    "Retrieval, and GLM-5.3-Flash is only invoked once the router has picked a document set. The "
    "BGE-M3 index is rebuilt nightly."
)
FOREIGN_PROSE = (
    "Section {page}. Another owner's notes mention the KangGraph Router and nothing else about "
    "this project."
)


def box(y0: float, y1: float) -> InventoryBBox:
    return InventoryBBox(x0=72.0, y0=y0, x1=500.0, y1=y1)


def page(page_number: int, text: str) -> InventoryPage:
    return InventoryPage(
        page_number=page_number,
        width_points=612.0,
        height_points=792.0,
        markdown=text,
        blocks=[
            InventoryTextBlock(kind="section_header", text=text.split(".")[0], bbox=box(24, 40)),
            InventoryTextBlock(kind="text", text=text, bbox=box(60, 110)),
        ],
    )


def figure_pdf(kind: str, labels: list[str], title: str) -> bytes:
    """Draw one synthetic figure on a page of its own and return that PDF."""
    buffer = io.BytesIO()
    canvas = Canvas(buffer, pagesize=(420, 300))
    canvas.setFont("Helvetica-Bold", 14)
    canvas.drawString(20, 268, title)
    canvas.setFont("Helvetica", 10)
    if kind == "recall":
        for index, (label, value) in enumerate(zip(labels, (0.61, 0.74, 0.68), strict=False)):
            height, left = value * 200, 40 + index * 120
            canvas.setFillColorRGB(0.2, 0.4, 0.8)
            canvas.rect(left, 60, 60, height, stroke=0, fill=1)
            canvas.setFillColorRGB(0, 0, 0)
            canvas.drawString(left + 4, 44, label)
            canvas.drawString(left + 4, 66 + height, f"Recall@5 {value:.2f}")
        canvas.drawString(40, 20, "Recall@5 by retriever (synthetic)")
    elif kind == "latency":
        for index, label in enumerate(labels):
            left = 50 + index * 120
            canvas.setFillColorRGB(0.9, 0.5, 0.2)
            canvas.rect(left, 60, 50, 40 + index * 60, stroke=0, fill=1)
            canvas.setFillColorRGB(0, 0, 0)
            canvas.drawString(left, 44, label)
        canvas.drawString(40, 20, "Median answer latency in seconds (synthetic)")
    else:
        for index, label in enumerate(labels):
            left = 20 + index * 100
            canvas.setStrokeColorRGB(0.2, 0.2, 0.2)
            canvas.rect(left, 130, 88, 60, stroke=1, fill=0)
            canvas.setFont("Helvetica", 8)
            canvas.drawString(left + 4, 160, label)
            canvas.setFont("Helvetica", 10)
            if index:
                canvas.line(left - 12, 160, left, 160)
        canvas.drawString(20, 20, "Pipeline stage diagram (synthetic)")
    canvas.showPage()
    canvas.save()
    return buffer.getvalue()


def rasterise(pdf: bytes) -> bytes:
    """Rasterise the drawing, so the model receives real pixels of the original figure."""
    document = pypdfium2.PdfDocument(pdf)
    image = document[0].render(scale=2).to_pil()
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    document.close()
    return buffer.getvalue()


def build_document(
    name: str, pages: int, prose: str, figures: list[tuple[str, str, list[str], int]]
) -> tuple[DocumentInventory, dict[str, tuple[bytes, str]]]:
    """Write the synthetic PDF plus its shared inventory, and rasterise every figure crop."""
    path = OUTPUT / name
    # ``invariant`` pins the PDF bytes, so a rerun rebuilds the same digest and reuses the cache.
    canvas = Canvas(str(path), pagesize=letter, invariant=1)
    assets: list[DocumentAsset] = []
    images: dict[str, tuple[bytes, str]] = {}
    for page_number in range(1, pages + 1):
        text = prose.format(page=page_number)
        canvas.setFont("Helvetica-Bold", 13)
        canvas.drawString(72, 720, text.split(".")[0])
        canvas.setFont("Helvetica", 10)
        for line_number, line in enumerate(_wrap(text, 95)[:20]):
            canvas.drawString(72, 695 - line_number * 13, line)
        for asset_id, kind, labels, on_page in figures:
            if on_page != page_number:
                continue
            title = f"synthetic {kind} on page {page_number}"
            crop = rasterise(figure_pdf(kind, labels, title))
            canvas.drawImage(ImageReader(io.BytesIO(crop)), 72, 200, 340, 240)
            canvas.setFont("Helvetica-Oblique", 9)
            caption = f"Figure {asset_id[-1]}: {title}"
            canvas.drawString(72, 186, caption)
            canvas.setFont("Helvetica", 10)
            assets.append(
                DocumentAsset(
                    asset_id=asset_id,
                    type="chart" if kind in {"recall", "latency"} else "diagram",
                    page_number=page_number,
                    bbox=box(200, 440),
                    source_caption=caption,
                    caption=f"{caption}. Drawn for this synthetic document.",
                    object_key=f"docs/{OWNER}/{name}/assets/{asset_id}.png",
                    content_type="image/png",
                    image_sha256=hashlib.sha256(crop).hexdigest(),
                    image_size_bytes=len(crop),
                )
            )
            images[asset_id] = (crop, "image/png")
        canvas.showPage()
    canvas.save()

    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    inventory = DocumentInventory(
        doc_id=digest[:12],
        sha256=digest,
        filename=name,
        num_pages=pages,
        parser_identity="synthetic-reportlab-demo",
        expires_at=EXPIRY,
        pages=[page(number, prose.format(page=number)) for number in range(1, pages + 1)],
        sections=[
            InventorySection(title=f"Section {number}", level=1, page_number=number)
            for number in range(1, pages + 1, 4)
        ],
        assets=assets,
    )
    path.with_suffix(".inventory.json").write_text(
        inventory.model_dump_json(indent=2), encoding="utf-8"
    )
    return inventory, images


def _wrap(text: str, width: int) -> list[str]:
    lines, current = [], ""
    for word in text.split():
        if len(current) + len(word) + 1 > width:
            lines.append(current)
            current = word
        else:
            current = f"{current} {word}".strip()
    return [*lines, current] if current else lines


def demo_config(root: Path):
    return replace(
        load_config(WORKER_PROFILE),
        extraction=ExtractionConfig(
            model=EXTRACTION_MODEL,
            temperature=0.0,
            timeout_s=180.0,
            concurrency=4,
            pricing=Pricing(input=0.01, output=0.125, cached_input=0.002),
        ),
        paths=PathsConfig(cache_dir=str(root / "cache"), runs_dir=str(root / "runs")),
    )


def extract(config, inventory, images, label: str):
    cache = ExtractionCache(Path(config.paths.cache_dir) / "graph-extraction")
    with Tracker.create(config.paths.runs_dir, pricing=config.llm.pricing, label=label) as tracker:
        started = time.perf_counter()
        extraction = extract_semantics(inventory, images, config, tracker, cache=cache)
        return extraction, tracker.path, time.perf_counter() - started


def triples_of(turtle: str) -> set[tuple[str, str, str]]:
    """The document's triples as text; a named graph is invisible to an unqualified query."""
    quads = parse(input=turtle.encode("utf-8"), format=RdfFormat.TURTLE)
    return {(quad.subject.value, quad.predicate.value, quad.object.value) for quad in quads}


def report_main(config, main_doc, main_images) -> tuple[DocumentExtraction, SemanticPayload, str]:
    print("## Extraction (real calls, GLM 5.3 Flash)\n")
    extraction, log_path, elapsed = extract(config, main_doc, main_images, "kan15-main")
    print(
        f"- main: {extraction.calls} calls, {len(extraction.units)} units, "
        f"{len(extraction.skipped)} skipped, cost_usd={extraction.cost_usd}, "
        f"reported_cost={extraction.reported_cost}, wall={elapsed:.1f}s, log={log_path}"
    )
    for reason in extraction.skipped:
        print(f"  - skipped: {reason}")

    print("\n### Manual sample (label each one yourself: correct / wrong / duplicate)\n")
    sampled = [*extraction.units[:3], *(unit for unit in extraction.units if unit.kind == "visual")]
    for unit in sampled:
        found = ", ".join(f"{entity.name} ({entity.confidence:.2f})" for entity in unit.entities)
        print(f"- {unit.unit} page {unit.page}: {found or '(nothing)'}")

    payload = semantic_payload(main_doc, extraction)
    started = time.perf_counter()
    turtle = build_turtle(main_doc, OWNER, payload)
    build_ms = (time.perf_counter() - started) * 1000
    (OUTPUT / "main.ttl").write_text(turtle, encoding="utf-8")
    print(
        f"\n- entities: {len(payload.entities)}, edges: {len(payload.edges)}, "
        f"co-occurrences: {len(payload.co_occurrences)}, turtle: {len(turtle) / 1024:.1f} KiB "
        f"built in {build_ms:.1f} ms"
    )
    return extraction, payload, turtle


def report_templates(store: Store, payload: SemanticPayload, base: str, entity) -> None:
    print(f"\n## Template demos for `{entity.label}` ({entity.iri})\n")
    started = time.perf_counter()
    rows = run_query(store, DEPICTS_OR_EXPLAINS, {"entity": entity.iri}, graphs=[base])
    print(f"### depicts_or_explains - {len(rows)} rows, {_ms(started)}")
    for row in rows:
        caption = row["caption"].value if row["caption"] else ""
        node, page = row["node"].value, row["page"].value
        print(f"- {row['relation'].value}: {node} (page {page}) {caption}")

    started = time.perf_counter()
    rows = run_query(store, CO_OCCURRING, {"entity": entity.iri}, graphs=[base])
    print(f"\n### co_occurring - {len(rows)} rows, {_ms(started)}")
    for row in rows[:10]:
        print(f"- {row['label'].value} ({row['normalizedName'].value})")

    edge = next((item for item in payload.edges if item.object == entity.iri), None)
    if edge is None:
        return
    started = time.perf_counter()
    rows = run_query(
        store,
        EVIDENCE_FOR,
        {"subject": edge.subject, "object": edge.object, "minConfidence": "0"},
        graphs=[base],
    )
    print(f"\n### evidence_for - {len(rows)} rows, {_ms(started)}")
    for row in rows:
        page_text = row["page"].value if row["page"] else None
        model = row["modelId"].value if row["modelId"] else None
        print(
            f"- {row['evidence'].value}: predicate={row['predicate'].value} page={page_text} "
            f"method={row['method'].value} model={model} confidence={row['confidence'].value}"
        )
        print(f"  snippet: {row['snippet'].value if row['snippet'] else ''}")


def _ms(started: float) -> str:
    return f"{(time.perf_counter() - started) * 1000:.1f} ms"


def report_evidence_node(turtle: str, payload: SemanticPayload) -> None:
    triples = triples_of(turtle)
    depicts = next(item for item in payload.edges if item.predicate == kg.DEPICTS)
    node = next(
        subject
        for subject, predicate, obj in sorted(triples)
        if predicate == kg.RDF_OBJECT and obj == depicts.object
    )
    print("\n## One entity with its depicts edge and that edge's evidence node\n")
    print(f"- entity: {depicts.object}")
    print(f"- edge:   {depicts.subject} kg:depicts {depicts.object}")
    print(f"- evidence node: {node}")
    for subject, predicate, obj in sorted(triples):
        if subject == node:
            print(f"    {_local(predicate)} {_local(obj)}")


def _local(value: str) -> str:
    for prefix, name in (
        (kg.KG, "kg"),
        ("http://www.w3.org/1999/02/22-rdf-syntax-ns#", "rdf"),
        ("http://www.w3.org/2001/XMLSchema#", "xsd"),
    ):
        if value.startswith(prefix):
            return f"{name}:{value[len(prefix) :]}"
    return value


def main() -> int:
    global OUTPUT
    OUTPUT = Path(sys.argv[1] if len(sys.argv) > 1 else "demo-out")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    config = demo_config(OUTPUT)

    print("## Synthetic documents (reportlab, not a real corpus)\n")
    main_doc, main_images = build_document(
        "synthetic-latency-report.pdf",
        MAIN_PAGES,
        PROSE,
        [
            ("asset-0001", "latency", ["Q1", "Q2", "Q3"], 4),
            # Label the boxes with the entities the prose names, so one entity is both depicted
            # by a figure and explained by text.
            (
                "asset-0002",
                "pipeline",
                ["KangGraph Router", "Adaptive Retrieval", "GLM-5.3-Flash"],
                9,
            ),
            ("asset-0003", "recall", ["BM25", "Adaptive", "Hybrid"], 14),
            ("asset-0004", "pipeline", ["Crop", "Chunk", "Embed"], 20),
            ("asset-0005", "latency", ["p50", "p95"], 25),
        ],
    )
    second_doc, second_images = build_document(
        "synthetic-router-notes.pdf",
        SECONDARY_PAGES,
        SECONDARY_PROSE,
        [("asset-0001", "pipeline", ["Router", "Adaptive", "GLM"], 3)],
    )
    foreign_doc, foreign_images = build_document(
        "synthetic-other-owner.pdf", FOREIGN_PAGES, FOREIGN_PROSE, []
    )
    print(
        f"- main: {main_doc.filename}, {main_doc.num_pages} pages, {len(main_doc.assets)} figures\n"
        f"- same owner: {second_doc.filename}, {second_doc.num_pages} pages, "
        f"{len(second_doc.assets)} figures\n"
        f"- other owner: {foreign_doc.filename}, {foreign_doc.num_pages} pages\n"
    )

    extraction, payload, turtle = report_main(config, main_doc, main_images)
    base = document_iri(main_doc.doc_id)
    store = Store()
    started = time.perf_counter()
    load_document_graph(store, base, turtle)
    print(f"- graph load into the store: {len(store)} triples in {_ms(started)}")

    entity = next(
        (item for item in payload.entities if item.normalized_name == "kanggraph router"),
        payload.entities[0],
    )
    depicted = next((item.object for item in payload.edges if item.predicate == kg.DEPICTS), None)
    report_templates(store, payload, base, entity)
    if depicted is not None:
        drawn = next(item for item in payload.entities if item.iri == depicted)
        print("\n(and, for comparison, the entity a figure depicts)\n")
        report_templates(store, payload, base, drawn)
    report_evidence_node(turtle, payload)

    print("\n## Extraction cache: the same settings buy no calls\n")
    again, log_path, elapsed = extract(config, main_doc, main_images, "kan15-main-again")
    print(
        f"- second run: calls={again.calls}, cache_hit={again.cache_hit}, "
        f"cost_usd={again.cost_usd}, wall={elapsed:.2f}s, log={log_path}"
    )
    cheaper = replace(
        config,
        extraction=replace(
            config.extraction, timeout_s=30.0, concurrency=1, pricing=Pricing(input=1.0)
        ),
    )
    third, _, _ = extract(cheaper, main_doc, main_images, "kan15-main-cheaper")
    print(f"- after changing only price, timeout and concurrency: calls={third.calls}")

    print("\n## SAME_AS across two documents of the same owner\n")
    second_extraction, second_log, _ = extract(config, second_doc, second_images, "kan15-second")
    second_payload = semantic_payload(second_doc, second_extraction)
    linked = link_same_as(second_payload, owner_entity_index({base: turtle}, OWNER))
    second_base = document_iri(second_doc.doc_id)
    second_turtle = build_turtle(second_doc, OWNER, linked)
    (OUTPUT / "second.ttl").write_text(second_turtle, encoding="utf-8")
    print(f"- second document: {second_extraction.calls} calls, log={second_log}")
    same_as = [edge for edge in linked.edges if edge.predicate.endswith("sameAs")]
    for edge in same_as:
        print(
            f"- {edge.subject} kg:sameAs {edge.object} (confidence "
            f"{edge.evidence.confidence:.2f}, method {edge.evidence.method}, "
            f"page {edge.evidence.page})"
        )
    print(f"- {len(same_as)} links over {len(linked.entities)} entities in the newer document")

    foreign_extraction, foreign_log, _ = extract(
        config, foreign_doc, foreign_images, "kan15-foreign"
    )
    foreign_base = document_iri(foreign_doc.doc_id)
    foreign_turtle = build_turtle(
        foreign_doc, OTHER_OWNER, semantic_payload(foreign_doc, foreign_extraction)
    )
    print(f"- other owner's document: {foreign_extraction.calls} calls, log={foreign_log}")

    print("\n### Proof another owner's document never appears\n")
    store = Store()
    load_document_graph(store, base, turtle)
    load_document_graph(store, second_base, second_turtle)
    load_document_graph(store, foreign_base, foreign_turtle)
    their_entity = f"{foreign_base}entity/kanggraph-router"
    rows = run_query(
        store, DEPICTS_OR_EXPLAINS, {"entity": their_entity}, graphs=[base, second_base]
    )
    print(f"- querying the other owner's entity IRI with only our graphs visible: {len(rows)} rows")
    rows = run_query(store, CO_OCCURRING, {"entity": their_entity}, graphs=[base, second_base])
    print(f"- co_occurring for it: {len(rows)} rows")
    foreign_index = owner_entity_index({foreign_base: foreign_turtle}, OWNER)
    print(f"- the other owner's index under {OWNER}: {foreign_index}")
    mixed = owner_entity_index({base: turtle, foreign_base: foreign_turtle}, OWNER)
    print(
        "- 'kanggraph router' entity IRIs under this owner: "
        f"{[ref.entity_iri for ref in mixed.get('kanggraph router', ())]}"
    )
    print(f"- kg:sameAs lines in the other owner's graph: {foreign_turtle.count('sameAs')}")

    import resource

    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(f"\n## Peak RSS for the whole demo process: {peak_mb:.1f} MiB")
    (OUTPUT / "summary.json").write_text(
        json.dumps(
            {
                "synthetic": True,
                "main_calls": extraction.calls,
                "main_cost_usd": extraction.cost_usd,
                "main_reported_cost": extraction.reported_cost,
                "second_calls": second_extraction.calls,
                "entities": len(payload.entities),
                "edges": len(payload.edges),
                "same_as": len(same_as),
                "peak_rss_mb": peak_mb,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
