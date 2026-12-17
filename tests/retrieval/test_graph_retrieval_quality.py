"""Offline regressions for Configuration C's cross-page, visual and ranking evidence."""

from collections.abc import Mapping, Sequence

from pyoxigraph import Store

from fakes import FakeLLM
from graph.conftest import OWNER, block, box, heading, make_inventory, structure_document
from kanggraph_rag.config import Config, GraphConfig, RetrievalConfig
from kanggraph_rag.graph.build import build_turtle, document_iri
from kanggraph_rag.graph.extract import DocumentExtraction, ExtractedEntity, UnitExtraction
from kanggraph_rag.graph.query import load_document_graph
from kanggraph_rag.graph.semantic import semantic_payload
from kanggraph_rag.retrieval.graph import GraphRetriever
from kanggraph_rag.tracker import Tracker
from kanggraph_rag.types import (
    Chunk,
    DocumentAsset,
    DocumentInventory,
    InventoryPage,
    InventorySection,
)
from kanggraph_rag.worker_storage import WorkerDocument, chunks_from_inventory, evidence_chunks


def entity(name: str, aliases=(), confidence: float = 0.9) -> ExtractedEntity:
    return ExtractedEntity(name=name, aliases=list(aliases), confidence=confidence)


def unit(page: int, kind: str, *entities: ExtractedEntity, asset: str | None = None):
    return UnitExtraction(
        unit=f"asset/{asset}" if asset else f"page/{page}",
        page=page,
        kind=kind,
        excerpt=f"unit {page}",
        entities=entities,
        model_id="test/model-returned",
    )


def graph_store(
    inventories: Sequence[DocumentInventory], owner: str = OWNER, semantic=None
) -> Store:
    store = Store()
    for inventory in inventories:
        turtle = build_turtle(
            inventory,
            owner,
            semantic(inventory) if semantic is not None else None,
        )
        load_document_graph(store, document_iri(inventory.doc_id), turtle)
    return store


def canonical(inventory: DocumentInventory) -> list[Chunk]:
    worker = WorkerDocument(
        owner_id=OWNER,
        document_id=inventory.sha256,
        num_pages=inventory.num_pages,
        chunks=tuple(chunks_from_inventory(inventory)),
        expires_at=inventory.expires_at,
        inventory=inventory,
    )
    return evidence_chunks(worker)


def retriever(
    tmp_path,
    store: Store,
    documents: Mapping[str, Sequence[Chunk]],
    *,
    llm=None,
    top_k=5,
    **graph,
) -> GraphRetriever:
    config = Config(
        graph=GraphConfig(question_analysis="llm", **graph), retrieval=RetrievalConfig(top_k=top_k)
    )
    tracker = Tracker.create(tmp_path / "runs")
    return GraphRetriever(store, documents, owner_id=OWNER, config=config, tracker=tracker, llm=llm)


def test_co_occurrence_only_joins_entities_from_the_same_extraction_unit():
    inventory = structure_document()
    payload = semantic_payload(
        inventory,
        DocumentExtraction(
            doc_id=inventory.doc_id,
            units=(
                unit(1, "text", entity("Alpha"), entity("Beta")),
                unit(2, "text", entity("Gamma")),
            ),
        ),
    )

    base = document_iri(inventory.doc_id)
    pairs = set(payload.co_occurrences)
    assert pairs == {
        (f"{base}entity/alpha", f"{base}entity/beta"),
        (f"{base}entity/beta", f"{base}entity/alpha"),
    }


def test_keyword_seeds_count_one_chunk_not_its_many_blocks_and_keep_bm25_order(tmp_path):
    inventory = make_inventory(
        "kw.pdf",
        pages=[
            InventoryPage(
                page_number=1,
                markdown="alpha beta target alpha beta target",
                blocks=[
                    heading("Overview", 40.0),
                    block("text", "alpha beta target one", 100.0),
                    block("text", "alpha beta target two", 120.0),
                    block("text", "alpha target three", 140.0),
                ],
            ),
            InventoryPage(
                page_number=2,
                markdown="alpha beta target " * 8,
                blocks=[block("text", "alpha beta target " * 8, 100.0)],
            ),
        ],
    )
    runner = retriever(
        tmp_path,
        graph_store([inventory]),
        {inventory.doc_id: canonical(inventory)},
        max_seeds=2,
        llm=FakeLLM(text='{"entities": [], "aliases": [], "question_type": "factual"}'),
    )

    retrieved = runner.retrieve("alpha beta target")

    assert runner.trace["seed_sources"]["keyword"]["seeds"] == 2
    assert {item.chunk.page for item in retrieved} == {1, 2}
    assert retrieved[0].chunk.id == f"{inventory.doc_id}-p2-0"
    assert runner.trace["seed_sources"]["name"]["candidates"] == ["alpha", "beta", "target"]

    capped = retriever(
        tmp_path,
        graph_store([inventory]),
        {inventory.doc_id: canonical(inventory)},
        max_nodes=1,
        llm=FakeLLM(text='{"entities": [], "aliases": [], "question_type": "factual"}'),
    )
    assert [item.chunk.page for item in capped.retrieve("alpha beta target")] == [2]
    assert capped.trace["node_count"] == 1


def test_section_heading_reaches_its_sibling_pages_and_visual_asset(tmp_path):
    figure = DocumentAsset(
        asset_id="asset-0001",
        type="figure",
        page_number=2,
        caption="A photo of the Eiffel Tower.",
    )
    inventory = make_inventory(
        "section.pdf",
        pages=[
            InventoryPage(
                page_number=1,
                markdown="Status icons overview",
                blocks=[
                    heading("Status Icons", 40.0),
                    block("text", "Status icons overview", 100.0),
                ],
            ),
            InventoryPage(
                page_number=2,
                markdown="More icon details",
                blocks=[block("text", "More icon details", 100.0)],
            ),
        ],
        sections=[
            InventorySection(title="Status Icons", level=1, page_number=1, bbox=box(40.0, 60.0))
        ],
        assets=[figure],
    )
    runner = retriever(
        tmp_path,
        graph_store([inventory]),
        {inventory.doc_id: canonical(inventory)},
        llm=FakeLLM(text='{"entities": [], "aliases": [], "question_type": "numeric"}'),
    )

    retrieved = runner.retrieve("Status Icons")

    ids = [item.chunk.id for item in retrieved]
    assert "Status Icons" in runner.trace["seed_sources"]["anchor"]["sections"]
    assert f"{inventory.doc_id}-p2-0" in ids
    assert f"{inventory.doc_id}-p2-1" in ids


def test_primary_entity_name_outranks_a_secondary_alias_match(tmp_path):
    inventory = make_inventory(
        "alias.pdf",
        pages=[
            InventoryPage(
                page_number=1,
                markdown="Primary page.",
                blocks=[block("text", "Primary page.", 100.0)],
            ),
            InventoryPage(
                page_number=2,
                markdown="Alias page.",
                blocks=[block("text", "Alias page.", 100.0)],
            ),
        ],
    )

    def semantic(doc):
        return semantic_payload(
            doc,
            DocumentExtraction(
                doc_id=doc.doc_id,
                units=(
                    unit(1, "text", entity("Hispanics")),
                    unit(2, "text", entity("Hispanic community", aliases=["Hispanics"])),
                ),
            ),
        )

    runner = retriever(
        tmp_path,
        graph_store([inventory], semantic=semantic),
        {inventory.doc_id: canonical(inventory)},
        top_k=1,
        llm=FakeLLM(text='{"entities": ["Hispanics"], "aliases": [], "question_type": "factual"}'),
    )

    retrieved = runner.retrieve("Tell me about Hispanics")

    assert [item.chunk.page for item in retrieved] == [1]


def test_slash_separated_names_seed_both_exact_entities(tmp_path):
    inventory = make_inventory(
        "slash.pdf",
        pages=[
            InventoryPage(
                page_number=1,
                markdown="Alpha page.",
                blocks=[block("text", "Alpha page.", 100.0)],
            ),
            InventoryPage(
                page_number=2,
                markdown="Beta page.",
                blocks=[block("text", "Beta page.", 100.0)],
            ),
        ],
    )

    def semantic(doc):
        return semantic_payload(
            doc,
            DocumentExtraction(
                doc_id=doc.doc_id,
                units=(unit(1, "text", entity("Alpha")), unit(2, "text", entity("Beta"))),
            ),
        )

    runner = retriever(
        tmp_path,
        graph_store([inventory], semantic=semantic),
        {inventory.doc_id: canonical(inventory)},
        llm=FakeLLM(text='{"entities": ["Alpha/Beta"], "aliases": [], "question_type": "factual"}'),
    )

    retrieved = runner.retrieve("Compare Alpha/Beta")

    assert {item.chunk.page for item in retrieved} == {1, 2}
    assert runner.trace["seed_sources"]["name"]["seeds"] == 2


def test_a_depicted_asset_expansion_is_an_evidence_edge(tmp_path):
    inventory = structure_document()

    def semantic(doc):
        return semantic_payload(
            doc,
            DocumentExtraction(
                doc_id=doc.doc_id,
                units=(unit(2, "visual", entity("Pipeline"), asset="asset-0002"),),
            ),
        )

    runner = retriever(
        tmp_path,
        graph_store([inventory], semantic=semantic),
        {inventory.doc_id: canonical(inventory)},
        llm=FakeLLM(text='{"entities": ["Pipeline"], "aliases": [], "question_type": "chart"}'),
    )

    retrieved = runner.retrieve("What does the Pipeline diagram show?")

    asset = f"{document_iri(inventory.doc_id)}asset/asset-0002"
    ranked = {entry["node"]: entry for entry in runner.trace["ranked"]}
    assert ranked[asset]["evidence_edge"] is True
    assert f"{inventory.doc_id}-p2-1" in [item.chunk.id for item in retrieved]


def test_numbered_section_headings_require_the_question_number(tmp_path):
    inventory = make_inventory(
        "modules.pdf",
        pages=[
            InventoryPage(
                page_number=1,
                markdown="MODULE 1 Basic maps",
                blocks=[heading("MODULE 1", 40.0), block("text", "MODULE 1 Basic maps", 100.0)],
            ),
            InventoryPage(
                page_number=2,
                markdown="MODULE 2 Advanced maps",
                blocks=[
                    heading("MODULE 2", 40.0),
                    block("text", "MODULE 2 Advanced maps", 100.0),
                ],
            ),
        ],
        sections=[
            InventorySection(title="MODULE 1", level=1, page_number=1, bbox=box(40.0, 60.0)),
            InventorySection(title="MODULE 2", level=1, page_number=2, bbox=box(40.0, 60.0)),
        ],
    )
    runner = retriever(
        tmp_path,
        graph_store([inventory]),
        {inventory.doc_id: canonical(inventory)},
        llm=FakeLLM(text='{"entities": ["module 1"], "aliases": [], "question_type": "factual"}'),
    )

    retrieved = runner.retrieve("What is the title of module 1?")

    assert runner.trace["seed_sources"]["anchor"]["sections"] == ["MODULE 1"]
    assert runner.trace["seeds"]["anchor"] == [f"{document_iri(inventory.doc_id)}page/1"]
    assert retrieved[0].chunk.page == 1


def test_an_exact_section_heading_outranks_an_entity_mention(tmp_path):
    title = "Use a Knuckle to Take a Scrolling Screenshot"
    inventory = make_inventory(
        "guide.pdf",
        pages=[
            InventoryPage(
                page_number=1,
                markdown="Scrolling screenshot settings",
                blocks=[block("text", "Scrolling screenshot settings", 100.0)],
            ),
            InventoryPage(
                page_number=2,
                markdown=title,
                blocks=[heading(title, 40.0), block("text", title, 100.0)],
            ),
        ],
        sections=[InventorySection(title=title, level=1, page_number=2, bbox=box(40.0, 60.0))],
    )

    def semantic(doc):
        return semantic_payload(
            doc,
            DocumentExtraction(
                doc_id=doc.doc_id,
                units=(unit(1, "text", entity("Scrolling screenshot")),),
            ),
        )

    runner = retriever(
        tmp_path,
        graph_store([inventory], semantic=semantic),
        {inventory.doc_id: canonical(inventory)},
        llm=FakeLLM(
            text='{"entities": ["Scrolling Screenshot"], "aliases": [], "question_type": "factual"}'
        ),
    )

    retrieved = runner.retrieve("How do I use a Knuckle to Take a Scrolling Screenshot?")

    assert runner.trace["seed_sources"]["anchor"]["sections"] == [title]
    assert retrieved[0].chunk.page == 2


def test_an_exact_section_heading_reaches_the_adjacent_pages(tmp_path):
    inventory = make_inventory(
        "section.pdf",
        pages=[
            InventoryPage(
                page_number=1,
                markdown="Overview of maps",
                blocks=[block("text", "Overview of maps", 100.0)],
            ),
            InventoryPage(
                page_number=2,
                markdown="MODULE 1 Basic maps",
                blocks=[heading("MODULE 1", 40.0), block("text", "MODULE 1 Basic maps", 100.0)],
            ),
            InventoryPage(
                page_number=3,
                markdown="Next module preview",
                blocks=[block("text", "Next module preview", 100.0)],
            ),
        ],
        sections=[InventorySection(title="MODULE 1", level=1, page_number=2, bbox=box(40.0, 60.0))],
    )
    runner = retriever(
        tmp_path,
        graph_store([inventory]),
        {inventory.doc_id: canonical(inventory)},
        llm=FakeLLM(text='{"entities": ["module 1"], "aliases": [], "question_type": "factual"}'),
    )

    retrieved = runner.retrieve("What is the title of module 1?")

    assert retrieved[0].chunk.page == 2
    assert {item.chunk.page for item in retrieved[1:]} >= {1, 3}


def test_a_promoted_asset_expands_to_its_adjacent_pages(tmp_path):
    inventory = make_inventory(
        "video.pdf",
        pages=[
            InventoryPage(page_number=1),
            InventoryPage(page_number=2),
            InventoryPage(page_number=3),
        ],
        assets=[
            DocumentAsset(
                asset_id="asset-0001", type="figure", page_number=1, caption="A car in water"
            ),
            DocumentAsset(
                asset_id="asset-0002",
                type="figure",
                page_number=2,
                caption="YouTube screenshot of the video",
            ),
            DocumentAsset(
                asset_id="asset-0003",
                type="figure",
                page_number=3,
                caption="Unrelated book cover",
            ),
        ],
    )

    def semantic(doc):
        return semantic_payload(
            doc,
            DocumentExtraction(
                doc_id=doc.doc_id,
                units=(unit(2, "visual", entity("YouTube"), asset="asset-0002"),),
            ),
        )

    runner = retriever(
        tmp_path,
        graph_store([inventory], semantic=semantic),
        {inventory.doc_id: canonical(inventory)},
        llm=FakeLLM(text='{"entities": ["YouTube"], "aliases": [], "question_type": "factual"}'),
    )

    retrieved = runner.retrieve("Which YouTube shows the data?")

    assert retrieved[0].chunk.page == 2
    assert {item.chunk.page for item in retrieved[1:]} >= {1, 3}


def test_a_longer_overlap_match_outranks_a_shorter_one(tmp_path):
    inventory = make_inventory(
        "index.pdf",
        pages=[
            InventoryPage(
                page_number=1,
                markdown="Europe page",
                blocks=[block("text", "Europe page", 100.0)],
            ),
            InventoryPage(
                page_number=2,
                markdown="Europe IPO index page",
                blocks=[block("text", "Europe IPO index page", 100.0)],
            ),
        ],
    )

    def semantic(doc):
        return semantic_payload(
            doc,
            DocumentExtraction(
                doc_id=doc.doc_id,
                units=(
                    unit(1, "text", entity("Europe")),
                    unit(2, "text", entity("Europe IPO - Index Value", aliases=["Europe IPO"])),
                ),
            ),
        )

    runner = retriever(
        tmp_path,
        graph_store([inventory], semantic=semantic),
        {inventory.doc_id: canonical(inventory)},
        llm=FakeLLM(
            text='{"entities": ["Europe IPO index"], "aliases": [], "question_type": "chart"}'
        ),
    )

    retrieved = runner.retrieve("Which was greater, Europe IPO index value or US IPO?")

    assert retrieved[0].chunk.page == 2
