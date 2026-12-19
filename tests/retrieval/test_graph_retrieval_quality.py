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
    StructuredTable,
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


def test_context_reserves_anchor_and_name_sources_in_page_order(tmp_path):
    inventory = make_inventory(
        "reserve.pdf",
        pages=[
            InventoryPage(
                page_number=1,
                markdown="Pipeline alpha",
                blocks=[block("text", "Pipeline alpha", 100.0)],
            ),
            InventoryPage(
                page_number=2,
                markdown="Pipeline alpha",
                blocks=[block("text", "Pipeline alpha", 100.0)],
            ),
            InventoryPage(
                page_number=3,
                markdown="alpha conclusion",
                blocks=[block("text", "alpha conclusion", 100.0)],
            ),
        ],
    )

    def semantic(doc):
        return semantic_payload(
            doc,
            DocumentExtraction(
                doc_id=doc.doc_id,
                units=(unit(1, "text", entity("Pipeline")),),
            ),
        )

    runner = retriever(
        tmp_path,
        graph_store([inventory], semantic=semantic),
        {inventory.doc_id: canonical(inventory)},
        top_k=3,
        llm=FakeLLM(text='{"entities": ["Pipeline"], "aliases": [], "question_type": "factual"}'),
    )

    retrieved = runner.retrieve("What does Page 3 show about alpha Pipeline?")

    assert [item.chunk.page for item in retrieved] == [3, 1, 2]
    assert runner.trace["seed_sources"]["anchor"]["seeds"] == 1


def test_keyword_hits_deduplicate_pages_before_the_seed_cap(tmp_path):
    strong = "alpha beta target " * 20
    table = DocumentAsset(
        asset_id="asset-0001",
        type="table",
        page_number=1,
        bbox=box(200.0, 240.0),
        source_caption="Table 1: alpha beta target",
        table=StructuredTable(
            rows=[["alpha", "beta", "target"]],
            markdown=strong,
        ),
    )
    inventory = make_inventory(
        "dedupe.pdf",
        pages=[
            InventoryPage(
                page_number=1,
                markdown=strong,
                blocks=[
                    block("text", strong, 100.0),
                    block("table", strong, 200.0),
                ],
            ),
            InventoryPage(
                page_number=2,
                markdown="alpha beta target",
                blocks=[block("text", "alpha beta target", 100.0)],
            ),
        ],
        assets=[table],
    )
    runner = retriever(
        tmp_path,
        graph_store([inventory]),
        {inventory.doc_id: canonical(inventory)},
        max_seeds=2,
        llm=FakeLLM(text='{"entities": [], "aliases": [], "question_type": "factual"}'),
    )

    retrieved = runner.retrieve("alpha beta target")

    assert {item.chunk.page for item in retrieved} == {1, 2}
    assert runner.trace["seed_sources"]["keyword"]["seeds"] == 2


def test_multiword_analysis_name_matches_graph_name_by_token_containment(tmp_path):
    inventory = make_inventory(
        "near.pdf",
        pages=[
            InventoryPage(
                page_number=1,
                markdown="Gestalt principles of visual perception overview",
                blocks=[
                    block(
                        "text",
                        "Gestalt principles of visual perception overview",
                        100.0,
                    )
                ],
            ),
            InventoryPage(
                page_number=2,
                markdown="Unrelated appendix",
                blocks=[block("text", "Unrelated appendix", 100.0)],
            ),
        ],
    )

    def semantic(doc):
        return semantic_payload(
            doc,
            DocumentExtraction(
                doc_id=doc.doc_id,
                units=(
                    unit(
                        1,
                        "text",
                        entity("Gestalt Principles of Visual Perception"),
                    ),
                ),
            ),
        )

    runner = retriever(
        tmp_path,
        graph_store([inventory], semantic=semantic),
        {inventory.doc_id: canonical(inventory)},
        llm=FakeLLM(
            text=('{"entities": ["Gestalt Principles"], "aliases": [], "question_type": "factual"}')
        ),
    )

    retrieved = runner.retrieve("Explain the Gestalt Principles.")

    assert retrieved[0].chunk.page == 1
    assert any(
        iri.endswith("/entity/gestalt-principles-of-visual-perception")
        for iri in runner.trace["seeds"]["name"]
    )

    single = retriever(
        tmp_path,
        graph_store([inventory], semantic=semantic),
        {inventory.doc_id: canonical(inventory)},
        llm=FakeLLM(text='{"entities": ["Gestalt"], "aliases": [], "question_type": "factual"}'),
    )

    single.retrieve("What is Gestalt?")

    assert single.trace["seeds"]["name"] == []


def _context_node(iri: str, chunk: Chunk, *, source: str, quality: int, seed_order: int = 0):
    from kanggraph_rag.retrieval.graph import SEED_RELATION, _Node

    return _Node(
        iri=iri,
        doc_id=chunk.doc_id,
        source=source,
        quality=quality,
        hop=0,
        relation=SEED_RELATION,
        bare_edge=0,
        chunk_id=chunk.id,
        seed_order=seed_order,
    )


def test_context_fill_prefers_a_page_covering_more_question_terms(tmp_path):
    from kanggraph_rag.retrieval.graph import KEYWORD_ONLY

    inventory = make_inventory(
        "coverage.pdf",
        pages=[
            InventoryPage(
                page_number=1,
                markdown="alpha",
                blocks=[block("text", "alpha", 100.0)],
            ),
            InventoryPage(
                page_number=2,
                markdown="alpha beta gamma",
                blocks=[block("text", "alpha beta gamma", 100.0)],
            ),
            InventoryPage(
                page_number=3,
                markdown="omega",
                blocks=[block("text", "omega", 100.0)],
            ),
        ],
    )
    chunks = canonical(inventory)
    by_page = {chunk.page: chunk for chunk in chunks}
    runner = retriever(
        tmp_path,
        graph_store([inventory]),
        {inventory.doc_id: chunks},
        top_k=2,
    )
    base = document_iri(inventory.doc_id)
    ranked = [
        _context_node(
            f"{base}page/1", by_page[1], source="keyword", quality=KEYWORD_ONLY, seed_order=0
        ),
        _context_node(
            f"{base}page/2", by_page[2], source="keyword", quality=KEYWORD_ONLY, seed_order=1
        ),
        _context_node(
            f"{base}page/3", by_page[3], source="keyword", quality=KEYWORD_ONLY, seed_order=2
        ),
    ]

    selected, _unresolved = runner._context(ranked, "alpha beta gamma")

    assert selected == [by_page[2].id, by_page[1].id]


def test_context_keeps_an_explicit_anchor_first_despite_page_coverage(tmp_path):
    from kanggraph_rag.retrieval.graph import KEYWORD_ONLY, STRUCTURAL_ANCHOR

    inventory = make_inventory(
        "anchor-order.pdf",
        pages=[
            InventoryPage(
                page_number=1,
                markdown="alpha",
                blocks=[block("text", "alpha", 100.0)],
            ),
            InventoryPage(
                page_number=2,
                markdown="alpha beta gamma",
                blocks=[block("text", "alpha beta gamma", 100.0)],
            ),
        ],
    )
    chunks = canonical(inventory)
    by_page = {chunk.page: chunk for chunk in chunks}
    runner = retriever(tmp_path, graph_store([inventory]), {inventory.doc_id: chunks}, top_k=2)
    base = document_iri(inventory.doc_id)
    ranked = [
        _context_node(
            f"{base}page/1",
            by_page[1],
            source="anchor",
            quality=STRUCTURAL_ANCHOR,
        ),
        _context_node(
            f"{base}page/2",
            by_page[2],
            source="keyword",
            quality=KEYWORD_ONLY,
            seed_order=0,
        ),
    ]

    selected, _unresolved = runner._context(ranked, "alpha beta gamma")

    assert selected == [by_page[1].id, by_page[2].id]


def test_context_uses_the_pages_best_excerpt_without_replacing_selected_assets(tmp_path):
    from kanggraph_rag.retrieval.graph import KEYWORD_ONLY

    table_markdown = "| metric | value |\n| --- | --- |\n| revenue | 8 |"
    inventory = make_inventory(
        "excerpt.pdf",
        pages=[
            InventoryPage(
                page_number=1,
                markdown="overview text",
                blocks=[
                    block("text", "overview text", 100.0),
                    block("table", table_markdown, 200.0),
                ],
            )
        ],
        assets=[
            DocumentAsset(
                asset_id="asset-0001",
                type="table",
                page_number=1,
                bbox=box(200.0, 240.0),
                source_caption="Table 1: revenue",
                table=StructuredTable(
                    rows=[["metric", "value"], ["revenue", "8"]],
                    markdown=table_markdown,
                ),
            )
        ],
    )
    chunks = canonical(inventory)
    text_chunk = next(chunk for chunk in chunks if chunk.kind == "text")
    table_chunk = next(chunk for chunk in chunks if chunk.kind == "table")
    runner = retriever(tmp_path, graph_store([inventory]), {inventory.doc_id: chunks}, top_k=2)
    base = document_iri(inventory.doc_id)

    from_text, _ = runner._context(
        [
            _context_node(
                f"{base}page/1",
                text_chunk,
                source="keyword",
                quality=KEYWORD_ONLY,
            )
        ],
        "revenue value",
    )
    assert from_text == [table_chunk.id]

    from_asset, _ = runner._context(
        [
            _context_node(
                f"{base}asset/asset-0001",
                table_chunk,
                source="anchor",
                quality=KEYWORD_ONLY,
            )
        ],
        "revenue value",
    )
    assert from_asset == [table_chunk.id]

    both, _ = runner._context(
        [
            _context_node(
                f"{base}page/1",
                text_chunk,
                source="keyword",
                quality=KEYWORD_ONLY,
            ),
            _context_node(
                f"{base}asset/asset-0001",
                table_chunk,
                source="keyword",
                quality=KEYWORD_ONLY,
            ),
        ],
        "revenue value",
    )
    assert set(both) == {text_chunk.id, table_chunk.id}


def rerank_retriever(tmp_path, texts, *, rerank, top_k=3):
    """Pages of ``texts`` where an entity named Pipeline is extracted from page 1 only."""
    inventory = make_inventory(
        "rerank.pdf",
        pages=[
            InventoryPage(page_number=index, markdown=text, blocks=[block("text", text, 100.0)])
            for index, text in enumerate(texts, start=1)
        ],
    )

    def semantic(doc):
        return semantic_payload(
            doc,
            DocumentExtraction(doc_id=doc.doc_id, units=(unit(1, "text", entity("Pipeline")),)),
        )

    return retriever(
        tmp_path,
        graph_store([inventory], semantic=semantic),
        {inventory.doc_id: canonical(inventory)},
        top_k=top_k,
        rerank=rerank,
        llm=FakeLLM(text='{"entities": ["Pipeline"], "aliases": [], "question_type": "factual"}'),
    )


BM25_PAGES = [
    "Pipeline notes about alpha",
    "alpha beta target alpha beta target",
    "beta target remarks",
]


def test_bm25_rerank_moves_the_rarest_word_page_first_without_choosing_other_pages(tmp_path):
    question = "Pipeline alpha beta target"
    plain = rerank_retriever(tmp_path, BM25_PAGES, rerank="none")
    reranked = rerank_retriever(tmp_path, BM25_PAGES, rerank="bm25")

    # The graph leads with the page that covers the most question words; BM25 weighs the rare
    # word "pipeline" more, so the page that alone carries it comes first.
    assert [item.chunk.page for item in plain.retrieve(question)] == [2, 1, 3]
    assert [item.chunk.page for item in reranked.retrieve(question)] == [1, 2, 3]
    assert plain.trace["rerank"] == "none"
    assert reranked.trace["rerank"] == "bm25"

    # A tighter context cap changes what is chosen, never how rerank chooses.
    capped_plain = rerank_retriever(tmp_path, BM25_PAGES, rerank="none", top_k=2)
    capped = rerank_retriever(tmp_path, BM25_PAGES, rerank="bm25", top_k=2)
    assert {item.chunk.page for item in capped.retrieve(question)} == {
        item.chunk.page for item in capped_plain.retrieve(question)
    }


def test_bm25_rerank_keeps_a_named_page_in_context_but_may_move_it(tmp_path):
    question = "What does Page 3 show about Pipeline alpha beta target?"
    pages = [*BM25_PAGES[:2], "closing remarks"]
    plain = rerank_retriever(tmp_path, pages, rerank="none")
    reranked = rerank_retriever(tmp_path, pages, rerank="bm25")

    # The graph leads with the page the question names. Page 3 matches no question word, so BM25
    # puts it last, but it is still in the context.
    assert [item.chunk.page for item in plain.retrieve(question)] == [3, 1, 2]
    assert [item.chunk.page for item in reranked.retrieve(question)] == [2, 1, 3]
    assert reranked.trace["seed_sources"]["anchor"]["seeds"] == 1


def test_bm25_rerank_leaves_the_order_when_no_question_word_matches(tmp_path):
    runner = rerank_retriever(tmp_path, BM25_PAGES, rerank="bm25")
    chunk_ids = [chunk.id for chunk in runner._chunk_by_id.values()]

    assert runner._rerank_bm25(chunk_ids, "the of and") == chunk_ids
    assert runner._rerank_bm25(chunk_ids, "zzzunmatched") == chunk_ids
