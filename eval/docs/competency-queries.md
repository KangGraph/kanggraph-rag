# KAN-17 competency queries

Five stored, parameterized, read-only SPARQL `SELECT` templates over the in-process Oxigraph store,
with deterministic Python wrappers for scope, entity resolution and row bounds. The templates live
in `src/kanggraph_rag/graph/query.py` and are registered in `TEMPLATES`; the wrappers live in
`src/kanggraph_rag/graph/competency.py`. They reuse the existing `Template`/`run_query` guard and
the existing `DOCUMENT_OWNERS`/`ENTITY_NAMES` templates. They add no model call and do not change
production retrieval behaviour: `retrieval/graph.py` still imports only the templates it already
used.

| CQ | Template | Wrapper | Inputs | Main returned columns |
| --- | --- | --- | --- | --- |
| CQ1 | `CQ1_VISUAL_ELEMENTS` (`cq1_visual_elements`) | `cq1_visual_elements` | `owner_id`, `documents`, `entity` | `entity`, `asset`, `assetType`, `assetId`, `relation` (`depicts`/`explains`), `page`, `caption`, `chunkId` |
| CQ2 | `CQ2_SECTION_REFERENCES` (`cq2_section_references`) | `cq2_section_references` | `owner_id`, `documents`, `entity` | `entity`, `section`, `sectionTitle`, `block`, `text`, `chunkId`, `page`, `asset`, `assetType`, `assetId`, `caption`, `assetChunkId`, `relation` (`refersToFigure`/`refersToTable`) |
| CQ3 | `CQ3_CO_OCCURRING_ENTITIES` (`cq3_co_occurring_entities`) | `cq3_co_occurring_entities` | `owner_id`, `documents`, `entity` | `entity`, `other`, `label`, `otherNormalizedName`, `context` (`text`/`visual`), `unit`, `unitType`, `page`, `chunkId` |
| CQ4 | `CQ4_CROSS_DOCUMENT_EVIDENCE` (`cq4_cross_document_evidence`) | `cq4_cross_document_evidence` | `owner_id`, `source_document`, `target_document`, `entity` | `sourceDoc`, `targetDoc`, `sourceUnit`, `sourcePage`, `sourceEntity`, `targetEntity`, `normalizedName`, `evidence` (asset IRI), `evidenceType`, `evidenceId`, `evidenceCaption`, `page`, `chunkId`, `section`, `sectionTitle`, `evidenceRole` |
| CQ5 | `CQ5_MULTIMODAL_SUBGRAPH` (`cq5_multimodal_subgraph`) | `cq5_multimodal_subgraph` | `owner_id`, `documents`, `question` | `entity`, `normalizedName`, `node`, `nodeType`, `relation`, `page`, `chunkId`, `caption`, `section`, `sectionTitle`, `evidence`, `confidence`, `method`, `snippet` |

`entity` accepts either a normalised name (normalised again with `extract.normalise_name`) or an
absolute entity IRI. `RESULT_COLUMNS` in `competency.py` is the authoritative column list for
dataset integration. Rows are JSON-serialisable `dict[str, str | None]`.

## Python interface for dataset integration

```python
from pyoxigraph import Store

from kanggraph_rag.graph import competency as cq

owner = "eval"
docs = ["396a0fadeb4c", "7cb9c5f18f75"]

# CQ1-CQ3: one entity name or IRI, selected documents only.
rows1 = cq.cq1_visual_elements(store, owner_id=owner, documents=[docs[1]], entity="knowledge graph")
rows2 = cq.cq2_section_references(store, owner_id=owner, documents=[docs[1]], entity="llama")
rows3 = cq.cq3_co_occurring_entities(store, owner_id=owner, documents=[docs[0]], entity="RAG")

# CQ4: explicitly named source and target document IDs plus the source concept name or IRI.
rows4 = cq.cq4_cross_document_evidence(
    store,
    owner_id=owner,
    source_document="396a0fadeb4c",
    target_document="7cb9c5f18f75",
    entity="llm",  # or "https://kanggraph.example/id/doc/396a0fadeb4c/entity/llm"
)

# CQ5: deterministic lexical entity seeds from the question, selected documents only.
rows5 = cq.cq5_multimodal_subgraph(
    store,
    owner_id=owner,
    documents=docs,
    question="Which text and figure evidence explains how RAG connects LLM and retrieval?",
    max_nodes=20,
)

# Optional helpers for a dataset runner.
scope = cq.verify_scope(store, owner_id=owner, documents=[docs[1]])  # doc_id -> document IRI
entity_iris = cq.resolve_entity_iris(
    store, owner_id=owner, documents=[docs[1]], entity="knowledge graph"
)
```

Every wrapper raises `competency.CompetencyScopeError` (a `ValueError`) for a document graph that
does not declare exactly the requested `kg:ownerId` and `kg:docId`, an entity IRI outside the
selected documents, or a returned node outside them. `QueryError` from the shared guard is raised
for an unsupported template or malformed parameter. `max_rows` defaults to 50 for CQ1-CQ4 and
`max_nodes` to 20 for CQ5; both are capped by the template's own row cap and reject negative or
non-integer limits. `cq4_cross_document_evidence` returns `[]` when source and target are the same
document.

## Scope and malicious-edge handling

- The caller names document IDs. `verify_scope` reads each document's own `kg:ownerId` and
  `kg:docId` from its named graph and refuses any mismatch before a competency query runs.
- Only those selected graphs are passed to `run_query` as the visible default graph; no template
  names `FROM`, `GRAPH`, `SERVICE` or `LOAD`, and only `SELECT` bodies are accepted by `Template`.
- Template bodies also require `kg:ownerId` on the queried entities, units and assets.
- Entity resolution runs one selected graph at a time against `ENTITY_NAMES` (the owner filter is
  inside the query and each document stays under the row cap), and checks that every entity IRI
  starts with that document's IRI.
- Every IRI column returned by a template is checked against the selected document roots. A
  malicious edge injected into a selected graph that returns a foreign document's asset (or any
  other IRI outside the selection) fails closed with `CompetencyScopeError`.
- CQ4 cannot see a third document: only the explicit source and target graphs are visible. It
  requires the source entity in the source document, the target entity and evidence in the target
  document, equal stored `kg:normalizedName` on both entities, and an evidenced `kg:sameAs` edge
  (either direction) owned by the requested owner. Raw `kg:sameAs` triples without an evidence node
  and `sameAs` links between differently named entities return no rows.
- CQ4 rows are deduplicated by `(sourceUnit, sourceEntity, targetEntity, evidence, evidenceRole)`; the chosen
  section is the first in the deterministic template order.

## Deterministic bounded replay on the real artifacts

The demo reads local Configuration C artifacts, writes
nothing, needs no `.env`, no network, no secrets and makes no provider call. The warm
`graph-extraction` cache holds the 11 extraction payloads used for these documents; the frozen
`graph.ttl` files predate `kg:sameAs`, so the demo verifies each `graph.ttl`'s document id and owner,
rebuilds each document in memory from its cached payload, and materialises same-owner links with
the existing `semantic.owner_entity_index`/`semantic.link_same_as` functions before loading the
store. It never calls `extract_semantics` and has no paid fallback.

From the repository root, set `EVAL_ROOT` to the directory containing the prepared `data/` and
`.cache/` (for example, `EVAL_ROOT=eval`). The demo uses the content and configuration hash from
`eval/configs/config-c-eval.toml` to find each extraction. It fails if that cache entry is missing.

```sh
uv run python scripts/kg_competency_demo.py \
  --artifacts "$EVAL_ROOT/data/config-b-artifacts/prep-43243c938393bb08/docs/eval" \
  --cache "$EVAL_ROOT/.cache/graph-extraction" \
  --cases eval/examples/cq4-cross-document.jsonl
```

Focused tests (fixtures only, no corpus, no model):

```sh
uv run pytest tests/graph/test_graph_competency.py tests/graph/test_graph_query.py
```

Keep the corpus and cache out of Git. The demo only prints compact evidence identifiers.

## Real corpus examples from the replay

The command above loads 11 documents and 127,666 triples with 57 same-owner `kg:sameAs` links
materialised in memory. Every input below is a real cached-corpus document ID and normalised entity
name; outputs are compact identifiers (no raw corpus text is reproduced here).

- **CQ1** — input `doc=7cb9c5f18f75`, `entity='knowledge graph'`: `asset-0001` (`kg:Figure`,
  `relation=depicts`, page 1, chunk `7cb9c5f18f75-p1-1`).
- **CQ2** — input `doc=7cb9c5f18f75`, `entity='llama'`: 22 rows covering both relations, for
  example block `7cb9c5f18f75:block/p6-1` → `refersToFigure` `asset-0007` (source text on page 6) and block
  `7cb9c5f18f75:block/p6-15` → `refersToTable` `asset-0005` (source text on page 6), in section
  `7cb9c5f18f75:section/16`.
- **CQ3** — input `doc=396a0fadeb4c`, `entity='RAG'`: 149 co-occurrence rows, 135 `text` and 14
  `visual`; for example `context=text`, other `2wikimultihopqa`, unit `396a0fadeb4c:page/13`,
  and `context=visual`, other `advanced rag`, unit `396a0fadeb4c:asset/asset-0005`, page 7.
- **CQ4** — input `source=396a0fadeb4c`, `target=7cb9c5f18f75`, `entity='llm'` (or the source
  entity IRI): target `7cb9c5f18f75:entity/llm`, evidence `asset-0001` (`kg:Figure`,
  `evidenceRole=depicts_or_explains`, page 1), linked through the materialised `kg:sameAs` edge.
- **CQ5** — input `docs=[396a0fadeb4c, 7cb9c5f18f75]`, question
  `"Which text and figure evidence explains how RAG connects LLM and retrieval?"`, limit 6 (selected rows):
  concept `llm` → `7cb9c5f18f75:asset/asset-0001` (`depicts`, page 1, method `llm`), concept `llm`
  → `396a0fadeb4c:asset/asset-0002` (`depicts`, page 3), concept `rag` →
  `396a0fadeb4c:asset/asset-0005` (`depicts`, page 7) and `396a0fadeb4c:page/2` (`explains`, page 2).

The [15 curated CQ4 questions and answers](../examples/cq4-cross-document.md) are independent of
the frozen benchmark. `--cases` verifies every source text page → concept → matching concept →
target visual asset and page. All 15 paths were found. This is an evidence check, not an answer score.

## Tradeoffs and known limits

- CQ2 attaches entity provenance through the page-level semantic unit, because KAN-15 writes
  `kg:mentions`/`kg:explains` on pages, not individual text blocks. Nested sections legitimately
  repeat the same block/asset row once per containing section.
- CQ1 allows the visual/table asset classes in the ontology, but extraction skips tables, so real
  corpus rows are figures/charts/diagrams/images. Tables enter CQ2/CQ4 through structural
  `refersToTable` and text-referenced evidence.
- CQ4 depends on `kg:sameAs` links being materialized by the graph producer. The frozen artifact
  `graph.ttl` files have none; the offline demo materialises them in memory. CQ4 is direct
  cross-document between the two named graphs, not a transitive walk through unselected documents.
  KAN-38 production retrieval instead derives same-name links across the selected ask documents at
  question time without storing them; see [cross-pdf-retrieval.md](cross-pdf-retrieval.md).
- CQ5 does not use the paid question-analysis model. It ranks entity seeds lexically from
  `question.content_words` plus normalised names/aliases, takes at most four seeds, then orders
  rows by seed score, evidence presence, relation (`depicts`/`refersTo*` before `explains` before
  `mentions`), page and IRI. It is deterministic and bounded, not a replacement for the production
  `GraphRetriever` ranking.
- Structural `refersToFigure`/`refersToTable` edges have no `kg:Evidence` node (KAN-12 design), so
  CQ4's `referenced_by_text` and CQ5's `refersTo*` rows are grounded structurally and rank below
  evidence-backed semantic rows.
- Every template remains capped by `MAX_ROWS` (1000) and every wrapper call is capped by its
  `max_rows`/`max_nodes` argument; results never include nodes from unselected named graphs.
