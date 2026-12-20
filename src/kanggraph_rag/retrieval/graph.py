"""Configuration C retrieval: the document graph is the only source of evidence.

Nothing here embeds anything. Three seed sources stand on their own, each capped by
``[graph].max_seeds``: exact names and aliases normalised with ``extract.normalise_name``, SQLite
FTS5 ``bm25`` keyword search over the canonical chunk text, and the pages and figures the question
names. Expansion walks the merged guarded templates hop by hop - no model ever writes SPARQL - and
the ranking is the total order below, so a rerun is reproducible.

Ranking key, best first:

1. match quality: an exact primary entity name or exact section heading the question quotes, then
   a page/figure/table/section anchor the question named, then an alias or token overlap with the
   question, then a keyword-only hit; an expanded node inherits the quality of the seed that
   reached it, so a weak seed cannot outrank a strong one;
2. hop distance from that seed, 0 for a seed;
3. overlap specificity: a longer matched name above a shorter one, so "Europe IPO" beats "Europe";
4. the seed's source order, so a BM25 keyword hit keeps its ``bm25`` ranking instead of sorting by
   lexicographic chunk id;
5. cross-document weight: a node reached through a derived cross-PDF ``sameAs`` link carries
   ``CROSS_DOCUMENT_PENALTY`` (1) and ranks after a same-PDF node with the same earlier criteria;
   the flag propagates to its descendants, so a cross-PDF neighbour cannot displace a stronger
   same-PDF match;
6. relation relevance: ``depicts``/``explains``/``refersTo*`` above ``mentions``/``sameAs`` above
   ``contains`` and the derived ``coOccursWith``;
7. evidence availability: an edge with an evidence node above a bare structural edge. A derived
   ``coOccursWith`` edge has no evidence node by design (see ``graph.semantic``), and neither does
   a ``contains`` or ``refersTo*`` edge, or KAN-38's query-time derived ``sameAs`` link, so this
   criterion reads the predicate, not a lookup that could fail;
8. chunk id, then node IRI, so equal rows still order the same way every run.

Context selection keeps the ranked order but spends the bounded chunk slots on evidence
diversity: the best resolvable chunk of each direct seed source (name, anchor, keyword) is
selected first, then remaining slots prefer chunks from pages not already in the context before
repeating a page. A strong coincidence cannot crowd out every other source or page. Remaining
unseen pages rank by their graph order shifted by how many question terms the page contains, the
best-covered selected page leads unless an explicit anchor is first, and a lone page-text excerpt
may be replaced by a richer excerpt (such as a table or figure) on the same page.

KAN-38 derives exact-normalised-name ``sameAs`` links in memory at question time across only the
selected same-owner document graphs (never persisted and never added to a stored graph). The
match rule stays KAN-15's: equal stored ``kg:normalizedName`` on entities with the same
``kg:ownerId`` in the selected documents. This departs from KAN-15's persisted edge in the later
document with an evidence node: the query-time link is marked ``derived`` in the trace, carries
no stored evidence node, and is traversed as an identity alias without spending an extra hop.
Page-to-entity expansion and page seeding are enabled only when such derived links exist, so a
single-PDF request follows exactly the previous path and evidence.

A retrieved node becomes the *canonical chunk* named by its ``kg:chunkId`` - the same object
Configuration B ranks and prints - so several blocks of one page collapse onto that page's text
chunk and each asset keeps its own. A node with no chunk of its own (an entity, a section) takes the
best-ranked chunk of the nodes it expands to, and a node that resolves to no chunk contributes no
citable evidence and is counted as unresolved.

``[graph].rerank = "bm25"`` is an opt-in final step on pure Configuration C. It reorders the chunks
the context already chose by their BM25 match to the question, so the page whose words fit the
question best is read and cited first. It never changes which chunks are chosen, so a page the
question names explicitly stays in the context and only its position can move, and the default
``"none"`` leaves the graph's own order untouched. Hybrid retrieval keeps its fused order.

Hybrid retrieval (Configuration B's vector hits plus this graph) runs the deterministic question
analysis without a model call, keeps the vector ranking as its own stream, merges graph-native
seeds with vector seed nodes into one bounded expansion, and fuses the deduplicated chunk lists
by best rank. Graph nodes reached only from vector seeds carry ``VECTOR_SEED`` quality, below
every graph-native match tier, and vector seed nodes themselves are not counted twice as graph
hits. Equal fused ranks keep vector order, except an explicit anchor or heading seed wins its
rank tie. When vector hits fill the fused cap and graph-only chunks displace them, the last slot
is reserved for the highest-ranked resolved cross-page neighbour reached from a vector seed; a
vector seed merged with a keyword seed keeps that reach. When the question selects several
documents, a document that the graph's own context reaches but the fused context misses takes the
lowest slot whose document keeps another chunk, so the vector hits cannot crowd it out; a question
over one document never changes. Pure Configuration C never takes this path or reads vectors.
"""

from __future__ import annotations

import math
import re
import sqlite3
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from pyoxigraph import Store

from ..config import Config
from ..graph import ontology as kg
from ..graph.build import document_iri
from ..graph.extract import normalise_name
from ..graph.query import (
    ADJACENT_PAGES,
    ASSETS_ON_PAGE,
    CHUNK_NODES,
    CO_OCCURRING,
    DOCUMENT_ASSETS,
    DOCUMENT_OWNERS,
    ENTITY_NAMES,
    MENTIONED_UNITS,
    PAGE_ENTITIES,
    SECTION_ITEMS,
    SECTION_TRAIL,
    TEXT_REFERRING_TO,
    QuerySolution,
    run_query,
)
from ..graph.question import (
    QuestionAnalysis,
    analyse_question,
    anchors,
    content_words,
    deterministic_analysis,
)
from ..llm import LLMClient
from ..tracker import Tracker
from ..types import Chunk, RetrievedChunk

EXACT_NAME = 0
STRUCTURAL_ANCHOR = 1
NAME_OVERLAP = 2
KEYWORD_ONLY = 3
VECTOR_SEED = KEYWORD_ONLY + 1  # hybrid-only graph evidence with no independent KG match tier

SEED_RELATION = -1
_WEAK_RELATION = 2
DERIVED_SAME_AS_TEMPLATE = "derived_same_as"
CROSS_DOCUMENT_PENALTY = 1
_RELATION_RANK = {
    kg.DEPICTS: 0,
    kg.EXPLAINS: 0,
    kg.REFERS_TO_FIGURE: 0,
    kg.REFERS_TO_TABLE: 0,
    kg.MENTIONS: 1,
    kg.SAME_AS: 1,
    kg.CONTAINS: _WEAK_RELATION,
    kg.CO_OCCURS_WITH: _WEAK_RELATION,
}
# Every extracted edge is written with one evidence node, except the derived ``coOccursWith`` pair.
_EVIDENCED_PREDICATES = frozenset(kg.EXTRACTED_PREDICATES - {kg.CO_OCCURS_WITH})
_DECLARED = re.compile(r"^\s*(fig(?:ure)?|tab(?:le)?)\.?\s*(\d+)\b", re.IGNORECASE)
_NUMBER = re.compile(r"[0-9]+")
_NAME_TOKEN = re.compile(r"[^\W_]+")
_RELATION_IRI = {
    "mentions": kg.MENTIONS,
    "depicts": kg.DEPICTS,
    "explains": kg.EXPLAINS,
}
_TRACE_CANDIDATE_LIMIT = 50


def _name_tokens(name: str) -> frozenset[str]:
    """Alphanumeric words of an already normalised entity name, ignoring single characters."""
    return frozenset(token for token in _NAME_TOKEN.findall(name) if len(token) > 1)


class GraphScopeError(ValueError):
    """A node, document or owner outside the request reached the retriever."""


@dataclass(frozen=True)
class _Node:
    """One graph node under consideration, with everything the ranking key needs."""

    iri: str
    doc_id: str
    source: str
    quality: int
    hop: int
    relation: int
    bare_edge: int  # 0 for an edge with an evidence node, 1 for a bare structural or derived edge
    chunk_id: str | None = None
    seed_order: int = 0
    cross_doc: int = 0
    derived: bool = False

    @property
    def key(self) -> tuple[object, ...]:
        return (
            self.quality,
            self.hop,
            self.seed_order,
            self.cross_doc * CROSS_DOCUMENT_PENALTY,
            self.relation,
            self.bare_edge,
            self.chunk_id or "",
            self.iri,
        )


def _value(row: QuerySolution, name: str) -> str | None:
    term = row[name]
    return None if term is None else term.value


@dataclass(frozen=True)
class _FusedChunk:
    """One distinct chunk with its rank in each stream and the best rank it earned."""

    chunk_id: str
    best_rank: int
    vector_rank: int | None
    graph_rank: int | None
    graph_node: _Node | None
    explicit_anchor: bool

    @property
    def key(self) -> tuple[object, ...]:
        return (
            self.best_rank,
            0 if self.explicit_anchor else 1,
            self.vector_rank if self.vector_rank is not None else math.inf,
            self.graph_rank if self.graph_rank is not None else math.inf,
            self.graph_node.key if self.graph_node is not None else (math.inf,),
            self.chunk_id,
        )


class GraphRetriever:
    """Retrieve over already loaded document graphs, one named graph per document.

    ``documents`` maps each document's graph identifier - ``build.document_iri``'s argument, the
    inventory's ``doc_id``, which is also the ``doc_id`` of its canonical chunks - to those chunks.
    The store is whatever holds the graphs: a worker's S3 copy, the evaluation adapter's local
    files, or one store with several documents' named graphs. Owner and document scope are checked
    here, in code, against the graph's own ``kg:ownerId`` and ``kg:docId``.
    """

    def __init__(
        self,
        store: Store,
        documents: Mapping[str, Sequence[Chunk]],
        *,
        owner_id: str,
        config: Config,
        tracker: Tracker,
        llm: LLMClient | None = None,
    ) -> None:
        if not documents:
            raise GraphScopeError("graph retrieval needs at least one document")
        self.store = store
        self.owner_id = owner_id
        self.config = config
        self.settings = config.graph
        self.tracker = tracker
        self._llm = llm
        self.trace: dict[str, Any] = {}
        self.documents = {doc_id: list(chunks) for doc_id, chunks in documents.items()}
        self._doc_iri = {doc_id: document_iri(doc_id) for doc_id in sorted(self.documents)}
        self._chunk_by_id: dict[str, Chunk] = {}
        self._page_first_chunk: dict[tuple[str, int], str] = {}
        self._page_chunks: dict[tuple[str, int], list[str]] = {}
        for doc_id, chunks in self.documents.items():
            for chunk in chunks:
                if chunk.doc_id != doc_id or chunk.id in self._chunk_by_id:
                    raise GraphScopeError("canonical chunks do not belong to their documents")
                self._chunk_by_id[chunk.id] = chunk
                self._page_first_chunk.setdefault((doc_id, chunk.page), chunk.id)
                self._page_chunks.setdefault((doc_id, chunk.page), []).append(chunk.id)
        self._page_node_cache: dict[tuple[str, int], list[tuple[str, str | None]]] = {}
        self._section_page_cache: dict[str, list[str]] = {}
        self._nodes: dict[str, _Node] = {}
        self._children: dict[str, list[str]] = {}
        self._resolved_chunks: dict[str, str] = {}
        self._vector_reached: set[str] = set()
        self._vector_expanded: set[str] = set()
        self._entity_names_cache: tuple[dict[str, list[str]], dict[str, list[str]]] | None = None
        self._derived_links: dict[str, tuple[str, tuple[str, ...]]] = {}
        self._derived_steps: list[dict[str, Any]] = []
        self._keyword_diag: dict[str, Any] = {}
        self._expansion_cutoff: dict[str, Any] = {}
        self._context_diag: dict[str, Any] = {}

    def retrieve(
        self,
        question: str,
        *,
        question_id: str | None = None,
        vector_seeds: Sequence[RetrievedChunk] | None = None,
        vector_trace: Mapping[str, Any] | None = None,
    ) -> list[RetrievedChunk]:
        with self.tracker.stage(
            "graph_retrieve", question_id=question_id, documents=len(self.documents)
        ) as meta:
            self.verify_scope()
            primary, _aliases = self._entity_names()
            self._derived_links = self._derive_cross_document_links(primary)
            question_anchors = [f"{kind} {number}" for kind, number in anchors(question)]
            fusion = None
            context_selection = None
            vector_candidates = None
            if vector_seeds is None:
                analysis, mode = analyse_question(
                    question, self.config, self.tracker, llm=self._llm, question_id=question_id
                )
                seeds, report = self._seeds(question, analysis)
                seed_sources = ("name", "keyword", "anchor")
                question_analysis = {"mode": mode, **analysis.model_dump()}
                nodes = self._expand(seeds)
                ranked = sorted(nodes.values(), key=lambda node: node.key)
                selected, unresolved = self._context(ranked, question)
                context_selection = self._context_diag
            else:
                with self.tracker.stage(
                    "question_analysis", question_id=question_id, mode="deterministic"
                ) as analysis_meta:
                    analysis = deterministic_analysis(question)
                    analysis_meta.update(entity_count=len(analysis.entities), fallback_reason=None)
                kg_seeds, kg_report = self._seeds(question, analysis)
                vector_nodes, vector_report = self._vector_seeds(vector_seeds)
                vector_candidates = (
                    dict(vector_trace)
                    if vector_trace is not None
                    else self._vector_seed_trace(vector_seeds)
                )
                seeds = self._merge_seeds(kg_seeds, vector_nodes)
                # Report the vector seed nodes that survived the shared node cap.
                vector_report["vector"]["seeds"] = sum(
                    1 for node in seeds if node.source == "vector"
                )
                report = {**kg_report, **vector_report}
                seed_sources = ("name", "keyword", "anchor", "vector")
                question_analysis = {"mode": "deterministic", **analysis.model_dump()}
                nodes = self._expand(seeds, vector_seed_iris=[node.iri for node in vector_nodes])
                ranked = sorted(nodes.values(), key=lambda node: node.key)
                graph_chunks, graph_nodes, resolved, unresolved = self._graph_chunks(ranked)
                self._resolved_chunks = resolved
                vector_chunks = [hit["chunk_id"] for hit in vector_report["vector"]["seed_chunks"]]
                fused = self._fuse_chunks(vector_chunks, graph_chunks, graph_nodes)
                cap = min(self.settings.max_nodes, self.config.retrieval.top_k)
                before_reserve = [entry.chunk_id for entry in fused]
                fused = self._reserve_vector_neighbour(fused, ranked, vector_chunks, cap)
                reserved_vector_neighbour = [entry.chunk_id for entry in fused] != before_reserve
                fused_context = [entry.chunk_id for entry in fused[:cap]]
                # The context pure Configuration C would read, from graph-native nodes only. It
                # decides which documents the graph has evidence in, not what the answer reads.
                graph_context, _ = self._context(
                    [node for node in ranked if node.source != "vector"], question
                )
                self._resolved_chunks = resolved
                selected = self._reserve_documents(fused_context, graph_context, cap)
                selected_set = set(selected)
                fused_context_set = set(fused_context)

                def fusion_status(chunk_id: str) -> dict[str, Any]:
                    selected_now = chunk_id in selected_set
                    if selected_now:
                        reason = None
                    elif chunk_id in fused_context_set:
                        reason = "document_reserve"
                    else:
                        reason = "fusion_cap"
                    return {"selected": selected_now, "cutoff_reason": reason}

                vector_scores = {
                    hit["chunk_id"]: hit["score"] for hit in vector_report["vector"]["seed_chunks"]
                }
                fusion = {
                    "method": "deduplicated_best_rank",
                    "cap": cap,
                    "selected_chunk_ids": selected,
                    "vector_neighbour_reserved": reserved_vector_neighbour,
                    "vector": [
                        {
                            "chunk_id": chunk_id,
                            "rank": rank,
                            "score": vector_scores[chunk_id],
                            **fusion_status(chunk_id),
                        }
                        for rank, chunk_id in enumerate(dict.fromkeys(vector_chunks), start=1)
                    ],
                    "graph": [
                        {
                            "chunk_id": chunk_id,
                            "rank": rank,
                            "node": graph_nodes[chunk_id].iri,
                            "source": graph_nodes[chunk_id].source,
                            "quality": graph_nodes[chunk_id].quality,
                            "hop": graph_nodes[chunk_id].hop,
                            "evidence_edge": not graph_nodes[chunk_id].bare_edge,
                            **fusion_status(chunk_id),
                        }
                        for rank, chunk_id in enumerate(dict.fromkeys(graph_chunks), start=1)
                    ],
                    "document_reserve": {
                        "graph_context": graph_context,
                        "added": [
                            chunk_id for chunk_id in selected if chunk_id not in fused_context
                        ],
                    },
                    "ranked": [
                        {
                            "chunk_id": entry.chunk_id,
                            "rank": rank,
                            "best_rank": entry.best_rank,
                            "vector_rank": entry.vector_rank,
                            "graph_rank": entry.graph_rank,
                            "explicit_anchor": entry.explicit_anchor,
                            **fusion_status(entry.chunk_id),
                        }
                        for rank, entry in enumerate(fused, start=1)
                    ],
                }
            trace = {
                "question_analysis": question_analysis,
                "documents": sorted(self._doc_iri),
                "anchors": question_anchors,
                "seed_sources": report,
                "seeds": {
                    source: [node.iri for node in seeds if node.source == source]
                    for source in seed_sources
                },
                "expansions": self._expansions,
                "expansion_cutoff": self._expansion_cutoff,
                "node_count": len(nodes),
                "limits": {
                    "top_k": self.config.retrieval.top_k,
                    "context_chunk_cap": min(self.settings.max_nodes, self.config.retrieval.top_k),
                    "max_nodes": self.settings.max_nodes,
                    "max_seeds": self.settings.max_seeds,
                    "hops": self.settings.hops,
                    "fts_limit": self.settings.fts_limit,
                },
                "ranked": [
                    {
                        "node": node.iri,
                        "source": node.source,
                        "quality": node.quality,
                        "hop": node.hop,
                        "chunk_id": node.chunk_id,
                        "evidence_edge": not node.bare_edge,
                        "derived": node.derived,
                        "cross_document": bool(node.cross_doc),
                        "cross_document_weight": node.cross_doc * CROSS_DOCUMENT_PENALTY,
                    }
                    for node in ranked
                ],
                "derived_cross_pdf_steps": self._derived_steps,
                "ranking_weights": {"cross_document": CROSS_DOCUMENT_PENALTY},
                "context_chunk_ids": selected,
                # A node that has no chunk of its own still reached the context through this one.
                "resolved_chunks": self._resolved_chunks,
                "context_chunk_cap": min(self.settings.max_nodes, self.config.retrieval.top_k),
                # Hybrid keeps its fused order, so the setting only applies on the pure graph path.
                "rerank": self.settings.rerank if vector_seeds is None else "none",
                "unresolved_nodes": unresolved,
                "empty_reason": None if seeds else self._empty_reason(report),
            }
            if fusion is not None:
                trace["fusion"] = fusion
            if context_selection is not None:
                trace["context_selection"] = context_selection
            if vector_candidates is not None:
                trace["vector_candidates"] = vector_candidates
            self.trace = trace
            meta.update(
                analysis_mode=question_analysis["mode"],
                seed_count=len(seeds),
                node_count=len(nodes),
                context_chunks=len(selected),
                unresolved_nodes=len(unresolved),
            )
            if not seeds:
                meta["empty_reason"] = self.trace["empty_reason"]
        return [
            RetrievedChunk(chunk=self._chunk_by_id[chunk_id], score=1.0 / rank, rank=rank)
            for rank, chunk_id in enumerate(selected, start=1)
        ]

    def verify_scope(self) -> None:
        """Refuse a document whose graph belongs to another owner or claims another document."""
        for doc_id, doc_iri in self._doc_iri.items():
            rows = run_query(self.store, DOCUMENT_OWNERS, {"doc": doc_iri}, graphs=[doc_iri])
            declared = {(_value(row, "owner"), _value(row, "docId")) for row in rows}
            if declared != {(self.owner_id, doc_id)}:
                raise GraphScopeError(
                    "document graph is outside the requested owner or document identifier"
                )

    def _document_of(self, iri: str) -> str:
        """The requested document a node belongs to; anything else is refused."""
        for doc_id, doc_iri in self._doc_iri.items():
            if iri.startswith(doc_iri):
                return doc_id
        raise GraphScopeError("graph node is outside the requested documents")

    def _seeds(
        self, question: str, analysis: QuestionAnalysis
    ) -> tuple[list[_Node], dict[str, Any]]:
        """The three seed sources, each able to stand alone, each capped at ``max_seeds``."""
        seeds: dict[str, _Node] = {}
        per_source = {"name": 0, "keyword": 0, "anchor": 0}

        def seed(
            iri: str,
            quality: int,
            source: str,
            chunk_id: str | None,
            seed_order: int = 0,
        ) -> None:
            known = seeds.get(iri)
            if known is not None:
                # A second source sees the same node: the stronger match sets its rank, not the
                # order the sources happen to run in.
                if (quality, seed_order) < (known.quality, known.seed_order):
                    seeds[iri] = replace(
                        known,
                        quality=quality,
                        source=source,
                        seed_order=seed_order,
                    )
                return
            if per_source[source] >= self.settings.max_seeds:
                return
            seeds[iri] = _Node(
                iri=iri,
                doc_id=self._document_of(iri),
                source=source,
                quality=quality,
                hop=0,
                relation=SEED_RELATION,
                bare_edge=0,
                chunk_id=chunk_id,
                seed_order=seed_order,
            )
            per_source[source] += 1

        names, aliases = self._entity_names()
        known_names = set(names) | set(aliases)
        candidates: list[str] = []
        for raw in analysis.names():
            # Keep exact compound names (e.g. AT&T) before trying individual terms.
            for part in [raw, *re.split(r"[/&,;]", raw)]:
                normalised = normalise_name(part)
                if normalised and normalised not in candidates:
                    candidates.append(normalised)
        exact = [name for name in candidates if name in known_names]
        normalised_question = normalise_name(question)
        overlap = [
            name
            for name in known_names
            if name not in exact
            and len(name) > 2
            and re.search(rf"(?<![a-z0-9]){re.escape(name)}(?![a-z0-9])", normalised_question)
        ]
        # A multi-word analysis name can contain or extend a graph name through modifiers
        # ("gestalt principles" vs "gestalt principles of visual perception"). Match those by
        # complete token containment, never by a single generic word.
        candidate_tokens = {tokens for name in candidates if len(tokens := _name_tokens(name)) >= 2}
        near = [
            name
            for name in known_names
            if name not in exact
            and len(tokens := _name_tokens(name)) >= 2
            and any(tokens <= candidate or candidate <= tokens for candidate in candidate_tokens)
        ]
        for name in candidates:
            for iri in names.get(name, ()):
                seed(iri, EXACT_NAME, "name", None)
            for iri in aliases.get(name, ()):
                seed(iri, NAME_OVERLAP, "name", None, seed_order=-len(name.split()))
        for name in sorted(set(overlap) | set(near)):
            specificity = -len(name.split())
            for iri in names.get(name, ()):
                seed(iri, NAME_OVERLAP, "name", None, seed_order=specificity)
            for iri in aliases.get(name, ()):
                seed(iri, NAME_OVERLAP, "name", None, seed_order=specificity)

        terms = content_words(question)
        hits = self._keyword_hits(terms)
        keyword_diag = dict(self._keyword_diag)
        seen_chunks: set[str] = set()
        for hit_order, chunk_id in enumerate(hits):
            if per_source["keyword"] >= self.settings.max_seeds:
                break
            if chunk_id in seen_chunks:
                continue
            chunk = self._chunk_by_id.get(chunk_id)
            if chunk is None:
                continue
            # With derived cross-PDF links, a page-level keyword seed can follow the page's
            # mentions to an entity that bridges to another selected document. Single-PDF and
            # link-free requests keep the previous block/asset seed exactly.
            if self._derived_links and chunk.kind == "text":
                page_iri = f"{self._doc_iri[chunk.doc_id]}page/{chunk.page}"
                seen_chunks.add(chunk_id)
                seed(page_iri, KEYWORD_ONLY, "keyword", chunk_id, seed_order=hit_order)
                continue
            # Multiple blocks on a page can refer to the same canonical text chunk.
            for iri, node_chunk in self._page_nodes(chunk.doc_id, chunk.page):
                if node_chunk == chunk_id:
                    seen_chunks.add(chunk_id)
                    seed(iri, KEYWORD_ONLY, "keyword", chunk_id, seed_order=hit_order)
                    break

        anchored = anchors(question)
        for kind, number in anchored:
            for doc_id in self._doc_iri:
                if kind == "page":
                    for iri, chunk_id in self._page_nodes(doc_id, number):
                        seed(iri, STRUCTURAL_ANCHOR, "anchor", chunk_id)
                    continue
                for iri, chunk_id in self._declared_assets(doc_id, kind, number):
                    seed(iri, STRUCTURAL_ANCHOR, "anchor", chunk_id)
                    # "what does the chart on page 12 show" also wants the text that points at it.
                    rows = run_query(
                        self.store,
                        TEXT_REFERRING_TO,
                        {"asset": iri},
                        graphs=[self._doc_iri[doc_id]],
                    )
                    for row in rows:
                        seed(
                            _value(row, "block") or "",
                            STRUCTURAL_ANCHOR,
                            "anchor",
                            _value(row, "chunkId"),
                        )

        matched_sections, section_pages = self._matching_sections(
            hits[: self.settings.max_seeds], terms, question
        )
        for page_node, exact in section_pages:
            seed(
                page_node,
                EXACT_NAME if exact else STRUCTURAL_ANCHOR,
                "anchor",
                None,
                seed_order=-1 if exact else 1,
            )

        selected = sorted(seeds.values(), key=lambda node: node.key)[: self.settings.max_nodes]
        counted = {
            source: sum(1 for node in selected if node.source == source) for source in per_source
        }
        keyword_seeded_chunks = [
            node.chunk_id
            for node in selected
            if node.source == "keyword" and node.chunk_id is not None
        ]
        report = {
            "name": {
                "candidates": candidates,
                "entity_names": len(known_names),
                "seeds": counted["name"],
            },
            "keyword": {
                "terms": list(terms),
                "matches": len(hits),
                "seeds": counted["keyword"],
                "seeded_chunk_ids": keyword_seeded_chunks,
                **keyword_diag,
            },
            "anchor": {
                "anchors": [f"{kind} {number}" for kind, number in anchored],
                "seeds": counted["anchor"],
                "sections": matched_sections,
            },
        }
        return selected, report

    def _vector_seeds(
        self, retrieved: Sequence[RetrievedChunk]
    ) -> tuple[list[_Node], dict[str, Any]]:
        """Validate Configuration B's ranked canonical chunks and make vector seed nodes."""
        ordered = sorted(retrieved, key=lambda item: item.rank)
        seeds: dict[str, _Node] = {}
        seen_chunks: set[str] = set()
        seed_limit = min(self.settings.max_seeds, self.settings.max_nodes)
        vector_hits: list[dict[str, Any]] = []
        for hit in ordered:
            chunk_key = getattr(hit.chunk, "id", None)
            canonical = self._chunk_by_id.get(chunk_key) if isinstance(chunk_key, str) else None
            if (
                canonical is None
                or canonical != hit.chunk
                or type(hit.rank) is not int
                or hit.rank < 1
                or type(hit.score) not in {int, float}
                or not math.isfinite(hit.score)
            ):
                raise GraphScopeError("vector seed is outside the requested documents")
            if canonical.id in seen_chunks:
                continue
            if len(seen_chunks) >= seed_limit:
                break
            doc_iri = self._doc_iri[canonical.doc_id]
            if canonical.kind == "text":
                nodes = [(f"{doc_iri}page/{canonical.page}", canonical.id)]
            else:
                rows = run_query(
                    self.store,
                    CHUNK_NODES,
                    {"doc": doc_iri, "chunkId": canonical.id},
                    graphs=[doc_iri],
                    max_rows=seed_limit,
                )
                nodes = [(_value(row, "node") or "", canonical.id) for row in rows]
                if not nodes:
                    raise GraphScopeError("vector asset seed is missing from its document graph")
            seen_chunks.add(canonical.id)
            vector_hits.append({"chunk_id": canonical.id, "rank": hit.rank, "score": hit.score})
            for iri, chunk_id in nodes:
                if self._document_of(iri) != canonical.doc_id:
                    raise GraphScopeError("vector seed belongs to another document")
                if len(seeds) >= seed_limit:
                    break
                if iri not in seeds:
                    seeds[iri] = _Node(
                        iri=iri,
                        doc_id=canonical.doc_id,
                        source="vector",
                        quality=VECTOR_SEED,
                        hop=0,
                        relation=SEED_RELATION,
                        bare_edge=0,
                        chunk_id=chunk_id,
                        seed_order=hit.rank,
                    )
        return sorted(seeds.values(), key=lambda node: node.key), {
            "vector": {
                "matches": len(retrieved),
                "input_total": len(ordered),
                "seed_chunks": vector_hits,
                "seeds": len(seeds),
                "limit": seed_limit,
            }
        }

    def _vector_seed_trace(self, retrieved: Sequence[RetrievedChunk]) -> dict[str, Any]:
        ordered = sorted(retrieved, key=lambda item: item.rank)
        limit = _TRACE_CANDIDATE_LIMIT
        return {
            "method": "vector",
            "requested_top_k": None,
            "candidate_limit": limit,
            "input_total": len(ordered),
            "candidates": [
                {
                    "chunk_id": item.chunk.id,
                    "page": item.chunk.page,
                    "kind": item.chunk.kind,
                    "rank": item.rank,
                    "score": float(item.score),
                }
                for item in ordered[:limit]
            ],
            "truncated": len(ordered) > limit,
            "deeper_ranks": "unavailable",
        }

    def _merge_seeds(self, kg_seeds: Sequence[_Node], vector_nodes: Sequence[_Node]) -> list[_Node]:
        """Merge both seed sets under one node cap, keeping a graph-native node's quality."""
        merged = {node.iri: node for node in kg_seeds}
        for node in vector_nodes:
            existing = merged.get(node.iri)
            if existing is None:
                merged[node.iri] = node
            elif existing.chunk_id is None and node.chunk_id is not None:
                merged[node.iri] = replace(existing, chunk_id=node.chunk_id)
        return sorted(merged.values(), key=lambda node: node.key)[: self.settings.max_nodes]

    def _graph_chunks(
        self, ranked: Sequence[_Node]
    ) -> tuple[list[str], dict[str, _Node], dict[str, str], list[str]]:
        """Resolve ranked graph nodes to distinct canonical chunks, excluding vector seeds."""
        chunks: list[str] = []
        by_chunk: dict[str, _Node] = {}
        resolved: dict[str, str] = {}
        unresolved: list[str] = []
        for node in ranked:
            if node.source == "vector":
                continue
            chunk_id = self._chunk_for(node)
            if chunk_id is None:
                unresolved.append(node.iri)
                continue
            if node.chunk_id is None:
                resolved[node.iri] = chunk_id
            if chunk_id not in self._chunk_by_id:
                raise GraphScopeError("graph named a chunk outside the requested documents")
            if chunk_id not in by_chunk:
                by_chunk[chunk_id] = node
                chunks.append(chunk_id)
        return chunks, by_chunk, resolved, unresolved

    def _fuse_chunks(
        self,
        vector_chunks: Sequence[str],
        graph_chunks: Sequence[str],
        graph_nodes: Mapping[str, _Node],
    ) -> list[_FusedChunk]:
        """Fuse deduplicated ranked chunks by best rank; ties keep vector order."""
        vector_rank: dict[str, int] = {}
        for chunk_id in vector_chunks:
            vector_rank.setdefault(chunk_id, len(vector_rank) + 1)
        graph_rank: dict[str, int] = {}
        for chunk_id in graph_chunks:
            graph_rank.setdefault(chunk_id, len(graph_rank) + 1)
        fused: list[_FusedChunk] = []
        for chunk_id in dict.fromkeys((*vector_rank, *graph_rank)):
            ranks = [
                rank
                for rank in (vector_rank.get(chunk_id), graph_rank.get(chunk_id))
                if rank is not None
            ]
            best = min(ranks)
            node = graph_nodes.get(chunk_id)
            anchor = node is not None and node.source == "anchor" and graph_rank[chunk_id] == best
            fused.append(
                _FusedChunk(
                    chunk_id=chunk_id,
                    best_rank=best,
                    vector_rank=vector_rank.get(chunk_id),
                    graph_rank=graph_rank.get(chunk_id),
                    graph_node=node,
                    explicit_anchor=anchor,
                )
            )
        return sorted(fused, key=lambda entry: entry.key)

    def _reserve_vector_neighbour(
        self,
        fused: Sequence[_FusedChunk],
        ranked: Sequence[_Node],
        vector_chunks: Sequence[str],
        cap: int,
    ) -> list[_FusedChunk]:
        """Keep one cross-page vector-expanded neighbour in the last fused slot when needed.

        The last slot is reserved only when vector hits fill the cap and a graph-only chunk already
        displaced one; otherwise vector order stays intact. The candidate must reach a page the
        selected fused context does not cover yet, so same-page assets do not evict another page.
        """
        if cap <= 1 or len(vector_chunks) < cap:
            return list(fused)
        selected = fused[:cap]
        if not any(entry.vector_rank is None for entry in selected):
            return list(fused)
        vector_ids = set(vector_chunks)
        selected_ids = {entry.chunk_id for entry in selected}
        selected_pages = set()
        for chunk_id in selected_ids:
            chunk = self._chunk_by_id[chunk_id]
            selected_pages.add((chunk.doc_id, chunk.page))
        for node in ranked:
            if node.source != "expansion" or node.iri not in self._vector_expanded:
                continue
            chunk_id = self._chunk_for(node)
            if chunk_id is None or chunk_id in vector_ids or chunk_id in selected_ids:
                continue
            chunk = self._chunk_by_id.get(chunk_id)
            if chunk is None or (chunk.doc_id, chunk.page) in selected_pages:
                continue
            entry = next((item for item in fused if item.chunk_id == chunk_id), None)
            if entry is None:
                continue
            reserved = list(fused)
            reserved.remove(entry)
            reserved.insert(cap - 1, entry)
            return reserved
        return list(fused)

    def _reserve_documents(
        self, selected: Sequence[str], graph_context: Sequence[str], cap: int
    ) -> list[str]:
        """Give every document the graph reached a place in the fused context.

        ``graph_context`` is the context pure Configuration C reads for the question. A document it
        reaches that the fused context misses takes a free slot, or else the lowest slot whose
        document keeps another chunk, so no covered document is dropped to make room. A question
        over one document never changes.
        """
        result = list(selected)
        for chunk_id in graph_context:
            documents = Counter(self._chunk_by_id[item].doc_id for item in result)
            if self._chunk_by_id[chunk_id].doc_id in documents:
                continue
            if len(result) < cap:
                result.append(chunk_id)
                continue
            for index in range(len(result) - 1, -1, -1):
                if documents[self._chunk_by_id[result[index]].doc_id] > 1:
                    result[index] = chunk_id
                    break
        return result

    def _empty_reason(self, report: Mapping[str, Any]) -> str:
        reasons: list[str] = []
        name, keyword, anchor = report.get("name"), report.get("keyword"), report.get("anchor")
        if name is not None and keyword is not None and anchor is not None:
            reasons.extend(
                (
                    f"name: {len(name['candidates'])} candidate names against the "
                    f"{name['entity_names']} entity names of the selected documents",
                    (
                        f"keyword: no chunk matched {len(keyword['terms'])} content words"
                        if keyword["terms"]
                        else "keyword: the question has no content word to search for"
                    ),
                    (
                        f"anchor: {', '.join(anchor['anchors'])} matched no node"
                        if anchor["anchors"]
                        else "anchor: the question names no page, figure or table"
                    ),
                )
            )
        if "vector" in report:
            reasons.append("vector: no candidate chunk resolved to this document graph")
        return "; ".join(reasons)

    def _matching_sections(
        self,
        hits: Sequence[str],
        terms: Sequence[str],
        question: str,
    ) -> tuple[list[str], list[tuple[str, bool]]]:
        """The sections whose heading the question names, with the pages they cover.

        The section hierarchy is the graph's layout structure: a heading hit on one page
        reaches its sibling pages through ``contains`` without spending a larger budget.
        Numbers in a heading are matched as tokens, so "MODULE 1" does not match "MODULE 2",
        and a heading whose full text the question quotes is an exact match like a primary name.
        """
        terms_set = set(terms)
        if not terms_set:
            return [], []
        normalised_question = normalise_name(question)
        question_numbers = set(_NUMBER.findall(normalised_question))
        visited_pages: set[tuple[str, int]] = set()
        found: dict[str, tuple[str, str, set[str], set[str]]] = {}
        for chunk_id in hits:
            chunk = self._chunk_by_id.get(chunk_id)
            if chunk is None:
                continue
            page_key = (chunk.doc_id, chunk.page)
            if page_key in visited_pages:
                continue
            visited_pages.add(page_key)
            doc_iri = self._doc_iri[chunk.doc_id]
            page_iri = f"{doc_iri}page/{chunk.page}"
            rows = run_query(
                self.store,
                SECTION_TRAIL,
                {"asset": page_iri},
                graphs=[doc_iri],
                max_rows=self.settings.max_nodes,
            )
            for row in rows:
                section_iri = _value(row, "section")
                title = _value(row, "title")
                if section_iri is None or title is None or section_iri in found:
                    continue
                title_words = set(content_words(title))
                title_numbers = set(_NUMBER.findall(normalise_name(title)))
                if not title_words or not title_words <= terms_set:
                    continue
                if not title_numbers <= question_numbers:
                    continue
                if not section_iri.startswith(f"{doc_iri}section/"):
                    raise GraphScopeError("section outside the requested document")
                found[section_iri] = (doc_iri, title, title_words, title_numbers)
                if len(found) >= self.settings.max_seeds:
                    break
            if len(found) >= self.settings.max_seeds:
                break
        # Prefer the most specific matching heading within each document.
        matched: list[str] = []
        pages: dict[str, bool] = {}
        for section_iri, (doc_iri, title, words, numbers) in found.items():
            covered = any(
                doc == doc_iri
                and words <= other_words
                and numbers <= other_numbers
                and (words < other_words or numbers < other_numbers)
                for doc, _, other_words, other_numbers in found.values()
            )
            if covered:
                continue
            matched.append(title)
            normalised_title = normalise_name(title)
            exact = bool(
                normalised_title
                and re.search(
                    rf"(?<![a-z0-9]){re.escape(normalised_title)}(?![a-z0-9])",
                    normalised_question,
                )
            )
            for page_node in self._section_pages(section_iri, doc_iri):
                if not page_node.startswith(f"{doc_iri}page/"):
                    raise GraphScopeError("section page outside the requested document")
                pages[page_node] = exact or pages.get(page_node, False)
                if len(pages) >= self.settings.max_seeds:
                    return matched, list(pages.items())
        return matched, list(pages.items())

    def _section_pages(self, section_iri: str, doc_iri: str) -> list[str]:
        """Page nodes below one section, using the bounded SECTION_ITEMS template."""
        if section_iri not in self._section_page_cache:
            rows = run_query(self.store, SECTION_ITEMS, {"section": section_iri}, graphs=[doc_iri])
            pages = [_value(row, "node") or "" for row in rows if _value(row, "type") == kg.PAGE]
            self._section_page_cache[section_iri] = pages
        return self._section_page_cache[section_iri]

    def _entity_names(
        self,
    ) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
        """Normalised primary names and aliases to entity IRIs, for this owner and documents."""
        if self._entity_names_cache is not None:
            return self._entity_names_cache
        primary: dict[str, set[str]] = {}
        aliases: dict[str, set[str]] = {}
        rows = run_query(
            self.store,
            ENTITY_NAMES,
            {"owner": self.owner_id},
            graphs=list(self._doc_iri.values()),
        )
        for row in rows:
            iri, normalized = _value(row, "entity"), _value(row, "normalizedName")
            if iri is None or normalized is None:
                continue
            self._document_of(iri)
            primary.setdefault(normalized, set()).add(iri)
            alias = _value(row, "alias")
            if alias and normalise_name(alias):
                aliases.setdefault(normalise_name(alias), set()).add(iri)
        self._entity_names_cache = (
            {name: sorted(iris) for name, iris in sorted(primary.items())},
            {name: sorted(iris) for name, iris in sorted(aliases.items())},
        )
        return self._entity_names_cache

    def _derive_cross_document_links(
        self, primary: Mapping[str, Sequence[str]]
    ) -> dict[str, tuple[str, tuple[str, ...]]]:
        """Exact-normalised-name same-owner links across the selected documents only.

        ``primary`` comes from ``ENTITY_NAMES`` filtered by owner and read from the selected named
        graphs, so unselected and foreign-owner graphs cannot contribute. The links live only in
        this retriever's memory and are never written to the store or a stored graph.
        """
        links: dict[str, tuple[str, tuple[str, ...]]] = {}
        for name, iris in primary.items():
            by_doc: dict[str, list[str]] = {}
            for iri in iris:
                by_doc.setdefault(self._document_of(iri), []).append(iri)
            if len(by_doc) < 2:
                continue
            for doc_id, sources in by_doc.items():
                peers = tuple(
                    sorted(
                        iri
                        for other_doc, group in by_doc.items()
                        if other_doc != doc_id
                        for iri in group
                    )
                )
                if peers:
                    for iri in sources:
                        links[iri] = (name, peers)
        return links

    def _page_nodes(self, doc_id: str, page: int) -> list[tuple[str, str | None]]:
        """Every node contained by one page, in reading order, with its chunk id when it has one."""
        key = (doc_id, page)
        if key not in self._page_node_cache:
            doc_iri = self._doc_iri[doc_id]
            rows = run_query(
                self.store, ASSETS_ON_PAGE, {"doc": doc_iri, "page": page}, graphs=[doc_iri]
            )
            self._page_node_cache[key] = [
                (_value(row, "node") or "", _value(row, "chunkId")) for row in rows
            ]
        return self._page_node_cache[key]

    def _declared_assets(self, doc_id: str, kind: str, number: int) -> list[tuple[str, str | None]]:
        """The asset a "Figure 3"/"Table 2" anchor means, by its own caption or by reading order.

        ``graph.build`` resolves a reference from the asset's declared number and otherwise from
        the n-th asset of that kind in reading order, so the retriever applies the same two rules in
        the same order on the same ``kg:sourceCaption`` the builder matched.
        """
        doc_iri = self._doc_iri[doc_id]
        rows = run_query(self.store, DOCUMENT_ASSETS, {"doc": doc_iri}, graphs=[doc_iri])
        table = kind == "table"
        candidates = [row for row in rows if (_value(row, "type") == kg.TABLE) == table]
        declared = [
            row for row in candidates if _declares(_value(row, "sourceCaption"), number, table)
        ]
        if 0 < number <= len(candidates):
            declared.append(candidates[number - 1])
        found: list[tuple[str, str | None]] = []
        for row in declared:
            asset = _value(row, "asset")
            if asset is not None and (asset, _value(row, "chunkId")) not in found:
                found.append((asset, _value(row, "chunkId")))
        return found

    def _fts_order(self, terms: Sequence[str], limit: int | None = None) -> list[str]:
        """Chunk ids matching any of ``terms``, best ``bm25`` first, over every chunk in scope."""
        if not terms:
            return []
        connection = sqlite3.connect(":memory:")
        try:
            connection.execute(
                "CREATE VIRTUAL TABLE chunk_text USING fts5(chunk_id UNINDEXED, text)"
            )
            connection.executemany(
                "INSERT INTO chunk_text (chunk_id, text) VALUES (?, ?)",
                [(chunk.id, chunk.text) for chunk in self._chunk_by_id.values()],
            )
            match = " OR ".join(f'"{term}"' for term in terms)
            query = (
                "SELECT chunk_id FROM chunk_text WHERE chunk_text MATCH ?"
                " ORDER BY bm25(chunk_text), chunk_id"
            )
            if limit is None:
                rows = connection.execute(query, (match,)).fetchall()
            else:
                rows = connection.execute(query + " LIMIT ?", (match, limit)).fetchall()
        finally:
            connection.close()
        return [row[0] for row in rows]

    def _keyword_hits(self, terms: Sequence[str]) -> list[str]:
        """Chunk ids matching the question's content words, best ``bm25`` first, capped.

        Hits are one best chunk per page, so a page with several matching blocks or assets does
        not spend the bounded keyword seed budget more than once.
        """
        if not terms:
            self._keyword_diag = {
                "candidate_limit": self.settings.fts_limit,
                "candidates": [],
                "candidate_total": 0,
                "candidates_truncated": False,
                "hit_limit_reached": False,
                "row_limit": self.settings.fts_limit * 10,
                "rows_returned": 0,
                "row_limit_reached": False,
                "seed_cap": self.settings.max_seeds,
            }
            return []
        row_limit = self.settings.fts_limit * 10
        rows = self._fts_order(terms, row_limit)
        hits: list[str] = []
        seen_pages: set[tuple[str, int]] = set()
        for chunk_id in rows:
            chunk = self._chunk_by_id.get(chunk_id)
            if chunk is None:
                continue
            page = (chunk.doc_id, chunk.page)
            if page in seen_pages:
                continue
            seen_pages.add(page)
            hits.append(chunk_id)
            if len(hits) >= self.settings.fts_limit:
                break
        self._keyword_diag = {
            "candidate_limit": self.settings.fts_limit,
            "candidates": [
                {
                    "chunk_id": chunk_id,
                    "page": self._chunk_by_id[chunk_id].page,
                    "rank": rank,
                    "within_seed_cap": rank <= self.settings.max_seeds,
                }
                for rank, chunk_id in enumerate(hits[:_TRACE_CANDIDATE_LIMIT], start=1)
            ],
            "candidate_total": len(hits),
            "candidates_truncated": len(hits) > _TRACE_CANDIDATE_LIMIT,
            "hit_limit_reached": len(hits) >= self.settings.fts_limit,
            "row_limit": row_limit,
            "rows_returned": len(rows),
            "row_limit_reached": len(rows) >= row_limit,
            "seed_cap": self.settings.max_seeds,
        }
        return hits

    def _rerank_bm25(self, chunk_ids: Sequence[str], question: str) -> list[str]:
        """Reorder already selected chunks by BM25 match to the question, never choosing others.

        A chunk no question word matches goes last, and equal ranks keep their selected order.
        """
        order = {
            chunk_id: rank for rank, chunk_id in enumerate(self._fts_order(content_words(question)))
        }
        if not order:
            return list(chunk_ids)
        position = {chunk_id: index for index, chunk_id in enumerate(chunk_ids)}
        return sorted(
            chunk_ids, key=lambda chunk_id: (order.get(chunk_id, len(order)), position[chunk_id])
        )

    def _expand(
        self, seeds: Sequence[_Node], *, vector_seed_iris: Sequence[str] = ()
    ) -> dict[str, _Node]:
        """Walk ``hops`` steps from the seeds through the guarded templates, deduplicated by IRI."""
        nodes = {node.iri: node for node in seeds}
        self._nodes, self._children, expansions = nodes, {}, []
        self._derived_steps = []
        seed_iris = set(vector_seed_iris)
        self._vector_reached = set(seed_iris)
        self._vector_expanded = set()
        derived_edges: list[tuple[str, str]] = []
        refused: list[dict[str, Any]] = []
        refused_count = 0
        frontier = sorted(seeds, key=lambda node: node.key)
        for hop in range(1, self.settings.hops + 1):
            if not frontier:
                break
            pending: list[tuple[str, str]] = []
            candidates: dict[str, tuple[_Node, _Node, str]] = {}
            promotions: dict[str, _Node] = {}
            for parent in frontier:
                self._children.setdefault(parent.iri, [])
                for template, iri, relation, chunk_id in self._neighbours(parent):
                    if not iri:
                        continue
                    derived = template == DERIVED_SAME_AS_TEMPLATE
                    if derived:
                        derived_edges.append((parent.iri, iri))
                    if parent.iri in self._vector_reached:
                        self._vector_reached.add(iri)
                        if iri not in seed_iris:
                            self._vector_expanded.add(iri)
                    pending.append((parent.iri, iri))
                    # The edge is recorded even when the target is already a node: resolving a
                    # node without a chunk follows the edges, not whichever seed arrived first.
                    # A target the node cap refuses gets no edge, so every recorded child has a
                    # node of its own to resolve instead of a missing one.
                    existing = nodes.get(iri)
                    if existing and not chunk_id:
                        chunk_id = existing.chunk_id
                    node = _Node(
                        iri=iri,
                        doc_id=self._document_of(iri),
                        source="expansion",
                        quality=parent.quality,
                        hop=hop,
                        relation=_RELATION_RANK.get(relation, _WEAK_RELATION),
                        bare_edge=(
                            1 if derived else (0 if relation in _EVIDENCED_PREDICATES else 1)
                        ),
                        chunk_id=chunk_id,
                        seed_order=parent.seed_order,
                        cross_doc=1 if (parent.cross_doc or derived) else 0,
                        derived=derived,
                    )
                    if existing is not None:
                        # A stronger seed reaching a node already seeded weakly (a keyword asset
                        # named by an exact entity) promotes it; its rank must reflect the best
                        # evidence, not whichever source happened to run first.
                        if node.key < existing.key:
                            previous = promotions.get(iri)
                            if previous is None or node.key < previous.key:
                                promotions[iri] = node
                        continue
                    known = candidates.get(iri)
                    if known is None or node.key < known[0].key:
                        candidates[iri] = (node, parent, template)
            for iri, node in promotions.items():
                nodes[iri] = node
            added: list[tuple[_Node, _Node, str]] = []
            for node, parent, template in sorted(candidates.values(), key=lambda item: item[0].key):
                if len(nodes) >= self.settings.max_nodes:
                    refused_count += 1
                    if len(refused) < _TRACE_CANDIDATE_LIMIT:
                        refused.append(
                            {
                                "node": node.iri,
                                "hop": hop,
                                "template": template,
                                "source": node.source,
                                "parent": parent.iri,
                                "derived": template == DERIVED_SAME_AS_TEMPLATE,
                                "reason": "max_nodes",
                            }
                        )
                    continue
                nodes[node.iri] = node
                added.append((node, parent, template))
            # A derived sameAs link is an identity alias across selected documents. Follow its
            # zero-cost closure in this hop layer after same-document candidates took their slots,
            # so a cross-PDF peer cannot displace a stronger same-PDF match or exceed max_nodes.
            closure_frontier = [node for node, _, _ in added] + [nodes[iri] for iri in promotions]
            while self._derived_links and closure_frontier:
                closure_candidates: dict[str, tuple[_Node, _Node, str]] = {}
                for parent in closure_frontier:
                    link = self._derived_links.get(parent.iri)
                    if link is None:
                        continue
                    _name, peers = link
                    for iri in peers:
                        if iri in nodes:
                            continue
                        node = _Node(
                            iri=iri,
                            doc_id=self._document_of(iri),
                            source="expansion",
                            quality=parent.quality,
                            hop=parent.hop,
                            relation=_RELATION_RANK.get(kg.SAME_AS, _WEAK_RELATION),
                            bare_edge=1,
                            chunk_id=None,
                            seed_order=parent.seed_order,
                            cross_doc=1,
                            derived=True,
                        )
                        known = closure_candidates.get(iri)
                        if known is None or node.key < known[0].key:
                            closure_candidates[iri] = (
                                node,
                                parent,
                                DERIVED_SAME_AS_TEMPLATE,
                            )
                closure_added: list[tuple[_Node, _Node, str]] = []
                for node, parent, template in sorted(
                    closure_candidates.values(), key=lambda item: item[0].key
                ):
                    if len(nodes) >= self.settings.max_nodes:
                        refused_count += 1
                        if len(refused) < _TRACE_CANDIDATE_LIMIT:
                            refused.append(
                                {
                                    "node": node.iri,
                                    "hop": node.hop,
                                    "template": template,
                                    "source": node.source,
                                    "parent": parent.iri,
                                    "derived": True,
                                    "reason": "max_nodes",
                                }
                            )
                        continue
                    nodes[node.iri] = node
                    if parent.iri in self._vector_reached:
                        self._vector_reached.add(node.iri)
                        if node.iri not in seed_iris:
                            self._vector_expanded.add(node.iri)
                    self._children.setdefault(parent.iri, [])
                    if node.iri not in self._children[parent.iri]:
                        self._children[parent.iri].append(node.iri)
                    derived_edges.append((parent.iri, node.iri))
                    closure_added.append((node, parent, template))
                if not closure_added:
                    break
                added.extend(closure_added)
                closure_frontier = [node for node, _, _ in closure_added]
            for parent_iri, iri in pending:
                if iri not in nodes:
                    continue
                children = self._children.setdefault(parent_iri, [])
                if iri not in children:
                    children.append(iri)
            groups: dict[tuple[str, str], list[str]] = {}
            for node, parent, template in added:
                groups.setdefault((parent.iri, template), []).append(node.iri)
            for (parent_iri, template), added_iris in groups.items():
                entry: dict[str, Any] = {
                    "hop": hop,
                    "from": parent_iri,
                    "template": template,
                    "nodes": added_iris,
                }
                if template == DERIVED_SAME_AS_TEMPLATE:
                    entry["derived"] = True
                    entry["source_document"] = self._document_of(parent_iri)
                    entry["target_documents"] = sorted({nodes[iri].doc_id for iri in added_iris})
                expansions.append(entry)
            frontier = sorted(
                [node for node, _, _ in added] + [nodes[iri] for iri in promotions],
                key=lambda node: node.key,
            )
        steps: list[dict[str, Any]] = []
        seen_links: set[tuple[str, str]] = set()
        for source_iri, target_iri in derived_edges:
            if target_iri not in nodes:
                continue
            # One trace step per undirected pair; the first traversal orients source -> target.
            pair: tuple[str, str] = (
                (source_iri, target_iri) if source_iri <= target_iri else (target_iri, source_iri)
            )
            if pair in seen_links:
                continue
            seen_links.add(pair)
            source = nodes.get(source_iri)
            target = nodes[target_iri]
            name = self._derived_links.get(source_iri, ("", ()))[0]
            steps.append(
                {
                    "entity": target_iri,
                    "normalized_name": name,
                    "source_entity": source_iri,
                    "source_document": (
                        source.doc_id if source is not None else self._document_of(source_iri)
                    ),
                    "target_document": target.doc_id,
                    "derived": True,
                    "hop": target.hop,
                }
            )
        steps.sort(
            key=lambda step: (
                step["hop"],
                step["source_document"],
                step["target_document"],
                step["entity"],
                step["source_entity"],
            )
        )
        self._derived_steps = steps
        self._expansions = expansions
        self._expansion_cutoff = {
            "node_cap": self.settings.max_nodes,
            "cap_reached": len(nodes) >= self.settings.max_nodes,
            "refused_count": refused_count,
            "refused": refused,
            "refused_truncated": refused_count > len(refused),
        }
        return nodes

    def _neighbours(self, node: _Node) -> Iterator[tuple[str, str | None, str, str | None]]:
        """The merge templates one node's kind can follow, as (template, node, predicate, chunk)."""
        doc_iri = self._doc_iri[node.doc_id]
        kind = node.iri[len(doc_iri) :].split("/", 1)[0]
        limit = self.settings.max_nodes
        if kind == "entity":
            for row in run_query(
                self.store, MENTIONED_UNITS, {"entity": node.iri}, graphs=[doc_iri], max_rows=limit
            ):
                relation = _value(row, "relation") or ""
                yield (
                    "mentioned_units",
                    _value(row, "node"),
                    _RELATION_IRI.get(relation, relation),
                    _value(row, "chunkId"),
                )
            for row in run_query(
                self.store, CO_OCCURRING, {"entity": node.iri}, graphs=[doc_iri], max_rows=limit
            ):
                yield "co_occurring", _value(row, "other"), kg.CO_OCCURS_WITH, None
            link = self._derived_links.get(node.iri)
            if link is not None:
                _name, peers = link
                for other in peers:
                    yield DERIVED_SAME_AS_TEMPLATE, other, kg.SAME_AS, None
        elif kind == "asset":
            for row in run_query(
                self.store, TEXT_REFERRING_TO, {"asset": node.iri}, graphs=[doc_iri], max_rows=limit
            ):
                # The template does not say which reference predicate matched, and both rank the
                # same, so the figure one stands for both when scoring the edge.
                yield (
                    "text_referring_to",
                    _value(row, "block"),
                    kg.REFERS_TO_FIGURE,
                    _value(row, "chunkId"),
                )
            for row in run_query(
                self.store, SECTION_TRAIL, {"asset": node.iri}, graphs=[doc_iri], max_rows=limit
            ):
                yield "section_trail", _value(row, "section"), kg.CONTAINS, None
            # Adjacent pages are weak layout context, worth one remaining hop only from a strong
            # match; a keyword-only asset would instead crowd the node cap with neighbours. A
            # vector-seeded hybrid walk keeps the same reach as its former exact-seed start.
            if (
                node.quality <= STRUCTURAL_ANCHOR
                or node.quality == VECTOR_SEED
                or node.iri in self._vector_reached
            ) and node.chunk_id is not None:
                chunk = self._chunk_by_id.get(node.chunk_id)
                if chunk is not None:
                    yield from self._adjacent_pages(doc_iri, chunk.page)
        elif kind == "section":
            for row in run_query(
                self.store, SECTION_ITEMS, {"section": node.iri}, graphs=[doc_iri], max_rows=limit
            ):
                yield "section_items", _value(row, "node"), kg.CONTAINS, _value(row, "chunkId")
        elif kind == "page":
            # A text unit's ``mentions`` edge starts at its page node, which has no chunk of its
            # own: its blocks carry that page's canonical text chunk.
            page = node.iri[len(doc_iri) + len("page/") :]
            try:
                page_number = int(page)
            except ValueError:
                page_number = 0
            if page_number > 0:
                for child, chunk_id in self._page_nodes(node.doc_id, page_number):
                    yield "assets_on_page", child, kg.CONTAINS, chunk_id
                # Only when selected documents have derived cross-PDF links can this page bridge
                # to an entity in its own document; single-PDF retrieval stays unchanged.
                if self._derived_links:
                    for row in run_query(
                        self.store,
                        PAGE_ENTITIES,
                        {"unit": node.iri, "owner": self.owner_id},
                        graphs=[doc_iri],
                        max_rows=limit,
                    ):
                        entity = _value(row, "entity")
                        if not entity or self._document_of(entity) != node.doc_id:
                            continue
                        relation = _value(row, "relation") or ""
                        yield (
                            "page_entities",
                            entity,
                            _RELATION_IRI.get(relation, kg.MENTIONS),
                            None,
                        )
                # Same weak layout context as an asset, only when the page match is strong or the
                # page was reached from a vector-seeded hybrid walk.
                if (
                    node.quality <= STRUCTURAL_ANCHOR
                    or node.quality == VECTOR_SEED
                    or node.iri in self._vector_reached
                ):
                    yield from self._adjacent_pages(doc_iri, int(page))

    def _adjacent_pages(
        self, doc_iri: str, page: int
    ) -> Iterator[tuple[str, str | None, str, str | None]]:
        """The pages immediately before and after one page, as weak structural context."""
        rows = run_query(
            self.store,
            ADJACENT_PAGES,
            {"doc": doc_iri, "page": page},
            graphs=[doc_iri],
            max_rows=2,
        )
        for row in rows:
            target = _value(row, "node")
            if target is None or not target.startswith(f"{doc_iri}page/"):
                raise GraphScopeError("adjacent page outside the requested document")
            yield "adjacent_pages", target, kg.CONTAINS, None

    def _context(self, ranked: Sequence[_Node], question: str) -> tuple[list[str], list[str]]:
        """Ranked chunks, deduplicated, capped by node count, plus the unresolved nodes."""
        cap = min(self.settings.max_nodes, self.config.retrieval.top_k)
        unresolved: list[str] = []
        self._resolved_chunks = {}
        candidates: list[tuple[_Node, str, int]] = []
        seen_chunks: set[str] = set()
        for rank, node in enumerate(ranked, start=1):
            chunk_id = self._chunk_for(node)
            if chunk_id is None:
                unresolved.append(node.iri)
                continue
            if node.chunk_id is None:
                self._resolved_chunks[node.iri] = chunk_id
            if chunk_id not in self._chunk_by_id:
                raise GraphScopeError("graph named a chunk outside the requested documents")
            if chunk_id not in seen_chunks:
                seen_chunks.add(chunk_id)
                candidates.append((node, chunk_id, rank))

        wanted = set(content_words(question))
        candidate_pages = {
            (self._chunk_by_id[chunk_id].doc_id, self._chunk_by_id[chunk_id].page)
            for _node, chunk_id, _rank in candidates
        }
        page_matches = self._page_term_matches(wanted, candidate_pages)
        selected: list[tuple[str, str]] = []
        selected_chunks: set[str] = set()
        selected_pages: set[tuple[str, int]] = set()

        def page_of(chunk_id: str) -> tuple[str, int]:
            chunk = self._chunk_by_id[chunk_id]
            return chunk.doc_id, chunk.page

        def matches(chunk_id: str) -> int:
            return len(page_matches.get(page_of(chunk_id), ()))

        def take(chunk_id: str, source: str) -> None:
            selected.append((chunk_id, source))
            selected_chunks.add(chunk_id)
            selected_pages.add(page_of(chunk_id))

        if cap > 0:
            # Each direct seed source gets its best distinct-page chunk before rank filling.
            for source in ("anchor", "name", "keyword"):
                for node, chunk_id, _rank in candidates:
                    if node.source != source or chunk_id in selected_chunks:
                        continue
                    if page_of(chunk_id) in selected_pages:
                        continue
                    take(chunk_id, source)
                    break
                if len(selected) >= cap:
                    break
            # Fill unseen pages by rank, shifted by how many question terms the page actually
            # contains, so a slightly lower-ranked page covering more of the question wins a slot.
            pool = [
                (node, chunk_id, rank)
                for node, chunk_id, rank in candidates
                if chunk_id not in selected_chunks and page_of(chunk_id) not in selected_pages
            ]
            pool.sort(key=lambda item: (item[2] - 2 * matches(item[1]), item[2]))
            for node, chunk_id, _rank in pool:
                if len(selected) >= cap:
                    break
                if chunk_id in selected_chunks or page_of(chunk_id) in selected_pages:
                    continue
                take(chunk_id, node.source)
            # Then any remaining ranked chunks, including repeated pages.
            for node, chunk_id, _rank in candidates:
                if len(selected) >= cap:
                    break
                if chunk_id in selected_chunks:
                    continue
                take(chunk_id, node.source)
        if len(selected) > 1 and selected[0][1] != "anchor":
            # An explicit anchor keeps rank 1. Otherwise lead with the excerpt whose page has the
            # most question terms; ties keep selection order so a strong source still leads.
            best = max(
                range(len(selected)),
                key=lambda index: (matches(selected[index][0]), -index),
            )
            if best:
                selected.insert(0, selected.pop(best))

        def chunk_terms(chunk_id: str) -> int:
            chunk = self._chunk_by_id[chunk_id]
            return len(wanted.intersection(_NAME_TOKEN.findall(chunk.text.casefold())))

        def best_page_chunk(chunk_id: str) -> str:
            """A strictly better excerpt on the same page, or the original chunk on a tie."""
            current = self._chunk_by_id[chunk_id]
            best_key = (chunk_terms(chunk_id), -len(current.text))
            best = chunk_id
            for other in self._page_chunks.get(page_of(chunk_id), ()):
                if other == chunk_id:
                    continue
                key = (chunk_terms(other), -len(self._chunk_by_id[other].text))
                if key > best_key:
                    best, best_key = other, key
            return best

        page_selected = Counter(page_of(chunk_id) for chunk_id, _source in selected)
        ordered: list[str] = []
        replacements: list[dict[str, str]] = []
        for chunk_id, _source in selected:
            page = page_of(chunk_id)
            original_chunk_id = chunk_id
            # Explicit asset excerpts and pages contributing several excerpts keep every chunk;
            # only a lone page-text excerpt may yield to a richer excerpt on the same page.
            if page_selected[page] == 1 and self._chunk_by_id[chunk_id].kind == "text":
                chunk_id = best_page_chunk(chunk_id)
            if chunk_id != original_chunk_id:
                replacements.append({"from": original_chunk_id, "to": chunk_id})
            if chunk_id not in ordered:
                ordered.append(chunk_id)
        selected_before = [chunk_id for chunk_id, _source in selected]
        selected_before_set = set(selected_before)
        ordered_set = set(ordered)
        candidate_status: list[dict[str, Any]] = []
        for node, chunk_id, rank in candidates[:_TRACE_CANDIDATE_LIMIT]:
            selected_now = chunk_id in ordered_set
            if selected_now:
                reason = None
            elif chunk_id in selected_before_set:
                reason = "same_page_replacement"
            else:
                reason = "context_cap"
            candidate_status.append(
                {
                    "node": node.iri,
                    "node_rank": rank,
                    "chunk_id": chunk_id,
                    "source": node.source,
                    "selected": selected_now,
                    "reason": reason,
                }
            )
        self._context_diag = {
            "cap": cap,
            "candidate_count": len(candidates),
            "selected_count": len(ordered),
            "selected_chunk_ids_before_replacement": selected_before[:_TRACE_CANDIDATE_LIMIT],
            "replacements": replacements,
            "candidates": candidate_status,
            "candidates_truncated": len(candidates) > _TRACE_CANDIDATE_LIMIT,
            "cutoff_count": sum(
                1 for _node, chunk_id, _rank in candidates if chunk_id not in ordered_set
            ),
            "unresolved_count": len(unresolved),
        }
        if self.settings.rerank == "bm25" and len(ordered) > 1:
            ordered = self._rerank_bm25(ordered, question)
        return ordered, unresolved

    def _page_term_matches(
        self, terms: Iterable[str], pages: Iterable[tuple[str, int]]
    ) -> dict[tuple[str, int], set[str]]:
        """Question terms that occur in any chunk on each candidate page."""
        wanted = set(terms)
        found: dict[tuple[str, int], set[str]] = {}
        if not wanted:
            return found
        for page in pages:
            matched: set[str] = set()
            for chunk_id in self._page_chunks.get(page, ()):
                chunk = self._chunk_by_id[chunk_id]
                matched.update(wanted.intersection(_NAME_TOKEN.findall(chunk.text.casefold())))
            if matched:
                found[page] = matched
        return found

    def _chunk_for(self, node: _Node, visited: set[str] | None = None) -> str | None:
        """A node's own chunk, or the first chunk reached by walking its edges in graph order."""
        if node.chunk_id is not None:
            return node.chunk_id
        doc_iri = self._doc_iri[node.doc_id]
        suffix = node.iri[len(doc_iri) :]
        if suffix.startswith("page/"):
            page_text = suffix[len("page/") :]
            if page_text.isdecimal() and len(page_text) <= 10:
                chunk_id = self._page_first_chunk.get((node.doc_id, int(page_text)))
                if chunk_id is not None:
                    return chunk_id
        visited = set() if visited is None else visited
        visited.add(node.iri)
        for iri in self._children.get(node.iri, ()):
            if iri in visited:
                continue
            child = self._nodes.get(iri)
            if child is None:
                # Skip and count: an edge with no node degrades this node to unresolved.
                continue
            chunk_id = self._chunk_for(child, visited)
            if chunk_id is not None:
                return chunk_id
        return None


def _declares(caption: str | None, number: int, table: bool) -> bool:
    """Whether an asset's own caption starts with "Table 2" or "Figure 3", as build.py reads it."""
    match = _DECLARED.match(caption or "")
    if match is None:
        return False
    try:
        declared_number = int(match.group(2))
    except ValueError:
        return False
    label = match.group(1).lower().startswith("t" if table else "f")
    return label and declared_number == number
