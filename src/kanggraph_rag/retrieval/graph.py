"""Configuration C retrieval: the document graph is the only source of evidence.

Nothing here embeds anything. Three seed sources stand on their own, each capped by
``[graph].max_seeds``: exact names and aliases normalised with ``extract.normalise_name``, SQLite
FTS5 ``bm25`` keyword search over the canonical chunk text, and the pages and figures the question
names. Expansion walks the merged guarded templates hop by hop - no model ever writes SPARQL - and
the ranking is the total order below, so a rerun is reproducible.

Ranking key, best first:

1. match quality: an exact name or alias, then a page or figure anchor the question named, then a
   token overlap with the question, then a keyword-only hit; an expanded node inherits the quality
   of the seed that reached it, so a weak seed cannot outrank a strong one;
2. hop distance from that seed, 0 for a seed;
3. relation relevance: ``depicts``/``explains``/``refersTo*`` above ``mentions``/``sameAs`` above
   ``contains`` and the derived ``coOccursWith``;
4. evidence availability: an edge with an evidence node above a bare structural edge. A derived
   ``coOccursWith`` edge has no evidence node by design (see ``graph.semantic``), and neither does
   a ``contains`` or ``refersTo*`` edge, so this criterion reads the predicate, not a lookup that
   could fail;
5. chunk id, then node IRI, so equal rows still order the same way every run.

A retrieved node becomes the *canonical chunk* named by its ``kg:chunkId`` - the same object
Configuration B ranks and prints - so several blocks of one page collapse onto that page's text
chunk and each asset keeps its own. A node with no chunk of its own (an entity, a section) takes the
best-ranked chunk of the nodes it expands to, and a node that resolves to no chunk contributes no
citable evidence and is counted as unresolved.
"""

from __future__ import annotations

import math
import re
import sqlite3
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from pyoxigraph import Store

from ..config import Config
from ..graph import ontology as kg
from ..graph.build import document_iri
from ..graph.extract import normalise_name
from ..graph.query import (
    ASSETS_ON_PAGE,
    CHUNK_NODES,
    CO_OCCURRING,
    DOCUMENT_ASSETS,
    DOCUMENT_OWNERS,
    ENTITY_NAMES,
    MENTIONED_UNITS,
    SECTION_ITEMS,
    SECTION_TRAIL,
    TEXT_REFERRING_TO,
    QuerySolution,
    run_query,
)
from ..graph.question import QuestionAnalysis, analyse_question, anchors, content_words
from ..llm import LLMClient
from ..tracker import Tracker
from ..types import Chunk, RetrievedChunk

EXACT_NAME = 0
STRUCTURAL_ANCHOR = 1
NAME_OVERLAP = 2
KEYWORD_ONLY = 3

SEED_RELATION = -1
_WEAK_RELATION = 2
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

    @property
    def key(self) -> tuple[object, ...]:
        return (
            self.quality,
            self.hop,
            self.seed_order,
            self.relation,
            self.bare_edge,
            self.chunk_id or "",
            self.iri,
        )


def _value(row: QuerySolution, name: str) -> str | None:
    term = row[name]
    return None if term is None else term.value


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
        for doc_id, chunks in self.documents.items():
            for chunk in chunks:
                if chunk.doc_id != doc_id or chunk.id in self._chunk_by_id:
                    raise GraphScopeError("canonical chunks do not belong to their documents")
                self._chunk_by_id[chunk.id] = chunk
        self._page_node_cache: dict[tuple[str, int], list[tuple[str, str | None]]] = {}
        self._nodes: dict[str, _Node] = {}
        self._children: dict[str, list[str]] = {}
        self._resolved_chunks: dict[str, str] = {}

    def retrieve(
        self,
        question: str,
        *,
        question_id: str | None = None,
        vector_seeds: Sequence[RetrievedChunk] | None = None,
    ) -> list[RetrievedChunk]:
        with self.tracker.stage(
            "graph_retrieve", question_id=question_id, documents=len(self.documents)
        ) as meta:
            self.verify_scope()
            if vector_seeds is None:
                analysis, mode = analyse_question(
                    question, self.config, self.tracker, llm=self._llm, question_id=question_id
                )
                seeds, report = self._seeds(question, analysis)
                seed_sources = ("name", "keyword", "anchor")
                question_analysis = {"mode": mode, **analysis.model_dump()}
                question_anchors = [f"{kind} {number}" for kind, number in anchors(question)]
            else:
                seeds, report = self._vector_seeds(vector_seeds)
                seed_sources = ("vector",)
                question_analysis = {"mode": "vector_seeded"}
                question_anchors = []
            nodes = self._expand(seeds)
            ranked = sorted(nodes.values(), key=lambda node: node.key)
            # Otherwise a full top-k of vector seeds crowds out every graph neighbour.
            k = self.config.retrieval.top_k
            if vector_seeds is not None and 1 < k <= len(seeds):
                seed_chunks = {seed.chunk_id for seed in seeds}
                for index, node in enumerate(ranked):
                    if node.chunk_id and node.chunk_id not in seed_chunks:
                        ranked.insert(k - 1, ranked.pop(index))
                        break
            selected, unresolved = self._context(ranked)
            self.trace = {
                "question_analysis": question_analysis,
                "documents": sorted(self._doc_iri),
                "anchors": question_anchors,
                "seed_sources": report,
                "seeds": {
                    source: [node.iri for node in seeds if node.source == source]
                    for source in seed_sources
                },
                "expansions": self._expansions,
                "node_count": len(nodes),
                "ranked": [
                    {
                        "node": node.iri,
                        "source": node.source,
                        "quality": node.quality,
                        "hop": node.hop,
                        "chunk_id": node.chunk_id,
                        "evidence_edge": not node.bare_edge,
                    }
                    for node in ranked
                ],
                "context_chunk_ids": selected,
                # A node that has no chunk of its own still reached the context through this one.
                "resolved_chunks": self._resolved_chunks,
                "context_chunk_cap": min(self.settings.max_nodes, self.config.retrieval.top_k),
                "unresolved_nodes": unresolved,
                "empty_reason": None if seeds else self._empty_reason(report),
            }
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

        def seed(iri: str, quality: int, source: str, chunk_id: str | None) -> None:
            known = seeds.get(iri)
            if known is not None:
                # A second source sees the same node: the stronger match sets its rank, not the
                # order the sources happen to run in.
                if quality < known.quality:
                    seeds[iri] = replace(known, quality=quality, source=source)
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
            )
            per_source[source] += 1

        names = self._entity_names()
        candidates = list(dict.fromkeys(normalise_name(name) for name in analysis.names()))
        candidates = [name for name in candidates if name]
        exact = [name for name in candidates if name in names]
        overlap = [
            name
            for name in names
            if name not in exact
            and len(name) > 2
            and f" {name} " in f" {normalise_name(question)} "
        ]
        for name in exact:
            for iri in names[name]:
                seed(iri, EXACT_NAME, "name", None)
        for name in sorted(overlap):
            for iri in names[name]:
                seed(iri, NAME_OVERLAP, "name", None)

        terms = content_words(question)
        hits = self._keyword_hits(terms)
        for chunk_id in hits:
            chunk = self._chunk_by_id[chunk_id]
            for iri, node_chunk in self._page_nodes(chunk.doc_id, chunk.page):
                if node_chunk == chunk_id:
                    seed(iri, KEYWORD_ONLY, "keyword", chunk_id)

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

        counted = {
            source: sum(1 for node in seeds.values() if node.source == source)
            for source in per_source
        }
        report = {
            "name": {
                "candidates": candidates,
                "entity_names": len(names),
                "seeds": counted["name"],
            },
            "keyword": {"terms": list(terms), "matches": len(hits), "seeds": counted["keyword"]},
            "anchor": {
                "anchors": [f"{kind} {number}" for kind, number in anchored],
                "seeds": counted["anchor"],
            },
        }
        return sorted(seeds.values(), key=lambda node: node.key), report

    def _vector_seeds(
        self, retrieved: Sequence[RetrievedChunk]
    ) -> tuple[list[_Node], dict[str, Any]]:
        """Seed the shared graph expansion from Configuration B's ranked canonical chunks."""
        ordered = sorted(retrieved, key=lambda item: item.rank)
        seeds: dict[str, _Node] = {}
        seen_chunks: set[str] = set()
        seed_limit = min(self.settings.max_seeds, self.settings.max_nodes)
        vector_hits: list[dict[str, Any]] = []
        for hit in ordered:
            canonical = self._chunk_by_id.get(getattr(hit.chunk, "id", None))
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
                        quality=EXACT_NAME,
                        hop=0,
                        relation=SEED_RELATION,
                        bare_edge=0,
                        chunk_id=chunk_id,
                        seed_order=hit.rank,
                    )
        return sorted(seeds.values(), key=lambda node: node.key), {
            "vector": {
                "matches": len(retrieved),
                "seed_chunks": vector_hits,
                "seeds": len(seeds),
                "limit": seed_limit,
            }
        }

    def _empty_reason(self, report: Mapping[str, Any]) -> str:
        if "vector" in report:
            return "vector: no candidate chunk resolved to this document graph"
        name, keyword, anchor = report["name"], report["keyword"], report["anchor"]
        return "; ".join(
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

    def _entity_names(self) -> dict[str, list[str]]:
        """Normalised name and alias to entity IRIs, for the owner and the visible documents."""
        found: dict[str, set[str]] = {}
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
            alias = _value(row, "alias")
            found.setdefault(normalized, set()).add(iri)
            if alias and normalise_name(alias):
                found.setdefault(normalise_name(alias), set()).add(iri)
        return {name: sorted(iris) for name, iris in sorted(found.items())}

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

    def _keyword_hits(self, terms: Sequence[str]) -> list[str]:
        """Chunk ids matching the question's content words, best ``bm25`` first, capped."""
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
            rows = connection.execute(
                "SELECT chunk_id FROM chunk_text WHERE chunk_text MATCH ?"
                " ORDER BY bm25(chunk_text), chunk_id LIMIT ?",
                (match, self.settings.fts_limit),
            ).fetchall()
        finally:
            connection.close()
        return [row[0] for row in rows]

    def _expand(self, seeds: Sequence[_Node]) -> dict[str, _Node]:
        """Walk ``hops`` steps from the seeds through the guarded templates, deduplicated by IRI."""
        nodes = {node.iri: node for node in seeds}
        self._nodes, self._children, expansions = nodes, {}, []
        frontier = sorted(seeds, key=lambda node: node.key)
        for hop in range(1, self.settings.hops + 1):
            if not frontier:
                break
            reached: list[_Node] = []
            for parent in frontier:
                by_template: dict[str, list[str]] = {}
                children = self._children.setdefault(parent.iri, [])
                for template, iri, relation, chunk_id in self._neighbours(parent):
                    if not iri:
                        continue
                    # The edge is recorded even when the target is already a node: resolving a
                    # node without a chunk follows the edges, not whichever seed arrived first.
                    # A target the node cap refuses gets no edge, so every recorded child has a
                    # node of its own to resolve instead of a missing one.
                    if iri in nodes:
                        if iri not in children:
                            children.append(iri)
                        continue
                    if len(nodes) >= self.settings.max_nodes:
                        continue
                    node = _Node(
                        iri=iri,
                        doc_id=self._document_of(iri),
                        source="expansion",
                        quality=parent.quality,
                        hop=hop,
                        relation=_RELATION_RANK.get(relation, _WEAK_RELATION),
                        bare_edge=0 if relation in _EVIDENCED_PREDICATES else 1,
                        chunk_id=chunk_id,
                        seed_order=parent.seed_order,
                    )
                    nodes[iri] = node
                    reached.append(node)
                    children.append(iri)
                    by_template.setdefault(template, []).append(iri)
                for template, added in by_template.items():
                    expansions.append(
                        {"hop": hop, "from": parent.iri, "template": template, "nodes": added}
                    )
            frontier = sorted(reached, key=lambda node: node.key)
        self._expansions = expansions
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
                yield (
                    "mentioned_units",
                    _value(row, "node"),
                    _value(row, "relation") or "",
                    _value(row, "chunkId"),
                )
            for row in run_query(
                self.store, CO_OCCURRING, {"entity": node.iri}, graphs=[doc_iri], max_rows=limit
            ):
                yield "co_occurring", _value(row, "other"), kg.CO_OCCURS_WITH, None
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

    def _context(self, ranked: Sequence[_Node]) -> tuple[list[str], list[str]]:
        """Ranked chunks, deduplicated, capped by node count, plus the unresolved nodes."""
        cap = min(self.settings.max_nodes, self.config.retrieval.top_k)
        selected: list[str] = []
        unresolved: list[str] = []
        self._resolved_chunks = {}
        for node in ranked:
            chunk_id = self._chunk_for(node)
            if chunk_id is None:
                unresolved.append(node.iri)
                continue
            if node.chunk_id is None:
                self._resolved_chunks[node.iri] = chunk_id
            if chunk_id not in self._chunk_by_id:
                raise GraphScopeError("graph named a chunk outside the requested documents")
            if chunk_id not in selected:
                selected.append(chunk_id)
            if len(selected) >= cap:
                break
        return selected, unresolved

    def _chunk_for(self, node: _Node, visited: set[str] | None = None) -> str | None:
        """A node's own chunk, or the first chunk reached by walking its edges in graph order."""
        if node.chunk_id is not None:
            return node.chunk_id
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
