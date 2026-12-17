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
5. relation relevance: ``depicts``/``explains``/``refersTo*`` above ``mentions``/``sameAs`` above
   ``contains`` and the derived ``coOccursWith``;
6. evidence availability: an edge with an evidence node above a bare structural edge. A derived
   ``coOccursWith`` edge has no evidence node by design (see ``graph.semantic``), and neither does
   a ``contains`` or ``refersTo*`` edge, so this criterion reads the predicate, not a lookup that
   could fail;
7. keyword relevance, for expanded nodes only: the ``bm25`` rank of the node's chunk among the
   keyword hits. An expanded node inherits its seed's rank (criterion 4), so every page an entity
   names ties with its siblings; this puts the one whose text matches the question first. A page
   node has no chunk of its own and takes the best rank of the chunks on that page; a node no
   keyword hit reaches ranks behind every node one reaches. Seeds already carry their own explicit
   order (criterion 4), which this does not second-guess;
8. chunk id, then node IRI, compared in natural order (``page 2`` before ``page 10``), so equal
   rows still order the same way every run and not by how the numbers happen to spell.

One rule is not a sort on those criteria: a figure or table that a paragraph cites is read together
with it, so it ranks directly behind that paragraph (its key is the paragraph's key plus its own).
Otherwise a paragraph found by keyword would be followed by every other hit before the exhibit it
points at, and with a five-chunk context the exhibit would never be read.

A retrieved node becomes the *canonical chunk* named by its ``kg:chunkId`` - the same object
Configuration B ranks and prints - so several blocks of one page collapse onto that page's text
chunk and each asset keeps its own. A node with no chunk of its own (an entity, a section) takes the
best-ranked chunk of the nodes it expands to, and a node that resolves to no chunk contributes no
citable evidence and is counted as unresolved.
"""

from __future__ import annotations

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
    ADJACENT_PAGES,
    ASSETS_ON_PAGE,
    CO_OCCURRING,
    DOCUMENT_ASSETS,
    DOCUMENT_OWNERS,
    ENTITY_NAMES,
    MENTIONED_UNITS,
    REFERRED_ASSETS,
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
_NUMBER = re.compile(r"[0-9]+")
_RELATION_IRI = {
    "mentions": kg.MENTIONS,
    "depicts": kg.DEPICTS,
    "explains": kg.EXPLAINS,
}
_DIGITS = re.compile(r"(\d+)")
# A node no keyword hit reaches. Any real bm25 rank is below ``[graph].fts_limit``.
_UNRANKED = 1 << 30


def _natural(text: str) -> tuple[object, ...]:
    """``text`` as alternating words and whole numbers, so ``p2`` sorts before ``p10``.

    ``re.split`` with a capturing group always alternates text (even positions) and digits (odd
    positions), so two keys never compare a string with an integer.
    """
    return tuple(int(part) if index % 2 else part for index, part in enumerate(_DIGITS.split(text)))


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
    relevance: int = _UNRANKED  # bm25 rank of the node's chunk; lower is a better match
    anchor: tuple[object, ...] | None = None  # the key of the paragraph that cites this exhibit

    @property
    def key(self) -> tuple[object, ...]:
        own = (
            self.quality,
            self.hop,
            self.seed_order,
            self.relation,
            self.bare_edge,
            self.relevance,
            _natural(self.chunk_id or ""),
            _natural(self.iri),
        )
        # Tuples compare element by element, so a key that starts with its paragraph's key sorts
        # after that paragraph and before the paragraph's next sibling.
        return own if self.anchor is None else self.anchor + own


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
        self._page_first_chunk: dict[tuple[str, int], str] = {}
        for doc_id, chunks in self.documents.items():
            for chunk in chunks:
                if chunk.doc_id != doc_id or chunk.id in self._chunk_by_id:
                    raise GraphScopeError("canonical chunks do not belong to their documents")
                self._chunk_by_id[chunk.id] = chunk
                self._page_first_chunk.setdefault((doc_id, chunk.page), chunk.id)
        self._page_node_cache: dict[tuple[str, int], list[tuple[str, str | None]]] = {}
        self._keyword_rank: dict[str, int] = {}
        self._section_page_cache: dict[str, list[str]] = {}
        self._nodes: dict[str, _Node] = {}
        self._children: dict[str, list[str]] = {}
        self._resolved_chunks: dict[str, str] = {}

    def retrieve(self, question: str, *, question_id: str | None = None) -> list[RetrievedChunk]:
        with self.tracker.stage(
            "graph_retrieve", question_id=question_id, documents=len(self.documents)
        ) as meta:
            analysis, mode = analyse_question(
                question, self.config, self.tracker, llm=self._llm, question_id=question_id
            )
            self._verify_scope()
            seeds, report = self._seeds(question, analysis)
            nodes = self._expand(seeds)
            ranked = sorted(nodes.values(), key=lambda node: node.key)
            selected, unresolved = self._context(ranked)
            self.trace = {
                "question_analysis": {"mode": mode, **analysis.model_dump()},
                "documents": sorted(self._doc_iri),
                "anchors": [f"{kind} {number}" for kind, number in anchors(question)],
                "seed_sources": report,
                "seeds": {
                    source: [node.iri for node in seeds if node.source == source]
                    for source in ("name", "keyword", "anchor")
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
                        "keyword_rank": None if node.relevance >= _UNRANKED else node.relevance,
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
                analysis_mode=mode,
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

    def _verify_scope(self) -> None:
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
            doc_id = self._document_of(iri)
            seeds[iri] = _Node(
                iri=iri,
                doc_id=doc_id,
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
        for name in candidates:
            for iri in names.get(name, ()):
                seed(iri, EXACT_NAME, "name", None)
            for iri in aliases.get(name, ()):
                seed(iri, NAME_OVERLAP, "name", None, seed_order=-len(name.split()))
        for name in sorted(overlap):
            specificity = -len(name.split())
            for iri in names.get(name, ()):
                seed(iri, NAME_OVERLAP, "name", None, seed_order=specificity)
            for iri in aliases.get(name, ()):
                seed(iri, NAME_OVERLAP, "name", None, seed_order=specificity)

        terms = content_words(question)
        hits = self._keyword_hits(terms)
        # Nodes built from here on are ranked by how well their chunk matched; the hits are
        # already in bm25 order. (Entity seeds above have no chunk and stay unranked.)
        self._keyword_rank = {chunk_id: rank for rank, chunk_id in enumerate(hits)}
        seen_chunks: set[str] = set()
        for hit_order, chunk_id in enumerate(hits):
            if per_source["keyword"] >= self.settings.max_seeds:
                break
            if chunk_id in seen_chunks:
                continue
            chunk = self._chunk_by_id.get(chunk_id)
            if chunk is None:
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
        report = {
            "name": {
                "candidates": candidates,
                "entity_names": len(known_names),
                "seeds": counted["name"],
            },
            "keyword": {"terms": list(terms), "matches": len(hits), "seeds": counted["keyword"]},
            "anchor": {
                "anchors": [f"{kind} {number}" for kind, number in anchored],
                "seeds": counted["anchor"],
                "sections": matched_sections,
            },
        }
        return selected, report

    def _empty_reason(self, report: Mapping[str, Any]) -> str:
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
        return (
            {name: sorted(iris) for name, iris in sorted(primary.items())},
            {name: sorted(iris) for name, iris in sorted(aliases.items())},
        )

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
                "SELECT chunk_id, bm25(chunk_text) FROM chunk_text WHERE chunk_text MATCH ?",
                (match,),
            ).fetchall()
        finally:
            connection.close()
        # Equal scores break by chunk id in natural order here, not in SQL, where ``p10`` < ``p2``.
        rows.sort(key=lambda row: (row[1], _natural(row[0])))
        return [row[0] for row in rows[: self.settings.fts_limit]]

    def _relevance(self, doc_id: str, iri: str, chunk_id: str | None) -> int:
        """The bm25 rank of a node's chunk, or of the best chunk on its page; lower is better."""
        if not self._keyword_rank:
            return _UNRANKED
        if chunk_id is not None:
            return self._keyword_rank.get(chunk_id, _UNRANKED)
        prefix = f"{self._doc_iri[doc_id]}page/"
        number = iri[len(prefix) :] if iri.startswith(prefix) else ""
        if not number.isdigit():
            return _UNRANKED
        ranks = [
            self._keyword_rank[chunk]
            for _, chunk in self._page_nodes(doc_id, int(number))
            if chunk in self._keyword_rank
        ]
        return min(ranks, default=_UNRANKED)

    def _expand(self, seeds: Sequence[_Node]) -> dict[str, _Node]:
        """Walk ``hops`` steps from the seeds through the guarded templates, deduplicated by IRI."""
        nodes = {node.iri: node for node in seeds}
        self._nodes, self._children, expansions = nodes, {}, []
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
                    pending.append((parent.iri, iri))
                    # The edge is recorded even when the target is already a node: resolving a
                    # node without a chunk follows the edges, not whichever seed arrived first.
                    # A target the node cap refuses gets no edge, so every recorded child has a
                    # node of its own to resolve instead of a missing one.
                    existing = nodes.get(iri)
                    if existing and not chunk_id:
                        chunk_id = existing.chunk_id
                    doc_id = self._document_of(iri)
                    node = _Node(
                        iri=iri,
                        doc_id=doc_id,
                        source="expansion",
                        quality=parent.quality,
                        hop=hop,
                        relation=_RELATION_RANK.get(relation, _WEAK_RELATION),
                        bare_edge=0 if relation in _EVIDENCED_PREDICATES else 1,
                        chunk_id=chunk_id,
                        seed_order=parent.seed_order,
                        relevance=self._relevance(doc_id, iri, chunk_id),
                        anchor=parent.key if template == "referred_assets" else None,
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
                    break
                nodes[node.iri] = node
                added.append((node, parent, template))
            for parent_iri, iri in pending:
                if iri not in nodes:
                    continue
                children = self._children[parent_iri]
                if iri not in children:
                    children.append(iri)
            groups: dict[tuple[str, str], list[str]] = {}
            for node, parent, template in added:
                groups.setdefault((parent.iri, template), []).append(node.iri)
            for (parent_iri, template), added_iris in groups.items():
                expansions.append(
                    {
                        "hop": hop,
                        "from": parent_iri,
                        "template": template,
                        "nodes": added_iris,
                    }
                )
            frontier = sorted(
                [node for node, _, _ in added] + [nodes[iri] for iri in promotions],
                key=lambda node: node.key,
            )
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
            # match; a keyword-only asset would instead crowd the node cap with neighbours.
            if node.quality <= STRUCTURAL_ANCHOR and node.chunk_id is not None:
                chunk = self._chunk_by_id.get(node.chunk_id)
                if chunk is not None:
                    yield from self._adjacent_pages(doc_iri, chunk.page)
        elif kind == "block":
            # The reverse of ``text_referring_to``: the exhibit a paragraph cites is usually on
            # another page, so without this step a paragraph found by keyword is a dead end.
            for row in run_query(
                self.store, REFERRED_ASSETS, {"block": node.iri}, graphs=[doc_iri], max_rows=limit
            ):
                # The template does not say which reference predicate matched, and both rank the
                # same, so the figure one stands for both when scoring the edge.
                yield (
                    "referred_assets",
                    _value(row, "asset"),
                    kg.REFERS_TO_FIGURE,
                    _value(row, "chunkId"),
                )
        elif kind == "section":
            for row in run_query(
                self.store, SECTION_ITEMS, {"section": node.iri}, graphs=[doc_iri], max_rows=limit
            ):
                yield "section_items", _value(row, "node"), kg.CONTAINS, _value(row, "chunkId")
        elif kind == "page":
            # A text unit's ``mentions`` edge starts at its page node, which has no chunk of its
            # own: its blocks carry that page's canonical text chunk.
            page = node.iri[len(doc_iri) + len("page/") :]
            if page.isdigit():
                for child, chunk_id in self._page_nodes(node.doc_id, int(page)):
                    yield "assets_on_page", child, kg.CONTAINS, chunk_id
                # Same weak layout context as an asset, only when the page match is strong.
                if node.quality <= STRUCTURAL_ANCHOR:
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
        """A node's own chunk, or the chunk of its best-ranked child that has one."""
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
        # An edge with no node is skipped and counted: it degrades this node to unresolved.
        children = [
            self._nodes[iri] for iri in self._children.get(node.iri, ()) if iri in self._nodes
        ]
        # Judge a child by itself: the match quality it inherited says how its seed was found, not
        # which of this node's children best stands for it.
        for child in sorted(children, key=_child_key):
            if child.iri in visited:
                continue
            chunk_id = self._chunk_for(child, visited)
            if chunk_id is not None:
                return chunk_id
        return None


def _child_key(child: _Node) -> tuple[object, ...]:
    """How well one child stands for the chunk-less node above it: the edge, then the text match."""
    return (
        child.relation,
        child.bare_edge,
        child.relevance,
        _natural(child.chunk_id or ""),
        _natural(child.iri),
    )


def _declares(caption: str | None, number: int, table: bool) -> bool:
    """Whether an asset's own caption starts with "Table 2" or "Figure 3", as build.py reads it."""
    match = _DECLARED.match(caption or "")
    if match is None:
        return False
    label = match.group(1).lower().startswith("t" if table else "f")
    return label and int(match.group(2)) == number
