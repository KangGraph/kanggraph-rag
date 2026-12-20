"""The two entry points: ``index_pdf`` (parse, chunk, embed, cache) and ``ask``.

The CLI, the eval harness and a later HTTP wrapper call only these.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, cast

import numpy as np

from . import retry
from .answering.citations import is_not_answerable, parse_citations
from .answering.prompt import build_messages, format_excerpt
from .config import Config, ConfigError
from .indexing.chunking import merge_chunks
from .indexing.embedder import load_embedder
from .indexing.store import index_dir, index_key, load_index, save_index
from .llm import LLMClient, LLMResponse, LLMStreamDelta, LLMStreamDone, OpenAICompatibleClient
from .parsing.docling_parser import parse_pdf, parser_signature, pdf_sha256
from .retrieval.base import Retriever
from .retrieval.vector import VectorRetriever
from .retry import run as retry_run
from .tracker import Tracker
from .types import NOT_ANSWERABLE, AskResult, DocIndex, Embedder, RetrievedChunk, ranked_pages


def index_pdf(
    pdf_path: str | Path,
    config: Config,
    *,
    tracker: Tracker,
    embedder: Embedder | None = None,
    converter: object | None = None,
    progress: Callable[[str, int | None, int | None], None] | None = None,
) -> DocIndex:
    """Parse, chunk and embed ``pdf_path``. A cached index is reused if nothing relevant changed."""
    pdf_path = Path(pdf_path)
    sha256 = pdf_sha256(pdf_path)
    key = index_key(
        sha256, parser_signature(config.parser), config.chunking, config.embedding, config.retrieval
    )
    directory = index_dir(config.paths.cache_dir, key)

    with tracker.stage("index_cache_lookup", file=pdf_path.name) as meta:
        cached = load_index(directory)
        meta["hit"] = cached is not None
    if cached is not None:
        if config.retrieval.backend == "llamaindex":
            from .retrieval.llamaindex import INDEX_DIR, persist_vector_index

            vector_store = Path(cached.storage_dir or directory) / INDEX_DIR
            if not vector_store.is_dir():
                with tracker.stage("build_vector_index", backend="llamaindex"):
                    persist_vector_index(cached, vector_store)
        return cached

    if progress:
        progress("parse", None, None)
    parsed = parse_pdf(
        pdf_path,
        config.parser,
        tracker=tracker,
        cache_dir=config.paths.cache_dir,
        converter=converter,
        progress=progress,
    )
    # Figures keep their bbox in the parse result but have no text to embed or cite yet.
    indexable = [c for c in parsed.chunks if c.text]
    chunks = merge_chunks(indexable, config.chunking.max_chars)
    if progress:
        progress("embed", None, parsed.num_pages)
    embedder = embedder or load_embedder(config.embedding, tracker)
    with tracker.stage(
        "embed",
        provider=config.embedding.provider,
        model=embedder.model_name,
        requested_model=config.embedding.model,
        chunks=len(chunks),
    ) as meta:
        vectors = (
            embedder.embed([c.text for c in chunks])
            if chunks
            else np.zeros((0, 0), dtype=np.float32)
        )
        meta["dim"] = int(vectors.shape[1])

    index = DocIndex(
        doc_id=parsed.doc_id,
        filename=parsed.filename,
        num_pages=parsed.num_pages,
        chunks=chunks,
        vectors=vectors,
        embedding_model=embedder.model_name,
    )
    save_index(directory, index)
    if config.retrieval.backend == "llamaindex":
        from .retrieval.llamaindex import INDEX_DIR, persist_vector_index

        with tracker.stage("build_vector_index", backend="llamaindex"):
            persist_vector_index(index, directory / INDEX_DIR)
    elif config.retrieval.backend != "numpy":
        raise ConfigError(f"Unsupported retrieval backend: {config.retrieval.backend}")
    return index


@dataclass(frozen=True)
class PreparedAnswer:
    """One question after retrieval and context budgeting, before any answer provider call."""

    question: str
    retrieved: list[RetrievedChunk]
    images: list[tuple[str, bytes, str]]
    messages: list[dict[str, Any]] | None
    # Canonical retrieval output before context budgeting; ``retrieved`` may be shortened or
    # deduplicated while keeping each chunk's identity and rank.
    pre_budget: list[RetrievedChunk] | None = None


@dataclass(frozen=True)
class AnswerDelta:
    """One provider answer token as it arrives."""

    text: str


@dataclass(frozen=True)
class AnswerComplete:
    """The final authoritative result after parsing and validating the complete answer."""

    result: AskResult


_DELIVERY_TRACE_LIMIT = 64


def context_delivery_trace(
    pre_budget: Sequence[RetrievedChunk],
    post_budget: Sequence[RetrievedChunk],
    *,
    max_context_chars: int | None = None,
    query_excerpt: bool = False,
    image_ids: Sequence[str] = (),
    attached_image_ids: Sequence[str] = (),
) -> dict[str, Any]:
    """Bounded, text-free summary of what retrieval offered and the prompt received."""
    post_items = list(post_budget)
    used: set[int] = set()
    matches: list[RetrievedChunk | None] = []
    for pre in pre_budget:
        match = None
        for index, post in enumerate(post_items):
            if index in used or post.chunk.id != pre.chunk.id:
                continue
            match = post
            used.add(index)
            break
        matches.append(match)

    limit = _DELIVERY_TRACE_LIMIT
    chunks: list[dict[str, Any]] = []
    for pre, post in zip(pre_budget, matches, strict=True):
        if len(chunks) >= limit:
            break
        original_chars = len(pre.chunk.text)
        if post is None:
            retained_chars = 0
            status = "dropped"
        else:
            retained_chars = len(post.chunk.text)
            status = (
                "kept"
                if retained_chars == original_chars and post.chunk.text == pre.chunk.text
                else "shortened"
            )
        entry: dict[str, Any] = {
            "chunk_id": pre.chunk.id,
            "page": pre.chunk.page,
            "kind": pre.chunk.kind,
            "pre_rank": pre.rank,
            "post_rank": None if post is None else post.rank,
            "original_chars": original_chars,
            "retained_chars": retained_chars,
            "status": status,
        }
        if status == "dropped":
            entry["reason"] = "context_budget"
        chunks.append(entry)

    provided_ids = list(image_ids)
    attached_ids = list(attached_image_ids)
    remaining = Counter(attached_ids)
    image_items: list[dict[str, Any]] = []
    dropped_ids: list[str] = []
    for chunk_id in provided_ids:
        if remaining[chunk_id] > 0:
            remaining[chunk_id] -= 1
            attached = True
            reason = None
        else:
            attached = False
            reason = "not_in_context"
            dropped_ids.append(chunk_id)
        if len(image_items) < limit:
            image_items.append({"chunk_id": chunk_id, "attached": attached, "reason": reason})
    images = {
        "provided_count": len(provided_ids),
        "attached_count": len(attached_ids),
        "provided_chunk_ids": provided_ids[:limit],
        "attached_chunk_ids": attached_ids[:limit],
        "dropped_chunk_ids": dropped_ids[:limit],
        "items": image_items,
        "truncated": len(provided_ids) > limit or len(attached_ids) > limit,
    }
    return {
        "budget": {
            "max_context_chars": max_context_chars,
            "query_excerpt": query_excerpt,
            "applied": max_context_chars is not None,
        },
        "pre_budget_count": len(pre_budget),
        "post_budget_count": len(post_budget),
        "pre_budget_chunk_ids": [item.chunk.id for item in pre_budget[:limit]],
        "post_budget_chunk_ids": [item.chunk.id for item in post_budget[:limit]],
        "chunks": chunks,
        "truncated": len(chunks) < len(pre_budget),
        "images": images,
    }


def prepare_answer(
    index: DocIndex | None,
    question: str,
    *,
    config: Config,
    tracker: Tracker,
    retriever: Retriever | None = None,
    embedder: Embedder | None = None,
    question_id: str | None = None,
    max_context_chars: int | None = None,
    images: Sequence[tuple[str, bytes, str]] | None = None,
    query_excerpt: bool = False,
) -> PreparedAnswer:
    """Retrieve, apply the context budget and build the answer messages without calling the LLM.

    Separating this from the answer call lets a streaming worker emit the retrieval event before
    the provider starts generating, while both paths share the same prompt, budget and citations.
    """
    if max_context_chars is not None and (
        type(max_context_chars) is not int or max_context_chars <= 0
    ):
        raise ValueError("max_context_chars must be a positive integer")
    if retriever is None:
        if index is None:
            raise ValueError("ask needs an index to rank, or a retriever that already ranked")
        active_embedder = embedder or load_embedder(config.embedding, tracker)
        if config.retrieval.backend == "numpy":
            retriever = VectorRetriever(index, active_embedder, tracker, config.retrieval.top_k)
        elif config.retrieval.backend == "llamaindex":
            from .retrieval.llamaindex import LlamaIndexVectorRetriever

            retriever = LlamaIndexVectorRetriever(
                index, active_embedder, tracker, config.retrieval.top_k
            )
        else:
            raise ConfigError(f"Unsupported retrieval backend: {config.retrieval.backend}")
    pre_budget = retriever.retrieve(question, question_id=question_id)
    retrieved = pre_budget
    # None keeps the legacy callers unbounded; Configuration B passes its configured budget.
    if max_context_chars is not None:
        retrieved = within_budget(
            retrieved,
            max_context_chars,
            query=question if query_excerpt else None,
        )
    # A crop whose excerpt the budget dropped is not part of the context either.
    context_chunks = {item.chunk.id for item in retrieved}
    provided_images = list(images or ())
    context_images = [image for image in provided_images if image[0] in context_chunks]
    delivery = context_delivery_trace(
        pre_budget,
        retrieved,
        max_context_chars=max_context_chars,
        query_excerpt=query_excerpt,
        image_ids=[image[0] for image in provided_images],
        attached_image_ids=[image[0] for image in context_images],
    )
    inherited = getattr(retriever, "delivery", None)
    if max_context_chars is None and isinstance(inherited, dict) and inherited:
        # An adapter that budgets inside its retriever (RagPipeline) keeps the real pre-budget
        # excerpt list there; only the crop filtering belongs to this step.
        merged = dict(inherited)
        merged["images"] = delivery["images"]
        delivery = merged
    with tracker.stage("context_delivery", question_id=question_id) as meta:
        meta.update(delivery)
    if not retrieved:
        return PreparedAnswer(
            question=question,
            retrieved=[],
            images=context_images,
            messages=None,
            pre_budget=pre_budget,
        )
    messages = build_messages(question, retrieved, images=context_images)
    return PreparedAnswer(
        question=question,
        retrieved=retrieved,
        images=context_images,
        messages=messages,
        pre_budget=pre_budget,
    )


def _abstain(prepared: PreparedAnswer, tracker: Tracker, question_id: str | None) -> AskResult:
    return AskResult(
        question=prepared.question,
        answer=NOT_ANSWERABLE,
        cited_chunk_ids=[],
        cited_pages=[],
        retrieved=[],
        retrieved_pages=[],
        model_id=None,
        run_log_path=str(tracker.path),
        question_id=question_id,
        extra={"reason": "no_chunks"},
    )


def _finish_ask(
    prepared: PreparedAnswer,
    response: LLMResponse,
    tracker: Tracker,
    question_id: str | None,
) -> AskResult:
    answer = response.text.strip()
    if is_not_answerable(answer):
        answer, cited_ids, cited_pages = NOT_ANSWERABLE, [], []
    else:
        context_pages = {item.chunk.id: item.chunk.page for item in prepared.retrieved}
        cited_ids, cited_pages = parse_citations(answer, context_pages)
    return AskResult(
        question=prepared.question,
        answer=answer,
        cited_chunk_ids=cited_ids,
        cited_pages=cited_pages,
        retrieved=prepared.retrieved,
        retrieved_pages=ranked_pages(prepared.retrieved),
        model_id=response.model_id,
        run_log_path=str(tracker.path),
        question_id=question_id,
    )


def answer_prepared(
    prepared: PreparedAnswer,
    *,
    config: Config,
    tracker: Tracker,
    llm: LLMClient | None = None,
    question_id: str | None = None,
) -> AskResult:
    """Complete one prepared question with the non-streaming provider path."""
    if not prepared.retrieved:
        # Nothing to ground an answer on, for example a scanned PDF with OCR off. Do not call the
        # model: it would answer from its own knowledge.
        return _abstain(prepared, tracker, question_id)
    llm = llm or OpenAICompatibleClient(config.llm, tracker)
    messages = prepared.messages or []
    # The answer call shares the paid paths' bounded retry: run 08 lost 20 of 200 questions to a
    # single transient provider error each, and every attempt is its own tracked call.
    response = retry_run(
        lambda attempt: llm.complete(
            messages, purpose="answer", question_id=question_id, attempt=attempt
        )
    )
    return _finish_ask(prepared, response, tracker, question_id)


def stream_prepared(
    prepared: PreparedAnswer,
    *,
    config: Config,
    tracker: Tracker,
    llm: LLMClient | None = None,
    question_id: str | None = None,
) -> Iterator[AnswerDelta | AnswerComplete]:
    """Yield provider tokens as they arrive, then the final validated-answer inputs.

    A transient provider failure before the first token is retried with the shared policy; once a
    token has been emitted a retry could duplicate text, so the failure propagates instead.
    """
    if not prepared.retrieved:
        yield AnswerComplete(_abstain(prepared, tracker, question_id))
        return
    llm = llm or OpenAICompatibleClient(config.llm, tracker)
    messages = prepared.messages or []
    stream_method = getattr(llm, "stream", None)
    if not callable(stream_method):
        # A test double that only implements the legacy completion method cannot stream. Emit its
        # whole reply once rather than slicing a buffered answer into fake tokens.
        response = retry_run(
            lambda attempt: llm.complete(
                messages, purpose="answer", question_id=question_id, attempt=attempt
            )
        )
        if response.text:
            yield AnswerDelta(response.text)
        yield AnswerComplete(_finish_ask(prepared, response, tracker, question_id))
        return
    stream = cast(Callable[..., Iterator[Any]], stream_method)
    attempt = 1
    while True:
        emitted = False
        done: LLMResponse | None = None
        plain_parts: list[str] = []
        saw_plain = False
        try:
            for event in stream(
                messages, purpose="answer", question_id=question_id, attempt=attempt
            ):
                if isinstance(event, LLMStreamDelta):
                    if event.text:
                        emitted = True
                        yield AnswerDelta(event.text)
                elif isinstance(event, LLMStreamDone):
                    done = event.response
                elif isinstance(event, str):
                    saw_plain = True
                    plain_parts.append(event)
                    if event:
                        emitted = True
                        yield AnswerDelta(event)
                else:
                    raise RuntimeError("Answer provider returned an invalid stream event")
            if done is None and saw_plain:
                done = LLMResponse(text="".join(plain_parts), model_id=None, usage={})
            if done is None:
                raise RuntimeError("Answer provider returned an incomplete stream")
            response = done
            break
        except Exception as error:
            if emitted or not getattr(error, "retryable", False) or attempt >= retry.ATTEMPTS:
                raise
            retry.sleep(retry.backoff(attempt))
            attempt += 1
    yield AnswerComplete(_finish_ask(prepared, response, tracker, question_id))


def ask(
    index: DocIndex | None,
    question: str,
    *,
    config: Config,
    tracker: Tracker,
    retriever: Retriever | None = None,
    llm: LLMClient | None = None,
    embedder: Embedder | None = None,
    question_id: str | None = None,
    max_context_chars: int | None = None,
    images: Sequence[tuple[str, bytes, str]] | None = None,
    query_excerpt: bool = False,
) -> AskResult:
    """Answer ``question`` from ``index``, citing chunks and pages that were in the context.

    ``index`` is needed only when ``ask`` builds the retriever itself: Configuration C ranks the
    graph and supplies its own retriever, so it passes ``None``. ``images`` are the crops of
    excerpts in the final context, as ``(chunk_id, data, media type)``; the crops of an excerpt the
    character budget dropped never reach the model.
    """
    prepared = prepare_answer(
        index,
        question,
        config=config,
        tracker=tracker,
        retriever=retriever,
        embedder=embedder,
        question_id=question_id,
        max_context_chars=max_context_chars,
        images=images,
        query_excerpt=query_excerpt,
    )
    return answer_prepared(
        prepared, config=config, tracker=tracker, llm=llm, question_id=question_id
    )


_MIN_TRUNCATED_CHARS = 40
_WORD_TOKEN = re.compile(r"[^\W_]+")
_TABLE_SEPARATOR = re.compile(r"^\s*\|?[\s:|-]+\|?\s*$")


def within_budget(
    retrieved: list[RetrievedChunk],
    max_chars: int,
    *,
    query: str | None = None,
) -> list[RetrievedChunk]:
    """Excerpts in rank order within ``max_chars``, shortening an overflowing excerpt fairly.

    Whole excerpts stay exact while they fit. When an oversized page or table excerpt would
    exceed the budget, it receives its fair share of the remaining budget (less room for the
    remaining excerpts' headers) instead of dropping every later excerpt and its crop. With
    ``query``, an overflowing excerpt keeps a bounded query-aware window of its page instead of
    only its prefix, and unused budget is redistributed across the shortened excerpts. Table
    content repeated in a same-page text chunk is dropped only when the dedicated table excerpt
    actually delivers those lines, and any remaining budget is redistributed.
    """
    ordered = sorted(retrieved, key=lambda item: item.rank)
    if query is None:
        return _within_budget_ranked(ordered, max_chars)
    return _within_budget_query(ordered, max_chars, query)


def _materialize(
    ordered: Sequence[RetrievedChunk], allocation: Sequence[tuple[int, str]]
) -> list[RetrievedChunk]:
    selected: list[RetrievedChunk] = []
    for index, text in allocation:
        item = ordered[index]
        if text == item.chunk.text:
            selected.append(item)
        else:
            selected.append(replace(item, chunk=replace(item.chunk, text=text)))
    return selected


def _within_budget_ranked(
    ordered: Sequence[RetrievedChunk], max_chars: int
) -> list[RetrievedChunk]:
    if not _duplicate_table_plan(ordered):
        return _materialize(ordered, _allocate_ranked(ordered, max_chars))
    baseline = dict(_allocate_ranked(ordered, max_chars))
    allocation = _table_dedup_allocation(
        ordered, lambda items: _allocate_ranked_floored(items, max_chars, baseline)
    )
    return _materialize(ordered, allocation)


def _allocate_ranked_floored(
    ordered: Sequence[RetrievedChunk],
    max_chars: int,
    baseline: dict[int, str],
) -> list[tuple[int, str]]:
    considered = [
        (index, item) for index, item in enumerate(ordered) if index in baseline and item.chunk.text
    ]
    if not considered:
        return []
    headers = [
        len(format_excerpt(replace(item, chunk=replace(item.chunk, text=""))))
        for _, item in considered
    ]
    separators = 2 * (len(considered) - 1)
    floors = [min(len(baseline[index]), len(item.chunk.text)) for index, item in considered]
    bodies = floors[:]
    remaining = max_chars - sum(headers) - separators - sum(bodies)
    for pos, (_, item) in enumerate(considered):
        if remaining <= 0:
            break
        room = len(item.chunk.text) - bodies[pos]
        if room <= 0:
            continue
        take = min(room, remaining)
        bodies[pos] += take
        remaining -= take
    selected: list[tuple[int, str]] = []
    for (index, item), body in zip(considered, bodies, strict=True):
        if body >= len(item.chunk.text):
            text = item.chunk.text
        else:
            if body <= _MIN_TRUNCATED_CHARS:
                continue
            text = item.chunk.text[: body - 1].rstrip() + "…"
        selected.append((index, text))
    return selected


def _allocate_ranked(ordered: Sequence[RetrievedChunk], max_chars: int) -> list[tuple[int, str]]:
    selected: list[tuple[int, str]] = []
    length = 0
    for index, item in enumerate(ordered):
        if not item.chunk.text:
            continue
        separator = 2 if selected else 0
        remaining = max_chars - length
        full_size = len(format_excerpt(item)) + separator
        if full_size <= remaining:
            selected.append((index, item.chunk.text))
            length += full_size
            continue
        slots = len(ordered) - index
        share = remaining // slots
        header = len(format_excerpt(replace(item, chunk=replace(item.chunk, text="")))) + separator
        body_chars = share - header
        if body_chars <= _MIN_TRUNCATED_CHARS:
            continue
        text = item.chunk.text[: body_chars - 1].rstrip() + "…"
        truncated = replace(item, chunk=replace(item.chunk, text=text))
        selected.append((index, text))
        length += len(format_excerpt(truncated)) + separator
    return selected


def _distribute_bodies(
    ordered: Sequence[RetrievedChunk], max_chars: int
) -> tuple[list[tuple[int, RetrievedChunk]], list[int], list[int] | None]:
    considered = [(index, item) for index, item in enumerate(ordered) if item.chunk.text]
    if not considered:
        return [], [], []
    headers = [
        len(format_excerpt(replace(item, chunk=replace(item.chunk, text=""))))
        for _, item in considered
    ]
    separators = 2 * (len(considered) - 1)
    remaining = max_chars - sum(headers) - separators
    if remaining <= 0:
        return considered, headers, None
    bodies = [0] * len(considered)
    active = list(range(len(considered)))
    while active and remaining > 0:
        share = remaining // len(active)
        capped = [i for i in active if len(considered[i][1].chunk.text) <= share]
        if not capped:
            for i in active:
                bodies[i] = share
            leftover = remaining - share * len(active)
            for i in active:
                if leftover <= 0:
                    break
                room = len(considered[i][1].chunk.text) - bodies[i]
                take = min(room, leftover)
                bodies[i] += take
                leftover -= take
            break
        for i in capped:
            bodies[i] = len(considered[i][1].chunk.text)
            remaining -= bodies[i]
            active.remove(i)
    return considered, headers, bodies


def _query_window_terms(query: str) -> set[str]:
    from .graph.question import content_words

    return set(content_words(query))


def _within_budget_query(
    ordered: Sequence[RetrievedChunk], max_chars: int, query: str
) -> list[RetrievedChunk]:
    allocation = _table_dedup_allocation(
        ordered, lambda items: _allocate_query(items, max_chars, query)
    )
    return _materialize(ordered, allocation)


def _allocate_query(
    ordered: Sequence[RetrievedChunk], max_chars: int, query: str
) -> list[tuple[int, str]]:
    considered, headers, bodies = _distribute_bodies(ordered, max_chars)
    if not considered:
        return []
    if bodies is None:
        return _allocate_ranked(ordered, max_chars)
    terms = _query_window_terms(query)
    selected: list[tuple[int, str, int]] = []
    for position, ((index, item), body) in enumerate(zip(considered, bodies, strict=True)):
        if body <= 0:
            continue
        if body >= len(item.chunk.text):
            text = item.chunk.text
        else:
            if body <= _MIN_TRUNCATED_CHARS:
                continue
            text = _query_excerpt(item.chunk.text, body, terms)
        selected.append((index, text, headers[position]))
    # Keep the rendered total within the caller's bound even if a window returned fewer chars.
    clipped: list[tuple[int, str]] = []
    used = 0
    for index, text, header in selected:
        separator = 2 if clipped else 0
        size = header + len(text) + separator
        if used + size > max_chars:
            continue
        clipped.append((index, text))
        used += size
    return clipped


def _markdown_table_blocks(text: str) -> list[list[str]]:
    blocks: list[list[str]] = []
    current: list[str] = []
    for line in text.splitlines():
        if line.strip().startswith("|"):
            current.append(line)
        else:
            if len(current) >= 2:
                blocks.append(current)
            current = []
    if len(current) >= 2:
        blocks.append(current)
    return blocks


def _find_block(lines: Sequence[str], block: Sequence[str], taken: set[int]) -> int | None:
    size = len(block)
    for start in range(0, len(lines) - size + 1):
        if any(index in taken for index in range(start, start + size)):
            continue
        if all(lines[start + offset].strip() == block[offset] for offset in range(size)):
            return start
    return None


def _duplicate_table_plan(ordered: Sequence[RetrievedChunk]) -> list[tuple]:
    tables: dict[tuple[str, int], list[tuple[int, list[list[str]]]]] = {}
    texts: dict[tuple[str, int], list[int]] = {}
    for index, item in enumerate(ordered):
        key = (item.chunk.doc_id, item.chunk.page)
        if item.chunk.kind == "table":
            blocks = _markdown_table_blocks(item.chunk.text)
            if blocks:
                tables.setdefault(key, []).append((index, blocks))
        elif item.chunk.kind == "text":
            texts.setdefault(key, []).append(index)
    plan: list[tuple] = []
    for key, entries in tables.items():
        for text_index in texts.get(key, ()):
            lines = ordered[text_index].chunk.text.splitlines()
            taken: set[int] = set()
            for table_index, blocks in entries:
                for raw_block in blocks:
                    block = tuple(line.strip() for line in raw_block)
                    if len(block) < 2:
                        continue
                    start = _find_block(lines, block, taken)
                    if start is None:
                        continue
                    indices = tuple(range(start, start + len(block)))
                    taken.update(indices)
                    plan.append((text_index, table_index, indices, block))
    return plan


def _without_lines(text: str, line_indices: set[int]) -> str:
    lines = text.splitlines()
    return "\n".join(line for index, line in enumerate(lines) if index not in line_indices).strip()


def _table_dedup_allocation(
    ordered: Sequence[RetrievedChunk],
    allocate: Callable[[Sequence[RetrievedChunk]], list[tuple[int, str]]],
) -> list[tuple[int, str]]:
    plan = _duplicate_table_plan(ordered)
    if not plan:
        return allocate(ordered)
    original_texts = [item.chunk.text for item in ordered]
    stripped = [set(pair[2]) for pair in plan]
    limit = 2 + sum(len(pair[2]) for pair in plan)
    for _ in range(limit):
        by_text: dict[int, set[int]] = {}
        for pair, removed_lines in zip(plan, stripped, strict=True):
            if removed_lines:
                by_text.setdefault(pair[0], set()).update(removed_lines)
        trial = list(ordered)
        for text_index, line_indices in by_text.items():
            item = ordered[text_index]
            trial[text_index] = replace(
                item,
                chunk=replace(
                    item.chunk, text=_without_lines(original_texts[text_index], line_indices)
                ),
            )
        allocation = allocate(trial)
        delivered = dict(allocation)
        updated: list[set[int]] = []
        for pair, current in zip(plan, stripped, strict=True):
            _text_index, table_index, line_indices, block = pair
            counts: dict[str, int] = {}
            for line in delivered.get(table_index, "").splitlines():
                key = line.strip()
                if key:
                    counts[key] = counts.get(key, 0) + 1
            chosen: set[int] = set()
            for line_index, needle in zip(line_indices, block, strict=True):
                if line_index in current and counts.get(needle, 0) > 0:
                    chosen.add(line_index)
                    counts[needle] -= 1
            updated.append(chosen)
        if updated == stripped:
            return allocation
        stripped = updated
    return allocate(ordered)


def _query_excerpt(text: str, budget: int, terms: set[str]) -> str:
    """A bounded excerpt keeping labels/headers and the best query-matching window of a page."""
    if len(text) <= budget:
        return text
    if budget <= 0:
        return ""
    lines = text.splitlines()
    if not lines:
        return text[: max(0, budget - 1)].rstrip() + "…"
    layout = _table_header_layout(lines)
    if layout is not None:
        caption_idx, header_idx = layout
        required_len = len("\n".join(lines[i] for i in header_idx))
        if required_len <= budget:
            return _query_table_excerpt(lines, budget, terms, caption_idx, header_idx)
    header_idx, table = _excerpt_header(lines, budget)
    header_cap = min(budget // 2, budget - 40) if table else min(budget // 3, min(budget - 20, 160))
    header = _render_header(lines, header_idx, max(0, header_cap)) if header_idx else ""
    if header:
        head = header + "\n…\n"
        room = budget - len(head)
    else:
        head = ""
        room = budget
    if room <= 20:
        return text[: max(0, budget - 1)].rstrip() + "…"
    body_lines = [line for i, line in enumerate(lines) if i not in set(header_idx)]
    if table:
        return _table_excerpt(body_lines, head, room, terms, budget)
    return _sliding_excerpt(body_lines, head, room, terms, budget)


def _table_header_layout(lines: list[str]) -> tuple[list[int], list[int]] | None:
    first = next((i for i, line in enumerate(lines) if line.strip()), None)
    if first is None:
        return None
    for i in range(first, min(len(lines), first + 5)):
        if (
            lines[i].strip().startswith("|")
            and i + 1 < len(lines)
            and _TABLE_SEPARATOR.match(lines[i + 1])
        ):
            caption = [first] if i != first else []
            return caption, [i, i + 1]
    return None


def _query_table_excerpt(
    lines: list[str], budget: int, terms: set[str], caption_idx: list[int], header_idx: list[int]
) -> str:
    caption_idx = [i for i in caption_idx if i not in header_idx and lines[i].strip()]
    header_row, separator = header_idx
    separator_len = len(lines[separator])
    candidates = []
    for include_caption, include_separator in (
        (True, True),
        (True, False),
        (False, True),
        (False, False),
    ):
        priority = len(candidates)
        chosen_indices = list(caption_idx) if include_caption else []
        chosen_indices.append(header_row)
        if include_separator:
            chosen_indices.append(separator)
        chosen_header = "\n".join(lines[i] for i in chosen_indices)
        head = chosen_header + "\n…\n"
        room = budget - len(head)
        if room <= 0:
            continue
        excluded = {header_row, separator}
        if include_caption:
            excluded.update(caption_idx)
        body_lines = [line for i, line in enumerate(lines) if i not in excluded]
        chosen, _ = _table_choice(body_lines, room, terms)
        relevant = sum(1 for i in chosen if _tokens(body_lines[i]) & terms)
        small_separator = include_separator and separator_len <= max(40, budget // 4)
        candidates.append(
            (
                int(relevant > 0),
                int(bool(chosen)),
                int(small_separator),
                relevant,
                len(chosen),
                priority,
                int(include_separator),
                body_lines,
                head,
                room,
            )
        )
    if not candidates:
        return "\n".join(lines[i] for i in header_idx)[:budget]

    def rank(candidate: tuple) -> tuple:
        has_relevant, has_rows, small_separator, relevant, rows, priority = candidate[:6]
        if small_separator:
            return (has_relevant, has_rows, 1, -priority, relevant, rows)
        return (has_relevant, has_rows, 0, relevant, rows, -priority)

    best = max(candidates, key=rank)
    if not best[6]:
        separator_candidates = [candidate for candidate in candidates if candidate[6]]
        if separator_candidates:
            best_separator = max(separator_candidates, key=rank)
            if best_separator[1] and best_separator[3] >= best[3]:
                best = best_separator
    return _table_excerpt(best[7], best[8], best[9], terms, budget)


def _excerpt_header(lines: list[str], budget: int) -> tuple[list[int], bool]:
    first = next((i for i, line in enumerate(lines) if line.strip()), None)
    if first is None:
        return [], False
    candidates = [first]
    table = False
    for i in range(first, min(len(lines), first + 5)):
        if (
            lines[i].strip().startswith("|")
            and i + 1 < len(lines)
            and _TABLE_SEPARATOR.match(lines[i + 1])
        ):
            candidates = [first]
            if i != first:
                candidates.append(i)
            candidates.append(i + 1)
            table = True
            break
    if not table and lines[first].lstrip().startswith("#"):
        j = first + 1
        while j < len(lines) and j < first + 3 and lines[j].lstrip().startswith("#"):
            candidates.append(j)
            j += 1
    limit = min(budget // 2, budget - 40) if table else min(budget // 3, min(budget - 20, 160))
    limit = max(limit, 0)
    chosen: list[int] = []
    total = 0
    for i in candidates:
        if i in chosen:
            continue
        cost = len(lines[i]) + (1 if chosen else 0)
        if total + cost <= limit:
            chosen.append(i)
            total += cost
        elif not chosen:
            chosen.append(i)
            break
    return chosen, table


def _render_header(lines: list[str], indices: Sequence[int], cap: int) -> str:
    parts: list[str] = []
    total = 0
    for i in indices:
        room = cap - total - (1 if parts else 0)
        if room <= 1:
            break
        line = lines[i]
        if len(line) > room:
            line = line[: max(1, room - 1)].rstrip() + "…"
        parts.append(line)
        total += len(line) + (1 if len(parts) > 1 else 0)
    return "\n".join(parts)


def _table_choice(
    lines: list[str], room: int, terms: set[str]
) -> tuple[list[int], list[tuple[int, int]]]:
    scores = [(len(_tokens(line) & terms), i) for i, line in enumerate(lines) if line]
    scored = sorted(
        (item for item in scores if item[0]),
        key=lambda item: (-item[0], item[1]),
    )
    chosen: list[int] = []
    used = 0
    for _score, i in scored:
        line = lines[i]
        if len(line) > room:
            continue
        cost = len(line) + (3 if chosen else 0)
        if used + cost <= room:
            chosen.append(i)
            used += cost
    for i, line in enumerate(lines):
        if i in chosen or len(line) > room:
            continue
        cost = len(line) + (3 if chosen else 0)
        if used + cost <= room:
            chosen.append(i)
            used += cost
    return chosen, scored


def _table_excerpt(lines: list[str], head: str, room: int, terms: set[str], budget: int) -> str:
    chosen, scored = _table_choice(lines, room, terms)
    if not chosen:
        source = lines[scored[0][1]] if scored else lines[0]
        piece = source[: max(1, room - 1)].rstrip() + "…"
        return (head + piece)[:budget]
    chosen.sort()
    parts: list[str] = []
    previous = None
    for i in chosen:
        if previous is not None:
            parts.append("\n" if i == previous + 1 else "\n…\n")
        parts.append(lines[i])
        previous = i
    return (head + "".join(parts))[:budget]


def _sliding_excerpt(lines: list[str], head: str, room: int, terms: set[str], budget: int) -> str:
    body = "\n".join(lines)
    if not body:
        return (head or budget * " ")[:budget].rstrip()
    folded = body.casefold()
    positions: list[int] = []
    for term in sorted(terms):
        for match in re.finditer(rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])", folded):
            positions.append(match.start())
    if not positions:
        piece = body[:room]
    else:
        positions.sort()
        best = body[:room]
        best_score: tuple[int, int, int] | None = None
        for pos in positions:
            center = max(0, pos - room // 2)
            newline = body.rfind("\n", max(0, center - 40), center + 1)
            starts = [center]
            if newline != -1:
                starts.append(newline + 1)
            starts.append(min(max(0, pos - room + 20), max(0, len(body) - room)))
            for start in starts:
                start = max(0, min(start, max(0, len(body) - room)))
                window = body[start : start + room]
                score = (
                    len(_tokens(window) & terms),
                    -abs(start - center),
                    -start,
                )
                if best_score is None or score > best_score:
                    best_score = score
                    best = window
        piece = best
    out = head + piece
    if len(out) < budget and len(body) > len(piece):
        out = out.rstrip() + "…"
    return out[:budget]


def _tokens(text: str) -> set[str]:
    return set(_WORD_TOKEN.findall(text.casefold()))


_within_budget = within_budget
