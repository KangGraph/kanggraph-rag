"""The two entry points: ``index_pdf`` (parse, chunk, embed, cache) and ``ask``.

The CLI, the eval harness and a later HTTP wrapper call only these.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from .answering.citations import is_not_answerable, parse_citations
from .answering.prompt import build_messages, format_excerpt
from .config import Config, ConfigError
from .indexing.chunking import merge_chunks
from .indexing.embedder import load_embedder
from .indexing.store import index_dir, index_key, load_index, save_index
from .llm import LLMClient, OpenAICompatibleClient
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
) -> AskResult:
    """Answer ``question`` from ``index``, citing chunks and pages that were in the context.

    ``index`` is needed only when ``ask`` builds the retriever itself: Configuration C ranks the
    graph and supplies its own retriever, so it passes ``None``. ``images`` are the crops of
    excerpts in the final context, as ``(chunk_id, data, media type)``; the crops of an excerpt the
    character budget dropped never reach the model.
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
    retrieved = retriever.retrieve(question, question_id=question_id)
    # None keeps the legacy callers unbounded; Configuration B passes its configured budget.
    if max_context_chars is not None:
        retrieved = _within_budget(retrieved, max_context_chars)
    # A crop whose excerpt the budget dropped is not part of the context either.
    context_chunks = {item.chunk.id for item in retrieved}
    context_images = [image for image in images or () if image[0] in context_chunks]

    if not retrieved:
        # Nothing to ground an answer on, for example a scanned PDF with OCR off. Do not call the
        # model: it would answer from its own knowledge.
        return AskResult(
            question=question,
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

    llm = llm or OpenAICompatibleClient(config.llm, tracker)
    messages = build_messages(question, retrieved, images=context_images)
    # The answer call shares the paid paths' bounded retry: run 08 lost 20 of 200 questions to a
    # single transient provider error each, and every attempt is its own tracked call.
    response = retry_run(
        lambda attempt: llm.complete(
            messages, purpose="answer", question_id=question_id, attempt=attempt
        )
    )
    answer = response.text.strip()
    if is_not_answerable(answer):
        answer, cited_ids, cited_pages = NOT_ANSWERABLE, [], []
    else:
        context_pages = {r.chunk.id: r.chunk.page for r in retrieved}
        cited_ids, cited_pages = parse_citations(answer, context_pages)

    return AskResult(
        question=question,
        answer=answer,
        cited_chunk_ids=cited_ids,
        cited_pages=cited_pages,
        retrieved=retrieved,
        retrieved_pages=ranked_pages(retrieved),
        model_id=response.model_id,
        run_log_path=str(tracker.path),
        question_id=question_id,
    )


def _within_budget(retrieved: list[RetrievedChunk], max_chars: int) -> list[RetrievedChunk]:
    """Whole excerpts in rank order until the next formatted excerpt would exceed the budget."""
    selected, length = [], 0
    for item in sorted(retrieved, key=lambda item: item.rank):
        size = len(format_excerpt(item)) + (2 if selected else 0)
        if length + size > max_chars:
            break
        selected.append(item)
        length += size
    return selected
