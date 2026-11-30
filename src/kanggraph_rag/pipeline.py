"""The two entry points: ``index_pdf`` (parse, chunk, embed, cache) and ``ask``.

The CLI, the eval harness and a later HTTP wrapper call only these.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .answering.citations import is_not_answerable, parse_citations
from .answering.prompt import build_messages
from .config import Config
from .indexing.chunking import merge_chunks
from .indexing.embedder import load_embedder
from .indexing.store import index_dir, index_key, load_index, save_index
from .llm import LLMClient, OpenAICompatibleClient
from .parsing.docling_parser import parse_pdf, parser_signature, pdf_sha256
from .retrieval.base import Retriever
from .retrieval.vector import VectorRetriever
from .tracker import Tracker
from .types import NOT_ANSWERABLE, AskResult, DocIndex, Embedder, ranked_pages


def index_pdf(
    pdf_path: str | Path,
    config: Config,
    *,
    tracker: Tracker,
    embedder: Embedder | None = None,
    converter: object | None = None,
) -> DocIndex:
    """Parse, chunk and embed ``pdf_path``. A cached index is reused if nothing relevant changed."""
    pdf_path = Path(pdf_path)
    sha256 = pdf_sha256(pdf_path)
    key = index_key(sha256, parser_signature(config.parser), config.chunking, config.embedding)
    directory = index_dir(config.paths.cache_dir, key)

    with tracker.stage("index_cache_lookup", file=pdf_path.name) as meta:
        cached = load_index(directory)
        meta["hit"] = cached is not None
    if cached is not None:
        return cached

    parsed = parse_pdf(
        pdf_path,
        config.parser,
        tracker=tracker,
        cache_dir=config.paths.cache_dir,
        converter=converter,
    )
    # Figures keep their bbox in the parse result but have no text to embed or cite yet (KAN-25).
    indexable = [c for c in parsed.chunks if c.text]
    chunks = merge_chunks(indexable, config.chunking.max_chars)
    embedder = embedder or load_embedder(config.embedding, tracker)
    with tracker.stage("embed", model=embedder.model_name, chunks=len(chunks)) as meta:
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
    return index


def ask(
    index: DocIndex,
    question: str,
    *,
    config: Config,
    tracker: Tracker,
    retriever: Retriever | None = None,
    llm: LLMClient | None = None,
    embedder: Embedder | None = None,
    question_id: str | None = None,
) -> AskResult:
    """Answer ``question`` from ``index``, citing chunks and pages that were in the context."""
    if retriever is None:
        retriever = VectorRetriever(
            index,
            embedder or load_embedder(config.embedding, tracker),
            tracker,
            config.retrieval.top_k,
        )
    retrieved = retriever.retrieve(question, question_id=question_id)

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
    response = llm.complete(
        build_messages(question, retrieved), purpose="answer", question_id=question_id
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
