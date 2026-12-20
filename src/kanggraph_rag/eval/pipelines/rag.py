"""Evaluation adapter for the shared index_pdf/ask Python API (no backend server)."""

import inspect
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import kanggraph_rag
from kanggraph_rag import pipeline
from kanggraph_rag.answering import prompt
from kanggraph_rag.config import PathsConfig, load_config
from kanggraph_rag.eval.io import digest, file_hash, inside, plugin
from kanggraph_rag.eval.pipelines.protocol import StageError
from kanggraph_rag.eval.pipelines.rag_tracker import JournalTracker
from kanggraph_rag.eval.provider_cost import cost_policy
from kanggraph_rag.eval.schemas import Page, PipelineResult
from kanggraph_rag.indexing.embedder import load_embedder
from kanggraph_rag.indexing.store import index_dir, index_key, load_index
from kanggraph_rag.llm import OpenAICompatibleClient
from kanggraph_rag.parsing.docling_parser import parser_signature
from kanggraph_rag.retrieval.vector import VectorRetriever


class ContextRetriever:
    """Apply the same chunk and formatted-excerpt budget to every retrieval strategy."""

    def __init__(self, delegate, top_k, max_chars, doc_id=None, page_count=None):
        self.delegate, self.top_k, self.max_chars = delegate, top_k, max_chars
        self.doc_id, self.page_count = doc_id, page_count
        self.trace: dict[str, Any] = {}
        self.delivery: dict[str, Any] = {}

    def retrieve(self, question, *, question_id=None):
        returned = sorted(
            self.delegate.retrieve(question, question_id=question_id),
            key=lambda item: item.rank,
        )
        candidates = returned[: self.top_k]
        for item in candidates:
            if self.doc_id is not None and (
                item.chunk.doc_id != self.doc_id or not 1 <= item.chunk.page <= self.page_count
            ):
                raise ValueError("retriever returned a chunk outside the allowed PDF/pages")
        selected = pipeline.within_budget(candidates, self.max_chars)
        self.delivery = pipeline.context_delivery_trace(
            candidates, selected, max_context_chars=self.max_chars
        )
        delegate_trace = getattr(self.delegate, "trace", None)
        self.trace = {
            "method": "context_retriever",
            "top_k": self.top_k,
            "returned_count": len(returned),
            "pre_top_k_count": len(candidates),
            "candidates": [
                {
                    "chunk_id": item.chunk.id,
                    "page": item.chunk.page,
                    "kind": item.chunk.kind,
                    "rank": item.rank,
                    "score": float(item.score),
                    "selected_by_top_k": index < self.top_k,
                }
                for index, item in enumerate(returned[:64])
            ],
            "truncated": len(returned) > 64,
            "delegate_trace": dict(delegate_trace) if isinstance(delegate_trace, dict) else None,
        }
        return selected


def latest_stage_meta(records, name: str, start: int = 0):
    found = None
    for event in records[start:]:
        if event.get("type") == "stage" and event.get("name") == name:
            found = event.get("meta")
    return found


class RagPipeline:
    mode = "live"
    supports_retrieval = True

    def __init__(self, options, root):
        allowed = {
            "rag_config_path",
            "context_max_chars",
            "retriever_factory",
            "retriever_options",
            "reported_cost_policy",
        }
        if set(options) - allowed:
            raise ValueError("unknown Python pipeline adapter option")
        self.root = root
        self.reported_cost_policy = cost_policy(options.get("reported_cost_policy", "unknown"))
        self.config_path = inside(root, options["rag_config_path"])
        raw = load_config(self.config_path)
        if type(raw.retrieval.top_k) is not int or raw.retrieval.top_k <= 0:
            raise ValueError("retrieval.top_k must be a positive chunk count")
        self.context_max_chars = options.get("context_max_chars", 12000)
        if type(self.context_max_chars) is not int or self.context_max_chars <= 0:
            raise ValueError("context_max_chars must be a positive integer")
        self.config = replace(
            raw,
            paths=PathsConfig(
                cache_dir=str(inside(root, raw.paths.cache_dir)),
                runs_dir=str(inside(root, raw.paths.runs_dir)),
            ),
        )
        self.factory_path = options.get("retriever_factory")
        self.factory = plugin(self.factory_path) if self.factory_path else None
        self.retriever_options = options.get("retriever_options", {})
        if self.retriever_options and not self.factory:
            raise ValueError("retriever_options requires retriever_factory")
        self.indexes = {}
        self.retrievers = {}
        self.llm = None
        self.embedder = None
        self._tracker: JournalTracker | None = None

    @property
    def tracker(self) -> JournalTracker:
        if self._tracker is None:
            raise RuntimeError("bind_tracker must be called before preparing or answering")
        return self._tracker

    def describe(self):
        settings = asdict(self.config)
        settings.pop("paths")
        settings.pop("worker")
        package = Path(kanggraph_rag.__file__).parent
        sources = {p.relative_to(package).as_posix(): file_hash(p) for p in package.rglob("*.py")}
        lock = package.parents[1] / "uv.lock"
        if lock.is_file():
            sources["uv.lock"] = file_hash(lock)
        if self.factory:
            sources[self.factory_path] = file_hash(Path(inspect.getfile(self.factory)))
        common = {
            "llm": settings["llm"],
            "embedding": settings["embedding"],
            "parser": settings["parser"],
            "chunking": settings["chunking"],
            "caption_model": None,  # The current pipeline does not caption figures.
            "prompt_sha256": file_hash(Path(prompt.__file__)),
            "context_max_chars": self.context_max_chars,
            "retrieval_top_k_chunks": self.config.retrieval.top_k,
        }
        return {
            "settings": settings,
            "implementation_hash": digest(sources),
            "comparison_settings": common,
            "retriever_factory": self.factory_path,
            "recall_k_unit": "unique_retrieved_pages_after_context_budget",
            "reported_cost_policy": self.reported_cost_policy,
        }

    def bind_tracker(self, journal, *, run_id, strategy, manifest_hash=None):
        if strategy != "vector" and not self.factory:
            raise ValueError("non-vector strategy requires a retriever_factory; no fallback")
        self._tracker = JournalTracker(journal, run_id, self.config, self.reported_cost_policy)

    def _check_index(self, document, index):
        if index.doc_id != document.sha256[:12] or index.num_pages != document.page_count:
            raise ValueError(
                f"index identity/page count differs from manifest: {document.document_id}"
            )

    def prepare(self, documents):
        start = len(self.tracker.usage)
        try:
            with self.tracker.scope("preparation"):
                for document in documents:
                    index = pipeline.index_pdf(
                        inside(self.root, document.pdf_path), self.config, tracker=self.tracker
                    )
                    self._check_index(document, index)
                    self.indexes[document.document_id] = index
        except Exception as error:
            raise StageError(str(error), usage=self.tracker.usage[start:]) from error
        return self.tracker.usage[start:]

    def restore(self, documents):
        """Reopen prepared indexes on resume; never silently repeat paid preparation."""
        for document in documents:
            key = index_key(
                document.sha256,
                parser_signature(self.config.parser),
                self.config.chunking,
                self.config.embedding,
                self.config.retrieval,
            )
            index = load_index(index_dir(self.config.paths.cache_dir, key))
            if index is None:
                raise ValueError(
                    "prepared index missing on resume; restore cache or start a new run"
                )
            self._check_index(document, index)
            self.indexes[document.document_id] = index

    def _retriever(self, document_id, index):
        if document_id not in self.retrievers:
            if self.factory:
                delegate = self.factory(
                    index=index,
                    config=self.config,
                    tracker=self.tracker,
                    options=self.retriever_options,
                )
            else:
                if self.embedder is None:
                    self.embedder = load_embedder(self.config.embedding, self.tracker)
                if self.config.retrieval.backend == "numpy":
                    cls = VectorRetriever
                elif self.config.retrieval.backend == "llamaindex":
                    from kanggraph_rag.retrieval.llamaindex import LlamaIndexVectorRetriever

                    cls = LlamaIndexVectorRetriever
                else:
                    raise ValueError("unsupported vector retrieval backend")
                delegate = cls(index, self.embedder, self.tracker, self.config.retrieval.top_k)
            self.retrievers[document_id] = ContextRetriever(
                delegate,
                self.config.retrieval.top_k,
                self.context_max_chars,
                index.doc_id,
                index.num_pages,
            )
        return self.retrievers[document_id]

    def answer(self, request):
        if len(request.documents) != 1:
            raise ValueError("the current Python pipeline accepts one PDF per question")
        document = request.documents[0]
        if document.document_id not in self.indexes:
            raise ValueError("document was not prepared/restored")
        index = self.indexes[document.document_id]
        usage_start, event_start = len(self.tracker.usage), len(self.tracker.records)
        try:
            with self.tracker.scope("question", request.sample_id):
                retriever = self._retriever(document.document_id, index)
                if self.llm is None:
                    self.llm = OpenAICompatibleClient(self.config.llm, self.tracker)
                result = pipeline.ask(
                    index,
                    request.question,
                    config=self.config,
                    tracker=self.tracker,
                    retriever=retriever,
                    llm=self.llm,
                    question_id=request.sample_id,
                )
                delivery = getattr(retriever, "delivery", None) or latest_stage_meta(
                    self.tracker.records, "context_delivery", event_start
                )
                retrieval_trace = getattr(retriever, "trace", None)
                for item in result.retrieved:
                    if item.chunk.doc_id != index.doc_id:
                        raise ValueError("retriever returned a chunk from a different PDF")
        except Exception as error:
            raise StageError(str(error), usage=self.tracker.usage[usage_start:]) from error
        timings = {}
        for event in self.tracker.records[event_start:]:
            name = event.get("name", event["type"])
            timings[name] = timings.get(name, 0) + event.get("latency_s", 0) * 1000
        return PipelineResult(
            response_text=result.answer,
            retrieved_pages=[
                Page(document_id=document.document_id, page_number=page)
                for page in result.retrieved_pages
            ],
            citations=[
                Page(document_id=document.document_id, page_number=page)
                for page in result.cited_pages
            ],
            usage=self.tracker.usage[usage_start:],
            timings_ms=timings,
            metadata={
                "model_id": result.model_id,
                "cited_chunk_ids": result.cited_chunk_ids,
                "retrieved_chunks": [
                    {"id": r.chunk.id, "page": r.chunk.page, "rank": r.rank, "score": r.score}
                    for r in result.retrieved
                ],
                "retrieved_page_count": len(result.retrieved_pages),
                "top_k_chunks": self.config.retrieval.top_k,
                "context_max_chars": self.context_max_chars,
                "retrieval_trace": retrieval_trace,
                "context_delivery": delivery,
                "answer_context_image_ids": (delivery or {})
                .get("images", {})
                .get("attached_chunk_ids", []),
            },
        )
