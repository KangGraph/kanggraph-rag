"""Private HTTP API consumed by kanggraph-be, separate from the public chat API."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import os
import re
import resource
import tempfile
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, HTTPException, Security
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.responses import JSONResponse, Response, StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from .config import (
    MAX_WORKER_CONCURRENT_INDEXES,
    MAX_WORKER_PAGES,
    MAX_WORKER_PARSE_TIMEOUT_S,
    MAX_WORKER_PDF_BYTES,
    Config,
    ConfigError,
    PathsConfig,
    load_config,
)
from .indexing.store import load_index
from .object_storage import (
    ObjectNotFound,
    ObjectStore,
    ObjectStoreError,
    ObjectTooLarge,
    S3ObjectStore,
)
from .parsing.docling_parser import parser_signature
from .pipeline import ask, index_pdf
from .tracker import Tracker
from .worker_artifacts import get_chunk_crop, load_index_directory, store_index, store_page_crops

SERVICE_TOKEN_ENV = "RAG_SERVICE_TOKEN"
SOURCE_FILENAME = "source.pdf"
_STATUS_KEY = "worker-status.json"
_PREFIX = re.compile(
    r"^rag/([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})/"
    r"([0-9a-f]{64})/([0-9a-f]{64})/"
    r"([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})$"
)
_STARTED_AT = time.monotonic()
_GATES: dict[int, threading.BoundedSemaphore] = {}
_GATE_LOCK = threading.Lock()
_SAFE_INDEX_STAGES = {"parse", "embed"}
logger = logging.getLogger(__name__)

bearer = HTTPBearer(auto_error=False, scheme_name="BearerAuth")
app = FastAPI(
    title="KangGraph RAG Worker",
    version="1.0.0",
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)


class IndexRequest(BaseModel):
    object_prefix: str
    max_pages: int = Field(gt=0)


class AskRequest(BaseModel):
    object_prefix: str
    question: str = Field(min_length=1, max_length=20_000)


class Citation(BaseModel):
    chunk_id: str
    page: int


class AskResponse(BaseModel):
    answer: str
    citations: list[Citation]


class ConfigResponse(BaseModel):
    fingerprint: str


class WorkerMetrics(BaseModel):
    uptime_s: float
    current_rss_mb: float | None
    peak_rss_mb: float | None


class IndexEvent(BaseModel):
    status: Literal["indexing", "ready", "failed"]
    stage: str
    page: int | None = None
    total_pages: int | None = None
    error: str | None = None


class WorkerFailure(Exception):
    def __init__(self, public_message: str) -> None:
        super().__init__(public_message)
        self.public_message = public_message


def require_service_token(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Security(bearer)],
) -> None:
    expected = os.environ.get(SERVICE_TOKEN_ENV)
    if not expected:
        raise HTTPException(status_code=503, detail="Worker authentication is not configured")
    if credentials is None or not hmac.compare_digest(credentials.credentials, expected):
        raise HTTPException(
            status_code=401,
            detail="Not authenticated",
            headers={"WWW-Authenticate": "Bearer"},
        )


def get_runtime() -> Config:
    try:
        config = load_config(os.environ.get("KANGGRAPH_RAG_CONFIG"))
    except (ConfigError, OSError):
        raise HTTPException(status_code=503, detail="Worker configuration is unavailable") from None
    if (
        config.worker.max_pdf_bytes <= 0
        or config.worker.max_pdf_bytes > MAX_WORKER_PDF_BYTES
        or config.worker.max_pages <= 0
        or config.worker.max_pages > MAX_WORKER_PAGES
        or config.worker.max_concurrent_indexes != MAX_WORKER_CONCURRENT_INDEXES
        or config.parser.timeout_s <= 0
        or config.parser.timeout_s > MAX_WORKER_PARSE_TIMEOUT_S
        or config.worker.heartbeat_interval_s <= 0
    ):
        raise HTTPException(status_code=503, detail="Worker configuration is invalid")
    return config


def get_object_store() -> ObjectStore:
    try:
        return S3ObjectStore.from_env()
    except ConfigError:
        raise HTTPException(
            status_code=503, detail="Private object storage is unavailable"
        ) from None


def config_fingerprint(config: Config) -> str:
    settings = {
        "parser": parser_signature(config.parser),
        "publishing_tier": config.parser.tier,
        "parser_version": config.parser.version,
        "chunk_chars": config.chunking.max_chars,
        "embedding_provider": config.embedding.provider,
        "embedding_model": config.embedding.model,
        "embedding_version": config.embedding.version,
        "embedding_base_url": config.embedding.base_url,
        "embedding_max_seq_length": config.embedding.max_seq_length,
        "retrieval_backend": config.retrieval.backend,
    }
    value = json.dumps(settings, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(value.encode()).hexdigest()


def validate_object_prefix(value: str, config: Config) -> str:
    match = _PREFIX.fullmatch(value)
    if match is None:
        raise HTTPException(status_code=422, detail="object_prefix is invalid")
    if not hmac.compare_digest(match.group(3), config_fingerprint(config)):
        raise HTTPException(status_code=409, detail="Document index configuration is stale")
    return value


@app.middleware("http")
async def private_no_store(request, call_next):
    response = await call_next(request)
    if request.url.path.startswith(("/v1/", "/docs", "/openapi.json")):
        response.headers["Cache-Control"] = "private, no-store"
    return response


@app.exception_handler(Exception)
async def safe_unexpected_error(_request, _exc):
    return JSONResponse(status_code=500, content={"detail": "Worker request failed"})


@app.get("/healthz", tags=["health"])
def healthz() -> dict[str, bool]:
    return {"ok": True}


@app.get(
    "/v1/config",
    response_model=ConfigResponse,
    tags=["worker"],
    dependencies=[Depends(require_service_token)],
)
def read_config(config: Annotated[Config, Depends(get_runtime)]) -> ConfigResponse:
    return ConfigResponse(fingerprint=config_fingerprint(config))


@app.get(
    "/v1/metrics",
    response_model=WorkerMetrics,
    tags=["worker"],
    dependencies=[Depends(require_service_token)],
)
def read_metrics() -> WorkerMetrics:
    try:
        pages = int(Path("/proc/self/statm").read_text(encoding="ascii").split()[1])
        current = round(pages * os.sysconf("SC_PAGE_SIZE") / (1024 * 1024), 1)
    except (OSError, ValueError, IndexError):
        current = None
    try:
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak_mb = round(peak if os.name == "nt" else peak / 1024, 1)
    except (OSError, ValueError):
        peak_mb = None
    return WorkerMetrics(
        uptime_s=round(time.monotonic() - _STARTED_AT, 3),
        current_rss_mb=current,
        peak_rss_mb=peak_mb,
    )


@app.post(
    "/v1/index",
    tags=["worker"],
    dependencies=[Depends(require_service_token)],
    response_class=StreamingResponse,
    responses={
        200: {"content": {"application/x-ndjson": {"schema": IndexEvent.model_json_schema()}}},
        409: {"description": "The supplied fingerprint is stale"},
        413: {"description": "The PDF exceeds the configured byte limit"},
    },
)
async def index_document(
    request: IndexRequest,
    config: Annotated[Config, Depends(get_runtime)],
    store: Annotated[ObjectStore, Depends(get_object_store)],
) -> StreamingResponse:
    object_prefix = validate_object_prefix(request.object_prefix, config)
    if request.max_pages > config.worker.max_pages:
        raise HTTPException(
            status_code=422, detail="max_pages exceeds the configured service limit"
        )
    source_key = f"{object_prefix}/{SOURCE_FILENAME}"
    try:
        if store.size(source_key) > config.worker.max_pdf_bytes:
            raise HTTPException(
                status_code=413, detail="PDF exceeds the configured file-size limit"
            )
    except ObjectNotFound:
        raise HTTPException(status_code=404, detail="Source PDF was not found") from None
    except ObjectStoreError:
        raise HTTPException(
            status_code=503, detail="Private object storage is unavailable"
        ) from None

    async def events():
        stage, page, total_pages = "parse", None, None
        yield _event("indexing", "parse")
        try:
            await asyncio.to_thread(
                _write_status, store, object_prefix, "indexing", stage, None, None
            )
        except Exception:
            yield _event("failed", stage, error="Indexing could not start. Retry later.")
            return

        loop = asyncio.get_running_loop()
        updates: asyncio.Queue[tuple[str, int | None, int | None]] = asyncio.Queue()

        def progress(next_stage: str, next_page: int | None, next_total: int | None) -> None:
            loop.call_soon_threadsafe(updates.put_nowait, (next_stage, next_page, next_total))

        semaphore = _index_gate(config.worker.max_concurrent_indexes)
        task = asyncio.create_task(
            asyncio.to_thread(
                _run_index,
                store,
                object_prefix,
                request.max_pages,
                config,
                progress,
                semaphore,
            )
        )
        while not task.done() or not updates.empty():
            try:
                stage, page, total_pages = await asyncio.wait_for(
                    updates.get(), timeout=config.worker.heartbeat_interval_s
                )
            except TimeoutError:
                if task.done():
                    break
                yield _event("indexing", stage, page, total_pages)
            else:
                yield _event("indexing", stage, page, total_pages)
        try:
            total_pages = await task
        except WorkerFailure as exc:
            try:
                await asyncio.to_thread(
                    _write_status, store, object_prefix, "failed", stage, page, total_pages
                )
            except Exception:
                pass
            yield _event("failed", stage, page, total_pages, exc.public_message)
            return
        except Exception:
            try:
                await asyncio.to_thread(
                    _write_status, store, object_prefix, "failed", stage, page, total_pages
                )
            except Exception:
                pass
            yield _event("failed", stage, page, total_pages, "Indexing failed. Retry later.")
            return

        yield _event("ready", "ready", total_pages, total_pages)

    return StreamingResponse(
        events(),
        media_type="application/x-ndjson",
        headers={"X-Content-Type-Options": "nosniff"},
    )


@app.post(
    "/v1/ask",
    response_model=AskResponse,
    tags=["worker"],
    dependencies=[Depends(require_service_token)],
)
def ask_document(
    request: AskRequest,
    config: Annotated[Config, Depends(get_runtime)],
    store: Annotated[ObjectStore, Depends(get_object_store)],
) -> AskResponse:
    object_prefix = validate_object_prefix(request.object_prefix, config)
    _require_ready(store, object_prefix, config)
    with tempfile.TemporaryDirectory(prefix="kanggraph-rag-ask-") as temporary:
        root = Path(temporary)
        index_dir = load_index_directory(store, object_prefix, root / "index")
        index = load_index(index_dir) if index_dir is not None else None
        if index is None:
            raise HTTPException(status_code=409, detail="Document index is not ready")
        run_config = replace(config, paths=PathsConfig(str(root / "cache"), str(root / "runs")))
        with Tracker.create(
            run_config.paths.runs_dir,
            pricing=run_config.llm.pricing,
            label="worker-ask",
            embedding_pricing=run_config.embedding.pricing,
        ) as tracker:
            try:
                result = ask(index, request.question, config=run_config, tracker=tracker)
            except ConfigError:
                raise HTTPException(
                    status_code=503, detail="Answer provider is unavailable"
                ) from None
            except Exception:
                raise HTTPException(
                    status_code=502, detail="Question could not be answered"
                ) from None
    chunks = {chunk.id: chunk for chunk in index.chunks}
    citations = [
        Citation(chunk_id=chunk_id, page=chunks[chunk_id].page)
        for chunk_id in result.cited_chunk_ids
        if chunk_id in chunks
    ]
    return AskResponse(answer=result.answer, citations=citations)


class CropRequest(BaseModel):
    object_prefix: str
    chunk_id: str = Field(pattern=r"^[0-9a-f]{12}-p[1-9][0-9]*-[0-9]+$")


@app.post(
    "/v1/crop",
    tags=["worker"],
    dependencies=[Depends(require_service_token)],
    response_class=Response,
    responses={
        200: {"content": {"image/png": {}}},
        404: {"description": "The citation crop was not found"},
    },
)
def read_crop(
    request: CropRequest,
    config: Annotated[Config, Depends(get_runtime)],
    store: Annotated[ObjectStore, Depends(get_object_store)],
) -> Response:
    object_prefix = validate_object_prefix(request.object_prefix, config)
    _require_ready(store, object_prefix, config)
    with tempfile.TemporaryDirectory(prefix="kanggraph-rag-crop-") as temporary:
        directory = load_index_directory(store, object_prefix, Path(temporary) / "index")
        index = load_index(directory) if directory is not None else None
        if index is None:
            raise HTTPException(status_code=404, detail="Citation crop was not found")
        try:
            image = get_chunk_crop(store, object_prefix, index, request.chunk_id)
        except ObjectNotFound:
            raise HTTPException(status_code=404, detail="Citation crop was not found") from None
    return Response(image, media_type="image/png", headers={"X-Content-Type-Options": "nosniff"})


@app.get("/docs", include_in_schema=False, dependencies=[Depends(require_service_token)])
def protected_docs():
    return get_swagger_ui_html(openapi_url="/openapi.json", title=app.title)


@app.get("/openapi.json", include_in_schema=False, dependencies=[Depends(require_service_token)])
def protected_openapi():
    return JSONResponse(app.openapi())


def _run_index(
    store: ObjectStore,
    object_prefix: str,
    max_pages: int,
    config: Config,
    progress,
    semaphore: threading.BoundedSemaphore,
) -> int:
    with semaphore, tempfile.TemporaryDirectory(prefix="kanggraph-rag-index-") as temporary:
        root = Path(temporary)
        source_path = root / SOURCE_FILENAME
        source_key = f"{object_prefix}/{SOURCE_FILENAME}"
        try:
            content = store.get_limited(source_key, config.worker.max_pdf_bytes)
        except ObjectTooLarge:
            raise WorkerFailure("PDF exceeds the configured file-size limit") from None
        except ObjectNotFound:
            raise WorkerFailure("Source PDF was not found") from None
        except ObjectStoreError:
            raise WorkerFailure("Private object storage is unavailable") from None
        if len(content) > config.worker.max_pdf_bytes:
            raise WorkerFailure("PDF exceeds the configured file-size limit")
        if not hmac.compare_digest(
            hashlib.sha256(content).hexdigest(), object_prefix.split("/")[2]
        ):
            raise WorkerFailure("Uploaded PDF does not match its document identifier")
        if not content.startswith(b"%PDF-"):
            raise WorkerFailure("Uploaded content is not a valid PDF")
        source_path.write_bytes(content)
        try:
            import pypdfium2 as pdfium

            page_count = len(pdfium.PdfDocument(str(source_path)))
        except Exception:
            raise WorkerFailure("Uploaded content is not a readable PDF") from None
        if page_count > max_pages:
            raise WorkerFailure("PDF exceeds the configured page limit")

        run_config = replace(config, paths=PathsConfig(str(root / "cache"), str(root / "runs")))
        _write_status(store, object_prefix, "indexing", "parse", None, None)
        with Tracker.create(
            run_config.paths.runs_dir,
            pricing=run_config.llm.pricing,
            label="worker-index",
            embedding_pricing=run_config.embedding.pricing,
        ) as tracker:
            index_stage = "parse"

            def report_progress(stage: str, page: int | None, total_pages: int | None) -> None:
                nonlocal index_stage
                index_stage = stage if stage in _SAFE_INDEX_STAGES else "index"
                progress(stage, page, total_pages)

            try:
                index = index_pdf(
                    source_path, run_config, tracker=tracker, progress=report_progress
                )
            except Exception as exc:
                logger.error(
                    "worker indexing failed stage=%s exception_class=%s",
                    index_stage,
                    type(exc).__name__,
                )
                raise WorkerFailure("PDF indexing failed. Retry later.") from None
            if index.num_pages > max_pages:
                raise WorkerFailure("PDF exceeds the configured page limit")
            if index.storage_dir is None:
                raise WorkerFailure("PDF index could not be saved")
            with tracker.stage("persist_index", chunks=len(index.chunks)):
                store_index(store, object_prefix, Path(index.storage_dir))
            with tracker.stage("render_crops", chunks=len(index.chunks)):
                store_page_crops(store, object_prefix, source_path, index, progress)
        _write_status(store, object_prefix, "ready", "ready", index.num_pages, index.num_pages)
        return index.num_pages


def _write_status(
    store: ObjectStore,
    object_prefix: str,
    status: str,
    stage: str,
    page: int | None,
    total_pages: int | None,
) -> None:
    body = json.dumps(
        {
            "status": status,
            "stage": stage,
            "page": page,
            "total_pages": total_pages,
            "fingerprint": object_prefix.split("/")[3],
        },
        separators=(",", ":"),
    ).encode()
    store.put(f"{object_prefix}/{_STATUS_KEY}", body, content_type="application/json")


def _require_ready(store: ObjectStore, object_prefix: str, config: Config) -> None:
    try:
        state = json.loads(store.get(f"{object_prefix}/{_STATUS_KEY}"))
    except (ObjectNotFound, ObjectStoreError, ValueError, TypeError):
        raise HTTPException(status_code=409, detail="Document index is not ready") from None
    if not isinstance(state, dict) or (
        state.get("status") != "ready" or state.get("fingerprint") != config_fingerprint(config)
    ):
        raise HTTPException(status_code=409, detail="Document index is not ready")


def _event(
    status: Literal["indexing", "ready", "failed"],
    stage: str,
    page: int | None = None,
    total_pages: int | None = None,
    error: str | None = None,
) -> bytes:
    return (
        IndexEvent(
            status=status, stage=stage, page=page, total_pages=total_pages, error=error
        ).model_dump_json(exclude_none=False)
        + "\n"
    ).encode()


def _index_gate(maximum: int) -> threading.BoundedSemaphore:
    with _GATE_LOCK:
        return _GATES.setdefault(maximum, threading.BoundedSemaphore(maximum))


def serve() -> None:
    import uvicorn

    uvicorn.run(
        "kanggraph_rag.service:app",
        host=os.environ.get("RAG_BIND_HOST", "127.0.0.1"),
        port=int(os.environ.get("PORT", "8080")),
        access_log=False,
    )
