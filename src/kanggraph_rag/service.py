"""Authenticated, private HTTP entry point for bounded PDF-to-answer requests."""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import io
import json
import logging
import math
import os
import re
import tempfile
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Annotated, Any, Literal, cast

from fastapi import Depends, FastAPI, HTTPException, Security
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response, StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    field_validator,
    model_validator,
)
from starlette.background import BackgroundTask

from .config import (
    MAX_WORKER_ASK_DOCUMENTS,
    MAX_WORKER_CONCURRENT_INDEXES,
    MAX_WORKER_CROP_BYTES,
    MAX_WORKER_INDEX_BYTES,
    MAX_WORKER_LLM_TIMEOUT_S,
    MAX_WORKER_OUTPUT_TOKENS,
    MAX_WORKER_PAGES,
    MAX_WORKER_PARSE_TIMEOUT_S,
    MAX_WORKER_PDF_BYTES,
    MAX_WORKER_QUESTION_CHARS,
    Config,
    ConfigError,
    PathsConfig,
    load_config,
)
from .graph.build import build_turtle
from .graph.extract import extract_semantics
from .graph.semantic import semantic_payload
from .indexing.embedder import load_embedder
from .indexing.store import (
    IndexArtifactError,
    IndexArtifactTooLarge,
    StaleIndexArtifact,
    deserialize_index,
    serialize_index,
)
from .parsing.asset_storage import AssetStorageError
from .parsing.docling_parser import parser_signature
from .parsing.inventory import _inventory_parser_identity, process_document, serialized_pdfium
from .pipeline import (
    AnswerComplete,
    AnswerDelta,
    PreparedAnswer,
    answer_prepared,
    ask,
    index_pdf,
    prepare_answer,
    stream_prepared,
)
from .retrieval.vector import VectorRetriever
from .tracker import Tracker
from .types import DocIndex
from .worker_retrieval import (
    HybridKnowledgeGraphStrategy,
    KnowledgeGraphStrategy,
    RetrievalStrategy,
    WorkerAnswer,
    WorkerCitation,
)
from .worker_storage import (
    S3WorkerStore,
    WorkerArtifactError,
    WorkerArtifactExpired,
    WorkerArtifactTooLarge,
    WorkerDocument,
    WorkerObjectStore,
    chunks_from_inventory,
)
from .worker_vector import (
    QuestionEmbedder,
    WorkerVectorError,
    build_vector_artifact,
    decode_vector_artifact,
    load_document_vectors,
    require_hosted_embedding,
    worker_answer,
)

SERVICE_TOKEN_ENV = "RAG_SERVICE_TOKEN"
MAX_ANSWER_REQUEST_BYTES = MAX_WORKER_INDEX_BYTES * 2 + 64 * 1024
MAX_INDEX_REQUEST_BYTES = MAX_WORKER_PDF_BYTES * 2 + 64 * 1024
MAX_ASK_REQUEST_BYTES = 64 * 1024
MAX_PROGRESS_REQUEST_BYTES = 8 * 1024
MAX_CROP_REQUEST_BYTES = 8 * 1024
WORKER_RUN_FILE_LIMIT = 100
WORKER_RUN_MAX_AGE_S = 24 * 60 * 60
_PRIVATE_ROUTES = {"/v1/index", "/v1/index/progress", "/v1/pages", "/v1/ask", "/v1/crop"}
logger = logging.getLogger(__name__)
# A strategy is built per request: it needs that request's store, configuration and tracker.
_STRATEGY_FACTORIES: dict[
    str, Callable[[WorkerObjectStore, Config, Tracker], RetrievalStrategy]
] = {"kg": KnowledgeGraphStrategy}
_INDEX_GATE = threading.BoundedSemaphore(MAX_WORKER_CONCURRENT_INDEXES)
# Preflight reads a bounded PDF independently so it can run while the index gate is held.
_PAGES_GATE = threading.BoundedSemaphore(1)
_PROGRESS_LOCK = threading.Lock()
_ACTIVE_INDEX_PROGRESS: dict[tuple[str, str], _IndexProgress] = {}


@dataclass(frozen=True)
class _IndexProgress:
    stage: str
    processed_pages: int | None
    total_pages: int | None


bearer = HTTPBearer(auto_error=False, scheme_name="BearerAuth")
app = FastAPI(
    title="KangGraph RAG Worker",
    version="1.0.0",
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)


class WorkerAPIError(Exception):
    def __init__(self, status_code: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message


class NDJSONResponse(StreamingResponse):
    media_type = "application/x-ndjson"


class AnswerRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=MAX_WORKER_QUESTION_CHARS)
    pdf_base64: str | None = None
    index: str | None = None

    @field_validator("question")
    @classmethod
    def question_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("question must not be blank")
        return value

    @model_validator(mode="after")
    def require_exactly_one_source(self) -> AnswerRequest:
        if (self.pdf_base64 is None) == (self.index is None):
            raise ValueError("provide exactly one of pdf_base64 or index")
        return self


class Citation(BaseModel):
    page: int = Field(ge=1, le=MAX_WORKER_PAGES)


class AnswerResponse(BaseModel):
    answer: str
    citations: list[Citation]
    index: str | None = None


class PrivateIndexRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    owner_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")
    document_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    strategy: str = Field(min_length=1, max_length=32)
    pdf_base64: str = Field(min_length=1)
    max_pages: StrictInt | None = Field(default=None, ge=1, le=MAX_WORKER_PAGES)


class PrivateIndexProgressRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    owner_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")
    document_id: str = Field(pattern=r"^[0-9a-f]{64}$")


class PrivateIndexProgressResponse(BaseModel):
    stage: str
    processed_pages: int | None
    total_pages: int | None


class PrivateCropRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    owner_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")
    document_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    page: StrictInt = Field(ge=1, le=MAX_WORKER_PAGES)
    chunk_id: str = Field(min_length=1, max_length=128)


class PrivateAskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    owner_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")
    document_ids: list[str] = Field(min_length=1, max_length=MAX_WORKER_ASK_DOCUMENTS)
    strategy: str = Field(default="kg", min_length=1, max_length=32)
    question: str = Field(min_length=1, max_length=MAX_WORKER_QUESTION_CHARS)
    stream: StrictBool = False

    @field_validator("document_ids")
    @classmethod
    def validate_document_ids(cls, values: list[str]) -> list[str]:
        if any(re.fullmatch(r"[0-9a-f]{64}", value) is None for value in values):
            raise ValueError("document identifiers must be lowercase SHA-256 digests")
        if len(set(values)) != len(values):
            raise ValueError("document identifiers must be unique")
        return values

    @field_validator("question")
    @classmethod
    def question_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("question must not be blank")
        return value


class PrivateCitation(BaseModel):
    document_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    page: int = Field(ge=1, le=MAX_WORKER_PAGES)
    chunk_id: str
    asset_id: str | None = None


IndexStrategyName = Literal["kg", "vector"]
StrategyName = Literal["kg", "vector", "hybrid"]


class PrivateAnswer(BaseModel):
    strategy: StrategyName
    document_ids: list[str]
    answer: str
    citations: list[PrivateCitation]


class AnswerEvent(BaseModel):
    type: Literal["answer"] = "answer"
    data: PrivateAnswer


class RetrievalData(BaseModel):
    sources: list[PrivateCitation]


class RetrievalEvent(BaseModel):
    type: Literal["retrieval"] = "retrieval"
    data: RetrievalData


class DeltaData(BaseModel):
    text: str


class DeltaEvent(BaseModel):
    type: Literal["delta"] = "delta"
    data: DeltaData


class StreamError(BaseModel):
    code: str
    message: str


class ErrorEvent(BaseModel):
    type: Literal["error"] = "error"
    error: StreamError


class WorkerErrorBody(BaseModel):
    code: str
    message: str


class WorkerErrorResponse(BaseModel):
    error: WorkerErrorBody


class PrivateIndexResponse(BaseModel):
    strategy: IndexStrategyName
    owner_id: str
    document_id: str
    pages: int
    indexed: bool
    cached: bool


class PrivatePagesResponse(BaseModel):
    pages: int = Field(ge=1, le=MAX_WORKER_PAGES)


class ConfigResponse(BaseModel):
    fingerprint: str


def _replace_schema_refs(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _replace_schema_refs(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_replace_schema_refs(item) for item in value]
    if isinstance(value, str):
        return value.replace("#/$defs/", "#/components/schemas/")
    return value


def _add_schema_component(components: dict[str, Any], model: type[BaseModel]) -> None:
    model_schema = model.model_json_schema()
    definitions = model_schema.pop("$defs", {})
    for name, definition in definitions.items():
        components[name] = _replace_schema_refs(definition)
    components[model.__name__] = _replace_schema_refs(model_schema)


def _worker_openapi():
    from fastapi.openapi.utils import get_openapi

    schema = get_openapi(title=app.title, version=app.version, routes=app.routes)
    components = schema.setdefault("components", {}).setdefault("schemas", {})
    for model in (
        PrivateCitation,
        PrivateAnswer,
        AnswerEvent,
        RetrievalEvent,
        DeltaEvent,
        StreamError,
        ErrorEvent,
    ):
        _add_schema_component(components, model)
    schema["paths"]["/v1/ask"]["post"]["responses"]["200"] = {
        "description": (
            "One typed event per NDJSON line. With stream=true a retrieval event comes before "
            "generation, delta events carry provider tokens, and the terminal event is the "
            "validated answer or a typed error; the legacy response is one answer event."
        ),
        "content": {
            "application/x-ndjson": {
                "schema": {
                    "oneOf": [
                        {"$ref": "#/components/schemas/RetrievalEvent"},
                        {"$ref": "#/components/schemas/DeltaEvent"},
                        {"$ref": "#/components/schemas/AnswerEvent"},
                        {"$ref": "#/components/schemas/ErrorEvent"},
                    ]
                }
            }
        },
    }
    return schema


app.openapi = _worker_openapi


class BoundedAnswerBodyMiddleware:
    """Buffer only the answer endpoint body, rejecting oversized fixed or streamed requests."""

    def __init__(self, app, max_bytes: int, path_limits: dict[str, int] | None = None) -> None:
        self.app = app
        self.max_bytes = max_bytes
        self.path_limits = {"/v1/answer": max_bytes, **(path_limits or {})}

    async def __call__(self, scope, receive, send) -> None:
        path = scope.get("path")
        if scope["type"] != "http" or path not in self.path_limits:
            await self.app(scope, receive, send)
            return
        max_bytes = self.path_limits[path]

        content_length = next(
            (value for key, value in scope.get("headers", []) if key.lower() == b"content-length"),
            None,
        )
        if content_length is not None:
            try:
                length = int(content_length)
                if length < 0:
                    raise ValueError
                if length > max_bytes:
                    await self._reject(
                        send,
                        413,
                        "Request body exceeds the allowed size",
                        structured=path in _PRIVATE_ROUTES,
                        code="request_too_large",
                    )
                    return
            except ValueError:
                await self._reject(
                    send,
                    400,
                    "Content-Length is invalid",
                    structured=path in _PRIVATE_ROUTES,
                    code="invalid_content_length",
                )
                return

        body = bytearray()
        more_body = True
        while more_body:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            body.extend(message.get("body", b""))
            if len(body) > max_bytes:
                await self._reject(
                    send,
                    413,
                    "Request body exceeds the allowed size",
                    structured=path in _PRIVATE_ROUTES,
                    code="request_too_large",
                )
                return
            more_body = message.get("more_body", False)

        buffered_body = bytes(body)
        replayed = False

        async def replay_body():
            nonlocal replayed
            if not replayed:
                replayed = True
                return {"type": "http.request", "body": buffered_body, "more_body": False}
            return await receive()

        await self.app(scope, replay_body, send)

    @staticmethod
    async def _reject(
        send,
        status_code: int,
        message: str,
        *,
        structured: bool = False,
        code: str = "request_failed",
    ) -> None:
        payload = (
            {"error": {"code": code, "message": message}} if structured else {"detail": message}
        )
        body = json.dumps(payload, separators=(",", ":")).encode()
        await send(
            {
                "type": "http.response.start",
                "status": status_code,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode()),
                    (b"cache-control", b"private, no-store"),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})


app.add_middleware(
    BoundedAnswerBodyMiddleware,
    max_bytes=MAX_ANSWER_REQUEST_BYTES,
    path_limits={
        "/v1/index": MAX_INDEX_REQUEST_BYTES,
        "/v1/index/progress": MAX_PROGRESS_REQUEST_BYTES,
        "/v1/pages": MAX_INDEX_REQUEST_BYTES,
        "/v1/ask": MAX_ASK_REQUEST_BYTES,
        "/v1/crop": MAX_CROP_REQUEST_BYTES,
    },
)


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
        type(config.worker.max_pdf_bytes) is not int
        or not 0 < config.worker.max_pdf_bytes <= MAX_WORKER_PDF_BYTES
        or type(config.worker.max_pages) is not int
        or not 0 < config.worker.max_pages <= MAX_WORKER_PAGES
        or not _valid_timeout(config.parser.timeout_s, MAX_WORKER_PARSE_TIMEOUT_S)
        or not _valid_timeout(config.llm.timeout_s, MAX_WORKER_LLM_TIMEOUT_S)
        or type(config.llm.max_output_tokens) is not int
        or not 0 < config.llm.max_output_tokens <= MAX_WORKER_OUTPUT_TOKENS
    ):
        raise HTTPException(status_code=503, detail="Worker configuration is invalid")
    return config


def _valid_timeout(value: object, maximum: float) -> bool:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(value) and 0 < value <= maximum
    except OverflowError:
        return False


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


@app.middleware("http")
async def private_no_store(request, call_next):
    response = await call_next(request)
    if request.url.path.startswith("/v1/") or request.url.path == "/openapi.json":
        response.headers["Cache-Control"] = "private, no-store"
    return response


@app.exception_handler(WorkerAPIError)
async def safe_worker_error(_request, exc: WorkerAPIError):
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": {"code": exc.code, "message": exc.message}},
        headers={"WWW-Authenticate": "Bearer"} if exc.status_code == 401 else None,
    )


@app.exception_handler(RequestValidationError)
async def safe_validation_error(request, _exc):
    if request.url.path in _PRIVATE_ROUTES:
        return JSONResponse(
            status_code=422,
            content={"error": {"code": "invalid_request", "message": "Request is invalid"}},
        )
    return JSONResponse(status_code=422, content={"detail": "Request is invalid"})


@app.exception_handler(HTTPException)
async def safe_http_error(request, exc: HTTPException):
    if request.url.path in _PRIVATE_ROUTES:
        code, message = {
            401: ("unauthorized", "Not authenticated"),
            413: ("request_too_large", "Request body exceeds the allowed size"),
            422: ("invalid_request", "Request is invalid"),
            429: ("worker_busy", "Worker is busy; retry later"),
            503: ("worker_unavailable", "Worker configuration is unavailable"),
        }.get(exc.status_code, ("request_failed", "Worker request failed"))
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": {"code": code, "message": message}},
            headers=exc.headers,
        )
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})


@app.exception_handler(Exception)
async def safe_unexpected_error(request, _exc):
    if request.url.path in _PRIVATE_ROUTES:
        return JSONResponse(
            status_code=500,
            content={"error": {"code": "worker_failure", "message": "Worker request failed"}},
        )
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


def _strategy_name(strategy: str) -> IndexStrategyName:
    if strategy == "kg" or strategy == "vector":
        return strategy
    if strategy == "hybrid":
        raise WorkerAPIError(501, "strategy_unavailable", "Retrieval strategy is not available")
    raise WorkerAPIError(422, "unsupported_strategy", "Retrieval strategy is not supported")


def _ask_strategy_name(strategy: str) -> StrategyName:
    if strategy == "kg":
        return "kg"
    if strategy == "vector":
        return "vector"
    if strategy == "hybrid":
        return "hybrid"
    raise WorkerAPIError(422, "unsupported_strategy", "Retrieval strategy is not supported")


def _require_hosted_embedding(config: Config) -> None:
    try:
        require_hosted_embedding(config.vector_embedding)
    except ConfigError:
        raise WorkerAPIError(
            503, "hosted_embedding_required", "Vector retrieval requires hosted embeddings"
        ) from None


def _private_error_responses() -> dict[int | str, dict[str, Any]]:
    return {
        status: {"model": WorkerErrorResponse, "description": description}
        for status, description in {
            401: "Authentication failed",
            404: "Document artifacts or an active indexing job were not found",
            410: "Stored artifacts have expired",
            413: "Input exceeds a configured limit",
            422: "Request is invalid",
            429: "Worker is busy or provider quota is exhausted",
            500: "Worker request failed",
            501: "Strategy is not available",
            502: "Processing failed",
            503: "Worker configuration is unavailable",
        }.items()
    }


def _private_run_config(config: Config, root: Path) -> Config:
    return replace(config, paths=PathsConfig(str(root / "cache"), config.paths.runs_dir))


def _prune_worker_runs(runs_dir: str | Path, protected: Path | None = None) -> None:
    """Bound local worker tracker retention; production logs still carry the safe summary."""
    directory = Path(runs_dir)
    try:
        paths = list(directory.glob("*-worker-private-*.jsonl"))
    except OSError:
        return
    now = time.time()
    kept: list[tuple[float, Path]] = []
    for path in paths:
        if path == protected:
            continue
        try:
            modified = path.stat().st_mtime
        except OSError:
            continue
        if now - modified > WORKER_RUN_MAX_AGE_S:
            try:
                path.unlink()
            except OSError:
                pass
            continue
        kept.append((modified, path))
    kept.sort(reverse=True)
    allowed = max(0, WORKER_RUN_FILE_LIMIT - (1 if protected is not None else 0))
    for _modified, path in kept[allowed:]:
        try:
            path.unlink()
        except OSError:
            pass


def _worker_tracker(
    config: Config,
    *,
    label: str,
    strategy: str,
    correlation: Mapping[str, Any],
) -> Tracker:
    tracker = Tracker.create(
        config.paths.runs_dir,
        pricing=config.llm.pricing,
        label=label,
        embedding_pricing=(
            config.vector_embedding.pricing
            if strategy in {"vector", "hybrid"}
            else config.embedding.pricing
        ),
        correlation=correlation,
        reported_cost_policy=config.llm.reported_cost_policy,
    )
    _prune_worker_runs(config.paths.runs_dir, protected=tracker.path)
    return tracker


def _persist_worker_telemetry(
    tracker: Tracker,
    *,
    route: str,
    strategy: str,
    status: str,
    error_code: str | None = None,
) -> None:
    try:
        metrics = tracker.telemetry()
        payload = {
            "route": route,
            "strategy": strategy,
            "status": status,
            "error_code": error_code,
            "latency_s": metrics["latency_s"],
            "cost_usd": metrics["cost_usd"],
            "billable_calls": metrics["billable_calls"],
            "input_tokens": metrics["input_tokens"],
            "output_tokens": metrics["output_tokens"],
            "cached_tokens": metrics["cached_tokens"],
            "reasoning_tokens": metrics["reasoning_tokens"],
        }
        tracker.log("worker_telemetry", **payload)
        safe = {
            "run_id": tracker.run_id,
            **{
                key: value
                for key, value in tracker.correlation.items()
                if key in {"owner_id", "document_id", "document_ids"}
            },
            **payload,
        }
        logger.info(
            "worker telemetry %s",
            json.dumps(safe, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
        )
    except Exception:
        pass


@contextmanager
def _track_worker_request(tracker: Tracker, *, route: str, strategy: str) -> Iterator[Tracker]:
    status, error_code = "ok", None
    try:
        yield tracker
    except WorkerAPIError as exc:
        status, error_code = "error", exc.code
        raise
    except Exception:
        status, error_code = "error", "internal_error"
        raise
    finally:
        _persist_worker_telemetry(
            tracker, route=route, strategy=strategy, status=status, error_code=error_code
        )
        tracker.close()


def _worker_store(config: Config) -> WorkerObjectStore:
    try:
        return S3WorkerStore.from_config(config.asset_storage)
    except (ConfigError, AssetStorageError):
        raise WorkerAPIError(
            503, "storage_unavailable", "Private artifact storage is unavailable"
        ) from None


def _worker_artifact_error(exc: Exception) -> WorkerAPIError:
    if isinstance(exc, WorkerArtifactExpired):
        return WorkerAPIError(410, "document_expired", "Document artifacts have expired")
    if isinstance(exc, ConfigError):
        return WorkerAPIError(
            503, "provider_unavailable", "Document processing provider is unavailable"
        )
    if isinstance(exc, WorkerArtifactError):
        return WorkerAPIError(502, "artifact_invalid", "Stored document artifacts are invalid")
    if isinstance(exc, AssetStorageError):
        return WorkerAPIError(503, "storage_unavailable", "Private artifact storage is unavailable")
    return WorkerAPIError(502, "processing_failed", "Document processing failed")


def _provider_http_status(error: BaseException) -> int | None:
    """A provider's HTTP status, following wrappers and exception causes without logging text."""
    seen: set[int] = set()
    pending: list[BaseException] = [error]
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        for attribute in ("status_code", "provider_status", "status", "code"):
            value = getattr(current, attribute, None)
            if type(value) is int and value == 429:
                return 429
        response = getattr(current, "response", None)
        value = getattr(response, "status_code", None)
        if type(value) is int and value == 429:
            return 429
        name = type(current).__name__.lower()
        if any(part in name for part in ("ratelimit", "toomanyrequests", "quota")):
            return 429
        message = str(current).lower()
        if "429" in message and any(
            part in message
            for part in (
                "quota",
                "rate limit",
                "too many",
                "throttl",
                "status=429",
                "status: 429",
                "error 429",
                "http 429",
            )
        ):
            return 429
        for link in (current.__cause__, current.__context__):
            if isinstance(link, BaseException) and id(link) not in seen:
                pending.append(link)
        for nested in getattr(current, "exceptions", ()) or ():
            if isinstance(nested, BaseException) and id(nested) not in seen:
                pending.append(nested)
    return None


def _provider_quota_exceeded(error: BaseException) -> bool:
    return _provider_http_status(error) == 429


def _provider_quota_error() -> WorkerAPIError:
    return WorkerAPIError(
        429, "provider_quota_exceeded", "Provider quota or rate limit exceeded; retry later"
    )


def _set_active_index_progress(
    key: tuple[str, str],
    stage: str,
    processed_pages: int | None,
    total_pages: int | None,
) -> None:
    with _PROGRESS_LOCK:
        if key in _ACTIVE_INDEX_PROGRESS:
            _ACTIVE_INDEX_PROGRESS[key] = _IndexProgress(stage, processed_pages, total_pages)


def _clear_active_index_progress(key: tuple[str, str]) -> None:
    with _PROGRESS_LOCK:
        _ACTIVE_INDEX_PROGRESS.pop(key, None)


def _decode_private_pdf(encoded: str, config: Config) -> bytes:
    max_bytes = min(config.worker.max_pdf_bytes, MAX_WORKER_PDF_BYTES)
    encoded_limit = 4 * ((max_bytes + 2) // 3)
    if len(encoded) > encoded_limit:
        raise WorkerAPIError(413, "pdf_too_large", "PDF exceeds the configured file-size limit")
    try:
        content = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError):
        raise WorkerAPIError(422, "invalid_pdf_base64", "PDF payload is not valid base64") from None
    if len(content) > max_bytes:
        raise WorkerAPIError(413, "pdf_too_large", "PDF exceeds the configured file-size limit")
    if not content.startswith(b"%PDF-"):
        raise WorkerAPIError(422, "invalid_pdf", "Uploaded content is not a valid PDF")
    return content


def _private_pdf_input(request: PrivateIndexRequest, config: Config) -> tuple[bytes, int]:
    content = _decode_private_pdf(request.pdf_base64, config)
    if hashlib.sha256(content).hexdigest() != request.document_id:
        raise WorkerAPIError(
            422, "document_id_mismatch", "Document identifier does not match the PDF"
        )
    max_pages = min(
        config.worker.max_pages,
        request.max_pages if request.max_pages is not None else config.worker.max_pages,
        MAX_WORKER_PAGES,
    )
    return content, max_pages


def _checked_private_page_count(source_path: Path, max_pages: int) -> int:
    try:
        page_count = _page_count(source_path, max_pages)
    except HTTPException:
        raise WorkerAPIError(422, "invalid_pdf", "Uploaded content is not a readable PDF") from None
    if page_count > max_pages:
        raise WorkerAPIError(413, "too_many_pages", "PDF exceeds the configured page limit")
    return page_count


@app.post(
    "/v1/index",
    response_model=PrivateIndexResponse,
    tags=["worker"],
    dependencies=[Depends(require_service_token)],
    responses=_private_error_responses(),
)
def index_private_document(
    request: PrivateIndexRequest,
    config: Annotated[Config, Depends(get_runtime)],
) -> PrivateIndexResponse:
    strategy = _strategy_name(request.strategy)
    if strategy == "vector":
        _require_hosted_embedding(config)
    if config.parser.provider != "llamaparse":
        raise WorkerAPIError(
            503,
            "hosted_parser_required",
            "Private indexing requires the configured hosted parser",
        )
    content, max_pages = _private_pdf_input(request, config)
    if not _INDEX_GATE.acquire(blocking=False):
        raise WorkerAPIError(429, "worker_busy", "Worker is busy; retry later")
    try:
        with tempfile.TemporaryDirectory(prefix="kanggraph-rag-private-index-") as temporary:
            root = Path(temporary)
            source_path = root / "source.pdf"
            source_path.write_bytes(content)
            page_count = _checked_private_page_count(source_path, max_pages)
            progress_key = (request.owner_id, request.document_id)

            def report_progress(
                stage: str,
                processed_pages: int | None,
                total_pages: int | None,
            ) -> None:
                _set_active_index_progress(progress_key, stage, processed_pages, total_pages)

            with _PROGRESS_LOCK:
                _ACTIVE_INDEX_PROGRESS[progress_key] = _IndexProgress("lookup", None, page_count)
            try:
                run_config = replace(
                    config,
                    paths=PathsConfig(str(root / "cache"), config.paths.runs_dir),
                )
                with _track_worker_request(
                    _worker_tracker(
                        run_config,
                        label=(
                            f"worker-private-index-{request.owner_id}-{request.document_id[:12]}"
                        ),
                        strategy=strategy,
                        correlation={
                            "owner_id": request.owner_id,
                            "document_id": request.document_id,
                        },
                    ),
                    route="index",
                    strategy=strategy,
                ) as tracker:
                    store = _worker_store(config)
                    try:
                        with tracker.stage("worker_artifact_lookup"):
                            cached = store.load_document(
                                request.owner_id,
                                request.document_id,
                                _inventory_parser_identity(config),
                            )
                    except WorkerArtifactExpired:
                        cached = None
                    except (WorkerArtifactError, AssetStorageError) as exc:
                        raise _worker_artifact_error(exc) from None
                    if cached is not None and (
                        _graph_is_current(store, cached, tracker)
                        if strategy == "kg"
                        else _vectors_are_current(store, cached, config, tracker)
                    ):
                        return PrivateIndexResponse(
                            strategy=strategy,
                            owner_id=request.owner_id,
                            document_id=request.document_id,
                            pages=cached.num_pages,
                            indexed=True,
                            cached=True,
                        )
                    document = cached
                    if document is None:
                        report_progress("parse", None, page_count)
                        try:
                            inventory = process_document(
                                source_path,
                                request.owner_id,
                                run_config,
                                tracker=tracker,
                                store=store,
                            )
                            chunks = chunks_from_inventory(inventory)
                            report_progress("store", page_count, page_count)
                            with tracker.stage("worker_artifact_store"):
                                document = store.save_document(
                                    request.owner_id,
                                    request.document_id,
                                    content,
                                    inventory,
                                    chunks,
                                )
                        except (ConfigError, AssetStorageError, WorkerArtifactError) as exc:
                            raise _worker_artifact_error(exc) from None
                        except Exception as exc:
                            if _provider_quota_exceeded(exc):
                                logger.warning(
                                    "worker private indexing quota exceeded exception_class=%s",
                                    type(exc).__name__,
                                )
                                raise _provider_quota_error() from None
                            logger.warning(
                                "worker private indexing failed exception_class=%s",
                                type(exc).__name__,
                            )
                            raise WorkerAPIError(
                                502, "processing_failed", "PDF could not be processed"
                            ) from None
                    if strategy == "vector":
                        report_progress("embed", page_count, page_count)
                        _store_document_vectors(store, document, config, tracker)
                    else:
                        report_progress("graph", page_count, page_count)
                        _store_document_graph(store, document, config, tracker)
                    return PrivateIndexResponse(
                        strategy=strategy,
                        owner_id=request.owner_id,
                        document_id=request.document_id,
                        pages=document.num_pages,
                        indexed=True,
                        cached=False,
                    )
            finally:
                _clear_active_index_progress(progress_key)
    finally:
        _INDEX_GATE.release()


@app.post(
    "/v1/pages",
    response_model=PrivatePagesResponse,
    tags=["worker"],
    dependencies=[Depends(require_service_token)],
    responses=_private_error_responses(),
)
def count_private_document_pages(
    request: PrivateIndexRequest,
    config: Annotated[Config, Depends(get_runtime)],
) -> PrivatePagesResponse:
    _strategy_name(request.strategy)
    # Let short overlapping uploads finish without waiting for a full indexing job.
    if not _PAGES_GATE.acquire(timeout=1):
        raise WorkerAPIError(429, "worker_busy", "Worker is busy; retry later")
    try:
        content, max_pages = _private_pdf_input(request, config)
        with tempfile.TemporaryDirectory(prefix="kanggraph-rag-private-pages-") as temporary:
            source_path = Path(temporary) / "source.pdf"
            source_path.write_bytes(content)
            pages = _checked_private_page_count(source_path, max_pages)
            return PrivatePagesResponse(pages=pages)
    finally:
        _PAGES_GATE.release()


@app.post(
    "/v1/index/progress",
    response_model=PrivateIndexProgressResponse,
    tags=["worker"],
    dependencies=[Depends(require_service_token)],
    responses=_private_error_responses(),
)
def index_progress(request: PrivateIndexProgressRequest) -> PrivateIndexProgressResponse:
    with _PROGRESS_LOCK:
        progress = _ACTIVE_INDEX_PROGRESS.get((request.owner_id, request.document_id))
    if progress is None:
        raise WorkerAPIError(404, "index_not_active", "No active indexing job")
    return PrivateIndexProgressResponse(
        stage=progress.stage,
        processed_pages=progress.processed_pages,
        total_pages=progress.total_pages,
    )


def _graph_is_current(store: WorkerObjectStore, document: WorkerDocument, tracker: Tracker) -> bool:
    """A kg document is only cached when its graph is there; retrieval has no fallback."""
    with tracker.stage("worker_graph_lookup", document_id=document.document_id):
        return store.load_graph(document.owner_id, document.document_id) is not None


def _store_document_graph(
    store: WorkerObjectStore, document: WorkerDocument, config: Config, tracker: Tracker
) -> None:
    """Extract this document's entities and persist its graph, so /v1/ask has one to read."""
    try:
        crops: dict[str, tuple[bytes, str]] = {}
        for asset in document.inventory.assets:
            if asset.type == "table" or asset.object_key is None or asset.content_type is None:
                continue
            data = store.load_asset(document.owner_id, document.document_id, asset.object_key)
            crops[asset.asset_id] = (data, asset.content_type)
        extraction = extract_semantics(document.inventory, crops, config, tracker)
        semantic = semantic_payload(document.inventory, extraction)
        turtle = build_turtle(document.inventory, document.owner_id, semantic)
        with tracker.stage("worker_graph_store", document_id=document.document_id):
            store.save_graph(document.owner_id, document.document_id, turtle)
    except ConfigError:
        raise WorkerAPIError(
            503, "provider_unavailable", "Extraction provider is unavailable"
        ) from None
    except (WorkerArtifactError, AssetStorageError) as exc:
        raise _worker_artifact_error(exc) from None
    except Exception as exc:
        if _provider_quota_exceeded(exc):
            logger.warning(
                "worker graph indexing quota exceeded exception_class=%s", type(exc).__name__
            )
            raise _provider_quota_error() from None
        logger.warning("worker graph indexing failed exception_class=%s", type(exc).__name__)
        raise WorkerAPIError(502, "processing_failed", "PDF could not be processed") from None


def _vectors_are_current(
    store: WorkerObjectStore, document: WorkerDocument, config: Config, tracker: Tracker
) -> bool:
    with tracker.stage("worker_vector_lookup", document_id=document.document_id):
        value = store.load_vectors(document.owner_id, document.document_id)
        if value is None:
            return False
        try:
            decode_vector_artifact(value, document, config)
        except WorkerVectorError:
            return False
        return True


def _store_document_vectors(
    store: WorkerObjectStore, document: WorkerDocument, config: Config, tracker: Tracker
) -> None:
    try:
        embedder = load_embedder(config.vector_embedding, tracker)
        with tracker.stage(
            "worker_vector_embed",
            chunks=len(document.chunks),
            model=config.vector_embedding.model,
        ) as meta:
            artifact = build_vector_artifact(document, config, embedder)
            meta["bytes"] = len(artifact.encode("utf-8"))
        with tracker.stage("worker_vector_store", document_id=document.document_id):
            store.save_vectors(document.owner_id, document.document_id, artifact)
    except ConfigError:
        raise WorkerAPIError(
            503, "embedding_unavailable", "Hosted vector embeddings are unavailable"
        ) from None
    except WorkerArtifactTooLarge:
        raise WorkerAPIError(
            413, "vector_too_large", "Document vectors exceed the configured limit"
        ) from None
    except WorkerVectorError:
        raise WorkerAPIError(
            502, "embedding_failed", "Document vectors could not be built"
        ) from None
    except AssetStorageError as exc:
        raise _worker_artifact_error(exc) from None
    except Exception as exc:
        if _provider_quota_exceeded(exc):
            logger.warning(
                "worker vector indexing quota exceeded exception_class=%s", type(exc).__name__
            )
            raise _provider_quota_error() from None
        logger.warning("worker vector indexing failed exception_class=%s", type(exc).__name__)
        raise WorkerAPIError(502, "processing_failed", "PDF could not be processed") from None


def _validated_worker_citations(value: object) -> list[WorkerCitation]:
    if not isinstance(value, list):
        raise WorkerAPIError(502, "invalid_strategy_result", "Retrieval returned invalid citations")
    citations: list[WorkerCitation] = []
    for citation in value:
        if not isinstance(citation, WorkerCitation) or (
            not isinstance(citation.document_id, str)
            or type(citation.page) is not int
            or not isinstance(citation.chunk_id, str)
            or (citation.asset_id is not None and not isinstance(citation.asset_id, str))
        ):
            raise WorkerAPIError(
                502, "invalid_strategy_result", "Retrieval returned invalid citations"
            )
        citations.append(citation)
    return citations


def _private_citations(
    worker_citations: Sequence[WorkerCitation], documents: Sequence[WorkerDocument]
) -> list[PrivateCitation]:
    by_id = {document.document_id: document for document in documents}
    citations: list[PrivateCitation] = []
    seen: set[tuple[str, str]] = set()
    for citation in worker_citations:
        document = by_id.get(citation.document_id)
        chunk = (
            next((item for item in document.chunks if item.id == citation.chunk_id), None)
            if document
            else None
        )
        if (
            chunk is None
            or citation.page != chunk.page
            or (citation.asset_id is not None and citation.asset_id != chunk.asset_id)
        ):
            raise WorkerAPIError(
                502, "invalid_strategy_result", "Retrieval returned invalid citations"
            )
        key = (citation.document_id, citation.chunk_id)
        if key not in seen:
            citations.append(
                PrivateCitation(
                    document_id=citation.document_id,
                    page=citation.page,
                    chunk_id=citation.chunk_id,
                    asset_id=citation.asset_id,
                )
            )
            seen.add(key)
    return citations


def _validate_worker_answer(
    result: WorkerAnswer,
    documents: Sequence[WorkerDocument],
    document_ids: list[str],
    strategy: StrategyName,
) -> PrivateAnswer:
    if not isinstance(result, WorkerAnswer) or not isinstance(result.answer, str):
        raise WorkerAPIError(502, "invalid_strategy_result", "Retrieval returned an invalid answer")
    worker_citations = _validated_worker_citations(result.citations)
    answer = result.answer.strip()
    if not answer or len(answer) > 32_000:
        raise WorkerAPIError(502, "invalid_strategy_result", "Retrieval returned an invalid answer")
    citations = _private_citations(worker_citations, documents)
    if answer == "Not answerable":
        if citations:
            raise WorkerAPIError(
                502, "invalid_strategy_result", "Retrieval returned invalid citations"
            )
    elif not citations:
        raise WorkerAPIError(
            502, "ungrounded_answer", "Retrieval returned an answer without evidence"
        )
    return PrivateAnswer(
        strategy=strategy,
        document_ids=document_ids,
        answer=answer,
        citations=citations,
    )


def _retrieved_private_citations(
    retrieved: Sequence[Any],
    documents: Sequence[WorkerDocument],
    *,
    pre_budget: Sequence[Any] | None = None,
) -> list[PrivateCitation]:
    """Map final delivered chunks to validated canonical worker citations in rank order."""
    evidence = {chunk.id: (document, chunk) for document in documents for chunk in document.chunks}
    worker_citations: list[WorkerCitation] = []
    try:
        ordered = sorted(retrieved, key=lambda item: item.rank)
        canonical = list(pre_budget) if pre_budget is not None else None
    except Exception:
        raise WorkerAPIError(
            502, "invalid_strategy_result", "Retrieval returned invalid citations"
        ) from None
    for item in ordered:
        chunk = getattr(item, "chunk", None)
        chunk_id = getattr(chunk, "id", None)
        if not isinstance(chunk_id, str):
            raise WorkerAPIError(
                502, "invalid_strategy_result", "Retrieval returned invalid citations"
            )
        if canonical is None:
            source = chunk
        else:
            rank = getattr(item, "rank", None)
            matches = [
                candidate
                for candidate in canonical
                if getattr(candidate, "rank", None) == rank
                and getattr(getattr(candidate, "chunk", None), "id", None) == chunk_id
            ]
            if len(matches) != 1:
                raise WorkerAPIError(
                    502, "invalid_strategy_result", "Retrieval returned invalid citations"
                )
            source = getattr(matches[0], "chunk", None)
            # The budget may shorten or deduplicate text, never change chunk identity fields.
            if (
                getattr(chunk, "doc_id", None) != getattr(source, "doc_id", None)
                or getattr(chunk, "page", None) != getattr(source, "page", None)
                or getattr(chunk, "kind", None) != getattr(source, "kind", None)
            ):
                raise WorkerAPIError(
                    502, "invalid_strategy_result", "Retrieval returned invalid citations"
                )
        source_id = getattr(source, "id", None)
        if not isinstance(source_id, str):
            raise WorkerAPIError(
                502, "invalid_strategy_result", "Retrieval returned invalid citations"
            )
        found = evidence.get(source_id)
        if found is None:
            raise WorkerAPIError(
                502, "invalid_strategy_result", "Retrieval returned invalid citations"
            )
        document, stored = found
        if (
            getattr(source, "doc_id", None) != document.document_id[:12]
            or getattr(source, "page", None) != stored.page
            or getattr(source, "kind", None) != stored.kind
            or getattr(source, "text", None) != stored.text
        ):
            raise WorkerAPIError(
                502, "invalid_strategy_result", "Retrieval returned invalid citations"
            )
        worker_citations.append(
            WorkerCitation(
                document_id=document.document_id,
                page=stored.page,
                chunk_id=stored.id,
                asset_id=stored.asset_id,
            )
        )
    return _private_citations(worker_citations, documents)


def _stream_retrieval_error(exc: Exception) -> WorkerAPIError:
    """Map an exception to a safe typed worker error without echoing provider or input text."""
    if isinstance(exc, WorkerAPIError):
        return exc
    if isinstance(exc, WorkerVectorError):
        return WorkerAPIError(
            502, "vector_data_unavailable", "Stored document vectors are unavailable"
        )
    if isinstance(exc, ConfigError):
        return WorkerAPIError(503, "provider_unavailable", "Answer provider is unavailable")
    if isinstance(exc, (WorkerArtifactError, AssetStorageError)):
        return _worker_artifact_error(exc)
    if _provider_quota_exceeded(exc):
        logger.warning(
            "worker private retrieval quota exceeded exception_class=%s", type(exc).__name__
        )
        return _provider_quota_error()
    logger.warning("worker private retrieval failed exception_class=%s", type(exc).__name__)
    return WorkerAPIError(502, "retrieval_failed", "Question could not be answered")


def _encode_event(event: BaseModel) -> bytes:
    return (event.model_dump_json() + "\n").encode("utf-8")


def _stream_answer(answer: PrivateAnswer) -> Iterator[bytes]:
    try:
        yield (AnswerEvent(data=answer).model_dump_json() + "\n").encode("utf-8")
    except Exception:
        yield (
            ErrorEvent(
                error=StreamError(code="stream_failed", message="Answer stream failed")
            ).model_dump_json()
            + "\n"
        ).encode("utf-8")


@app.post(
    "/v1/ask",
    response_class=NDJSONResponse,
    response_model=RetrievalEvent | DeltaEvent | AnswerEvent | ErrorEvent,
    tags=["worker"],
    dependencies=[Depends(require_service_token)],
    responses=_private_error_responses(),
)
def ask_private_documents(
    request: PrivateAskRequest,
    config: Annotated[Config, Depends(get_runtime)],
) -> StreamingResponse:
    strategy = _ask_strategy_name(request.strategy)
    if strategy in {"vector", "hybrid"}:
        _require_hosted_embedding(config)
    if request.stream:
        return _ask_private_stream(request, config, strategy)
    if not _INDEX_GATE.acquire(blocking=False):
        raise WorkerAPIError(429, "worker_busy", "Worker is busy; retry later")
    try:
        with tempfile.TemporaryDirectory(prefix="kanggraph-rag-private-ask-") as temporary:
            run_config = _private_run_config(config, Path(temporary))
            with _track_worker_request(
                _worker_tracker(
                    run_config,
                    label=(f"worker-private-ask-{request.owner_id}-{request.document_ids[0][:12]}"),
                    strategy=strategy,
                    correlation={
                        "owner_id": request.owner_id,
                        "document_ids": list(request.document_ids),
                    },
                ),
                route="ask",
                strategy=strategy,
            ) as tracker:
                store = _worker_store(config)
                documents: list[WorkerDocument] = []
                try:
                    with tracker.stage("worker_artifact_load", documents=len(request.document_ids)):
                        for document_id in request.document_ids:
                            document = store.load_document(request.owner_id, document_id)
                            if document is None:
                                raise WorkerAPIError(
                                    404, "document_not_found", "Document artifacts were not found"
                                )
                            if strategy in {"kg", "hybrid"}:
                                document = replace(
                                    document,
                                    graph=store.load_graph(request.owner_id, document_id),
                                )
                            documents.append(document)
                    with tracker.stage("worker_retrieve", strategy=strategy):
                        if strategy == "kg":
                            result = _STRATEGY_FACTORIES["kg"](store, run_config, tracker).answer(
                                request.question, documents
                            )
                        elif strategy == "vector":
                            result = _vector_answer(
                                request.question, documents, config, tracker, store
                            )
                        else:
                            result = HybridKnowledgeGraphStrategy(
                                store,
                                run_config,
                                tracker,
                                embedder_loader=_load_hybrid_embedder,
                            ).answer(request.question, documents)
                except WorkerAPIError:
                    raise
                except WorkerVectorError:
                    raise WorkerAPIError(
                        502, "vector_data_unavailable", "Stored document vectors are unavailable"
                    ) from None
                except ConfigError:
                    raise WorkerAPIError(
                        503, "provider_unavailable", "Answer provider is unavailable"
                    ) from None
                except (WorkerArtifactError, AssetStorageError) as exc:
                    raise _worker_artifact_error(exc) from None
                except Exception as exc:
                    if _provider_quota_exceeded(exc):
                        logger.warning(
                            "worker private retrieval quota exceeded exception_class=%s",
                            type(exc).__name__,
                        )
                        raise _provider_quota_error() from None
                    logger.warning(
                        "worker private retrieval failed exception_class=%s", type(exc).__name__
                    )
                    raise WorkerAPIError(
                        502, "retrieval_failed", "Question could not be answered"
                    ) from None
                answer = _validate_worker_answer(result, documents, request.document_ids, strategy)
        return NDJSONResponse(_stream_answer(answer))
    finally:
        _INDEX_GATE.release()


def _ask_private_stream(
    request: PrivateAskRequest, config: Config, strategy: StrategyName
) -> StreamingResponse:
    """Prepare retrieval under the gate, then stream retrieval, deltas and one terminal event."""
    if not _INDEX_GATE.acquire(blocking=False):
        raise WorkerAPIError(429, "worker_busy", "Worker is busy; retry later")
    temporary: tempfile.TemporaryDirectory[str] | None = None
    tracker: Tracker | None = None
    released = False
    telemetry = {"status": "ok", "error_code": None}

    def cleanup() -> None:
        nonlocal released
        if released:
            return
        released = True
        if tracker is not None:
            _persist_worker_telemetry(tracker, route="ask", strategy=strategy, **telemetry)
            try:
                tracker.close()
            except Exception:
                pass
        if temporary is not None:
            try:
                temporary.cleanup()
            except Exception:
                pass
        _INDEX_GATE.release()

    try:
        temporary = tempfile.TemporaryDirectory(prefix="kanggraph-rag-private-ask-")
        run_config = _private_run_config(config, Path(temporary.name))
        tracker = _worker_tracker(
            run_config,
            label=f"worker-private-ask-{request.owner_id}-{request.document_ids[0][:12]}",
            strategy=strategy,
            correlation={
                "owner_id": request.owner_id,
                "document_ids": list(request.document_ids),
            },
        )
        store = _worker_store(config)
        documents: list[WorkerDocument] = []
        prepared: PreparedAnswer | None = None
        fallback_answer: PrivateAnswer | None = None
        try:
            with tracker.stage("worker_artifact_load", documents=len(request.document_ids)):
                for document_id in request.document_ids:
                    document = store.load_document(request.owner_id, document_id)
                    if document is None:
                        raise WorkerAPIError(
                            404, "document_not_found", "Document artifacts were not found"
                        )
                    if strategy in {"kg", "hybrid"}:
                        document = replace(
                            document,
                            graph=store.load_graph(request.owner_id, document_id),
                        )
                    documents.append(document)
            with tracker.stage("worker_retrieve", strategy=strategy):
                if strategy == "kg":
                    strategy_object = _STRATEGY_FACTORIES["kg"](store, run_config, tracker)
                    prepare_method = getattr(strategy_object, "prepare", None)
                    if callable(prepare_method):
                        prepared = cast(PreparedAnswer, prepare_method(request.question, documents))
                    else:
                        fallback_answer = _validate_worker_answer(
                            strategy_object.answer(request.question, documents),
                            documents,
                            request.document_ids,
                            strategy,
                        )
                elif strategy == "vector":
                    prepared = _vector_prepare(
                        request.question, documents, run_config, tracker, store
                    )
                else:
                    prepared = HybridKnowledgeGraphStrategy(
                        store,
                        run_config,
                        tracker,
                        embedder_loader=_load_hybrid_embedder,
                    ).prepare(request.question, documents)
        except Exception as exc:
            mapped = _stream_retrieval_error(exc)
            telemetry["status"] = "error"
            telemetry["error_code"] = mapped.code
            raise mapped from None
        if prepared is not None:
            sources = _retrieved_private_citations(
                prepared.retrieved, documents, pre_budget=prepared.pre_budget
            )
        else:
            assert fallback_answer is not None
            sources = [
                PrivateCitation(**citation.model_dump()) for citation in fallback_answer.citations
            ]

        def events() -> Iterator[bytes]:
            try:
                yield _encode_event(RetrievalEvent(data=RetrievalData(sources=sources)))
                if prepared is None:
                    assert fallback_answer is not None
                    yield _encode_event(AnswerEvent(data=fallback_answer))
                    return
                result = None
                for item in stream_prepared(prepared, config=run_config, tracker=tracker):
                    if isinstance(item, AnswerDelta):
                        yield _encode_event(DeltaEvent(data=DeltaData(text=item.text)))
                    elif isinstance(item, AnswerComplete):
                        result = item.result
                if result is None:
                    raise WorkerAPIError(502, "retrieval_failed", "Question could not be answered")
                validated = _validate_worker_answer(
                    worker_answer(result, documents),
                    documents,
                    request.document_ids,
                    strategy,
                )
                yield _encode_event(AnswerEvent(data=validated))
            except Exception as exc:
                error = _stream_retrieval_error(exc)
                telemetry["status"] = "error"
                telemetry["error_code"] = error.code
                yield _encode_event(
                    ErrorEvent(error=StreamError(code=error.code, message=error.message))
                )
            finally:
                cleanup()

        return NDJSONResponse(events(), background=BackgroundTask(cleanup))
    except Exception as exc:
        mapped = _stream_retrieval_error(exc)
        if telemetry["status"] == "ok":
            telemetry["status"] = "error"
            telemetry["error_code"] = mapped.code
        cleanup()
        raise mapped from None


def _load_hybrid_embedder(embedding, tracker):
    try:
        return load_embedder(embedding, tracker)
    except ConfigError:
        raise WorkerAPIError(
            503, "embedding_unavailable", "Hosted vector embeddings are unavailable"
        ) from None


def _vector_prepare(
    question: str,
    documents: Sequence[WorkerDocument],
    config: Config,
    tracker: Tracker,
    store: WorkerObjectStore,
) -> PreparedAnswer:
    index = load_document_vectors(store, documents, config, tracker)
    try:
        embedder = load_embedder(config.vector_embedding, tracker)
    except ConfigError:
        raise WorkerAPIError(
            503, "embedding_unavailable", "Hosted vector embeddings are unavailable"
        ) from None
    retriever = VectorRetriever(index, QuestionEmbedder(embedder), tracker, config.retrieval.top_k)
    # The evaluation adapter passes this same bound into ask(); worker and harness agree.
    return prepare_answer(
        None,
        question,
        config=config,
        tracker=tracker,
        retriever=retriever,
        max_context_chars=config.retrieval.context_max_chars,
    )


def _vector_answer(
    question: str,
    documents: Sequence[WorkerDocument],
    config: Config,
    tracker: Tracker,
    store: WorkerObjectStore,
) -> WorkerAnswer:
    prepared = _vector_prepare(question, documents, config, tracker, store)
    result = answer_prepared(prepared, config=config, tracker=tracker)
    return worker_answer(result, documents)


def _verified_crop_source(store: WorkerObjectStore, document: WorkerDocument) -> bytes:
    loader = getattr(store, "load_source", None)
    try:
        if callable(loader):
            source = loader(document.owner_id, document.document_id)
        else:
            key = f"docs/{document.owner_id}/{document.document_id}/source.pdf"
            source = store.load_asset(document.owner_id, document.document_id, key)
    except (ConfigError, WorkerArtifactError, AssetStorageError) as exc:
        raise _worker_artifact_error(exc) from None
    if (
        not isinstance(source, bytes)
        or not source.startswith(b"%PDF-")
        or hashlib.sha256(source).hexdigest() != document.document_id
    ):
        raise WorkerAPIError(502, "artifact_invalid", "Stored source document is invalid")
    return source


@serialized_pdfium()
def _render_pdf_png(
    source: bytes,
    document: WorkerDocument,
    page_number: int,
    bbox: Any | None,
) -> bytes:
    pdf = None
    page = None
    try:
        import pypdfium2 as pdfium

        pdf = pdfium.PdfDocument(source)
        if len(pdf) != document.num_pages:
            raise WorkerAPIError(502, "artifact_invalid", "Stored source document is invalid")
        page = pdf[page_number - 1]
        width, height = float(page.get_width()), float(page.get_height())
        if not all(math.isfinite(value) and value > 0 for value in (width, height)):
            raise WorkerAPIError(502, "artifact_invalid", "Stored source document is invalid")
        if bbox is None:
            crop = (0.0, 0.0, 0.0, 0.0)
            area_width, area_height = width, height
        else:
            x0 = min(max(float(bbox.x0), 0.0), width)
            x1 = min(max(float(bbox.x1), 0.0), width)
            y0 = min(max(float(bbox.y0), 0.0), height)
            y1 = min(max(float(bbox.y1), 0.0), height)
            if x0 >= x1 or y0 >= y1:
                raise WorkerAPIError(422, "crop_mismatch", "Asset bbox is outside the page")
            crop = (x0, height - y1, width - x1, y0)
            area_width, area_height = x1 - x0, y1 - y0
        # Bound raster memory and PNG size for pathological page dimensions.
        scale = min(2.0, 2400.0 / max(area_width, area_height))
        if not math.isfinite(scale) or scale <= 0:
            raise WorkerAPIError(502, "crop_failed", "Document crop could not be created")
        # pypdfium2 accepts a fractional scale even though its stub types it as int.
        bitmap = page.render(scale=cast(Any, scale), crop=crop)
        image = bitmap.to_pil()
        output = io.BytesIO()
        image.save(output, format="PNG")
        return output.getvalue()
    except WorkerAPIError:
        raise
    except Exception:
        raise WorkerAPIError(502, "crop_failed", "Document crop could not be created") from None
    finally:
        if page is not None:
            try:
                page.close()
            except Exception:
                pass
        if pdf is not None:
            try:
                pdf.close()
            except Exception:
                pass


def _as_png(data: bytes, content_type: str) -> bytes:
    png_magic = b"\x89PNG\r\n\x1a\n"
    if data.startswith(png_magic):
        return data
    if not content_type.startswith("image/"):
        raise WorkerAPIError(502, "artifact_invalid", "Stored document artifacts are invalid")
    try:
        from PIL import Image

        with Image.open(io.BytesIO(data)) as image:
            image.load()
            output = io.BytesIO()
            image.save(output, format="PNG")
            return output.getvalue()
    except Exception:
        raise WorkerAPIError(
            502, "artifact_invalid", "Stored document artifacts are invalid"
        ) from None


def _crop_png(
    store: WorkerObjectStore,
    document: WorkerDocument,
    chunk: Any,
    page_number: int,
) -> bytes:
    if chunk.asset_id is None:
        source = _verified_crop_source(store, document)
        return _render_pdf_png(source, document, page_number, None)
    asset = next(
        (item for item in document.inventory.assets if item.asset_id == chunk.asset_id), None
    )
    if asset is None or asset.page_number != chunk.page or asset.page_number != page_number:
        raise WorkerAPIError(422, "crop_mismatch", "Asset does not match the requested chunk")
    page = next(
        (item for item in document.inventory.pages if item.page_number == page_number), None
    )
    if (
        asset.bbox is not None
        and page is not None
        and page.width_points is not None
        and page.height_points is not None
    ):
        x0 = min(max(asset.bbox.x0, 0.0), page.width_points)
        x1 = min(max(asset.bbox.x1, 0.0), page.width_points)
        y0 = min(max(asset.bbox.y0, 0.0), page.height_points)
        y1 = min(max(asset.bbox.y1, 0.0), page.height_points)
        if x0 >= x1 or y0 >= y1:
            raise WorkerAPIError(422, "crop_mismatch", "Asset bbox is outside the page")
    if asset.object_key is not None:
        prefix = f"docs/{document.owner_id}/{document.document_id}/"
        relative = asset.object_key[len(prefix) :] if asset.object_key.startswith(prefix) else None
        parts = relative.split("/") if relative is not None else []
        if (
            relative is None
            or any(part in {"", ".", ".."} for part in parts)
            or "assets" not in parts
        ):
            raise WorkerAPIError(502, "artifact_invalid", "Stored asset key is invalid")
        try:
            data = store.load_asset(document.owner_id, document.document_id, asset.object_key)
        except (ConfigError, WorkerArtifactError, AssetStorageError) as exc:
            raise _worker_artifact_error(exc) from None
        if (
            not data
            or (asset.image_size_bytes is not None and len(data) != asset.image_size_bytes)
            or (
                asset.image_sha256 is not None
                and hashlib.sha256(data).hexdigest() != asset.image_sha256
            )
            or asset.content_type is None
            or not asset.content_type.startswith("image/")
        ):
            raise WorkerAPIError(502, "artifact_invalid", "Stored document artifacts are invalid")
        return _as_png(data, asset.content_type)
    source = _verified_crop_source(store, document)
    return _render_pdf_png(source, document, page_number, asset.bbox)


def _crop_artifact_error(exc: Exception) -> WorkerAPIError:
    if isinstance(exc, WorkerAPIError):
        return exc
    if isinstance(exc, ConfigError):
        return _worker_artifact_error(exc)
    if isinstance(exc, (WorkerArtifactError, AssetStorageError)):
        return _worker_artifact_error(exc)
    logger.warning("worker private crop failed exception_class=%s", type(exc).__name__)
    return WorkerAPIError(502, "crop_failed", "Document crop could not be created")


@app.post(
    "/v1/crop",
    response_class=Response,
    tags=["worker"],
    dependencies=[Depends(require_service_token)],
    responses={
        200: {"content": {"image/png": {}}, "description": "PNG crop of the cited evidence"},
        **_private_error_responses(),
    },
)
def crop_private_document(
    request: PrivateCropRequest,
    config: Annotated[Config, Depends(get_runtime)],
) -> Response:
    # Browsers request all citation thumbnails together; serialize short bursts.
    if not _INDEX_GATE.acquire(timeout=2):
        raise WorkerAPIError(429, "worker_busy", "Worker is busy; retry later")
    try:
        try:
            store = _worker_store(config)
            document = store.load_document(request.owner_id, request.document_id)
        except Exception as exc:
            raise _crop_artifact_error(exc) from None
        if document is None:
            raise WorkerAPIError(404, "document_not_found", "Document artifacts were not found")
        if not 1 <= request.page <= document.num_pages:
            raise WorkerAPIError(422, "crop_mismatch", "Page is outside the stored document")
        chunk = next((item for item in document.chunks if item.id == request.chunk_id), None)
        if chunk is None:
            raise WorkerAPIError(404, "chunk_not_found", "Document chunk was not found")
        if chunk.page != request.page:
            raise WorkerAPIError(
                422, "crop_mismatch", "Chunk page does not match the requested page"
            )
        try:
            png = _crop_png(store, document, chunk, request.page)
        except Exception as exc:
            raise _crop_artifact_error(exc) from None
        if len(png) > MAX_WORKER_CROP_BYTES:
            raise WorkerAPIError(413, "crop_too_large", "Crop image exceeds the size limit")
        return Response(content=png, media_type="image/png")
    finally:
        _INDEX_GATE.release()


@app.post(
    "/v1/answer",
    response_model=AnswerResponse,
    response_model_exclude_none=True,
    tags=["worker"],
    dependencies=[Depends(require_service_token)],
    responses={
        409: {"description": "The supplied index fingerprint is stale"},
        413: {"description": "The PDF, index, or request exceeds a configured limit"},
        429: {"description": "The worker is busy indexing another PDF"},
    },
)
def answer_document(
    request: AnswerRequest,
    config: Annotated[Config, Depends(get_runtime)],
) -> AnswerResponse:
    if request.index is not None:
        logger.info("worker answer input=index")
        try:
            index = deserialize_index(request.index, config_fingerprint(config))
        except StaleIndexArtifact:
            raise HTTPException(
                status_code=409, detail="Document index configuration is stale"
            ) from None
        except IndexArtifactTooLarge:
            raise HTTPException(
                status_code=413, detail="Document index exceeds the size limit"
            ) from None
        except IndexArtifactError:
            raise HTTPException(status_code=422, detail="Document index is invalid") from None
        if index.num_pages > config.worker.max_pages:
            raise HTTPException(status_code=413, detail="PDF exceeds the configured page limit")
        return _answer_index(index, request.question, config)

    if not _INDEX_GATE.acquire(blocking=False):
        raise HTTPException(status_code=429, detail="Worker is busy; retry later")
    try:
        logger.info("worker answer input=pdf")
        return _answer_pdf(request.pdf_base64 or "", request.question, config)
    finally:
        _INDEX_GATE.release()


def _answer_pdf(pdf_base64: str, question: str, config: Config) -> AnswerResponse:
    encoded_limit = 4 * ((config.worker.max_pdf_bytes + 2) // 3)
    if len(pdf_base64) > encoded_limit:
        raise HTTPException(status_code=413, detail="PDF exceeds the configured file-size limit")
    try:
        content = base64.b64decode(pdf_base64, validate=True)
    except (binascii.Error, ValueError):
        raise HTTPException(status_code=422, detail="PDF payload is not valid base64") from None
    if len(content) > config.worker.max_pdf_bytes:
        raise HTTPException(status_code=413, detail="PDF exceeds the configured file-size limit")
    if not content.startswith(b"%PDF-"):
        raise HTTPException(status_code=422, detail="Uploaded content is not a valid PDF")

    with tempfile.TemporaryDirectory(prefix="kanggraph-rag-answer-") as temporary:
        root = Path(temporary)
        source_path = root / "source.pdf"
        source_path.write_bytes(content)
        page_count = _page_count(source_path, config.worker.max_pages)
        if page_count > config.worker.max_pages:
            raise HTTPException(status_code=413, detail="PDF exceeds the configured page limit")
        run_config = replace(config, paths=PathsConfig(str(root / "cache"), str(root / "runs")))
        with Tracker.create(
            run_config.paths.runs_dir,
            pricing=run_config.llm.pricing,
            label="worker-answer-pdf",
            embedding_pricing=run_config.embedding.pricing,
            reported_cost_policy=run_config.llm.reported_cost_policy,
        ) as tracker:
            try:
                index = index_pdf(source_path, run_config, tracker=tracker)
            except ConfigError:
                raise HTTPException(
                    status_code=503, detail="Document processing provider is unavailable"
                ) from None
            except Exception as exc:
                logger.warning("worker indexing failed exception_class=%s", type(exc).__name__)
                raise HTTPException(status_code=502, detail="PDF could not be processed") from None
            if index.num_pages > config.worker.max_pages:
                raise HTTPException(status_code=413, detail="PDF exceeds the configured page limit")
            try:
                artifact = serialize_index(index, config_fingerprint(config))
            except IndexArtifactTooLarge:
                raise HTTPException(
                    status_code=413, detail="Document index exceeds the size limit"
                ) from None
            except IndexArtifactError:
                raise HTTPException(
                    status_code=502, detail="Document index could not be saved"
                ) from None
            return _answer_with_tracker(index, question, config, tracker, artifact)


@serialized_pdfium()
def _page_count(path: Path, max_pages: int) -> int:
    document = None
    try:
        import pypdfium2 as pdfium

        document = pdfium.PdfDocument(str(path))
        count = len(document)
        if count < 1:
            raise ValueError("PDF has no pages")
        if count > max_pages:
            return count
        for page_number in range(count):
            page = document[page_number]
            width, height = page.get_width(), page.get_height()
            page.close()
            if not math.isfinite(width) or not math.isfinite(height) or width <= 0 or height <= 0:
                raise ValueError("PDF page dimensions are invalid")
        return count
    except Exception:
        raise HTTPException(
            status_code=422, detail="Uploaded content is not a readable PDF"
        ) from None
    finally:
        if document is not None:
            document.close()


def _answer_index(index: DocIndex, question: str, config: Config) -> AnswerResponse:
    with tempfile.TemporaryDirectory(prefix="kanggraph-rag-ask-") as temporary:
        run_config = replace(
            config,
            paths=PathsConfig(str(Path(temporary) / "cache"), str(Path(temporary) / "runs")),
        )
        with Tracker.create(
            run_config.paths.runs_dir,
            pricing=run_config.llm.pricing,
            label="worker-answer-index",
            embedding_pricing=run_config.embedding.pricing,
            reported_cost_policy=run_config.llm.reported_cost_policy,
        ) as tracker:
            return _answer_with_tracker(index, question, run_config, tracker, None)


def _answer_with_tracker(
    index: DocIndex,
    question: str,
    config: Config,
    tracker: Tracker,
    artifact: str | None,
) -> AnswerResponse:
    try:
        result = ask(index, question, config=config, tracker=tracker)
    except ConfigError:
        raise HTTPException(status_code=503, detail="Answer provider is unavailable") from None
    except Exception as exc:
        logger.warning("worker answering failed exception_class=%s", type(exc).__name__)
        raise HTTPException(status_code=502, detail="Question could not be answered") from None

    pages: list[int] = []
    seen: set[int] = set()
    for page in result.cited_pages:
        if type(page) is not int or not 1 <= page <= index.num_pages:
            raise HTTPException(
                status_code=502, detail="Answer provider returned invalid citations"
            )
        if page not in seen:
            pages.append(page)
            seen.add(page)
    return AnswerResponse(
        answer=result.answer,
        citations=[Citation(page=page) for page in pages],
        index=artifact,
    )


@app.get("/openapi.json", include_in_schema=False, dependencies=[Depends(require_service_token)])
def protected_openapi():
    return JSONResponse(app.openapi())


def serve() -> None:
    import uvicorn

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        force=True,
    )
    logging.getLogger("kanggraph_rag").setLevel(logging.INFO)
    uvicorn.run(
        "kanggraph_rag.service:app",
        host=os.environ.get("RAG_BIND_HOST", "127.0.0.1"),
        port=int(os.environ.get("PORT", "8080")),
        access_log=False,
    )
