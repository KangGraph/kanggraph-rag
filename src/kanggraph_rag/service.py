"""Authenticated, private HTTP entry point for bounded PDF-to-answer requests."""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import logging
import math
import os
import tempfile
import threading
from dataclasses import replace
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Security
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .config import (
    MAX_WORKER_CONCURRENT_INDEXES,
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
from .indexing.store import (
    IndexArtifactError,
    IndexArtifactTooLarge,
    StaleIndexArtifact,
    deserialize_index,
    serialize_index,
)
from .parsing.docling_parser import parser_signature
from .pipeline import ask, index_pdf
from .tracker import Tracker
from .types import DocIndex

SERVICE_TOKEN_ENV = "RAG_SERVICE_TOKEN"
MAX_ANSWER_REQUEST_BYTES = MAX_WORKER_INDEX_BYTES * 2 + 64 * 1024
logger = logging.getLogger(__name__)
_INDEX_GATE = threading.BoundedSemaphore(MAX_WORKER_CONCURRENT_INDEXES)

bearer = HTTPBearer(auto_error=False, scheme_name="BearerAuth")
app = FastAPI(
    title="KangGraph RAG Worker",
    version="1.0.0",
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)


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


class ConfigResponse(BaseModel):
    fingerprint: str


class BoundedAnswerBodyMiddleware:
    """Buffer only the answer endpoint body, rejecting oversized fixed or streamed requests."""

    def __init__(self, app, max_bytes: int) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http" or scope.get("path") != "/v1/answer":
            await self.app(scope, receive, send)
            return

        content_length = next(
            (value for key, value in scope.get("headers", []) if key.lower() == b"content-length"),
            None,
        )
        if content_length is not None:
            try:
                length = int(content_length)
                if length < 0:
                    raise ValueError
                if length > self.max_bytes:
                    await self._reject(send, 413, "Request body exceeds the allowed size")
                    return
            except ValueError:
                await self._reject(send, 400, "Content-Length is invalid")
                return

        body = bytearray()
        more_body = True
        while more_body:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            body.extend(message.get("body", b""))
            if len(body) > self.max_bytes:
                await self._reject(send, 413, "Request body exceeds the allowed size")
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
    async def _reject(send, status_code: int, message: str) -> None:
        body = json.dumps({"detail": message}, separators=(",", ":")).encode()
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


app.add_middleware(BoundedAnswerBodyMiddleware, max_bytes=MAX_ANSWER_REQUEST_BYTES)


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


@app.exception_handler(RequestValidationError)
async def safe_validation_error(_request, _exc):
    return JSONResponse(status_code=422, content={"detail": "Request is invalid"})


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

    uvicorn.run(
        "kanggraph_rag.service:app",
        host=os.environ.get("RAG_BIND_HOST", "127.0.0.1"),
        port=int(os.environ.get("PORT", "8080")),
        access_log=False,
    )
