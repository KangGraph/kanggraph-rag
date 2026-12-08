"""Authenticated adapter for the backend document endpoints; no model scoring."""

import os
import time
from pathlib import Path
from uuid import UUID, uuid4

import httpx
from pydantic import BaseModel, Field
from pypdf import PdfReader

from kanggraph_rag.eval.io import file_hash, inside
from kanggraph_rag.eval.pipelines.chat_stream import parse_chat_stream
from kanggraph_rag.eval.schemas import Page, PipelineResult, Record


class BackendOptions(Record):
    base_url_env: str = "KG_EVAL_BACKEND_URL"
    session_env: str = "KG_EVAL_BACKEND_SESSION"
    accept_processing: bool = False
    request_timeout_seconds: float = Field(default=60, gt=0, le=120)
    answer_timeout_seconds: float = Field(default=300, gt=0, le=7200)
    model_id: str | None = Field(default=None, min_length=1, max_length=128)


class Limits(BaseModel):
    enabled: bool = Field(strict=True)
    maxUploadBytes: int = Field(gt=0, strict=True)
    maxPages: int = Field(gt=0, strict=True)


class BackendPipeline:
    mode = "live"
    supports_retrieval = False

    def __init__(
        self,
        options,
        root: Path,
        *,
        client=None,
        event=None,
        clock=time.monotonic,
    ):
        self.options = BackendOptions.model_validate(options)
        self.root = root
        self.clock = clock
        self.event = event or (lambda **data: None)
        self.documents = {}
        self.backend_ids = {}
        self.chat_ids = {}
        self.upload_timings_ms = {}
        self.chat_model_ids = {}
        self._owned_client = client is None
        self.client = client or httpx.Client(follow_redirects=False)
        self.base = os.environ.get(self.options.base_url_env, "").rstrip("/")
        url = httpx.URL(self.base)
        if (
            url.scheme not in ("http", "https")
            or not url.host
            or url.userinfo
            or url.query
            or url.fragment
            or url.path not in ("", "/")
            or (url.scheme == "http" and url.host not in ("localhost", "127.0.0.1", "::1"))
        ):
            self.close()
            raise ValueError("backend URL must be an HTTPS origin or local HTTP origin")

    def close(self):
        if self._owned_client:
            self.client.close()

    def _headers(self):
        token = os.environ.get(self.options.session_env, "")
        if not token or any(c in token for c in "\r\n;"):
            raise ValueError("a valid backend session environment variable is required")
        return {"Cookie": f"kg_session={token}"}

    def _request(self, method, route, *, timeout=None, **kwargs):
        headers = self._headers()
        try:
            response = self.client.request(
                method,
                self.base + "/api/v1/" + route,
                headers=headers,
                follow_redirects=False,
                timeout=timeout or self.options.request_timeout_seconds,
                **kwargs,
            )
        except httpx.HTTPError:
            raise RuntimeError("backend request failed or timed out") from None
        if not 200 <= response.status_code < 300:
            # Do not expose server bodies, cookies or credentials in the run log.
            raise RuntimeError(f"backend {method} {route}: HTTP {response.status_code}")
        try:
            return response.json()
        except ValueError:
            raise RuntimeError("backend returned invalid JSON") from None

    def prepare(self, documents):
        if not self.options.accept_processing:
            raise ValueError("explicit processing consent is required")
        session = self._request("GET", "auth/session")
        if not isinstance(session, dict) or not session.get("user"):
            raise ValueError("backend session is not authenticated")
        limits = Limits.model_validate(self._request("GET", "documents/config"))
        if not limits.enabled:
            raise ValueError("backend document RAG is disabled or not configured")
        # Validate every document before sending the first upload.
        for doc in documents:
            path = inside(self.root, doc.pdf_path)
            if path.stat().st_size > min(limits.maxUploadBytes, 5 * 1024 * 1024):
                raise ValueError(f"document exceeds backend upload limit: {doc.document_id}")
            if not doc.sha256 or file_hash(path) != doc.sha256:
                raise ValueError("document checksum mismatch")
            pages = len(PdfReader(path).pages)
            if pages != doc.page_count or pages > min(limits.maxPages, 10):
                raise ValueError(
                    f"document page count exceeds limit or differs from manifest: {doc.document_id}"
                )
        for doc in documents:
            begin = self.clock()
            with inside(self.root, doc.pdf_path).open("rb") as stream:
                value = self._request(
                    "POST",
                    "documents",
                    data={"acceptProcessing": "true"},
                    files={"file": ("document.pdf", stream, "application/pdf")},
                )
            identity = str(UUID(value["id"]))
            self.backend_ids[doc.document_id] = identity
            self.documents[doc.document_id] = doc
            self.upload_timings_ms[doc.document_id] = (self.clock() - begin) * 1000
            self.event(
                document_id=doc.document_id,
                backend_document_id=identity,
                status="uploaded",
                elapsed_ms=self.upload_timings_ms[doc.document_id],
            )
        return []  # Backend does not report usage; this does not mean zero cost.

    def answer(self, request):
        if len(request.documents) != 1:
            raise ValueError("backend integration currently supports one document per question")
        doc = request.documents[0]
        if self.documents.get(doc.document_id) != doc:
            raise ValueError("document has not been prepared by this adapter")
        if not request.question.strip() or len(request.question) > 4000:
            raise ValueError("backend question must contain 1 to 4000 characters")
        if not self.options.accept_processing:
            raise ValueError("explicit processing consent is required")
        if request.sample_id in self.chat_ids:
            raise ValueError("question already attempted; automatic retries are disabled")
        chat = self._request("POST", "chats")["chat"]
        chat_id = str(UUID(chat["id"]))
        self.chat_ids[request.sample_id] = chat_id
        self.event(status="chat_created", backend_chat_id=chat_id)
        model = self.options.model_id or chat.get("modelId")
        if not isinstance(model, str) or not 1 <= len(model) <= 128:
            raise ValueError("backend returned an invalid chat model ID")
        self.chat_model_ids[request.sample_id] = model
        payload = {
            "messages": [
                {
                    "id": uuid4().hex,
                    "role": "user",
                    "parts": [{"type": "text", "text": request.question}],
                }
            ],
            "modelId": model,
            "ragDocumentId": self.backend_ids[doc.document_id],
            "acceptProcessing": True,
        }
        begin = self.clock()
        try:
            with self.client.stream(
                "POST",
                self.base + f"/api/v1/chats/{chat_id}/stream",
                headers={**self._headers(), "Accept": "text/event-stream"},
                json=payload,
                timeout=self.options.answer_timeout_seconds,
                follow_redirects=False,
            ) as response:
                if response.status_code != 200:
                    raise RuntimeError(f"backend chat stream: HTTP {response.status_code}")
                if (
                    response.headers.get("content-type", "").split(";")[0].strip()
                    != "text/event-stream"
                ):
                    raise ValueError("backend did not return an event stream")
                answer, citations = parse_chat_stream(
                    response.iter_bytes(),
                    self.backend_ids[doc.document_id],
                    doc.page_count,
                    deadline=begin + self.options.answer_timeout_seconds,
                    clock=self.clock,
                )
        except httpx.HTTPError:
            raise RuntimeError(
                "backend chat stream failed or timed out; server processing may continue"
            ) from None
        return PipelineResult(
            response_text=answer,
            retrieved_pages=None,
            citations=[Page(document_id=doc.document_id, page_number=p) for p in citations],
            usage=[],
            timings_ms={"index_and_answer_request": (self.clock() - begin) * 1000},
        )
