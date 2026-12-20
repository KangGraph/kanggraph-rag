"""Configuration. Provider and model live in a TOML file, never in code."""

from __future__ import annotations

import os
import re
import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from .provider_cost import cost_policy

DEFAULT_CONFIG_NAME = "kanggraph-rag.toml"
MAX_WORKER_PDF_BYTES = 5 * 1024 * 1024
MAX_WORKER_PAGES = 50
MAX_WORKER_CONCURRENT_INDEXES = 1
MAX_WORKER_PARSE_TIMEOUT_S = 120.0
MAX_WORKER_LLM_TIMEOUT_S = 120.0
MAX_WORKER_OUTPUT_TOKENS = 2048
MAX_WORKER_QUESTION_CHARS = 4000
MAX_WORKER_ASK_DOCUMENTS = 5
MAX_WORKER_INDEX_BYTES = 8 * 1024 * 1024
MAX_WORKER_CROP_BYTES = 4 * 1024 * 1024


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class Pricing:
    """USD per 1M tokens. ``None`` means unknown: cost is then logged as null, never 0."""

    input: float | None = None
    output: float | None = None
    cached_input: float | None = None


@dataclass(frozen=True)
class LLMConfig:
    # "openai-compatible" keeps the existing router behaviour; "opencode-go" adds that client's
    # required identification and session headers without changing the endpoint or key source.
    provider: str = "openai-compatible"
    base_url: str = "https://kiyararouter.web.id/v1"
    model: str = "deepseek-ai/deepseek-v4.1-flash"
    api_key_env: str = "AI_API_KEY"  # name of the env var; the key itself never goes in a file
    temperature: float = 0.0
    max_output_tokens: int = 1024
    timeout_s: float = 120.0
    # Passed through to the provider as-is. The default switches thinking off for the default
    # router and model (measured: reasoning tokens 17-39 per call without it, 0 with it). It is
    # provider-specific: when you change base_url or model, set extra_body = {} or the right
    # switch, and check reasoning_tokens in the run log to confirm it worked.
    extra_body: dict[str, Any] = field(default_factory=lambda: {"thinking": {"type": "disabled"}})
    pricing: Pricing = field(default_factory=Pricing)
    reported_cost_policy: str = "unknown"

    def __post_init__(self) -> None:
        try:
            cost_policy(self.reported_cost_policy)
        except ValueError as exc:
            raise ConfigError(f"[llm] {exc}") from None

    def api_key(self) -> str:
        key = os.environ.get(self.api_key_env)
        if not key:
            raise ConfigError(f"Environment variable {self.api_key_env} is not set")
        return key


@dataclass(frozen=True)
class EmbeddingConfig:
    provider: str = "sentence-transformers"
    model: str = "BAAI/bge-m3"
    version: str | None = None
    device: str = "cpu"
    batch_size: int = 8
    max_seq_length: int = 1024  # longer chunks are truncated for embedding only, never for answers
    base_url: str = "https://api.openai.com/v1"
    api_key_env: str = "OPENAI_API_KEY"
    pricing: Pricing = field(default_factory=Pricing)

    def api_key(self) -> str:
        key = os.environ.get(self.api_key_env)
        if not key:
            raise ConfigError(f"Environment variable {self.api_key_env} is not set")
        return key


@dataclass(frozen=True)
class RetrievalConfig:
    top_k: int = 5
    backend: str = "numpy"
    # Formatted-excerpt character budget for the context sent to the answer model. Shared by
    # Configuration B's worker and evaluation paths; characters, not tokens.
    context_max_chars: int = 12000


@dataclass(frozen=True)
class ChunkingConfig:
    max_chars: int = 1200  # consecutive same-page text items are merged up to this size


@dataclass(frozen=True)
class ParserConfig:
    provider: str = "docling"
    ocr: bool = False
    # Local tesseract OCR for raster-dominated pages whose text and assets are missing or
    # fragmentary. False keeps the full-page visual fallback but never runs local OCR.
    selective_ocr: bool = True
    # Per-document cap on Docling full-page fallback assets (and therefore paid captions and OCR
    # attempts). 0 explicitly disables the whole visual fallback for Docling.
    visual_fallback_max_pages: int = 25
    tier: str = "agentic"
    version: str = "latest"
    api_key_env: str = "LLAMA_CLOUD_API_KEY"
    timeout_s: float = MAX_WORKER_PARSE_TIMEOUT_S

    def __post_init__(self) -> None:
        if type(self.visual_fallback_max_pages) is not int or self.visual_fallback_max_pages < 0:
            raise ConfigError(
                "[parser] visual_fallback_max_pages must be an integer of at least 0, got "
                f"{self.visual_fallback_max_pages}"
            )

    def api_key(self) -> str:
        key = os.environ.get(self.api_key_env)
        if not key:
            raise ConfigError(f"Environment variable {self.api_key_env} is not set")
        return key


@dataclass(frozen=True)
class AssetCaptionConfig:
    extra_body: dict[str, Any] = field(default_factory=lambda: {"thinking": {"type": "disabled"}})
    # Reasoning tokens count against the output cap, so a caption model that cannot disable
    # thinking needs its own budget. ``None`` keeps the ``[llm]`` cap.
    max_output_tokens: int | None = None
    # ``None`` keeps ``[llm].temperature``; a benchmark sets 0 so captions are reproducible.
    temperature: float | None = None
    # ``None`` keeps ``[llm].timeout_s``; a stall must bound sooner than a dead call.
    timeout_s: float | None = None
    # Captions are network-bound, so a bounded pool is the lever on preparation time. 1 keeps the
    # serial path; concurrency cannot change prepared content, so it is not part of the identity.
    concurrency: int = 1

    def __post_init__(self) -> None:
        if self.concurrency < 1:
            raise ConfigError(
                f"[asset_caption] concurrency must be at least 1, got {self.concurrency}"
            )


@dataclass(frozen=True)
class ExtractionConfig:
    """Entity extraction from page text and original images (KAN-15).

    GLM-5.3-Flash cannot disable reasoning on this router, and reasoning tokens count against the
    output cap, so extraction takes its own budget: a cap sized for reasoning plus a JSON reply,
    and the documented lowest reasoning depth. ``model = None`` keeps ``[llm].model`` so nothing
    diverges silently; set a cheaper id explicitly and record it.
    """

    model: str | None = None
    extra_body: dict[str, Any] = field(default_factory=lambda: {"reasoning_effort": "low"})
    max_output_tokens: int = 8192
    # ``None`` keeps ``[llm].temperature``; a benchmark sets 0 so extraction is reproducible.
    temperature: float | None = None
    # ``None`` keeps ``[llm].timeout_s``. No timeout, price or concurrency value can change
    # extracted content, so none of them belongs in the extraction cache key.
    timeout_s: float | None = None
    concurrency: int = 1
    pricing: Pricing = field(default_factory=Pricing)

    def __post_init__(self) -> None:
        if self.max_output_tokens < 1:
            raise ConfigError(
                f"[extraction] max_output_tokens must be at least 1, got {self.max_output_tokens}"
            )
        if self.concurrency < 1:
            raise ConfigError(
                f"[extraction] concurrency must be at least 1, got {self.concurrency}"
            )


@dataclass(frozen=True)
class GraphConfig:
    """Configuration C retrieval: pure graph, no embeddings (KAN-16).

    ``hops`` bounds how far expansion walks from a seed, ``max_seeds`` caps each of the three seed
    sources, ``max_nodes`` bounds both the expanded node set and the context chunk count,
    ``max_image_assets`` caps how many original crops ride along with the text, ``fts_limit`` caps
    the keyword search's raw hits before they are resolved to nodes, and ``question_analysis``
    chooses between the paid analysis call and the deterministic ablation. ``rerank`` is ``"none"``
    (the graph's own order, the default) or ``"bm25"``, which reorders the chunks the context
    already selected by their BM25 match to the question without changing which chunks are chosen.
    """

    hops: int = 2
    max_seeds: int = 12
    max_nodes: int = 40
    max_image_assets: int = 3
    question_analysis: str = "llm"
    fts_limit: int = 20
    rerank: str = "none"

    def __post_init__(self) -> None:
        for name, value, minimum in (
            ("hops", self.hops, 0),
            ("max_seeds", self.max_seeds, 1),
            ("max_nodes", self.max_nodes, 1),
            ("max_image_assets", self.max_image_assets, 0),
            ("fts_limit", self.fts_limit, 1),
        ):
            if type(value) is not int or value < minimum:
                raise ConfigError(f"[graph].{name} must be an integer of at least {minimum}")
        if self.question_analysis not in {"llm", "deterministic"}:
            raise ConfigError('[graph].question_analysis must be "llm" or "deterministic"')
        if self.rerank not in {"none", "bm25"}:
            raise ConfigError('[graph].rerank must be "none" or "bm25"')


@dataclass(frozen=True)
class AssetStorageConfig:
    endpoint_url_env: str = "RAG_ASSET_S3_ENDPOINT_URL"
    bucket_env: str = "RAG_ASSET_S3_BUCKET"
    access_key_env: str = "RAG_ASSET_S3_ACCESS_KEY_ID"
    secret_key_env: str = "RAG_ASSET_S3_SECRET_ACCESS_KEY"
    region_env: str = "RAG_ASSET_S3_REGION"

    def settings(self) -> tuple[str, str, str, str, str]:
        names = (
            self.endpoint_url_env,
            self.bucket_env,
            self.access_key_env,
            self.secret_key_env,
            self.region_env,
        )
        values = tuple(os.environ.get(name, "") for name in names)
        if not all(values):
            missing = [name for name, value in zip(names, values, strict=True) if not value]
            raise ConfigError(
                f"Asset storage environment variable(s) not set: {', '.join(missing)}"
            )
        endpoint, bucket, access_key, secret_key, region = values
        parsed = urlsplit(endpoint)
        if (
            parsed.scheme not in {"https", "http"}
            or not parsed.hostname
            or parsed.query
            or parsed.fragment
            or parsed.username
            or parsed.password
        ):
            raise ConfigError("Asset storage endpoint URL is invalid")
        if parsed.scheme == "http" and parsed.hostname not in {"localhost", "127.0.0.1", "::1"}:
            raise ConfigError("Asset storage requires HTTPS except for local endpoints")
        if not re.fullmatch(r"[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]", bucket):
            raise ConfigError("Asset storage bucket name is invalid")
        return endpoint, bucket, access_key, secret_key, region


@dataclass(frozen=True)
class WorkerConfig:
    max_pdf_bytes: int = MAX_WORKER_PDF_BYTES
    max_pages: int = MAX_WORKER_PAGES


@dataclass(frozen=True)
class PathsConfig:
    cache_dir: str = ".cache"
    runs_dir: str = "runs"


@dataclass(frozen=True)
class Config:
    llm: LLMConfig = field(default_factory=LLMConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    # Hosted embeddings for the vector strategy only; the legacy ``embedding`` stays separate.
    vector_embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    chunking: ChunkingConfig = field(default_factory=ChunkingConfig)
    parser: ParserConfig = field(default_factory=ParserConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)
    worker: WorkerConfig = field(default_factory=WorkerConfig)
    asset_caption: AssetCaptionConfig = field(default_factory=AssetCaptionConfig)
    extraction: ExtractionConfig = field(default_factory=ExtractionConfig)
    graph: GraphConfig = field(default_factory=GraphConfig)
    asset_storage: AssetStorageConfig = field(default_factory=AssetStorageConfig)


def _build(cls: type, data: dict[str, Any], section: str):
    unknown = set(data) - {f.name for f in fields(cls)}
    if unknown:
        raise ConfigError(f"Unknown key(s) in [{section}]: {', '.join(sorted(unknown))}")
    return cls(**data)


def parse_config(data: dict[str, Any]) -> Config:
    data = dict(data)
    sections = {
        "llm",
        "embedding",
        "vector_embedding",
        "retrieval",
        "chunking",
        "parser",
        "paths",
        "worker",
        "asset_caption",
        "extraction",
        "graph",
        "asset_storage",
    }
    unknown = set(data) - sections
    if unknown:
        raise ConfigError(f"Unknown section(s): {', '.join(sorted(unknown))}")

    llm = dict(data.get("llm", {}))
    pricing = _build(Pricing, dict(llm.pop("pricing", {})), "llm.pricing")
    embedding = dict(data.get("embedding", {}))
    embedding_pricing = _build(Pricing, dict(embedding.pop("pricing", {})), "embedding.pricing")
    vector_embedding = dict(data.get("vector_embedding", {}))
    vector_embedding_pricing = _build(
        Pricing, dict(vector_embedding.pop("pricing", {})), "vector_embedding.pricing"
    )
    extraction = dict(data.get("extraction", {}))
    extraction_pricing = _build(Pricing, dict(extraction.pop("pricing", {})), "extraction.pricing")
    return Config(
        llm=_build(LLMConfig, {**llm, "pricing": pricing}, "llm"),
        embedding=_build(EmbeddingConfig, {**embedding, "pricing": embedding_pricing}, "embedding"),
        vector_embedding=_build(
            EmbeddingConfig,
            {**vector_embedding, "pricing": vector_embedding_pricing},
            "vector_embedding",
        ),
        retrieval=_build(RetrievalConfig, dict(data.get("retrieval", {})), "retrieval"),
        chunking=_build(ChunkingConfig, dict(data.get("chunking", {})), "chunking"),
        parser=_build(ParserConfig, dict(data.get("parser", {})), "parser"),
        paths=_build(PathsConfig, dict(data.get("paths", {})), "paths"),
        worker=_build(WorkerConfig, dict(data.get("worker", {})), "worker"),
        asset_caption=_build(
            AssetCaptionConfig, dict(data.get("asset_caption", {})), "asset_caption"
        ),
        extraction=_build(
            ExtractionConfig, {**extraction, "pricing": extraction_pricing}, "extraction"
        ),
        graph=_build(GraphConfig, dict(data.get("graph", {})), "graph"),
        asset_storage=_build(
            AssetStorageConfig, dict(data.get("asset_storage", {})), "asset_storage"
        ),
    )


def load_config(path: str | Path | None = None) -> Config:
    """Load ``path``. With no path, use ``./kanggraph-rag.toml`` if it exists, else defaults."""
    if path is None:
        candidate = Path(DEFAULT_CONFIG_NAME)
        if not candidate.exists():
            return Config()
        path = candidate
    with Path(path).open("rb") as handle:
        return parse_config(tomllib.load(handle))
