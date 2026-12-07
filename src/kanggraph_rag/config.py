"""Configuration. Provider and model live in a TOML file, never in code (KAN-5, KAN-6)."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

DEFAULT_CONFIG_NAME = "kanggraph-rag.toml"
MAX_WORKER_PDF_BYTES = 5 * 1024 * 1024
MAX_WORKER_PAGES = 10
MAX_WORKER_CONCURRENT_INDEXES = 1
MAX_WORKER_PARSE_TIMEOUT_S = 120.0
MAX_WORKER_LLM_TIMEOUT_S = 120.0
MAX_WORKER_OUTPUT_TOKENS = 2048
MAX_WORKER_QUESTION_CHARS = 4000
MAX_WORKER_INDEX_BYTES = 8 * 1024 * 1024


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


@dataclass(frozen=True)
class ChunkingConfig:
    max_chars: int = 1200  # consecutive same-page text items are merged up to this size


@dataclass(frozen=True)
class ParserConfig:
    provider: str = "docling"
    ocr: bool = False
    tier: str = "agentic"
    version: str = "latest"
    api_key_env: str = "LLAMA_CLOUD_API_KEY"
    timeout_s: float = MAX_WORKER_PARSE_TIMEOUT_S

    def api_key(self) -> str:
        key = os.environ.get(self.api_key_env)
        if not key:
            raise ConfigError(f"Environment variable {self.api_key_env} is not set")
        return key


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
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    chunking: ChunkingConfig = field(default_factory=ChunkingConfig)
    parser: ParserConfig = field(default_factory=ParserConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)
    worker: WorkerConfig = field(default_factory=WorkerConfig)


def _build(cls: type, data: dict[str, Any], section: str):
    unknown = set(data) - {f.name for f in fields(cls)}
    if unknown:
        raise ConfigError(f"Unknown key(s) in [{section}]: {', '.join(sorted(unknown))}")
    return cls(**data)


def parse_config(data: dict[str, Any]) -> Config:
    data = dict(data)
    sections = {"llm", "embedding", "retrieval", "chunking", "parser", "paths", "worker"}
    unknown = set(data) - sections
    if unknown:
        raise ConfigError(f"Unknown section(s): {', '.join(sorted(unknown))}")

    llm = dict(data.get("llm", {}))
    pricing = _build(Pricing, dict(llm.pop("pricing", {})), "llm.pricing")
    embedding = dict(data.get("embedding", {}))
    embedding_pricing = _build(Pricing, dict(embedding.pop("pricing", {})), "embedding.pricing")
    return Config(
        llm=_build(LLMConfig, {**llm, "pricing": pricing}, "llm"),
        embedding=_build(EmbeddingConfig, {**embedding, "pricing": embedding_pricing}, "embedding"),
        retrieval=_build(RetrievalConfig, dict(data.get("retrieval", {})), "retrieval"),
        chunking=_build(ChunkingConfig, dict(data.get("chunking", {})), "chunking"),
        parser=_build(ParserConfig, dict(data.get("parser", {})), "parser"),
        paths=_build(PathsConfig, dict(data.get("paths", {})), "paths"),
        worker=_build(WorkerConfig, dict(data.get("worker", {})), "worker"),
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
