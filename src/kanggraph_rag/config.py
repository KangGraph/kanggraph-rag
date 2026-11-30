"""Configuration. Provider and model live in a TOML file, never in code (KAN-5, KAN-6)."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

DEFAULT_CONFIG_NAME = "kanggraph-rag.toml"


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
    # Passed through to the provider as-is, e.g. to switch thinking off. The right parameter
    # is provider-specific: check the tracker log's reasoning fields to confirm it worked.
    extra_body: dict[str, Any] = field(default_factory=dict)
    pricing: Pricing = field(default_factory=Pricing)

    def api_key(self) -> str:
        key = os.environ.get(self.api_key_env)
        if not key:
            raise ConfigError(f"Environment variable {self.api_key_env} is not set")
        return key


@dataclass(frozen=True)
class EmbeddingConfig:
    model: str = "BAAI/bge-m3"
    device: str = "cpu"
    batch_size: int = 8


@dataclass(frozen=True)
class RetrievalConfig:
    top_k: int = 5


@dataclass(frozen=True)
class ParserConfig:
    ocr: bool = False


@dataclass(frozen=True)
class PathsConfig:
    cache_dir: str = ".cache"
    runs_dir: str = "runs"


@dataclass(frozen=True)
class Config:
    llm: LLMConfig = field(default_factory=LLMConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    parser: ParserConfig = field(default_factory=ParserConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)


def _build(cls: type, data: dict[str, Any], section: str):
    unknown = set(data) - {f.name for f in fields(cls)}
    if unknown:
        raise ConfigError(f"Unknown key(s) in [{section}]: {', '.join(sorted(unknown))}")
    return cls(**data)


def parse_config(data: dict[str, Any]) -> Config:
    data = dict(data)
    sections = {"llm", "embedding", "retrieval", "parser", "paths"}
    unknown = set(data) - sections
    if unknown:
        raise ConfigError(f"Unknown section(s): {', '.join(sorted(unknown))}")

    llm = dict(data.get("llm", {}))
    pricing = _build(Pricing, dict(llm.pop("pricing", {})), "llm.pricing")
    return Config(
        llm=_build(LLMConfig, {**llm, "pricing": pricing}, "llm"),
        embedding=_build(EmbeddingConfig, dict(data.get("embedding", {})), "embedding"),
        retrieval=_build(RetrievalConfig, dict(data.get("retrieval", {})), "retrieval"),
        parser=_build(ParserConfig, dict(data.get("parser", {})), "parser"),
        paths=_build(PathsConfig, dict(data.get("paths", {})), "paths"),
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
