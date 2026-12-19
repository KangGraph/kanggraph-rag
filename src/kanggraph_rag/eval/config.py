from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import Field, model_validator

from kanggraph_rag.eval.io import inside, native_path
from kanggraph_rag.eval.schemas import Record


class PluginConfig(Record):
    factory: str
    options: dict[str, Any] = Field(default_factory=dict)


class SamplingConfig(Record):
    size: int = Field(default=200, gt=0)
    seed: int = 42
    tolerance_fraction: float = Field(default=0.02, ge=0, le=1)


class RunConfig(Record):
    output_dir: str = "runs"
    max_questions: int = Field(default=8, gt=0)
    # Run exactly these samples of the frozen manifest, in manifest order, instead of the first
    # ``max_questions``. The manifest, and so the preparation, stays the one already frozen.
    question_ids: list[str] | None = Field(default=None, min_length=1)
    max_attempts_per_stage: int = Field(default=3, ge=1, le=10)
    retry_delay_seconds: float = Field(default=0.1, ge=0, le=60)
    mode: Literal["fixture", "live"] = "fixture"

    @model_validator(mode="after")
    def _question_ids_are_distinct(self):
        if self.question_ids is not None and len(set(self.question_ids)) != len(self.question_ids):
            raise ValueError("run.question_ids must not repeat an id")
        return self


class Config(Record):
    workspace: str = ".."
    strategy: str = Field(default="vector", pattern=r"^[A-Za-z0-9_-]+$")
    dataset: PluginConfig
    manifest_dir: str
    sampling: SamplingConfig = Field(default_factory=SamplingConfig)
    pipeline: PluginConfig | None = None
    extractor: PluginConfig | None = None
    recall_k: list[int] = Field(default_factory=lambda: [1, 3, 5, 10], min_length=1)
    run: RunConfig = Field(default_factory=RunConfig)
    # provider/model -> rates per million; no default prices are invented.
    pricing: dict[str, dict[str, Any]] = Field(default_factory=dict)


def load_config(path: Path):
    path = native_path(path).resolve()
    config = Config.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    if any(type(k) is not int or k <= 0 for k in config.recall_k):
        raise ValueError("recall_k must contain positive integers")
    config.recall_k = sorted(set(config.recall_k))
    root = (path.parent / config.workspace).resolve()
    # All data/output paths remain in this workspace, including plugin data files.
    inside(root, config.manifest_dir)
    inside(root, config.run.output_dir)
    return config, root
