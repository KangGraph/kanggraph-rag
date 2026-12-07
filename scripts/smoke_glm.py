"""Smoke the configured GLM provider without parsing a PDF or loading embeddings."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from kanggraph_rag.config import load_config
from kanggraph_rag.llm import OpenAICompatibleClient
from kanggraph_rag.tracker import Tracker

EXPECTED = "KangGraph GLM smoke OK"
DEFAULT_CONFIG = Path(__file__).parents[1] / "kanggraph-rag.worker-glm-5.3-flash.toml"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    config = load_config(parser.parse_args().config)
    with Tracker.create(
        config.paths.runs_dir,
        pricing=config.llm.pricing,
        label="glm-provider-smoke",
        embedding_pricing=config.embedding.pricing,
    ) as tracker:
        response = OpenAICompatibleClient(config.llm, tracker).complete(
            [{"role": "user", "content": f"Reply with exactly: {EXPECTED}"}],
            purpose="provider_smoke",
        )
        model_id = response.model_id
        log_path = str(tracker.path)

    passed = response.text.strip() == EXPECTED and model_id == config.llm.model
    print(json.dumps({"ok": passed, "model_id": model_id, "run_log_path": log_path}))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
