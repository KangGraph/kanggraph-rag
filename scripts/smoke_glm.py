"""Verify vision and JSON mode through the configured worker GLM router profile."""

from __future__ import annotations

import base64
import importlib.metadata
import json
import re
import time
from pathlib import Path
from typing import Any

from openai import OpenAI
from synthetic_document_fixtures import synthetic_image_png

from kanggraph_rag.config import load_config
from kanggraph_rag.llm import OpenAICompatibleClient
from kanggraph_rag.tracker import Tracker

ROOT = Path(__file__).parents[1]
CONFIG = ROOT / "kanggraph-rag.worker-glm-5.3-flash.toml"
OUTPUT = ROOT / "runs/managed-service-probes/glm.json"
IMAGE_PROMPT = (
    "Name the color of the single large circle in this synthetic image. "
    "Reply with only the color name."
)
JSON_SYSTEM_PROMPT = (
    'Return one JSON object with exactly these keys: "marker" (string) and "count" (integer). '
    "Use the supplied values exactly; do not add prose."
)
JSON_USER_PROMPT = "marker=SYNTHETIC-MARKER; count=3. Return those values."


class _JsonModeSDK:
    """Add JSON mode only to this spike request, without changing runtime behavior."""

    def __init__(self, sdk: Any) -> None:
        self._sdk = sdk
        self.chat = self
        self.completions = self

    def create(self, **kwargs: Any) -> Any:
        return self._sdk.chat.completions.create(**kwargs, response_format={"type": "json_object"})


def _client(config: Any, tracker: Tracker, *, json_mode: bool = False) -> OpenAICompatibleClient:
    sdk: Any = OpenAI(
        base_url=config.llm.base_url,
        api_key=config.llm.api_key(),
        timeout=config.llm.timeout_s,
        max_retries=2,
    )
    if json_mode:
        sdk = _JsonModeSDK(sdk)
    return OpenAICompatibleClient(config.llm, tracker, sdk_client=sdk)


def _usage(response: Any) -> dict[str, int]:
    return {
        key: value
        for key, value in response.usage.items()
        if key in {"prompt_tokens", "completion_tokens", "total_tokens"} and isinstance(value, int)
    }


def _record_call(
    client: OpenAICompatibleClient,
    messages: list[dict[str, Any]],
    purpose: str,
    *,
    expected: str,
) -> dict[str, Any]:
    started = time.perf_counter()
    try:
        response = client.complete(messages, purpose=purpose)
    except Exception as exc:
        return {"status": "error", "error_type": type(exc).__name__}

    text = response.text.strip()
    return {
        "status": "passed" if expected in text.upper() else "failed",
        "response_model": response.model_id,
        "latency_seconds": round(time.perf_counter() - started, 4),
        "response_text": text,
        "usage": _usage(response),
    }


def run() -> dict[str, Any]:
    config = load_config(CONFIG)
    if (
        config.llm.base_url != "https://kiyararouter.web.id/v1"
        or config.llm.model != "z-ai/glm-5.3-flash"
    ):
        raise RuntimeError("Expected the checked-in worker router profile")
    image_png = synthetic_image_png()
    image_url = "data:image/png;base64," + base64.b64encode(image_png).decode("ascii")
    with Tracker.create(
        config.paths.runs_dir,
        pricing=config.llm.pricing,
        label="managed-service-glm-verification",
        embedding_pricing=config.embedding.pricing,
    ) as tracker:
        image_result = _record_call(
            _client(config, tracker),
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": image_url}},
                        {"type": "text", "text": IMAGE_PROMPT},
                    ],
                }
            ],
            "managed_service_glm_synthetic_image",
            expected="ORANGE",
        )
        json_result = _record_call(
            _client(config, tracker, json_mode=True),
            [
                {"role": "system", "content": JSON_SYSTEM_PROMPT},
                {"role": "user", "content": JSON_USER_PROMPT},
            ],
            "managed_service_glm_json_mode",
            expected="SYNTHETIC-MARKER",
        )

    try:
        parsed_json = json.loads(json_result.get("response_text", ""))
    except json.JSONDecodeError:
        parsed_json = None
    json_result["local_json_validation"] = {
        "valid": (
            type(parsed_json) is dict
            and set(parsed_json) == {"marker", "count"}
            and parsed_json.get("marker") == "SYNTHETIC-MARKER"
            and type(parsed_json.get("count")) is int
            and parsed_json.get("count") == 3
        ),
        "parsed_value": parsed_json,
    }
    image_result["image_content_verified"] = bool(
        re.search(r"\bORANGE\b", image_result.get("response_text", ""), re.IGNORECASE)
    )
    image_result["requested_input"] = "one synthetic raster image with one orange circle"
    image_result["image_png_bytes"] = len(image_png)
    image_result["image_data_uri_bytes"] = len(image_url.encode("ascii"))
    json_result["response_format"] = {"type": "json_object"}
    json_result["schema_mode"] = "unknown: not requested from the worker router"

    evidence = {
        "status": "passed"
        if image_result["image_content_verified"] and json_result["local_json_validation"]["valid"]
        else "failed",
        "profile": CONFIG.name,
        "router_base_url": config.llm.base_url,
        "requested_model": config.llm.model,
        "configured_timeout_seconds": config.llm.timeout_s,
        "configured_max_output_tokens": config.llm.max_output_tokens,
        "openai_sdk_version": importlib.metadata.version("openai"),
        "openai_sdk_max_retries": 2,
        "application_completion_calls": 2,
        "requests": {"image": image_result, "json_mode": json_result},
        "limits": {
            "documented": {
                "request_size": (
                    "No official numeric limit verified for this configured router/model"
                ),
                "rate": "No numeric limit verified; no load test performed",
                "timeout": "No provider timeout limit verified",
            },
            "configured": {
                "request_timeout_seconds": config.llm.timeout_s,
                "max_output_tokens": config.llm.max_output_tokens,
                "sdk_max_retries": 2,
            },
            "observed": {
                "image_png_bytes": len(image_png),
                "image_data_uri_bytes": len(image_url.encode("ascii")),
                "application_completion_calls": 2,
                "http_attempt_count": "not exposed by the router",
                "rate_tested": False,
            },
        },
        "sources": {"zai_chat_completion": "https://docs.z.ai/api-reference/llm/chat-completion"},
        "notes": {
            "routing": (
                "Both requests used the checked-in router/model; internal router selection is "
                "opaque. Exact response model IDs are recorded per request."
            ),
            "json_mode": "response_format=json_object was explicitly passed and locally validated",
            "json_schema": (
                "not requested; official Z.AI chat docs list only text/json_object response_format "
                "types, and router passthrough was not established"
            ),
        },
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(evidence, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return evidence


def main() -> None:
    evidence = run()
    print(json.dumps(evidence, indent=2, ensure_ascii=False))
    if evidence["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
