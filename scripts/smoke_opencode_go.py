"""Bounded synthetic OpenCode Go smoke through the real clients.

Four sequential requests at most: GLM-5.3-Flash text JSON, GLM-5.3-Flash synthetic image
caption, GLM-5.3-Flash graph extraction JSON, and the DeepSeek V4.1 Flash evaluator. The
budget transport hard-stops at six network calls. Requires only OPENCODE_API_KEY from the
environment; the public base URL is set for the evaluator in-process. Prints sanitized facts
only: no key, headers, prompts, replies, or private corpus. Stops if the provider reports a
non-Go billing source (for example balance pay-as-you-go) or the usage meter is unavailable.
"""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path

import httpx
from openai import OpenAI
from synthetic_document_fixtures import synthetic_image_png

from kanggraph_rag.config import load_config
from kanggraph_rag.eval.config import load_config as load_eval_config
from kanggraph_rag.eval.extraction import OpenAICompatibleExtractor
from kanggraph_rag.graph.extract import TEXT_PROMPT, extraction_llm_config, parse_reply
from kanggraph_rag.llm import OpenAICompatibleClient
from kanggraph_rag.parsing.inventory import _caption_client_config
from kanggraph_rag.tracker import Tracker

ROOT = Path(__file__).parents[1]
GO_PROFILE = ROOT / "kanggraph-rag.opencode-go.toml"
GO_YAML = ROOT / "eval" / "configs" / "mmlongbench-doc-config-c-opencode-go.yaml"
BASE_URL = "https://opencode.ai/inference/go/openai/v1"
USAGE_URL = "https://opencode.ai/inference/go/v1/usage"
MAX_CALLS = 6
IMAGE_PROMPT = (
    "Name the color of the single large circle in this synthetic image. "
    "Reply with only the color name."
)


class BudgetTransport(httpx.BaseTransport):
    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.calls = 0
        self._inner = httpx.HTTPTransport()

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        if self.calls >= self.limit:
            raise RuntimeError("smoke_call_budget_exceeded")
        self.calls += 1
        return self._inner.handle_request(request)

    def close(self) -> None:
        self._inner.close()


def _safe_json(response: httpx.Response) -> dict:
    try:
        body = response.read()
        value = json.loads(body)
    except (ValueError, TypeError):
        raise RuntimeError("go_response_body_invalid") from None
    return value if isinstance(value, dict) else {}


def main() -> int:
    try:
        config = load_config(GO_PROFILE)
        if config.llm.base_url != BASE_URL or config.llm.provider != "opencode-go":
            raise RuntimeError("go_profile_mismatch")
        key = config.llm.api_key()
        with httpx.Client(timeout=30) as probe:
            response = probe.get(USAGE_URL, headers={"Authorization": f"Bearer {key}"})
        if response.status_code in {401, 403}:
            raise RuntimeError(f"go_usage_denied:{response.status_code}")
        response.raise_for_status()
        meters = {
            name: {"status": meter.get("status"), "percent": meter.get("percent")}
            for name, meter in (response.json().get("usage") or {}).items()
            if isinstance(meter, dict)
        }
        if not meters or any(
            meter["status"] != "ok"
            or not isinstance(meter["percent"], int)
            or meter["percent"] >= 90
            for meter in meters.values()
        ):
            raise RuntimeError("go_usage_limit_or_risk")

        observed_usage: list[dict] = []
        observed_models: list[str] = []
        observed_sessions: list[str | None] = []
        observed_user_agents: list[str | None] = []
        billing_sources: list[str | None] = []

        def inspect_response(response: httpx.Response) -> None:
            if not response.request.url.path.endswith("/chat/completions"):
                return
            headers = {name.lower(): value for name, value in response.request.headers.items()}
            observed_sessions.append(headers.get("x-opencode-session"))
            observed_user_agents.append(headers.get("user-agent"))
            if response.status_code != 200:
                return
            body = _safe_json(response)
            usage = body.get("usage") if isinstance(body.get("usage"), dict) else {}
            opencode = usage.get("opencode") if isinstance(usage.get("opencode"), dict) else {}
            billing_sources.append(opencode.get("billing_source"))
            if isinstance(body.get("model"), str):
                observed_models.append(body["model"])
            observed_usage.append(
                {
                    "prompt_tokens": usage.get("prompt_tokens"),
                    "completion_tokens": usage.get("completion_tokens"),
                    "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get(
                        "reasoning_tokens"
                    ),
                    "cost": usage.get("cost"),
                    "list_cost": opencode.get("list_cost"),
                    "allowance": opencode.get("allowance"),
                    "billing_source": opencode.get("billing_source"),
                }
            )

        transport = BudgetTransport(MAX_CALLS)
        with (
            httpx.Client(
                transport=transport,
                timeout=config.llm.timeout_s,
                event_hooks={"response": [inspect_response]},
            ) as http_client,
            Tracker.create(config.paths.runs_dir, label="opencode-go-smoke") as tracker,
        ):
            sdk = OpenAI(
                base_url=config.llm.base_url,
                api_key=key,
                timeout=config.llm.timeout_s,
                max_retries=0,
                http_client=http_client,
            )

            def checked_call(stage: str) -> None:
                if (
                    not observed_sessions
                    or any(not session for session in observed_sessions)
                    or any(agent != "kanggraph-rag/0.1.0" for agent in observed_user_agents)
                ):
                    raise RuntimeError(f"go_headers_invalid:{stage}")
                if not billing_sources or any(source != "go" for source in billing_sources):
                    raise RuntimeError(f"go_subscription_not_confirmed:{stage}")

            answer_client = OpenAICompatibleClient(config.llm, tracker, sdk_client=sdk)
            answer_response = answer_client.complete(
                [
                    {
                        "role": "system",
                        "content": (
                            'Return one JSON object with exactly these keys: "marker" (string) '
                            'and "count" (integer). Use the supplied values exactly; no prose.'
                        ),
                    },
                    {"role": "user", "content": "marker=SYNTHETIC-MARKER; count=3."},
                ],
                purpose="smoke_text_json",
            )
            checked_call("text_json")
            try:
                answer_json = json.loads(answer_response.text.strip())
            except (ValueError, TypeError):
                raise RuntimeError("text_json_invalid") from None
            text_json_ok = type(answer_json) is dict and answer_json == {
                "marker": "SYNTHETIC-MARKER",
                "count": 3,
            }
            if not text_json_ok:
                raise RuntimeError("text_json_invalid")

            image = synthetic_image_png()
            image_url = "data:image/png;base64," + base64.b64encode(image).decode("ascii")
            caption_client = OpenAICompatibleClient(
                _caption_client_config(config), tracker, sdk_client=sdk
            )
            caption_response = caption_client.complete(
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": image_url}},
                            {"type": "text", "text": IMAGE_PROMPT},
                        ],
                    }
                ],
                purpose="smoke_vision_caption",
            )
            checked_call("vision_caption")
            if "ORANGE" not in caption_response.text.upper():
                raise RuntimeError("vision_caption_invalid")

            extraction_client = OpenAICompatibleClient(
                extraction_llm_config(config), tracker, sdk_client=sdk
            )
            extraction_response = extraction_client.complete(
                [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": (
                                    f"{TEXT_PROMPT}\n\nPage 1 of 1. Page text:\n"
                                    "Synthetic system: KangGraph Router routes the synthetic "
                                    "marker SYNTHETIC-MARKER with count 3."
                                ),
                            }
                        ],
                    }
                ],
                purpose="smoke_graph_extraction",
            )
            checked_call("graph_extraction")
            try:
                extraction_reply = parse_reply(extraction_response.text)
            except ValueError:
                raise RuntimeError("graph_extraction_invalid") from None
            if not extraction_reply.entities:
                raise RuntimeError("graph_extraction_empty")

            os.environ["KG_GO_EXTRACTOR_URL"] = BASE_URL
            eval_config, eval_root = load_eval_config(GO_YAML)
            if eval_config.extractor is None:
                raise RuntimeError("go_evaluator_missing")
            evaluator = OpenAICompatibleExtractor(
                eval_config.extractor.options, eval_root, client=http_client
            )
            extracted = evaluator.extract(
                "What is the synthetic count?", "The synthetic count is 3."
            )
            checked_call("evaluator")
            if extracted.answer_format != "Integer" or "3" not in extracted.answer:
                raise RuntimeError("evaluator_invalid")

        evidence = {
            "status": "passed",
            "profile": GO_PROFILE.name,
            "base_url": BASE_URL,
            "checks": {
                "text_json": text_json_ok,
                "vision_caption_orange": True,
                "graph_extraction_json": True,
                "graph_extraction_entity_count": len(extraction_reply.entities),
                "evaluator_answer_format": extracted.answer_format,
            },
            "models": {
                "answer_requested": config.llm.model,
                "caption_requested": config.llm.model,
                "extraction_requested": config.llm.model,
                "evaluator_requested": eval_config.extractor.options["model"],
                "observed": observed_models,
            },
            "client_headers": {
                "user_agent": sorted(set(observed_user_agents)),
                "sessions_present": all(observed_sessions),
                "distinct_sessions": len(set(observed_sessions)),
            },
            "billing_sources": sorted(set(billing_sources)),
            "network_calls": transport.calls,
            "usage_meters_before": meters,
            "usage": observed_usage,
        }
        print(json.dumps(evidence, indent=2, ensure_ascii=False))
        return 0
    except Exception as error:
        code = str(error)
        if not code.startswith(
            ("go_", "text_json_", "vision_caption_", "graph_extraction_", "evaluator_")
        ):
            code = type(error).__name__
        print(json.dumps({"status": "error", "error": code}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
