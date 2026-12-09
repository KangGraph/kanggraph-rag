"""Official output parser, fixture extractor, and a transport-tested LLM adapter."""

import os
import re
import uuid
from pathlib import Path

import httpx

from kanggraph_rag.eval.io import digest
from kanggraph_rag.eval.pipelines.protocol import StageError
from kanggraph_rag.eval.provider_cost import cost_policy, provider_cost_fields
from kanggraph_rag.eval.schemas import Extraction, Usage


def usage_mapping(value):
    """Missing usage is unknown; malformed usage must not be mistaken for missing."""
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError("expected a usage object")
    return value


def parse_extraction(text: str) -> Extraction:
    match = re.fullmatch(
        r"\s*Extracted answer:\s*(.+?)\s*\nAnswer format:\s*(Integer|Float|String|List)\s*",
        text,
        flags=re.DOTALL,
    )
    if not match:
        raise ValueError("invalid extractor output; expected official two-field format")
    return Extraction(answer=match[1].strip(), answer_format=match[2], raw_response=text)


class FixtureExtractor:
    """Only parses deliberately preformatted synthetic responses. Never an LLM judge."""

    mode = "fixture"

    def __init__(self, options: dict, root: Path):
        if options:
            raise ValueError("fixture extractor takes no options")

    def extract(self, question: str, response: str) -> Extraction:
        return parse_extraction(response)


class OpenAICompatibleExtractor:
    """Extract answers with the pinned benchmark prompt, then score them by rules.

    Select an inexpensive exact model ID explicitly. There is no model fallback.
    Tests inject MockTransport; real provider checks are separate manual runs.
    """

    mode = "live"

    def __init__(self, options: dict, root: Path, *, client=None):
        allowed = {
            "model",
            "provider",
            "base_url_env",
            "api_key_env",
            "request_parameters",
            "reported_cost_policy",
        }
        if set(options) - allowed:
            raise ValueError("unknown extractor option")
        self.model = options["model"]
        self.provider = options["provider"]
        self.reported_cost_policy = cost_policy(options.get("reported_cost_policy", "unknown"))
        self.base_url = os.environ[options["base_url_env"]].rstrip("/")
        self.key = os.environ[options["api_key_env"]]
        if not self.key or not self.model:
            raise ValueError("extractor model and API key are required")
        if self.model.startswith("REPLACE_"):
            raise ValueError("replace the extractor model placeholder with an approved exact ID")
        self.parameters = options.get("request_parameters", {"max_tokens": 256, "temperature": 0})
        if set(self.parameters) - {
            "max_tokens",
            "max_completion_tokens",
            "temperature",
            "top_p",
            "reasoning_effort",
        }:
            raise ValueError("unsupported generation parameter")
        self.client = client
        self.prompt = (Path(__file__).parent / "resources/extraction_prompt.md").read_text(
            encoding="utf-8"
        )

    def describe(self):
        """Fingerprint effective settings without persisting environment secrets."""
        return {
            "provider": self.provider,
            "model_requested": self.model,
            # The URL may itself contain credentials; store only its digest.
            "endpoint_sha256": digest(self.base_url),
            "request_parameters": dict(self.parameters),
            "prompt_sha256": digest(self.prompt),
            "reported_cost_policy": self.reported_cost_policy,
        }

    def extract(self, question: str, response: str) -> Extraction:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "user", "content": self.prompt},
                {"role": "assistant", "content": f"\n\nQuestion:{question}\nAnalysis:{response}\n"},
            ],
            **self.parameters,
        }
        headers = {"Authorization": f"Bearer {self.key}"}
        url = self.base_url + "/chat/completions"
        # Keep a valid unknown-cost record even if response/usage parsing fails.
        record = Usage(
            call_id=f"{self.provider}:{uuid.uuid4().hex}",
            stage="extraction",
            provider=self.provider,
            model=None,
            model_requested=self.model,
        )
        try:
            if self.client is not None:
                result = self.client.post(url, headers=headers, json=payload)
            else:
                with httpx.Client(timeout=60) as client:
                    result = client.post(url, headers=headers, json=payload)
            result.raise_for_status()
            body = result.json()
            if not isinstance(body, dict):
                raise ValueError("expected a response object")
        except (httpx.HTTPError, ValueError) as error:
            raise StageError(
                "Extraction provider request failed; usage is unknown",
                usage=[record],
            ) from error
        if isinstance(body.get("id"), str) and body["id"]:
            record.call_id = f"{self.provider}:{body['id']}"
        if isinstance(body.get("model"), str):
            record.model = body["model"]
        if isinstance(body.get("usage"), dict):
            # A valid provider charge survives malformed token metadata or answer formatting.
            record = record.model_copy(
                update=provider_cost_fields(
                    body["usage"].get("cost"),
                    self.reported_cost_policy,
                )
            )
        try:
            raw_usage = usage_mapping(body.get("usage"))
            record = Usage.model_validate(
                {
                    **record.model_dump(),
                    "model": body.get("model"),
                    "input_tokens": raw_usage.get("prompt_tokens"),
                    "output_tokens": raw_usage.get("completion_tokens"),
                    "cached_input_tokens": usage_mapping(
                        raw_usage.get("prompt_tokens_details")
                    ).get("cached_tokens"),
                    "reasoning_tokens": usage_mapping(
                        raw_usage.get("completion_tokens_details")
                    ).get("reasoning_tokens"),
                },
                strict=True,
            )
        except (ValueError, TypeError) as error:
            raise StageError(
                "Extraction provider returned invalid usage; available charge retained",
                usage=[record],
            ) from error
        try:
            parsed = parse_extraction(body["choices"][0]["message"]["content"])
        except (ValueError, KeyError, IndexError, TypeError) as error:
            raise StageError("LLM extraction output was not parseable", usage=[record]) from error
        parsed.usage = [record]
        return parsed
