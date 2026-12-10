"""Official output parser, fixture extractor, and a transport-tested LLM adapter."""

import os
import re
import uuid
from pathlib import Path
from typing import Literal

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


# A label starts a line, possibly behind markdown emphasis, a bullet or a quote marker;
# a label quoted inside a sentence stays prose.
_LABEL = re.compile(
    r"^[ \t>*_#`-]*(extracted answer|answer format)[ \t*_`]*:[ \t*_`]*",
    re.IGNORECASE | re.MULTILINE,
)
_FORMATS: dict[str, Literal["Integer", "Float", "String", "List"]] = {
    "integer": "Integer",
    "float": "Float",
    "string": "String",
    "list": "List",
}


def _value(block: str) -> str:
    """A field value is its first non-blank line; later lines are prose, not part of it.

    A value spanning lines is not reassembled, which keeps trailing commentary out.
    """
    return next((line.strip() for line in block.splitlines() if line.strip()), "")


def parse_extraction(text: str) -> Extraction:
    """Parse the official two-field reply, tolerating presentation noise only."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    labels = list(_LABEL.finditer(normalized))
    if not labels:
        raise ValueError("invalid extractor output; expected official two-field format")
    values = {}
    for index, label in enumerate(labels):
        end = labels[index + 1].start() if index + 1 < len(labels) else len(normalized)
        values.setdefault(label[1].lower(), set()).add(_value(normalized[label.end() : end]))
    answers = values.get("extracted answer", set())
    formats = values.get("answer format", set())
    if "" in answers:
        raise ValueError("invalid extractor output; extracted answer is empty")
    if not answers:
        raise ValueError("invalid extractor output; extracted answer is missing")
    # Two different answers mean the reply contradicts itself; there is no safe pick.
    if len(answers) > 1:
        raise ValueError(f"invalid extractor output; conflicting answers {sorted(answers)}")
    if not formats:
        raise ValueError("invalid extractor output; answer format is missing")
    if len(formats) > 1:
        raise ValueError(f"invalid extractor output; conflicting answer formats {sorted(formats)}")
    (format_value,) = formats
    literal = format_value.strip("*_`.,;: ")
    if literal.lower() not in _FORMATS:
        raise ValueError(f"invalid extractor output; unsupported answer format {literal!r}")
    return Extraction(
        answer=answers.pop(), answer_format=_FORMATS[literal.lower()], raw_response=text
    )


class FixtureExtractor:
    """Only parses deliberately preformatted synthetic responses. Never an LLM judge."""

    mode = "fixture"

    def __init__(self, options: dict, root: Path):
        if options:
            raise ValueError("fixture extractor takes no options")

    def extract(self, question: str, response: str) -> Extraction:
        return parse_extraction(response)


# Finish reasons that mean the output budget ran out, not that a format was wrong.
_TRUNCATED = {"length", "max_tokens"}
_SAFE_REASON = re.compile(r"[a-z0-9_]{1,24}")


_DEBUG_EXTRACT_ENV = "KANGGRAPH_EVAL_DEBUG_EXTRACT"


def _capture_unparseable(text: str) -> None:
    """Write a failed reply to the operator's debug path only; never log or journal it.

    Off unless the environment names a path, so a benchmark reply never reaches a log, the
    journal, metrics or an error message by itself.
    """
    path = os.environ.get(_DEBUG_EXTRACT_ENV)
    if not path:
        return
    try:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
    except OSError:
        # A debug capture never replaces the parse failure and never adds detail to it.
        pass


def _unparseable_message(finish_reason, reasoning_tokens, content_chars) -> str:
    """Name only the discriminating facts, so no reply text reaches the journal."""
    reason = finish_reason.lower() if isinstance(finish_reason, str) else ""
    if not _SAFE_REASON.fullmatch(reason):
        reason = "unknown"
    tokens = "unknown" if reasoning_tokens is None else reasoning_tokens
    detail = f"finish_reason={reason}, reasoning_tokens={tokens}, content_chars={content_chars}"
    if reason in _TRUNCATED:
        return f"LLM extraction output was not parseable, output truncated ({detail})"
    return f"LLM extraction output was not parseable ({detail})"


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
        choices = body.get("choices")
        choice = (
            choices[0]
            if isinstance(choices, list) and choices and isinstance(choices[0], dict)
            else {}
        )
        message = choice.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        # Missing or non-text content is a parse failure with nothing visible, not a crash.
        content = content if isinstance(content, str) else ""
        try:
            parsed = parse_extraction(content)
        except ValueError as error:
            _capture_unparseable(content)
            detail = _unparseable_message(
                choice.get("finish_reason"), record.reasoning_tokens, len(content)
            )
            raise StageError(detail, usage=[record]) from error
        parsed.usage = [record]
        return parsed
