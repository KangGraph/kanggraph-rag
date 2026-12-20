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
from kanggraph_rag.llm import provider_headers
from kanggraph_rag.retry import ATTEMPTS
from kanggraph_rag.retry import run as retry_run


def usage_mapping(value):
    """Missing usage is unknown; malformed usage must not be mistaken for missing."""
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError("expected a usage object")
    return value


# A label starts a line, possibly behind markdown emphasis, a bullet, a numbered list marker
# or a quote marker. It may also follow sentence-ending punctuation on the same line, where a
# reasoning model glues its final field to the preceding sentence; a label quoted inside a
# sentence stays prose.
_LABEL = re.compile(
    r"(?:^[ \t>*_#`-]*(?:\d{1,3}[.)][ \t]+)?|(?<=[.!?])[\]\"')}]?[ \t>*_#`-]*)"
    r"(extracted answer|answer format)[ \t*_`]*:[ \t*_`]*",
    re.IGNORECASE | re.MULTILINE,
)
_FORMATS: dict[str, Literal["Integer", "Float", "String", "List"]] = {
    "integer": "Integer",
    "float": "Float",
    "string": "String",
    "list": "List",
}
# A rejected format literal comes from the benchmark's fixed vocabulary only when it is one bare
# word; anything else is reply prose and stays out of the journal.
_FORMAT_LITERAL = re.compile(r"[A-Za-z]{1,24}")

Refusal = Literal[
    "no_label",
    "missing_answer",
    "empty_answer",
    "conflicting_answers",
    "missing_format",
    "unsupported_format",
]


class UnparseableExtraction(ValueError):
    """A refused reply, with the machine-readable reason a journal entry may name.

    ``refusal`` is the code alone, plus the rejected literal when it is a single alphabetic token
    such as ``None``. Quoting one is safe because it comes from a fixed vocabulary; the reply's
    own prose never is.
    """

    def __init__(self, message: str, code: Refusal, literal: str = "") -> None:
        super().__init__(message)
        self.code = code
        self.literal = literal

    @property
    def refusal(self) -> str:
        if self.literal and _FORMAT_LITERAL.fullmatch(self.literal):
            return f"{self.code}:{self.literal}"
        return self.code


def _unquoted(text: str, label: re.Match) -> bool:
    """A label inside a straight-quoted sentence on its line is prose, not a field."""
    line_start = text.rfind("\n", 0, label.start(1)) + 1
    return text.count('"', line_start, label.start(1)) % 2 == 0


def _value(block: str) -> str:
    """A field value is its first non-blank line; later lines are prose, not part of it.

    A value spanning lines is not reassembled, which keeps trailing commentary out.
    """
    return next((line.strip() for line in block.splitlines() if line.strip()), "")


def parse_extraction(text: str) -> Extraction:
    """Parse the official two-field reply, tolerating presentation noise only.

    Repeated label pairs follow the pinned upstream parser's split semantics: it splits on
    ``Answer format:`` and takes the first ``Extracted answer`` value, so a reply that restates the
    pair is accepted there. This accepts such a reply only when every extracted answer value is
    identical and at least one format value reduces to a recognized literal, then uses the first
    recognized literal. Different answers, no recognized format at all, a missing field and an
    empty answer stay refused as genuinely ambiguous.
    """
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    labels = [label for label in _LABEL.finditer(normalized) if _unquoted(normalized, label)]
    if not labels:
        raise UnparseableExtraction(
            "invalid extractor output; expected official two-field format", "no_label"
        )
    values: dict[str, list[str]] = {}
    for index, label in enumerate(labels):
        end = labels[index + 1].start() if index + 1 < len(labels) else len(normalized)
        values.setdefault(label[1].lower(), []).append(_value(normalized[label.end() : end]))
    answers = values.get("extracted answer", [])
    formats = values.get("answer format", [])
    if "" in answers:
        raise UnparseableExtraction(
            "invalid extractor output; extracted answer is empty", "empty_answer"
        )
    if not answers:
        raise UnparseableExtraction(
            "invalid extractor output; extracted answer is missing", "missing_answer"
        )
    # Two different answers mean the reply contradicts itself; there is no safe pick.
    if len(set(answers)) > 1:
        raise UnparseableExtraction(
            f"invalid extractor output; conflicting answers {sorted(set(answers))}",
            "conflicting_answers",
        )
    if not formats:
        raise UnparseableExtraction(
            "invalid extractor output; answer format is missing", "missing_format"
        )
    literals = [format_value.strip("*_`.,;: ") for format_value in formats]
    recognized = [literal for literal in literals if literal.lower() in _FORMATS]
    if not recognized:
        raise UnparseableExtraction(
            f"invalid extractor output; unsupported answer format {literals[0]!r}",
            "unsupported_format",
            literals[0],
        )
    return Extraction(
        answer=answers[0], answer_format=_FORMATS[recognized[0].lower()], raw_response=text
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
# Stable policy identity for comparison and resume fingerprints; bump when retry or acceptance
# rules change so reports distinguish behavior versions explicitly.
POLICY_VERSION = "extractor-response-retry-v1"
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


def _finish_reason(finish_reason) -> str:
    """Keep a short provider token, so a forged finish reason cannot carry text into a message."""
    reason = finish_reason.lower() if isinstance(finish_reason, str) else ""
    return reason if _SAFE_REASON.fullmatch(reason) else "unknown"


def _unparseable_message(finish_reason, reasoning_tokens, content_chars, refusal) -> str:
    """Name only the discriminating facts, so no reply text reaches the journal."""
    reason = _finish_reason(finish_reason)
    tokens = "unknown" if reasoning_tokens is None else reasoning_tokens
    detail = (
        f"finish_reason={reason}, reasoning_tokens={tokens}, content_chars={content_chars}, "
        f"refusal={refusal}"
    )
    if reason in _TRUNCATED:
        return f"LLM extraction output was not parseable, output truncated ({detail})"
    return f"LLM extraction output was not parseable ({detail})"


def _truncated_reply_message(finish_reason, reasoning_tokens, content_chars) -> str:
    """Fail closed on an exhausted budget even when the visible fields happened to parse."""
    reason = _finish_reason(finish_reason)
    tokens = "unknown" if reasoning_tokens is None else reasoning_tokens
    return (
        "LLM extraction output was truncated "
        f"(finish_reason={reason}, reasoning_tokens={tokens}, content_chars={content_chars})"
    )


# The router sometimes answers with a DeepSeek moderation preamble instead of a completion. It
# holds no answer field, so no parser can recover one; it lands randomly per call rather than per
# question, which is why every gate run lost a different handful of questions.
_SAFETY_MARKER = "<ds_safety>"


def _safety_message(finish_reason, content_chars) -> str:
    """Name the router artefact; the preamble's own text stays out of the journal."""
    return (
        "LLM extraction output was the router safety preamble, not an answer "
        f"(finish_reason={_finish_reason(finish_reason)}, content_chars={content_chars})"
    )


def _choice(body: dict) -> dict:
    choices = body.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        return choices[0]
    return {}


def _content(choice: dict) -> str:
    """Missing or non-text content is an empty reply, not a crash."""
    message = choice.get("message")
    content = message.get("content") if isinstance(message, dict) else None
    return content if isinstance(content, str) else ""


# The paid paths' shared rule, applied to the extractor: four attempts in total. Run 10 lost 5 of
# 20 questions to a single transport error each, because this adapter retried nothing. Transient
# failures and the router safety preamble keep their existing retry behavior; empty/non-text,
# strict parse failure and truncated replies earn one additional response attempt inside the same
# ceiling. Malformed usage stays terminal, and a valid answer is never retried by its score.
def _retryable(error: Exception) -> bool:
    """Whether the failed request can clear on its own; a malformed 200 cannot.

    A timeout or dropped connection never got an answer, a 5xx means the provider was momentarily
    unable to serve, and a 429 asks for a slower pace. Every other status is the request's own
    fault. Nor does an unusable 200 body repeat on a transport retry, with one exception: the
    router's safety preamble is a provider artefact rather than a reply, so that attempt keeps
    retrying under the same ceiling. Other unusable responses get at most one extra attempt in
    extract(), while malformed usage fails at once. The extractor flags those decisions itself;
    this classifier only sees transport errors.
    """
    if isinstance(error, httpx.HTTPStatusError):
        status = error.response.status_code
        return status == 429 or 500 <= status < 600
    return isinstance(error, httpx.HTTPError)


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
            "policy_version": POLICY_VERSION,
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
        # One extract() is one question/answer conversation; retries keep its session ID.
        headers.update(provider_headers(self.provider, uuid.uuid4().hex))
        url = self.base_url + "/chat/completions"
        failed: list[Usage] = []
        used_call_ids: set[str] = set()
        response_retry_used = False
        client = self.client if self.client is not None else httpx.Client(timeout=60)
        owned = None if self.client is not None else client

        def response_retryable(attempt: int) -> bool:
            """Allow one response-level retry, still bounded by the shared transport ceiling."""
            nonlocal response_retry_used
            if response_retry_used or attempt >= ATTEMPTS:
                return False
            response_retry_used = True
            return True

        def attempt_once(attempt: int) -> Extraction:
            # Keep a valid unknown-cost record per attempt, even if response parsing fails.
            record = Usage(
                call_id=f"{self.provider}:{uuid.uuid4().hex}",
                stage="extraction",
                provider=self.provider,
                model=None,
                model_requested=self.model,
            )
            try:
                result = client.post(url, headers=headers, json=payload)
                result.raise_for_status()
                body = result.json()
                if not isinstance(body, dict):
                    raise ValueError("expected a response object")
            except (httpx.HTTPError, ValueError) as error:
                failed.append(record)
                used_call_ids.add(record.call_id)
                raise StageError(
                    "Extraction provider request failed; usage is unknown",
                    usage=list(failed),
                    retryable=_retryable(error),
                ) from error
            if isinstance(body.get("id"), str) and body["id"]:
                call_id = f"{self.provider}:{body['id']}"
                # Each paid attempt needs its own unique row; a repeated provider response ID is
                # disambiguated by attempt instead of collapsing two billed calls.
                if call_id in used_call_ids:
                    call_id = f"{call_id}:{attempt}"
                if call_id in used_call_ids:
                    call_id = f"{self.provider}:{uuid.uuid4().hex}"
                record.call_id = call_id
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
                input_tokens = raw_usage.get("prompt_tokens")
                output_tokens = raw_usage.get("completion_tokens")
                cached_tokens = usage_mapping(raw_usage.get("prompt_tokens_details")).get(
                    "cached_tokens"
                )
                if cached_tokens is None and input_tokens is not None:
                    # Absent cache detail means the provider reported no cache hits, not an unknown
                    # count; a reply with no prompt_tokens at all stays unpriceable instead.
                    cached_tokens = 0
                record = Usage.model_validate(
                    {
                        **record.model_dump(),
                        "model": body.get("model"),
                        "input_tokens": input_tokens,
                        "output_tokens": output_tokens,
                        "cached_input_tokens": cached_tokens,
                        "reasoning_tokens": usage_mapping(
                            raw_usage.get("completion_tokens_details")
                        ).get("reasoning_tokens"),
                        # A token-rate basis is a claim about the numbers, not a price: a call
                        # whose price row is incomplete stays unpriceable, and
                        # by_stage.unknown_calls remains what measures completeness. A provider
                        # charge keeps its own basis.
                        "cost_basis": record.cost_basis
                        or (
                            "token_rates"
                            if input_tokens is not None and output_tokens is not None
                            else None
                        ),
                    },
                    strict=True,
                )
            except (ValueError, TypeError) as error:
                raise StageError(
                    "Extraction provider returned invalid usage; available charge retained",
                    usage=[*failed, record],
                ) from error
            used_call_ids.add(record.call_id)
            choice = _choice(body)
            content = _content(choice)
            if _SAFETY_MARKER in content:
                # Nothing to parse, but the artefact is random per call, so the answer is one
                # attempt away; every attempt keeps its own enriched usage row.
                failed.append(record)
                raise StageError(
                    _safety_message(choice.get("finish_reason"), len(content)),
                    usage=list(failed),
                    retryable=True,
                )
            finish_reason = choice.get("finish_reason")
            try:
                parsed = parse_extraction(content)
            except UnparseableExtraction as error:
                _capture_unparseable(content)
                detail = _unparseable_message(
                    finish_reason,
                    record.reasoning_tokens,
                    len(content),
                    error.refusal,
                )
                failed.append(record)
                raise StageError(
                    detail,
                    usage=list(failed),
                    retryable=response_retryable(attempt),
                ) from error
            if _finish_reason(finish_reason) in _TRUNCATED:
                detail = _truncated_reply_message(
                    finish_reason, record.reasoning_tokens, len(content)
                )
                _capture_unparseable(content)
                failed.append(record)
                raise StageError(
                    detail,
                    usage=list(failed),
                    retryable=response_retryable(attempt),
                )
            parsed.usage = [*failed, record]
            return parsed

        try:
            return retry_run(attempt_once)
        finally:
            if owned is not None:
                owned.close()
