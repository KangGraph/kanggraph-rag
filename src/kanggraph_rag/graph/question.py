"""Question analysis for Configuration C: one paid JSON call, with a deterministic fallback.

The analysis names what retrieval should look for: entities, their aliases, the question type and
the relations that matter. It is one call on the answer route with the extraction client's settings,
because it is the same kind of task as extraction - a short JSON reply from a model that cannot
disable reasoning, so it needs the documented lowest reasoning depth and a budget that fits
reasoning plus the reply.

A provider hiccup must degrade retrieval, never lose the question: a failed call, unparseable JSON
or an empty result falls back to the question's own content words and records which path ran.
Nothing here decides what is in the documents; the retriever matches these names against the graph.
"""

from __future__ import annotations

import re

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ..config import Config
from ..llm import LLMClient, OpenAICompatibleClient
from ..retry import run as retry_run
from ..tracker import Tracker
from .extract import extraction_llm_config, normalise_name

QUESTION_PROMPT = """You analyse one question about documents so a graph search can look for it.
Reply with JSON only, no prose, in exactly this shape:
{"entities": [], "aliases": [], "question_type": "", "relations": []}
- entities: the names the question asks about, copied from the question.
- aliases: other names the question itself gives for those entities.
- question_type: one of factual, numeric, comparison, chart, table, layout, other.
- relations: which of mentions, depicts, explains, coOccursWith, contains matter here.
At most 12 entries in each list. Copy names as written; do not invent any."""

MAX_ITEMS = 12
MAX_TERMS = 32
_FENCE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.IGNORECASE)
_WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_STOPWORDS = frozenset(
    """a an and are as at be been both by can could did do does for from has have how in into is it
    its may most much no not of on or over same should show so some such than that the their them
    then there these this those through to too under up was were what when where which who why will
    with within would you""".split()
)
_PAGE = re.compile(r"\bpages?\s+(\d{1,4})\b", re.IGNORECASE)
_FIGURE = re.compile(r"\bfig(?:ure)?\.?\s*(\d{1,3})\b", re.IGNORECASE)
_TABLE = re.compile(r"\btab(?:le)?\.?\s*(\d{1,3})\b", re.IGNORECASE)


class QuestionAnalysis(BaseModel):
    """What the question asks retrieval to look for. Extra keys are refused, never ignored."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    entities: tuple[str, ...] = Field(default=(), max_length=MAX_ITEMS)
    aliases: tuple[str, ...] = Field(default=(), max_length=MAX_ITEMS)
    question_type: str = ""
    relations: tuple[str, ...] = Field(default=(), max_length=MAX_ITEMS)

    def names(self) -> tuple[str, ...]:
        """Every surface form the question gave, entities first, without repeats."""
        return tuple(dict.fromkeys([*self.entities, *self.aliases]))

    def empty(self) -> bool:
        return not (self.entities or self.aliases)


def parse_analysis(text: str) -> QuestionAnalysis:
    """A reply is JSON, optionally fenced; anything else is refused, never repaired."""
    stripped = _FENCE.sub("", text.strip())
    if not stripped:
        raise ValueError("empty reply")
    return QuestionAnalysis.model_validate_json(stripped)


def content_words(question: str) -> tuple[str, ...]:
    """The question's own words: normalised, stopword-free, at most ``MAX_TERMS``."""
    words: dict[str, None] = {}
    for word in _WORD.findall(question):
        normalised = normalise_name(word)
        if len(normalised) < 3 or normalised in _STOPWORDS:
            continue
        words.setdefault(normalised, None)
    return tuple(words)[:MAX_TERMS]


def deterministic_analysis(question: str) -> QuestionAnalysis:
    """The fallback and the ablation: the question's content words, capped at the schema limit."""
    return QuestionAnalysis(entities=content_words(question)[:MAX_ITEMS])


def analyse_question(
    question: str,
    config: Config,
    tracker: Tracker,
    *,
    llm: LLMClient | None = None,
    question_id: str | None = None,
) -> tuple[QuestionAnalysis, str]:
    """Return the analysis and the mode that produced it: ``"llm"`` or ``"deterministic"``."""
    mode = config.graph.question_analysis
    if mode == "deterministic":
        with tracker.stage("question_analysis", question_id=question_id, mode=mode) as meta:
            analysis = deterministic_analysis(question)
            meta.update(entity_count=len(analysis.entities), fallback_reason=None)
        return analysis, mode

    messages = [
        {"role": "system", "content": QUESTION_PROMPT},
        {"role": "user", "content": question},
    ]
    with tracker.stage("question_analysis", question_id=question_id, mode=mode) as meta:
        analysis, reason = _paid_analysis(messages, config, tracker, llm, question_id)
        if analysis is None or analysis.empty():
            reason = reason or "analysis named nothing"
            analysis = deterministic_analysis(question)
            mode = "deterministic"
        meta.update(
            entity_count=len(analysis.entities),
            alias_count=len(analysis.aliases),
            fallback_reason=reason,
        )
    return analysis, mode


def _paid_analysis(messages, config, tracker, llm, question_id):
    """The paid call: the analysis, or ``None`` and why it could not be used."""
    try:
        client = llm or OpenAICompatibleClient(extraction_llm_config(config), tracker)
        response = retry_run(
            lambda attempt: client.complete(
                messages, purpose="question_analysis", question_id=question_id, attempt=attempt
            )
        )
        return parse_analysis(response.text), None
    except (ValueError, ValidationError, RuntimeError) as error:
        # A provider failure is not the question's fault: the deterministic path still answers.
        return None, f"{type(error).__name__}: {error}"


def anchors(question: str) -> list[tuple[str, int]]:
    """Page, figure and table numbers the question names, in the order it names them."""
    found: list[tuple[int, str, int]] = []
    for kind, pattern in (("page", _PAGE), ("figure", _FIGURE), ("table", _TABLE)):
        for match in pattern.finditer(question):
            found.append((match.start(), kind, int(match.group(1))))
    ordered: list[tuple[str, int]] = []
    for _, kind, number in sorted(found):
        if (kind, number) not in ordered:
            ordered.append((kind, number))
    return ordered
