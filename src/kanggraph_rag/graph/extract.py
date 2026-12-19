"""Paid entity extraction: one call per page of text and one per visual asset, never per caption.

The original crops are sent, not their captions, because the ticket asks what the picture shows.
Two defects of a cheap reasoning model are handled here rather than by the caller: a reply whose
output budget went to reasoning arrives empty and truncated, and a reply can be invalid JSON or a
schema-invalid entity list. Both skip that unit and are counted, so one bad reply degrades a
document instead of killing it. A provider failure is not skipped: an exhausted outage or a bad
request means the run itself is wrong, so it propagates. The prompt asks for concise names and
aliases, but a longer or denser valid reply is evidence, not malformed data: those fields are not
rejected, while malformed JSON and invalid entity fields still skip the unit.

Entity identity inside one document is the deterministic normalised name, with no embeddings. The
result is cached under an identity built only from what can change extracted content, so a rerun
with a different price, timeout or concurrency buys no calls. Successful units are reused, but a
cached skip is not a permanent answer: the missing unit is retried on the next run. An explicit
frozen-cache read for evaluation reuses recorded units and residual skips with no model call and
never rewrites the cache; it is off by default, so normal runs still retry a skip.
"""

from __future__ import annotations

import base64
import hashlib
import json
import re
import unicodedata
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from ..config import Config, LLMConfig, Pricing
from ..llm import LLMClient, LLMResponse, OpenAICompatibleClient
from ..retry import run as retry_run
from ..tracker import Tracker, compute_cost, parse_usage, reported_cost
from ..types import DocumentAsset, DocumentInventory

SCHEMA_VERSION = 1
"""Version of the cached extraction payload. Accepting wider valid replies left stored units and
their meaning unchanged and skips are retried instead of trusted, so existing caches stay safe."""

METHOD = "llm"
"""Recorded on every evidence node: the entities came from a model, not from the parser."""

MAX_PAGE_CHARS = 6000
"""Page text sent to the model; a longer page is truncated rather than split into a second call."""

MAX_SNIPPET_CHARS = 200

_TRUNCATED_FINISH = {"length", "max_tokens"}
_FENCE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.IGNORECASE)
_FINISH = re.compile(r"[a-z_]{1,24}")

TEXT_PROMPT = """You extract entities from one page of a document.

Reply with JSON only, shaped exactly like this:
{"entities": [{"name": "…", "aliases": ["…"], "confidence": 0.9, "explained": false}]}

- name: the entity as the page writes it, at most 120 characters.
- aliases: other surface forms of the same entity on this page, at most 6.
- confidence: 0.0 to 1.0, how sure you are this page really is about that entity.
- explained: true only when this page's text explains, defines or describes the entity, false when
  it merely names it.
Take named systems, methods, metrics, datasets, organizations, products and people. Skip generic
nouns, single numbers and page furniture. Do not invent an entity the page does not name. An empty
list is a valid answer."""

VISUAL_PROMPT = """You extract the entities this visual element (figure, chart, diagram or image)
shows.

Reply with JSON only, shaped exactly like this:
{"entities": [{"name": "…", "aliases": ["…"], "confidence": 0.9}]}

- name: the label the visual itself uses for the entity, at most 120 characters.
- aliases: other labels the visual uses for the same entity, at most 6.
- confidence: 0.0 to 1.0, how sure you are the visual itself shows that entity.
Read the labels, legend entries, axis names, units, numbers and the drawn relationships. Name what
is visible; do not guess a missing value or a merely related topic. An empty list is a valid
answer."""


class ExtractedEntity(BaseModel):
    """One entity as the model reported it in one unit."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1)
    aliases: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
    # Only the page call sets this: the page's text explains or defines the entity, rather than
    # naming it in passing. It is what separates ``kg:explains`` from ``kg:mentions``.
    explained: bool = False

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("entity name must not be blank")
        return value


class ExtractionReply(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    entities: list[ExtractedEntity] = Field(default_factory=list)


def prompt_identity() -> str:
    """Only the prompt text can change extracted content, so only its digest enters the key."""
    return hashlib.sha256((TEXT_PROMPT + VISUAL_PROMPT).encode("utf-8")).hexdigest()


def normalise_name(text: str) -> str:
    """NFKC, casefold, collapsed whitespace, no surrounding punctuation: the identity key."""
    folded = unicodedata.normalize("NFKC", text).casefold()
    collapsed = " ".join(folded.split())
    start, end = 0, len(collapsed)
    while start < end and _edge_character(collapsed[start]):
        start += 1
    while end > start and _edge_character(collapsed[end - 1]):
        end -= 1
    return " ".join(collapsed[start:end].split())


def _edge_character(character: str) -> bool:
    return character.isspace() or unicodedata.category(character)[0] in {"P", "S"}


def slug_for(normalised: str, taken: set[str]) -> str:
    """ASCII slug of a normalised name; a collision inside one document gets ``-{n}``."""
    decomposed = unicodedata.normalize("NFKD", normalised)
    ascii_text = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    base = re.sub(r"[^a-z0-9]+", "-", ascii_text.lower()).strip("-") or "entity"
    slug = base
    suffix = 2
    while slug in taken:
        slug = f"{base}-{suffix}"
        suffix += 1
    return slug


def parse_reply(text: str) -> ExtractionReply:
    """A reply is JSON, optionally fenced; anything else is refused, never repaired."""
    stripped = _FENCE.sub("", text.strip())
    if not stripped:
        raise ValueError("empty reply")
    return ExtractionReply.model_validate_json(stripped)


@dataclass(frozen=True)
class UnitExtraction:
    """What one paid call saw and returned."""

    unit: str  # "page/3" or "asset/asset-0002", the IRI path below the document
    page: int
    kind: Literal["text", "visual"]
    excerpt: str
    entities: tuple[ExtractedEntity, ...] = ()
    model_id: str | None = None


@dataclass(frozen=True)
class DocumentExtraction:
    """One document's extraction: the units that answered, the skips, and what they cost."""

    doc_id: str
    units: tuple[UnitExtraction, ...] = ()
    skipped: tuple[str, ...] = ()
    calls: int = 0
    cost_usd: float | None = None
    reported_cost: float | None = None
    model_ids: tuple[str, ...] = ()
    cache_hit: bool = False

    def unit(self, unit: str) -> UnitExtraction | None:
        return next((candidate for candidate in self.units if candidate.unit == unit), None)


def extraction_llm_config(config: Config) -> LLMConfig:
    """The extraction client: the answer route and key, its own model, budget and thinking."""
    extraction, llm = config.extraction, config.llm
    return replace(
        llm,
        model=extraction.model or llm.model,
        extra_body=extraction.extra_body,
        max_output_tokens=extraction.max_output_tokens,
        temperature=llm.temperature if extraction.temperature is None else extraction.temperature,
        timeout_s=llm.timeout_s if extraction.timeout_s is None else extraction.timeout_s,
    )


def extraction_pricing(config: Config) -> Pricing:
    """Extraction prices when configured; the answer model's otherwise, since that is its model."""
    extraction = config.extraction.pricing
    return extraction if extraction != Pricing() else config.llm.pricing


def extraction_identity(inventory: DocumentInventory, config: Config) -> dict[str, Any]:
    """What can change extracted content, and nothing else.

    Prices, timeouts and concurrency stay out: the B session lost multi-hour recaption runs to a
    key that forked whenever a price was added. A price cannot change a reply.
    """
    client = extraction_llm_config(config)
    return {
        "schema_version": SCHEMA_VERSION,
        "sha256": inventory.sha256,
        "parser": inventory.parser_identity,
        "prompt": prompt_identity(),
        "provider": client.provider,
        "endpoint_sha256": hashlib.sha256(client.base_url.encode("utf-8")).hexdigest(),
        "model": client.model,
        "max_output_tokens": client.max_output_tokens,
        "temperature": client.temperature,
        "extra_body": client.extra_body,
    }


def extraction_key(inventory: DocumentInventory, config: Config) -> str:
    identity = json.dumps(extraction_identity(inventory, config), sort_keys=True)
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def default_cache_dir(config: Config) -> Path:
    """Replies live beside the other derived artifacts, never inside a document graph."""
    return Path(config.paths.cache_dir) / "graph-extraction"


class ExtractionCache:
    """One JSON file per content identity; a hit means the same settings already answered."""

    def __init__(self, root: str | Path | None = None) -> None:
        self.root = Path(root) if root is not None else None

    def load(self, key: str) -> DocumentExtraction | None:
        path = self._path(key)
        if path is None or not path.is_file():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if payload.get("schema_version") != SCHEMA_VERSION or payload.get("key") != key:
                return None
            extraction = DocumentExtraction(
                doc_id=payload["doc_id"],
                units=tuple(
                    UnitExtraction(
                        unit=unit["unit"],
                        page=unit["page"],
                        kind=unit["kind"],
                        excerpt=unit["excerpt"],
                        entities=tuple(
                            ExtractedEntity.model_validate(entity) for entity in unit["entities"]
                        ),
                        model_id=unit.get("model_id"),
                    )
                    for unit in payload["units"]
                ),
                skipped=tuple(payload["skipped"]),
                model_ids=tuple(payload["model_ids"]),
            )
        except (OSError, ValueError, KeyError, TypeError):
            return None
        return replace(extraction, cache_hit=True)

    def save(self, key: str, extraction: DocumentExtraction) -> None:
        path = self._path(key)
        if path is None:
            return
        payload = {
            "schema_version": SCHEMA_VERSION,
            "key": key,
            "doc_id": extraction.doc_id,
            "units": [
                {
                    "unit": unit.unit,
                    "page": unit.page,
                    "kind": unit.kind,
                    "excerpt": unit.excerpt,
                    "model_id": unit.model_id,
                    "entities": [entity.model_dump(mode="json") for entity in unit.entities],
                }
                for unit in extraction.units
            ],
            "skipped": list(extraction.skipped),
            "model_ids": list(extraction.model_ids),
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    def _path(self, key: str) -> Path | None:
        if self.root is None or not re.fullmatch(r"[0-9a-f]{64}", key):
            return None
        return self.root / f"{key}.json"


def page_excerpt(inventory: DocumentInventory, page_number: int) -> str:
    page = next(page for page in inventory.pages if page.page_number == page_number)
    text = page.markdown or "\n".join(block.text for block in page.blocks if block.text.strip())
    return text.strip()[:MAX_PAGE_CHARS]


def _snippet(text: str) -> str:
    return " ".join(text.split())[:MAX_SNIPPET_CHARS]


def _message(prompt: str, summary: str, image: tuple[bytes, str] | None) -> list[dict[str, Any]]:
    parts: list[dict[str, Any]] = [{"type": "text", "text": f"{prompt}\n\n{summary}"}]
    if image is not None:
        content, content_type = image
        encoded = base64.b64encode(content).decode("ascii")
        parts.append(
            {"type": "image_url", "image_url": {"url": f"data:{content_type};base64,{encoded}"}}
        )
    return [{"role": "user", "content": parts}]


def _finish_reason(response: LLMResponse) -> str:
    finish = response.finish_reason.lower() if isinstance(response.finish_reason, str) else ""
    return finish if _FINISH.fullmatch(finish) else "unknown"


def truncated_empty(response: LLMResponse) -> bool:
    """The one skippable reply: the output budget ran out and no text came back."""
    return _finish_reason(response) in _TRUNCATED_FINISH and not response.text.strip()


def _empty_reason(unit: str, page: int, response: LLMResponse) -> str:
    """Sanitized provider facts only: no reply text and no image ever reaches the run log."""
    reasoning = parse_usage(response.usage).reasoning_tokens
    tokens = "unknown" if reasoning is None else reasoning
    return (
        f"{unit} page {page}: empty reply (finish_reason={_finish_reason(response)}, "
        f"reasoning_tokens={tokens}, content_chars={len(response.text)})"
    )


def _reason(error: BaseException) -> str:
    if isinstance(error, ValidationError):
        return "; ".join(
            f"{'.'.join(str(part) for part in item['loc'])}: {item['msg']}"
            for item in error.errors()[:3]
        )
    return str(error)[:200] or type(error).__name__


def _page_summary(inventory: DocumentInventory, page_number: int) -> str:
    excerpt = page_excerpt(inventory, page_number)
    if not excerpt:
        return "(this page has no text)"
    return f"Page {page_number} of {inventory.num_pages}. Page text:\n{excerpt}"


def _asset_summary(asset: DocumentAsset) -> str:
    kind = f"{asset.type} on page {asset.page_number} of the document"
    if asset.source_caption:
        return f"The original image of a {kind}. Its printed caption is: {asset.source_caption}"
    return f"The original image of a {kind} with no printed caption."


def _call(client: LLMClient, messages: list[dict[str, Any]]) -> LLMResponse:
    """Every attempt is its own tracked call; only a flagged transient failure is retried."""
    return retry_run(
        lambda attempt: client.complete(messages, purpose="entity_extraction", attempt=attempt)
    )


@dataclass(frozen=True)
class _UnitOutcome:
    """One unit's place in the result: a unit, or a skip reason, plus what its call cost."""

    called: bool = False
    unit: UnitExtraction | None = None
    skip: str | None = None
    cost_usd: float | None = None
    reported_cost: float | None = None
    model_id: str | None = None


def _frozen_extraction(
    inventory: DocumentInventory,
    jobs: list[tuple[str, int, DocumentAsset | None]],
    cached: DocumentExtraction | None,
    key: str,
) -> DocumentExtraction:
    """Reuse one complete cache entry read-only, or fail closed on any mismatch."""
    if cached is None:
        raise ValueError(
            f"frozen graph extraction cache is missing or invalid for {inventory.doc_id} ({key})"
        )
    if cached.doc_id != inventory.doc_id:
        raise ValueError(
            f"frozen graph extraction cache document mismatch: expected {inventory.doc_id}, "
            f"got {cached.doc_id}"
        )
    expected = {unit: (page, "text" if asset is None else "visual") for unit, page, asset in jobs}
    units: dict[str, UnitExtraction] = {}
    for unit in cached.units:
        if unit.unit not in expected or unit.unit in units:
            raise ValueError(f"frozen graph extraction cache has unexpected unit {unit.unit!r}")
        page, kind = expected[unit.unit]
        if unit.page != page or unit.kind != kind:
            raise ValueError(
                f"frozen graph extraction cache unit {unit.unit!r} does not match inventory"
            )
        units[unit.unit] = unit
    skipped: dict[str, str] = {}
    for skip in cached.skipped:
        name = skip.split(" ", 1)[0]
        if name not in expected or name in units or name in skipped:
            raise ValueError(f"frozen graph extraction cache has unexpected skip {skip!r}")
        skipped[name] = skip
    missing = [name for name in expected if name not in units and name not in skipped]
    if missing:
        raise ValueError(
            "frozen graph extraction cache is incomplete: missing " + ", ".join(missing)
        )
    return DocumentExtraction(
        doc_id=cached.doc_id,
        units=tuple(units[name] for name in expected if name in units),
        skipped=tuple(skipped[name] for name in expected if name in skipped),
        calls=0,
        cost_usd=0.0,
        reported_cost=0.0,
        model_ids=cached.model_ids,
        cache_hit=True,
    )


def extract_semantics(
    inventory: DocumentInventory,
    images: Mapping[str, tuple[bytes, str]],
    config: Config,
    tracker: Tracker,
    *,
    llm: LLMClient | None = None,
    cache: ExtractionCache | None = None,
    frozen_cache: bool = False,
) -> DocumentExtraction:
    """Extract entities for one document.

    A complete cache returns the stored units and buys nothing. A cache with skipped units reuses
    its successful units and retries only the units that did not answer. ``frozen_cache`` is the
    opt-in evaluation read: a required cache entry, including residual skips, is returned as-is
    without a model call or a cache write, and an absent, mismatched or incomplete entry raises.
    """
    key = extraction_key(inventory, config)
    store = cache if cache is not None else ExtractionCache(default_cache_dir(config))
    client_config = extraction_llm_config(config)
    with tracker.stage(
        "graph_extraction",
        document_sha256=inventory.sha256,
        cache_key=key,
        cache_hit=False,
        provider=client_config.provider,
        endpoint_sha256=hashlib.sha256(client_config.base_url.encode("utf-8")).hexdigest(),
        model=client_config.model,
        max_output_tokens=client_config.max_output_tokens,
        temperature=client_config.temperature,
        reasoning=client_config.extra_body,
        unit_count=0,
        skipped_count=0,
        skipped=[],
        call_count=0,
        cost_usd=None,
        reported_cost=None,
        model_ids=[],
    ) as meta:
        jobs: list[tuple[str, int, DocumentAsset | None]] = [
            (f"page/{page.page_number}", page.page_number, None) for page in inventory.pages
        ]
        jobs += [
            (f"asset/{asset.asset_id}", asset.page_number, asset)
            for asset in inventory.assets
            if asset.type != "table"
        ]
        cached = store.load(key)
        if frozen_cache:
            extraction = _frozen_extraction(inventory, jobs, cached, key)
            meta.update(
                cache_hit=True,
                cost_usd=0.0,
                reported_cost=0.0,
                unit_count=len(extraction.units),
                skipped_count=len(extraction.skipped),
                skipped=list(extraction.skipped),
                call_count=0,
                model_ids=list(extraction.model_ids),
            )
            return extraction
        cached_units = {unit.unit: unit for unit in cached.units} if cached is not None else {}
        pending_jobs = [job for job in jobs if job[0] not in cached_units]
        if cached is not None and not pending_jobs and not cached.skipped:
            # Nothing was bought on this run, so its cost is zero rather than an unknown price.
            complete = replace(
                cached,
                units=tuple(cached_units[job[0]] for job in jobs),
                calls=0,
                cost_usd=0.0,
                reported_cost=0.0,
            )
            meta.update(
                cache_hit=True,
                cost_usd=0.0,
                unit_count=len(complete.units),
                skipped_count=0,
                skipped=[],
                model_ids=list(complete.model_ids),
            )
            return complete

        client = llm or OpenAICompatibleClient(client_config, tracker)
        pricing = extraction_pricing(config)

        def extract_unit(unit: str, page: int, asset: DocumentAsset | None) -> _UnitOutcome:
            if asset is None:
                messages = _message(TEXT_PROMPT, _page_summary(inventory, page), None)
                excerpt = page_excerpt(inventory, page)
            else:
                image = images.get(asset.asset_id)
                if image is None:
                    # A unit that bought nothing costs nothing; an unknown price stays None.
                    return _UnitOutcome(
                        skip=f"{unit} page {page}: image bytes are unavailable",
                        cost_usd=0.0,
                        reported_cost=0.0,
                    )
                messages = _message(VISUAL_PROMPT, _asset_summary(asset), image)
                excerpt = asset.source_caption or ""
            response = _call(client, messages)
            outcome = _UnitOutcome(
                called=True,
                cost_usd=compute_cost(pricing, parse_usage(response.usage)),
                reported_cost=reported_cost(response.usage),
                model_id=response.model_id,
            )
            if not response.text.strip():
                return replace(outcome, skip=_empty_reason(unit, page, response))
            try:
                reply = parse_reply(response.text)
            except (ValueError, ValidationError) as error:
                unparseable = f"{unit} page {page}: unparseable reply ({_reason(error)})"
                return replace(outcome, skip=unparseable)
            return replace(
                outcome,
                unit=UnitExtraction(
                    unit=unit,
                    page=page,
                    kind="text" if asset is None else "visual",
                    excerpt=_snippet(excerpt),
                    entities=tuple(reply.entities),
                    model_id=response.model_id,
                ),
            )

        if config.extraction.concurrency > 1:
            # ``map`` yields in input order, so a cache file never depends on call completion order.
            with ThreadPoolExecutor(max_workers=config.extraction.concurrency) as pool:
                outcomes = list(pool.map(lambda job: extract_unit(*job), pending_jobs))
        else:
            outcomes = [extract_unit(*job) for job in pending_jobs]

        new_by_unit = {job[0]: outcome for job, outcome in zip(pending_jobs, outcomes, strict=True)}
        units: list[UnitExtraction] = []
        skipped: list[str] = []
        for unit_name, _, _ in jobs:
            if unit_name in cached_units:
                units.append(cached_units[unit_name])
                continue
            outcome = new_by_unit[unit_name]
            if outcome.unit is not None:
                units.append(outcome.unit)
            if outcome.skip is not None:
                skipped.append(outcome.skip)
        model_ids = set(cached.model_ids if cached is not None else ())
        model_ids.update(item.model_id for item in outcomes if item.model_id)
        cache_hit = bool(cached is not None and all(not item.called for item in outcomes))
        extraction = DocumentExtraction(
            doc_id=inventory.doc_id,
            units=tuple(units),
            skipped=tuple(skipped),
            calls=sum(1 for item in outcomes if item.called),
            cost_usd=_total([item.cost_usd for item in outcomes]),
            reported_cost=_total([item.reported_cost for item in outcomes]),
            model_ids=tuple(sorted(model_ids)),
            cache_hit=cache_hit,
        )
        meta.update(
            cache_hit=cache_hit,
            unit_count=len(extraction.units),
            skipped_count=len(extraction.skipped),
            skipped=list(extraction.skipped),
            call_count=extraction.calls,
            cost_usd=extraction.cost_usd,
            reported_cost=extraction.reported_cost,
            model_ids=list(extraction.model_ids),
        )
        store.save(key, extraction)
        return extraction


def _total(costs: list[float | None]) -> float | None:
    """A total with an unknown part is unknown, never a partial sum presented as the total."""
    if not all(cost is not None for cost in costs):
        return None
    return sum(cost for cost in costs if cost is not None)
