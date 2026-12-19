"""Extraction tests: no network, no download, no key. A scripted client stands in for the model."""

import hashlib
import json
from dataclasses import replace

import pytest

from kanggraph_rag import retry
from kanggraph_rag.config import Config, ConfigError, Pricing, parse_config
from kanggraph_rag.graph import extract
from kanggraph_rag.graph.extract import (
    VISUAL_PROMPT,
    DocumentExtraction,
    ExtractedEntity,
    ExtractionCache,
    extraction_identity,
    extraction_key,
    extraction_llm_config,
    normalise_name,
    parse_reply,
    slug_for,
)
from kanggraph_rag.llm import LLMRequestError, LLMResponse
from kanggraph_rag.tracker import Tracker
from kanggraph_rag.types import DocumentInventory

USAGE = {"prompt_tokens": 100, "completion_tokens": 20, "cost": 0.25}
PRICED = Config(
    llm=replace(
        Config().llm,
        pricing=Pricing(input=0.01, output=0.125),
        model="test/answer-model",
    ),
    extraction=replace(
        Config().extraction, pricing=Pricing(input=2.0, output=4.0), model="test/extract-model"
    ),
)


def reply(entities: list[dict], *, finish_reason="stop", usage=USAGE) -> LLMResponse:
    return LLMResponse(
        text=json.dumps({"entities": entities}),
        model_id="test/model-returned",
        usage=usage,
        finish_reason=finish_reason,
    )


def entity(name: str, confidence: float = 0.9, *, explained: bool = False) -> dict:
    return {"name": name, "aliases": [], "confidence": confidence, "explained": explained}


class ScriptedLLM:
    """Answers from ``respond(prompt, attempt)``; records every call so a test can count them."""

    def __init__(self, respond, model_id="test/model-returned") -> None:
        self._respond, self.model_id, self.calls = respond, model_id, []

    def complete(self, messages, *, purpose, question_id=None, attempt=1):
        prompt = messages[0]["content"][0]["text"]
        self.calls.append(
            {"prompt": prompt, "messages": messages, "purpose": purpose, "attempt": attempt}
        )
        return self._respond(prompt, attempt)


def is_visual(prompt: str) -> bool:
    return prompt.startswith(VISUAL_PROMPT[:40])


def extraction_llm(entities_by_page: dict[int, list[dict]], visuals: list[dict] | None = None):
    """One reply per page, one per visual asset, everything else empty."""

    def respond(prompt: str, attempt: int) -> LLMResponse:
        if is_visual(prompt):
            return reply(visuals or [])
        page = int(prompt.split("Page ")[1].split(" of ")[0])
        return reply(entities_by_page.get(page, []))

    return ScriptedLLM(respond)


def run_extraction(
    inventory: DocumentInventory,
    config: Config,
    llm,
    tmp_path,
    *,
    images: dict[str, tuple[bytes, str]] | None = None,
) -> DocumentExtraction:
    tracker = Tracker(tmp_path / "run.jsonl", "run-1")
    cache = ExtractionCache(tmp_path / "cache")
    return extract.extract_semantics(inventory, images or {}, config, tracker, llm=llm, cache=cache)


def records(tmp_path, event_type: str) -> list[dict]:
    lines = (tmp_path / "run.jsonl").read_text(encoding="utf-8").splitlines()
    return [event for event in map(json.loads, lines) if event["type"] == event_type]


def test_extraction_normalises_a_name_the_same_way_every_time():
    assert normalise_name("  **KangGraph  Router, Inc.** ") == "kanggraph router, inc"
    assert normalise_name("ＫＡＮＧＧＲＡＰＨ Router") == "kanggraph router"
    assert normalise_name("BGE—M3") == normalise_name("bge—m3")
    assert normalise_name("...") == ""


def test_extraction_slugs_collisions_in_first_appearance_order():
    taken: set[str] = set()
    slugs = []
    for name in ("KangGraph Router", "KangGraph  Router!", "kanggraph router"):
        slug = slug_for(normalise_name(name), taken)
        taken.add(slug)
        slugs.append(slug)
    assert slugs == ["kanggraph-router", "kanggraph-router-2", "kanggraph-router-3"]
    assert slug_for(normalise_name("模型"), taken) == "entity"


def test_extraction_parses_a_fenced_json_reply():
    parsed = parse_reply('```json\n{"entities": [{"name": "BGE-M3", "confidence": 0.4}]}\n```')
    assert parsed.entities == [
        ExtractedEntity(name="BGE-M3", aliases=[], confidence=0.4, explained=False)
    ]


@pytest.mark.parametrize(
    "text",
    [
        "",
        "not json at all",
        '{"entities": [{"name": "", "confidence": 0.5}]}',
        '{"entities": [{"name": "A", "confidence": 1.5}]}',
        '{"entities": [{"name": "A", "confidence": 0.5, "extra": 1}]}',
    ],
)
def test_extraction_refuses_a_reply_it_cannot_trust(text: str):
    with pytest.raises(ValueError):
        parse_reply(text)


def test_extraction_keeps_valid_entities_beyond_the_prompt_guidance_caps():
    entities = [
        {"name": f"Entity {index}", "aliases": [f"E{index}"], "confidence": 0.5}
        for index in range(33)
    ]
    entities[0]["name"] = "A" * 200
    entities[0]["aliases"] = [f"alias {index}" for index in range(11)]

    parsed = parse_reply(json.dumps({"entities": entities}))

    assert len(parsed.entities) == 33
    assert parsed.entities[0].name == "A" * 200
    assert parsed.entities[0].aliases == [f"alias {index}" for index in range(11)]
    assert parsed.entities[-1].name == "Entity 32"


def test_extraction_calls_once_per_page_and_once_per_visual_asset(
    inventory: DocumentInventory, owner: str, tmp_path
):
    crop = b"\x89PNG-original-crop-bytes"
    llm = extraction_llm({1: [entity("Pipeline")]}, [entity("Pipeline")])
    run_extraction(inventory, Config(), llm, tmp_path, images={"asset-0002": (crop, "image/png")})

    visual = [call for call in llm.calls if is_visual(call["prompt"])]
    text = [call for call in llm.calls if not is_visual(call["prompt"])]
    # Three pages of text and one figure; a table is structured content, not a visual unit.
    assert len(text) == 3 and len(visual) == 1
    assert "image_url" not in json.dumps([call["messages"] for call in text])
    assert [call["purpose"] for call in llm.calls] == ["entity_extraction"] * 4


def test_extraction_puts_the_crop_and_its_caption_in_the_visual_message(
    inventory: DocumentInventory, owner: str, tmp_path
):
    import base64

    crop = b"\x89PNG-original-crop-bytes"
    llm = extraction_llm({}, [entity("Pipeline")])
    run_extraction(inventory, Config(), llm, tmp_path, images={"asset-0002": (crop, "image/png")})

    assert base64.b64encode(crop).decode() in json.dumps(llm.calls[-1]["messages"])
    assert "Figure 1: pipeline overview" in llm.calls[-1]["prompt"]


def test_extraction_skips_and_counts_a_truncated_empty_reply(
    inventory: DocumentInventory, owner: str, tmp_path
):
    def respond(prompt: str, attempt: int) -> LLMResponse:
        if "Page 2 of " in prompt:
            return LLMResponse(
                text="", model_id="test/model-returned", usage=USAGE, finish_reason="length"
            )
        return reply([entity("Pipeline")])

    extraction = run_extraction(
        inventory,
        Config(),
        ScriptedLLM(respond),
        tmp_path,
        images={"asset-0002": (b"crop", "image/png")},
    )

    assert [unit.unit for unit in extraction.units] == ["page/1", "page/3", "asset/asset-0002"]
    assert len(extraction.skipped) == 1
    assert extraction.skipped[0].startswith("page/2 page 2: empty reply (finish_reason=length")


def test_extraction_skips_a_schema_invalid_reply_and_keeps_the_rest(
    inventory: DocumentInventory, owner: str, tmp_path
):
    def respond(prompt: str, attempt: int) -> LLMResponse:
        if "Page 3 of " in prompt:
            return LLMResponse(
                text='{"entities": [{"name": "x", "confidence": 7}]}',
                model_id="test/model-returned",
                usage=USAGE,
                finish_reason="stop",
            )
        return reply([entity("Pipeline")])

    extraction = run_extraction(inventory, Config(), ScriptedLLM(respond), tmp_path)

    assert [unit.unit for unit in extraction.units] == ["page/1", "page/2"]
    assert extraction.skipped[0].startswith("page/3 page 3: unparseable reply (entities.0.confid")


def test_extraction_retries_a_transient_failure_and_never_matches_message_text(
    inventory: DocumentInventory, owner: str, tmp_path, monkeypatch
):
    monkeypatch.setattr(retry, "sleep", lambda seconds: None)
    failures = {"left": 1}

    def respond(prompt: str, attempt: int) -> LLMResponse:
        if "Page 1 of " in prompt and failures["left"]:
            failures["left"] -= 1
            raise LLMRequestError("provider said something transient", retryable=True)
        return reply([entity("Pipeline")])

    llm = ScriptedLLM(respond)
    extraction = run_extraction(inventory, Config(), llm, tmp_path)

    assert [call["attempt"] for call in llm.calls[:2]] == [1, 2]
    assert extraction.unit("page/1") is not None


def test_extraction_lets_a_fatal_provider_error_through(
    inventory: DocumentInventory, owner: str, tmp_path
):
    def respond(prompt: str, attempt: int) -> LLMResponse:
        raise LLMRequestError("bad request", retryable=False)

    with pytest.raises(LLMRequestError):
        run_extraction(inventory, Config(), ScriptedLLM(respond), tmp_path)


def test_extraction_cache_key_holds_content_settings_only(inventory: DocumentInventory):
    base = extraction_key(inventory, PRICED)
    for change in (
        replace(PRICED, extraction=replace(PRICED.extraction, pricing=Pricing())),
        replace(PRICED, extraction=replace(PRICED.extraction, timeout_s=5.0)),
        replace(PRICED, extraction=replace(PRICED.extraction, concurrency=8)),
        replace(PRICED, llm=replace(PRICED.llm, pricing=Pricing(), timeout_s=1.0)),
    ):
        assert extraction_key(inventory, change) == base

    for change in (
        replace(PRICED, extraction=replace(PRICED.extraction, model="test/cheaper")),
        replace(PRICED, extraction=replace(PRICED.extraction, max_output_tokens=1024)),
        replace(PRICED, extraction=replace(PRICED.extraction, temperature=0.7)),
        replace(PRICED, extraction=replace(PRICED.extraction, extra_body={})),
        replace(PRICED, llm=replace(PRICED.llm, temperature=1.0)),
    ):
        assert extraction_key(inventory, change) != base

    assert extraction_key(inventory.model_copy(update={"sha256": "0" * 64}), PRICED) != base
    assert extraction_key(inventory.model_copy(update={"parser_identity": "other"}), PRICED) != base
    identity = extraction_identity(inventory, PRICED)
    assert identity["model"] == "test/extract-model"
    assert "prompt" in identity and "pricing" not in identity and "timeout_s" not in identity


def test_extraction_defaults_to_the_answer_model_with_its_own_budget():
    client = extraction_llm_config(Config())
    assert client.model == Config().llm.model
    assert client.max_output_tokens == 8192
    assert client.extra_body == {"reasoning_effort": "low"}

    explicit = replace(
        Config(), extraction=replace(Config().extraction, model="cheaper/model", temperature=0.0)
    )
    assert extraction_llm_config(explicit).model == "cheaper/model"
    assert extraction_llm_config(explicit).temperature == 0.0


def test_extraction_second_run_with_the_same_settings_buys_no_calls(
    inventory: DocumentInventory, owner: str, tmp_path
):
    first_llm = extraction_llm({1: [entity("Pipeline", 0.8)]})
    first = run_extraction(inventory, Config(), first_llm, tmp_path)

    second_llm = extraction_llm({})
    second = run_extraction(inventory, Config(), second_llm, tmp_path)

    assert first.calls == 3 and second_llm.calls == []
    assert second.calls == 0 and second.cache_hit is True
    assert second.units == first.units


def test_extraction_retries_a_cached_skip_without_rebuying_its_successful_siblings(
    inventory: DocumentInventory, owner: str, tmp_path
):
    images = {"asset-0002": (b"crop", "image/png")}

    def malformed_page_two(prompt: str, attempt: int) -> LLMResponse:
        del attempt
        if "Page 2 of " in prompt:
            return LLMResponse(
                text="not json at all",
                model_id="test/model-returned",
                usage=USAGE,
                finish_reason="stop",
            )
        return reply([entity("Pipeline")])

    first_llm = ScriptedLLM(malformed_page_two)
    first = run_extraction(inventory, PRICED, first_llm, tmp_path, images=images)
    assert first.calls == 4 and len(first.skipped) == 1
    assert [unit.unit for unit in first.units] == [
        "page/1",
        "page/3",
        "asset/asset-0002",
    ]
    assert first.skipped[0].startswith("page/2 page 2: unparseable reply")

    calls: list[str] = []

    def repaired_page_two(prompt: str, attempt: int) -> LLMResponse:
        del attempt
        calls.append(prompt)
        assert "Page 2 of " in prompt
        return reply([entity("Retried", 0.7)])

    second_llm = ScriptedLLM(repaired_page_two)
    second = run_extraction(inventory, PRICED, second_llm, tmp_path, images=images)

    assert len(second_llm.calls) == 1 and len(calls) == 1
    assert second.cache_hit is False
    assert second.calls == 1
    assert second.cost_usd == pytest.approx((100 * 2.0 + 20 * 4.0) / 1_000_000)
    assert second.reported_cost == pytest.approx(0.25)
    assert second.skipped == ()
    assert [unit.unit for unit in second.units] == [
        "page/1",
        "page/2",
        "page/3",
        "asset/asset-0002",
    ]
    assert second.unit("page/2") is not None
    page_two = second.unit("page/2")
    page_one = second.unit("page/1")
    assert page_two is not None and page_one is not None
    assert [item.name for item in page_two.entities] == ["Retried"]
    assert [item.name for item in page_one.entities] == ["Pipeline"]

    def forbidden_call(prompt: str, attempt: int) -> LLMResponse:
        raise AssertionError(f"complete cache was re-called: {prompt[:40]} {attempt}")

    third_llm = ScriptedLLM(forbidden_call)
    third = run_extraction(inventory, PRICED, third_llm, tmp_path, images=images)
    assert third_llm.calls == []
    assert third.cache_hit is True and third.calls == 0
    assert third.cost_usd == 0.0 and third.reported_cost == 0.0
    assert third.units == second.units
    assert third.skipped == ()


def test_frozen_extraction_reuses_a_residual_skip_without_calls_or_cache_write(
    inventory: DocumentInventory, owner: str, tmp_path, monkeypatch
):
    images = {"asset-0002": (b"crop", "image/png")}

    def malformed_page_two(prompt: str, attempt: int) -> LLMResponse:
        del attempt
        if "Page 2 of " in prompt:
            return LLMResponse(
                text="not json at all",
                model_id="test/model-returned",
                usage=USAGE,
                finish_reason="stop",
            )
        return reply([entity("Pipeline")])

    first = run_extraction(
        inventory, PRICED, ScriptedLLM(malformed_page_two), tmp_path, images=images
    )
    assert len(first.skipped) == 1
    cache_dir = tmp_path / "cache"
    cache_file = next(cache_dir.glob("*.json"))
    before = cache_file.read_bytes()

    monkeypatch.setattr(
        extract,
        "OpenAICompatibleClient",
        lambda *args, **kwargs: pytest.fail("frozen extraction constructed a model client"),
    )
    tracker = Tracker(tmp_path / "frozen.jsonl", "run-frozen")
    frozen = extract.extract_semantics(
        inventory,
        {},
        PRICED,
        tracker,
        cache=ExtractionCache(cache_dir),
        frozen_cache=True,
    )

    assert frozen.cache_hit is True
    assert frozen.calls == 0
    assert frozen.cost_usd == 0.0 and frozen.reported_cost == 0.0
    assert frozen.units == first.units
    assert frozen.skipped == first.skipped
    assert frozen.model_ids == first.model_ids
    assert cache_file.read_bytes() == before
    assert list(cache_dir.glob("*.json")) == [cache_file]

    stage = json.loads((tmp_path / "frozen.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert stage["type"] == "stage" and stage["name"] == "graph_extraction"
    meta = stage["meta"]
    assert meta["cache_hit"] is True
    assert meta["unit_count"] == len(first.units)
    assert meta["skipped_count"] == 1
    assert meta["skipped"] == list(first.skipped)
    assert meta["call_count"] == 0
    assert meta["cost_usd"] == 0.0 and meta["reported_cost"] == 0.0
    assert meta["model_ids"] == list(first.model_ids)


def test_frozen_extraction_fails_closed_on_absent_or_mismatched_cache(
    inventory: DocumentInventory, owner: str, tmp_path, monkeypatch
):
    monkeypatch.setattr(
        extract,
        "OpenAICompatibleClient",
        lambda *args, **kwargs: pytest.fail("frozen extraction constructed a model client"),
    )
    tracker = Tracker(tmp_path / "frozen.jsonl", "run-frozen")
    absent = ExtractionCache(tmp_path / "empty-cache")
    with pytest.raises(ValueError, match="frozen graph extraction cache is missing or invalid"):
        extract.extract_semantics(inventory, {}, PRICED, tracker, cache=absent, frozen_cache=True)
    assert not (tmp_path / "empty-cache").exists()

    run_extraction(inventory, PRICED, extraction_llm({}), tmp_path)
    changed = replace(PRICED, extraction=replace(PRICED.extraction, model="test/other-model"))
    with pytest.raises(ValueError, match="frozen graph extraction cache is missing or invalid"):
        extract.extract_semantics(
            inventory,
            {},
            changed,
            tracker,
            cache=ExtractionCache(tmp_path / "cache"),
            frozen_cache=True,
        )


def test_frozen_extraction_refuses_an_incomplete_cache_entry(
    inventory: DocumentInventory, owner: str, tmp_path, monkeypatch
):
    run_extraction(inventory, PRICED, extraction_llm({}), tmp_path)
    cache_dir = tmp_path / "cache"
    cache_file = next(cache_dir.glob("*.json"))
    payload = json.loads(cache_file.read_text(encoding="utf-8"))
    payload["units"] = [unit for unit in payload["units"] if unit["unit"] != "page/1"]
    cache_file.write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.setattr(
        extract,
        "OpenAICompatibleClient",
        lambda *args, **kwargs: pytest.fail("frozen extraction constructed a model client"),
    )

    with pytest.raises(ValueError, match="incomplete: missing page/1"):
        extract.extract_semantics(
            inventory,
            {},
            PRICED,
            Tracker(tmp_path / "frozen.jsonl", "run-frozen"),
            cache=ExtractionCache(cache_dir),
            frozen_cache=True,
        )


def test_extraction_prices_each_call_and_records_the_document_total(
    inventory: DocumentInventory, owner: str, tmp_path
):
    extraction = run_extraction(inventory, PRICED, extraction_llm({}), tmp_path)

    # 100 input tokens at 2.0 and 20 output at 4.0 USD per 1M is 0.00028 per call.
    assert extraction.calls == 3
    assert extraction.cost_usd == pytest.approx(3 * (100 * 2.0 + 20 * 4.0) / 1_000_000)
    assert extraction.reported_cost == pytest.approx(0.75)
    assert extraction.model_ids == ("test/model-returned",)

    stage = records(tmp_path, "stage")[-1]
    assert stage["name"] == "graph_extraction"
    assert stage["meta"]["call_count"] == 3
    assert stage["meta"]["cost_usd"] == pytest.approx(extraction.cost_usd)
    assert stage["meta"]["cache_hit"] is False


def test_extraction_logs_an_unknown_price_as_null(
    inventory: DocumentInventory, owner: str, tmp_path
):
    extraction = run_extraction(inventory, Config(), extraction_llm({}), tmp_path)

    assert extraction.cost_usd is None
    assert extraction.reported_cost == pytest.approx(0.75)


def test_extraction_refuses_a_budget_or_pool_it_cannot_honour():
    with pytest.raises(ConfigError):
        parse_config({"extraction": {"max_output_tokens": 0}})
    with pytest.raises(ConfigError):
        parse_config({"extraction": {"concurrency": 0}})
    with pytest.raises(ConfigError):
        parse_config({"extraction": {"unknown_key": 1}})


def test_extraction_cache_separates_provider_and_endpoint_without_leaking_url(
    inventory: DocumentInventory,
):
    base = extraction_key(inventory, PRICED)
    go = replace(
        PRICED,
        llm=replace(
            PRICED.llm,
            provider="opencode-go",
            base_url="https://opencode.ai/inference/go/openai/v1",
        ),
    )
    assert extraction_key(inventory, go) != base
    identity = extraction_identity(inventory, go)
    assert identity["provider"] == "opencode-go"
    assert (
        identity["endpoint_sha256"]
        == hashlib.sha256(b"https://opencode.ai/inference/go/openai/v1").hexdigest()
    )
    assert "https://" not in json.dumps(identity)

    credential_url = replace(
        go, llm=replace(go.llm, base_url="https://user:secret@example.invalid/v1?key=hidden")
    )
    assert extraction_key(inventory, credential_url) != extraction_key(inventory, go)
    assert "secret" not in json.dumps(extraction_identity(inventory, credential_url))
    assert "hidden" not in json.dumps(extraction_identity(inventory, credential_url))
