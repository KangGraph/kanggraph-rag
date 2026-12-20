import base64
import hashlib
import json
import math
import sys
import threading
import time
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any, cast

import httpx
import pytest
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    InternalServerError,
    RateLimitError,
)

from fakes import FakeBBox, FakeConverter, item, make_pdf
from kanggraph_rag import retry
from kanggraph_rag.config import (
    AssetCaptionConfig,
    Config,
    LLMConfig,
    ParserConfig,
    Pricing,
    WorkerConfig,
)
from kanggraph_rag.llm import LLMRequestError, LLMResponse, OpenAICompatibleClient
from kanggraph_rag.parsing import inventory as inventory_module
from kanggraph_rag.parsing.docling_parser import parser_signature
from kanggraph_rag.parsing.inventory import (
    VISUAL_FALLBACK_MAX_EDGE_PX,
    VISUAL_FALLBACK_MAX_IMAGE_BYTES,
    VISUAL_FALLBACK_MAX_PIXELS,
    _caption_fingerprint,
    _inventory_parser_identity,
    process_document,
)
from kanggraph_rag.tracker import Tracker
from kanggraph_rag.types import (
    DocumentAsset,
    DocumentInventory,
    InventoryBBox,
    InventoryPage,
    StructuredTable,
)


class MemoryInventoryStore:
    def __init__(self):
        self.entries = {}
        self.saved = 0

    def load_inventory(self, user_id, sha256, parser_identity):
        value = self.entries.get((user_id, sha256, parser_identity))
        if value is not None and value.expires_at > datetime.now(UTC):
            return value
        return None

    def save_inventory(self, user_id, sha256, parser_identity, inventory, images):
        assets = []
        for asset in inventory.assets:
            image = images.get(asset.asset_id)
            if image is None:
                assets.append(asset)
                continue
            content, content_type = image
            digest = hashlib.sha256(content).hexdigest()
            extension = "png" if content_type == "image/png" else "jpg"
            assets.append(
                asset.model_copy(
                    update={
                        "object_key": (
                            f"docs/{user_id}/{sha256}/parsers/test/assets/"
                            f"{asset.asset_id}-{digest}.{extension}"
                        ),
                        "content_type": content_type,
                        "image_sha256": digest,
                        "image_size_bytes": len(content),
                    }
                )
            )
        stored = inventory.model_copy(
            update={
                "assets": assets,
                "expires_at": datetime.now(UTC) + timedelta(hours=24),
            }
        )
        self.entries[(user_id, sha256, parser_identity)] = stored
        self.saved += 1
        return stored


class FakeLlamaClient:
    def __init__(self, result):
        self.result = result
        self.uploads = 0
        self.files = SimpleNamespace(create=self.create_file, delete=lambda **kwargs: None)
        self.parsing = SimpleNamespace(
            create=lambda **kwargs: SimpleNamespace(id="job"),
            wait_for_completion=lambda *args, **kwargs: None,
            get=self.get,
            delete=lambda **kwargs: None,
            cancel=lambda *args, **kwargs: None,
        )

    def create_file(self, **kwargs):
        self.uploads += 1
        return SimpleNamespace(id="file")

    def get(self, job_id, *, expand=None):
        if expand:
            return self.result
        return SimpleNamespace(job=SimpleNamespace(status="COMPLETED"))


class TrackingCaptioner:
    def __init__(self, tracker, image_bytes):
        self.tracker = tracker
        self.image_bytes = image_bytes
        self.calls = []

    def complete(self, messages, *, purpose, question_id=None, attempt=1):
        self.calls.append(messages)
        self.tracker.llm_call(
            purpose=purpose,
            model_requested="z-ai/glm-5.3-flash",
            model_id="router/glm-5.3-flash",
            usage_raw={"prompt_tokens": 100, "completion_tokens": 20, "cost": 0.007},
            latency_s=0.001,
            question_id=question_id,
        )
        return LLMResponse(
            text="Series A rises from 3 to 9 units.",
            model_id="router/glm-5.3-flash",
            usage={"prompt_tokens": 100, "completion_tokens": 20, "cost": 0.007},
        )


def make_llama_result():
    def box(x, y, w, h):
        return [SimpleNamespace(x=x, y=y, w=w, h=h)]

    items = [
        SimpleNamespace(
            type="heading",
            value="Results",
            md="# Results",
            level="invalid",
            bbox=box(50, 40, 100, 20),
        ),
        SimpleNamespace(
            type="text",
            value="The chart compares Series A over time.",
            md="The chart compares Series A over time.",
            bbox=box(50, 70, 300, 20),
        ),
        SimpleNamespace(
            type="table",
            caption="Summary table",
            rows=[["Metric", "Value"], ["Samples", 17]],
            csv="Metric,Value\nSamples,17",
            html="<table><tr><td>Samples</td><td>17</td></tr></table>",
            md="| Metric | Value |\n| --- | --- |\n| Samples | 17 |",
            bbox=box(50, 300, 250, 80),
        ),
    ]
    image_url = "https://parser.invalid/presigned?token=synthetic-secret"
    return (
        SimpleNamespace(
            markdown=SimpleNamespace(
                pages=[
                    SimpleNamespace(
                        page_number=1,
                        markdown="# Results\n\nThe chart compares Series A over time.",
                    )
                ]
            ),
            items=SimpleNamespace(
                pages=[
                    SimpleNamespace(
                        page_number=1,
                        page_width="invalid",
                        page_height=792,
                        success=True,
                        items=items,
                    )
                ]
            ),
            images_content_metadata=SimpleNamespace(
                images=[
                    SimpleNamespace(
                        page_number=1,
                        filename="page_1_chart_crop.png",
                        category="layout",
                        content_type="image/png",
                        bbox=box(100, 140, 200, 120),
                        presigned_url=image_url,
                    )
                ]
            ),
            job_metadata=SimpleNamespace(cost=None),
        ),
        image_url,
    )


def test_llamaparse_inventory_captions_saved_crop_preserves_structure_and_reuses_cache(
    tmp_path, monkeypatch
):
    pdf = make_pdf(tmp_path)
    image_bytes = b"synthetic-chart-png-bytes"
    result, image_url = make_llama_result()
    client = FakeLlamaClient(result)
    store = MemoryInventoryStore()
    config = Config(
        llm=LLMConfig(pricing=Pricing(input=1.0, output=2.0)),
        parser=ParserConfig(provider="llamaparse"),
    )
    monkeypatch.setattr(inventory_module, "_pdf_dimensions", lambda *args: [(612.0, 792.0)])
    fetched = []

    def fetch_image(url):
        fetched.append(url)
        return image_bytes

    with Tracker.create(tmp_path / "runs", pricing=config.llm.pricing) as tracker:
        captioner = TrackingCaptioner(tracker, image_bytes)
        inventory = process_document(
            pdf,
            "user-a",
            config,
            tracker=tracker,
            store=store,
            llm=captioner,
            llamaparse_client=client,
            image_fetcher=fetch_image,
        )
        cached = process_document(
            pdf,
            "user-a",
            config,
            tracker=tracker,
            store=store,
            llm=captioner,
            llamaparse_client=client,
            image_fetcher=fetch_image,
        )
        log = [json.loads(line) for line in tracker.path.read_text().splitlines()]

    assert inventory == cached
    assert inventory.num_pages == 1
    assert inventory.pages[0].page_number == 1
    assert inventory.pages[0].width_points == 612.0
    text_bbox = inventory.pages[0].blocks[1].bbox
    assert text_bbox is not None
    assert text_bbox.model_dump() == {
        "x0": 50.0,
        "y0": 70.0,
        "x1": 350.0,
        "y1": 90.0,
    }
    assert inventory.sections[0].title == "Results"
    assert inventory.sections[0].level == 1
    expected_content = (
        "The chart compares Series A over time.\n"
        "| Metric | Value |\n| --- | --- |\n| Samples | 17 |"
    )
    assert inventory.sections[0].content == expected_content
    table = next(asset for asset in inventory.assets if asset.type == "table")
    assert table.source_caption == "Summary table"
    assert table.table is not None
    assert table.table.rows == [["Metric", "Value"], ["Samples", 17]]
    assert table.table.csv == "Metric,Value\nSamples,17"
    chart = next(asset for asset in inventory.assets if asset.type == "chart")
    assert chart.caption == "Series A rises from 3 to 9 units."
    assert chart.object_key is not None
    assert chart.object_key.startswith(f"docs/user-a/{inventory.sha256}/")
    assert chart.image_sha256 == hashlib.sha256(image_bytes).hexdigest()
    assert chart.image_size_bytes == len(image_bytes)
    assert inventory.expires_at > datetime.now(UTC)
    assert fetched == [image_url]
    assert client.uploads == 1
    assert len(captioner.calls) == 1
    image_data_uri = captioner.calls[0][0]["content"][1]["image_url"]["url"]
    assert base64.b64decode(image_data_uri.split(",", 1)[1]) == image_bytes
    assert image_url not in inventory.model_dump_json()
    assert image_url not in tracker.path.read_text()

    stages = [event for event in log if event["type"] == "stage"]
    assert [event["meta"]["cache_hit"] for event in stages] == [False, True]
    assert stages[0]["meta"]["parser_reported_cost"] is None
    assert stages[0]["meta"]["caption_cost_usd"] == 0.00014
    assert stages[0]["meta"]["caption_reported_cost"] == 0.007
    assert [event["purpose"] for event in log if event["type"] == "llm_call"] == ["asset_caption"]


class StaticCaptioner:
    """Caption client with a fixed reply plus the provider facts the error must sanitize."""

    def __init__(self, text="", finish_reason="length", reasoning_tokens=2048):
        self.text = text
        self.finish_reason = finish_reason
        self.reasoning_tokens = reasoning_tokens

    def complete(self, messages, *, purpose, question_id=None, attempt=1):
        return LLMResponse(
            text=self.text,
            model_id="router/glm-5.3-flash",
            usage={
                "prompt_tokens": 1195,
                "completion_tokens": 2048,
                "completion_tokens_details": {"reasoning_tokens": self.reasoning_tokens},
            },
            finish_reason=self.finish_reason,
        )


def test_empty_caption_error_names_only_sanitized_provider_facts(tmp_path):
    asset = DocumentAsset(asset_id="asset-0001", type="figure", page_number=1)
    image = b"synthetic-figure-crop-bytes"
    with Tracker.create(tmp_path / "runs") as tracker, pytest.raises(RuntimeError) as raised:
        inventory_module._caption_inventory(
            [asset],
            {asset.asset_id: (image, "image/png")},
            Config(),
            tracker,
            StaticCaptioner(),
        )
    assert str(raised.value) == (
        "Caption provider returned an empty caption, output truncated "
        "(finish_reason=length, reasoning_tokens=2048, content_chars=0)"
    )
    assert image.decode() not in str(raised.value)


def test_caption_client_config_overrides_only_the_caption_budget_and_thinking():
    config = Config(
        asset_caption=AssetCaptionConfig(
            extra_body={"reasoning_effort": "low"},
            max_output_tokens=4096,
            temperature=0.0,
        )
    )
    built = inventory_module._caption_client_config(config)
    assert built.max_output_tokens == 4096
    assert built.extra_body == {"reasoning_effort": "low"}
    # A benchmark sets the caption temperature explicitly, including the falsy 0.0.
    assert built.temperature == 0.0
    assert (built.model, built.max_output_tokens) == (config.llm.model, 4096)
    # A profile without caption overrides keeps the answer cap and sampling: no default changes.
    default = inventory_module._caption_client_config(Config())
    assert default.max_output_tokens == Config().llm.max_output_tokens
    assert default.temperature == Config().llm.temperature


def test_docling_evaluation_parser_returns_the_same_inventory_model(tmp_path, monkeypatch):
    pdf = make_pdf(tmp_path)
    provenance = [SimpleNamespace(page_no=1, bbox=FakeBBox(10, 700, 200, 680))]
    heading = SimpleNamespace(
        label=SimpleNamespace(value="section_header"), text="Overview", prov=provenance
    )
    body = SimpleNamespace(label=SimpleNamespace(value="text"), text="Shared text", prov=provenance)
    document = SimpleNamespace(
        pages={1: object()}, iterate_items=lambda: iter([(heading, 0), (body, 0)])
    )
    converter = SimpleNamespace(convert=lambda path: SimpleNamespace(document=document))
    config = Config(parser=ParserConfig(provider="docling"))
    store = MemoryInventoryStore()
    monkeypatch.setattr(inventory_module, "_pdf_dimensions", lambda *args: [(612.0, 792.0)])

    with Tracker.create(tmp_path / "runs") as tracker:
        result = process_document(
            pdf,
            "user-a",
            config,
            tracker=tracker,
            store=store,
            converter=converter,
        )

    assert result.parser_identity.startswith("docling-")
    assert result.sections[0].title == "Overview"
    assert result.pages[0].blocks[1].text == "Shared text"
    assert result.expires_at > datetime.now(UTC)


def test_docling_table_without_structure_keeps_plain_text_as_markdown(tmp_path, monkeypatch):
    pdf = make_pdf(tmp_path)
    converter = FakeConverter([item("table", "Metric Value Samples 17", markdown=None)], pages=1)
    store = MemoryInventoryStore()
    config = Config(parser=ParserConfig(provider="docling"))
    monkeypatch.setattr(inventory_module, "_pdf_dimensions", lambda *args: [(612.0, 792.0)])

    with Tracker.create(tmp_path / "runs") as tracker:
        inventory = process_document(
            pdf, "user-a", config, tracker=tracker, store=store, converter=converter
        )

    table = next(asset for asset in inventory.assets if asset.type == "table")
    assert table.table is not None
    assert table.table.rows == []
    assert table.table.markdown == "Metric Value Samples 17"
    assert [block.text for block in inventory.pages[0].blocks] == ["Metric Value Samples 17"]


def test_docling_table_without_rows_markdown_or_text_is_skipped(tmp_path, monkeypatch):
    pdf = make_pdf(tmp_path)
    converter = FakeConverter([item("table", None, markdown=None)], pages=1)
    store = MemoryInventoryStore()
    config = Config(parser=ParserConfig(provider="docling"))
    monkeypatch.setattr(inventory_module, "_pdf_dimensions", lambda *args: [(612.0, 792.0)])

    with Tracker.create(tmp_path / "runs") as tracker:
        inventory = process_document(
            pdf, "user-a", config, tracker=tracker, store=store, converter=converter
        )

    assert not [asset for asset in inventory.assets if asset.type == "table"]
    assert inventory.pages[0].blocks == []


CROP_BYTES = b"\x89PNG-synthetic-crop"


class FakeCropPage:
    """A pypdfium2 page standing in for a real crop: records the insets and scale it is asked."""

    def __init__(self, failure=None, *, width=612.0, height=792.0, content=CROP_BYTES):
        self.failure = failure
        self.width, self.height, self.content = width, height, content
        self.crops, self.scales, self.closed = [], [], False

    def get_width(self):
        return self.width

    def get_height(self):
        return self.height

    def render(self, *, scale, crop):
        if self.failure is not None:
            raise self.failure
        self.scales.append(scale)
        self.crops.append(crop)
        content = self.content
        painter = lambda buffer, format: buffer.write(content)  # noqa: E731
        return SimpleNamespace(to_pil=lambda: SimpleNamespace(save=painter))

    def close(self):
        self.closed = True


class FakeCropDocument:
    def __init__(self, page):
        self.page = page

    def __getitem__(self, index):
        return self.page

    def close(self):
        pass


def fake_pdfium(monkeypatch, page):
    """``_docling_image`` imports pypdfium2 lazily, so the fake is installed in sys.modules."""
    monkeypatch.setitem(
        sys.modules, "pypdfium2", SimpleNamespace(PdfDocument=lambda path: FakeCropDocument(page))
    )


def asset_inventory_meta(tracker):
    events = [json.loads(line) for line in tracker.path.read_text().splitlines()]
    stage = next(
        event for event in events if event["type"] == "stage" and event["name"] == "asset_inventory"
    )
    return stage["meta"]


def docling_inventory(tmp_path, converter, captioner=None, **process_kwargs):
    pdf = make_pdf(tmp_path)
    config = Config(parser=ParserConfig(provider="docling"))
    tracker = Tracker.create(tmp_path / "runs")
    inventory = process_document(
        pdf,
        "user-a",
        config,
        tracker=tracker,
        store=MemoryInventoryStore(),
        llm=captioner,
        converter=converter,
        **process_kwargs,
    )
    return inventory, asset_inventory_meta(tracker)


def test_docling_out_of_page_figure_box_is_clamped_and_cropped(tmp_path, monkeypatch):
    page = FakeCropPage()
    fake_pdfium(monkeypatch, page)
    box = InventoryBBox(x0=-20.0, y0=-10.0, x1=640.0, y1=800.0)

    content = inventory_module._docling_image(tmp_path / "paper.pdf", 2, box)

    assert content == CROP_BYTES
    # Insets from the page edge: the crop is the whole page, never a negative inset.
    assert page.crops == [(0.0, 0.0, 0.0, 0.0)]


def test_docling_degenerate_figure_box_after_clamping_is_skipped_and_counted(tmp_path, monkeypatch):
    monkeypatch.setattr(inventory_module, "_pdf_dimensions", lambda *args: [(612.0, 792.0)])
    fake_pdfium(monkeypatch, FakeCropPage())
    converter = FakeConverter([item("picture", "", bbox=(700, 700, 800, 680))], pages=1)

    inventory, meta = docling_inventory(tmp_path, converter)

    assert inventory.assets == []
    assert inventory.pages[0].blocks == []
    assert meta["skipped_crop_count"] == 1
    assert meta["skipped_crops"] == [
        "page 1: Docling image crop box has no area inside page 1 "
        "(x0=700.0, y0=92.0, x1=800.0, y1=112.0; page=612.0x792.0 points)"
    ]


def test_docling_genuine_crop_failure_is_skipped_and_counted(tmp_path, monkeypatch):
    monkeypatch.setattr(inventory_module, "_pdf_dimensions", lambda *args: [(612.0, 792.0)])
    fake_pdfium(monkeypatch, FakeCropPage(failure=OSError("/tmp/secret/paper.pdf exploded")))
    converter = FakeConverter([item("picture", "", bbox=(72, 700, 200, 680))], pages=1)

    inventory, meta = docling_inventory(tmp_path, converter)

    assert inventory.assets == []
    # A genuine renderer failure keeps the generic message and never leaks provider text.
    assert meta["skipped_crop_count"] == 1
    assert meta["skipped_crops"] == ["page 1: Docling image crop could not be created"]


def test_docling_box_error_keeps_its_specific_message(tmp_path, monkeypatch):
    page = FakeCropPage()
    fake_pdfium(monkeypatch, page)
    box = InventoryBBox(x0=700.0, y0=92.0, x1=800.0, y1=112.0)

    with pytest.raises(inventory_module.DoclingCropError) as raised:
        inventory_module._docling_image(tmp_path / "paper.pdf", 2, box)

    message = str(raised.value)
    assert "no area inside page 2" in message
    assert "x0=700.0, y0=92.0, x1=800.0, y1=112.0" in message
    assert "612.0x792.0" in message
    assert "could not be created" not in message
    assert page.crops == []


@pytest.mark.parametrize(
    ("width", "height"),
    [
        (1e9, 792.0),
        (612.0, 1e9),
        (float("inf"), 792.0),
        (float("nan"), 792.0),
        (0.0, 792.0),
        (612.0, -792.0),
    ],
)
def test_docling_image_rejects_pathological_dimensions_before_render(
    tmp_path, monkeypatch, width, height
):
    page = FakeCropPage(width=width, height=height)
    fake_pdfium(monkeypatch, page)

    with pytest.raises(inventory_module.DoclingCropError) as raised:
        inventory_module._docling_image(
            tmp_path / "paper.pdf", 1, InventoryBBox(x0=0.0, y0=0.0, x1=612.0, y1=792.0)
        )

    assert "dimensions" in str(raised.value)
    assert page.scales == []
    assert page.crops == []


def test_docling_image_bounds_pixels_before_render(tmp_path, monkeypatch):
    page = FakeCropPage(width=4000.0, height=6000.0)
    fake_pdfium(monkeypatch, page)

    content = inventory_module._docling_image(
        tmp_path / "paper.pdf", 1, InventoryBBox(x0=0.0, y0=0.0, x1=4000.0, y1=6000.0)
    )

    assert content == CROP_BYTES
    assert len(page.scales) == 1
    scale = page.scales[0]
    pixel_width = math.ceil(4000.0 * scale)
    pixel_height = math.ceil(6000.0 * scale)
    assert scale <= 2.0
    assert pixel_width <= VISUAL_FALLBACK_MAX_EDGE_PX
    assert pixel_height <= VISUAL_FALLBACK_MAX_EDGE_PX
    assert pixel_width * pixel_height <= VISUAL_FALLBACK_MAX_PIXELS


def test_docling_image_enforces_encoded_byte_limit(tmp_path, monkeypatch):
    page = FakeCropPage(content=b"x" * (VISUAL_FALLBACK_MAX_IMAGE_BYTES + 1))
    fake_pdfium(monkeypatch, page)

    with pytest.raises(inventory_module.DoclingCropError) as raised:
        inventory_module._docling_image(
            tmp_path / "paper.pdf", 1, InventoryBBox(x0=0.0, y0=0.0, x1=612.0, y1=792.0)
        )

    assert "encoded limit" in str(raised.value)


def test_visual_fallback_enforces_encoded_byte_limit(tmp_path, monkeypatch):
    page = FakeCropPage(content=b"x" * (VISUAL_FALLBACK_MAX_IMAGE_BYTES + 1))
    fake_pdfium(monkeypatch, page)
    monkeypatch.setattr(
        inventory_module,
        "_probe_raster_pages",
        lambda *args: {1: inventory_module._PageRasterProbe(coverage=1.0, text_chars=0)},
    )

    _, assets, images, meta = inventory_module._apply_visual_fallback(
        tmp_path / "paper.pdf",
        Config(parser=ParserConfig(provider="docling", selective_ocr=False)),
        [(612.0, 792.0)],
        [InventoryPage(page_number=1, width_points=612.0, height_points=792.0)],
        [],
        {},
    )

    assert assets == []
    assert images == {}
    assert meta["skipped_visual_fallback_count"] == 1
    assert "encoded limit" in meta["skipped_visual_fallbacks"][0]


def test_docling_document_with_one_bad_figure_keeps_the_rest_of_the_inventory(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(inventory_module, "_pdf_dimensions", lambda *args: [(612.0, 792.0)])
    page = FakeCropPage()
    fake_pdfium(monkeypatch, page)

    def picture(bbox):
        provenance = [SimpleNamespace(page_no=1, bbox=FakeBBox(*bbox))]
        return SimpleNamespace(
            label=SimpleNamespace(value="picture"),
            text="",
            prov=provenance,
            caption="Series A",
        )

    converter = FakeConverter(
        [
            item("section_header", "Overview", bbox=(50, 730, 250, 710)),
            item("text", "Body text", bbox=(50, 700, 400, 680)),
            item("table", "", markdown="| metric | value |\n| --- | --- |\n| revenue | 8 |"),
            picture((700, 736, 800, 700)),
            picture((-10, 400, 300, 300)),
        ],
        pages=1,
    )

    tracker = Tracker.create(tmp_path / "runs")
    inventory = process_document(
        make_pdf(tmp_path),
        "user-a",
        Config(parser=ParserConfig(provider="docling")),
        tracker=tracker,
        store=MemoryInventoryStore(),
        llm=TrackingCaptioner(tracker, CROP_BYTES),
        converter=converter,
    )
    meta = asset_inventory_meta(tracker)

    assert inventory.num_pages == 1
    assert [block.text for block in inventory.pages[0].blocks] == [
        "Overview",
        "Body text",
        "| metric | value |\n| --- | --- |\n| revenue | 8 |",
    ]
    assert inventory.sections[0].title == "Overview"
    assert [asset.type for asset in inventory.assets] == ["table", "figure"]
    figure = inventory.assets[-1]
    assert figure.bbox is not None and figure.bbox.x0 == 0.0
    assert figure.source_caption == "Series A"
    assert figure.caption == "Series A rises from 3 to 9 units."
    assert meta["skipped_crop_count"] == 1
    assert meta["skipped_crops"][0].startswith("page 1: Docling image crop box has no area")
    # The clamped figure is the one that was cropped, not the degenerate one.
    assert len(page.crops) == 1


def test_cached_inventory_does_not_bypass_configured_pdf_size_limit(tmp_path, monkeypatch):
    pdf = make_pdf(tmp_path)
    monkeypatch.setattr(inventory_module, "_pdf_dimensions", lambda *args: [(612.0, 792.0)])
    document = SimpleNamespace(pages={1: object()}, iterate_items=lambda: iter([]))
    converter = SimpleNamespace(convert=lambda path: SimpleNamespace(document=document))
    store = MemoryInventoryStore()
    config = Config(parser=ParserConfig(provider="docling"))

    with Tracker.create(tmp_path / "runs") as tracker:
        process_document(
            pdf,
            "user-a",
            config,
            tracker=tracker,
            store=store,
            converter=converter,
        )
        limited_config = Config(
            parser=ParserConfig(provider="docling"),
            worker=WorkerConfig(max_pdf_bytes=1),
        )
        monkeypatch.undo()
        with pytest.raises(ValueError, match="file-size limit"):
            process_document(
                pdf,
                "user-a",
                limited_config,
                tracker=tracker,
                store=store,
                converter=converter,
            )


class ScriptedCaptionSDK:
    """An SDK whose successive calls raise from ``script`` and then answer with a caption."""

    def __init__(self, script):
        self.script = list(script)
        self.calls = []
        self.chat = self
        self.completions = self

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.script:
            failure = self.script.pop(0)
            if failure is not None:
                raise failure
        usage = SimpleNamespace(model_dump=lambda: {"prompt_tokens": 10, "completion_tokens": 4})
        choice = SimpleNamespace(
            message=SimpleNamespace(content="A synthetic caption."), finish_reason="stop"
        )
        return SimpleNamespace(model="router/caption-model", usage=usage, choices=[choice])


def caption_attempts(script, tmp_path, monkeypatch, *, jitter=(0.5,)):
    """Run one caption through the real client with a scripted SDK; return the recorded events.

    The retry backoff is injected rather than slept: ``sleeps`` records each wait and ``jitter``
    fixes the fraction, so the spacing is asserted deterministically and the suite stays fast.
    """
    monkeypatch.setenv("AI_API_KEY", "test-key")
    sleeps = []
    fractions = iter(jitter * 8)
    monkeypatch.setattr(retry, "sleep", sleeps.append)
    monkeypatch.setattr(retry, "jitter", lambda: next(fractions))
    asset = DocumentAsset(asset_id="asset-0001", type="figure", page_number=1)
    config = Config(asset_caption=AssetCaptionConfig(extra_body={}, max_output_tokens=64))
    sdk = ScriptedCaptionSDK(script)
    with Tracker.create(tmp_path / "runs") as tracker:
        client = OpenAICompatibleClient(
            inventory_module._caption_client_config(config), tracker, sdk_client=sdk
        )
        captions, error = None, None
        try:
            captions, _, _, _ = inventory_module._caption_inventory(
                [asset],
                {asset.asset_id: (b"synthetic-crop", "image/png")},
                config,
                tracker,
                client,
            )
        except Exception as exc:
            error = exc
        events = [json.loads(line) for line in tracker.path.read_text().splitlines()]
    return captions, error, events, sdk, sleeps


def test_caption_timeout_is_retried_once_and_both_attempts_are_recorded(tmp_path, monkeypatch):
    request: Any = httpx.Request("POST", "https://example.test/v1/chat/completions")
    captions, error, events, sdk, sleeps = caption_attempts(
        [APITimeoutError(request=request)], tmp_path, monkeypatch
    )
    assert error is None
    assert captions is not None and captions[0].caption == "A synthetic caption."
    assert [(event["attempt"], event["status"], event["error"]) for event in events] == [
        (1, "error", "APITimeoutError"),
        (2, "ok", None),
    ]
    assert len(sdk.calls) == 2
    assert sleeps == [1.5]  # jitter 0.5 of the 1-2 s window before the second attempt


def test_caption_connection_error_is_retried_once(tmp_path, monkeypatch):
    request: Any = httpx.Request("POST", "https://example.test/v1/chat/completions")
    captions, error, events, sdk, sleeps = caption_attempts(
        [APIConnectionError(request=request)], tmp_path, monkeypatch
    )
    assert error is None
    assert captions is not None and captions[0].caption == "A synthetic caption."
    assert [(event["attempt"], event["status"], event["error"]) for event in events] == [
        (1, "error", "APIConnectionError"),
        (2, "ok", None),
    ]
    assert len(sdk.calls) == 2
    assert sleeps == [1.5]


@pytest.mark.parametrize(
    ("failure", "code", "name"),
    [(InternalServerError, 503, "InternalServerError"), (RateLimitError, 429, "RateLimitError")],
)
def test_caption_transient_provider_status_is_retried_once(
    tmp_path, monkeypatch, failure, code, name
):
    request: Any = httpx.Request("POST", "https://example.test/v1/chat/completions")
    error = failure("try again later", response=httpx.Response(code, request=request), body=None)
    captions, captured, events, sdk, sleeps = caption_attempts([error], tmp_path, monkeypatch)
    assert captured is None
    assert captions is not None and captions[0].caption == "A synthetic caption."
    # A 5xx and a 429 mean "not now", not "bad request": one spaced retry, and the journal names it.
    assert [(event["attempt"], event["status"], event["error"]) for event in events] == [
        (1, "error", f"{name}:{code}"),
        (2, "ok", None),
    ]
    assert sleeps == [1.5]
    assert len(sdk.calls) == 2


def test_caption_provider_status_error_is_not_retried(tmp_path, monkeypatch):
    request: Any = httpx.Request("POST", "https://example.test/v1/chat/completions")
    failure = APIStatusError(
        "bad request", response=cast(Any, httpx.Response(400, request=request)), body=None
    )
    captions, error, events, sdk, sleeps = caption_attempts([failure], tmp_path, monkeypatch)
    assert captions is None
    assert isinstance(error, LLMRequestError) and error.retryable is False
    assert [(event["attempt"], event["status"], event["error"]) for event in events] == [
        (1, "error", "APIStatusError:400")
    ]
    assert len(sdk.calls) == 1
    assert sleeps == []  # a non-retryable provider error is not delayed either


def test_caption_two_timeouts_then_success_records_three_attempts(tmp_path, monkeypatch):
    request: Any = httpx.Request("POST", "https://example.test/v1/chat/completions")
    script = [APITimeoutError(request=request), APITimeoutError(request=request)]
    captions, error, events, sdk, sleeps = caption_attempts(script, tmp_path, monkeypatch)
    assert error is None
    assert captions is not None and captions[0].caption == "A synthetic caption."
    # A second consecutive stall is still recoverable, inside the four-attempt ceiling.
    assert [(event["attempt"], event["status"], event["error"]) for event in events] == [
        (1, "error", "APITimeoutError"),
        (2, "error", "APITimeoutError"),
        (3, "ok", None),
    ]
    assert len(sdk.calls) == 3
    assert sleeps == [1.5, 6.0]  # 1-2 s before attempt 2, then 4-8 s before attempt 3


def test_caption_three_timeouts_then_success_records_four_attempts(tmp_path, monkeypatch):
    request: Any = httpx.Request("POST", "https://example.test/v1/chat/completions")
    script = [APITimeoutError(request=request)] * 3
    captions, error, events, sdk, sleeps = caption_attempts(script, tmp_path, monkeypatch)
    assert error is None
    assert captions is not None and captions[0].caption == "A synthetic caption."
    # The fourth and last attempt is the one that turns the old fatal stall into a kept caption.
    assert [(event["attempt"], event["status"], event["error"]) for event in events] == [
        (1, "error", "APITimeoutError"),
        (2, "error", "APITimeoutError"),
        (3, "error", "APITimeoutError"),
        (4, "ok", None),
    ]
    assert len(sdk.calls) == 4
    assert sleeps == [1.5, 6.0, 12.0]  # 1-2 s, then 4-8 s, then 8-16 s before attempt 4


def test_caption_retry_is_capped_at_four_attempts(tmp_path, monkeypatch):
    request: Any = httpx.Request("POST", "https://example.test/v1/chat/completions")
    script = [APITimeoutError(request=request)] * 4
    captions, error, events, sdk, sleeps = caption_attempts(script, tmp_path, monkeypatch)
    assert captions is None
    assert isinstance(error, LLMRequestError) and error.retryable is True
    # The ceiling is four attempts in total: no fifth call is made even though one would succeed.
    assert [event["attempt"] for event in events] == [1, 2, 3, 4]
    assert [event["status"] for event in events] == ["error"] * 4
    assert len(sdk.calls) == 4
    # Three waits only: no fourth backoff is taken once the ceiling is reached.
    assert sleeps == [1.5, 6.0, 12.0]


@pytest.mark.parametrize(
    ("jitter", "expected"),
    [
        ((0.0, 0.0, 0.0), [1.0, 4.0, 8.0]),
        ((1.0, 1.0, 1.0), [2.0, 8.0, 16.0]),
        ((0.25, 0.75, 0.5), [1.25, 7.0, 12.0]),
    ],
)
def test_caption_retry_waits_are_jittered_inside_their_windows(
    tmp_path, monkeypatch, jitter, expected
):
    request: Any = httpx.Request("POST", "https://example.test/v1/chat/completions")
    script = [APITimeoutError(request=request)] * 3
    captions, error, events, sdk, sleeps = caption_attempts(
        script, tmp_path, monkeypatch, jitter=jitter
    )
    assert error is None
    assert captions is not None and captions[0].caption == "A synthetic caption."
    # 1-2 s before the second attempt, 4-8 s before the third and 8-16 s before the fourth, and the
    # jitter picks the offset, so concurrent captions do not retry in lockstep.
    assert sleeps == expected


def _captioned_label(messages):
    """The fake image payload is the asset index, so a fake can script each asset separately."""
    url = messages[0]["content"][1]["image_url"]["url"]
    return base64.b64decode(url.split(",", 1)[1]).decode()


class DelayedCaptioner:
    """Caption client with artificial latency and an in-flight counter.

    Overlap is asserted from ``max_active``, never from wall-clock timing, so the concurrency
    tests stay deterministic. Latency is a short fixed sleep: the test only needs the calls to be
    genuinely in flight together, not to take real time.
    """

    def __init__(self, tracker=None, delay=0.01, retries=(), empty=()):
        self.tracker = tracker
        self.delay = delay
        self.retries = set(retries)
        self.empty = set(empty)
        self.lock = threading.Lock()
        self.active = 0
        self.max_active = 0
        self.attempts = {}

    def complete(self, messages, *, purpose, question_id=None, attempt=1):
        label = _captioned_label(messages)
        with self.lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            self.attempts[label] = self.attempts.get(label, 0) + 1
        time.sleep(self.delay)
        try:
            if self.tracker is not None:
                # Mirror the real client: every attempt is its own tracked call.
                self.tracker.llm_call(
                    purpose=purpose,
                    model_requested="router/fake-caption",
                    model_id="router/fake-caption",
                    usage_raw={"prompt_tokens": 100, "completion_tokens": 10},
                    latency_s=self.delay,
                    attempt=attempt,
                )
            if label in self.retries and attempt == 1:
                raise LLMRequestError("caption call stalled", retryable=True)
            text = "" if label in self.empty else f"caption-{label}"
        finally:
            with self.lock:
                self.active -= 1
        return LLMResponse(
            text=text,
            model_id="router/fake-caption",
            usage={"prompt_tokens": 100, "completion_tokens": 10},
        )


class ReverseOrderCaptioner:
    """Asset 1 answers before asset 0, so completion order is the reverse of input order."""

    def __init__(self):
        self.both_in_flight = threading.Barrier(2, timeout=5)
        self.second_done = threading.Event()
        self.lock = threading.Lock()
        self.order = []

    def complete(self, messages, *, purpose, question_id=None, attempt=1):
        label = _captioned_label(messages)
        # A serial path would block here until the barrier times out: the pool must be real.
        self.both_in_flight.wait()
        if label == "0001":
            with self.lock:
                self.order.append(label)
            self.second_done.set()
        else:
            assert self.second_done.wait(5)
            with self.lock:
                self.order.append(label)
        return LLMResponse(
            text=f"caption-{label}",
            model_id="router/fake-caption",
            usage={"prompt_tokens": 100, "completion_tokens": 10},
        )


def _caption_assets(count, *, tables=0):
    figures = [
        DocumentAsset(asset_id=f"asset-{index:04d}", type="figure", page_number=1)
        for index in range(count)
    ]
    unstructured = [
        DocumentAsset(
            asset_id=f"asset-{9000 + index:04d}",
            type="table",
            page_number=1,
            table=StructuredTable(markdown="Metric | Value"),
        )
        for index in range(tables)
    ]
    return figures + unstructured


def _caption_images(assets):
    return {
        asset.asset_id: (asset.asset_id.removeprefix("asset-").encode(), "image/png")
        for asset in assets
        if asset.type != "table"
    }


def _caption_config(concurrency):
    return Config(
        llm=LLMConfig(pricing=Pricing(input=0.5, output=2.0)),
        asset_caption=AssetCaptionConfig(concurrency=concurrency),
    )


def _caption(tmp_path, assets, config, captioner, label):
    with Tracker.create(tmp_path / label) as tracker:
        return inventory_module._caption_inventory(
            assets, _caption_images(assets), config, tracker, captioner
        )[:3]


def _caption_with_skips(tmp_path, assets, config, captioner, label, **kwargs):
    with Tracker.create(tmp_path / label) as tracker:
        return inventory_module._caption_inventory(
            assets, _caption_images(assets), config, tracker, captioner, **kwargs
        )


def test_caption_pool_produces_identical_inventory_and_cost_as_serial(tmp_path):
    assets = _caption_assets(6, tables=1)

    serial_captioner = DelayedCaptioner(delay=0.001)
    pooled_captioner = DelayedCaptioner(delay=0.001)
    serial, serial_cost, serial_reported = _caption(
        tmp_path, assets, _caption_config(1), serial_captioner, "serial"
    )
    pooled, pooled_cost, pooled_reported = _caption(
        tmp_path, assets, _caption_config(4), pooled_captioner, "pooled"
    )

    # Byte-identical: same captions, same order, same untouched table, same identity fields.
    assert [asset.model_dump_json() for asset in pooled] == [
        asset.model_dump_json() for asset in serial
    ]
    assert [asset.caption for asset in pooled if asset.type != "table"] == [
        "caption-0000",
        "caption-0001",
        "caption-0002",
        "caption-0003",
        "caption-0004",
        "caption-0005",
    ]
    assert (pooled_cost, pooled_reported) == (serial_cost, serial_reported)
    assert pooled_cost == pytest.approx(6 * (100 * 0.5 + 10 * 2.0) / 1_000_000)
    # Real overlap in the pool, none in the serial path: asserted from the counter, not the clock.
    assert pooled_captioner.max_active > 1
    assert serial_captioner.max_active == 1


def test_caption_pool_result_ignores_completion_order(tmp_path):
    assets = _caption_assets(2)
    captioner = ReverseOrderCaptioner()

    captioned, _, _ = _caption(tmp_path, assets, _caption_config(2), captioner, "reverse")

    assert captioner.order == ["0001", "0000"]  # completion order is the reverse of input order
    assert [asset.caption for asset in captioned] == ["caption-0000", "caption-0001"]
    assert [asset.asset_id for asset in captioned] == ["asset-0000", "asset-0001"]


def test_caption_stall_is_retried_once_and_still_succeeds_inside_the_pool(tmp_path, monkeypatch):
    assets = _caption_assets(3)
    captioner = DelayedCaptioner(delay=0.001, retries={"0001"})
    sleeps = []
    monkeypatch.setattr(retry, "sleep", sleeps.append)
    monkeypatch.setattr(retry, "jitter", lambda: 0.5)

    captioned, _, _ = _caption(tmp_path, assets, _caption_config(3), captioner, "retry")

    assert captioner.attempts == {"0000": 1, "0001": 2, "0002": 1}
    assert captioner.max_active > 1
    # The pool retries inside the same bounded rule: one spaced wait, not an immediate re-hit.
    assert sleeps == [1.5]
    assert [asset.caption for asset in captioned] == [
        "caption-0000",
        "caption-0001",
        "caption-0002",
    ]


def test_permanent_caption_failure_with_a_pool_still_fails_preparation(tmp_path):
    assets = _caption_assets(4)
    captioner = DelayedCaptioner(delay=0.001, empty={"0002"})

    with pytest.raises(RuntimeError, match="Caption provider returned an empty caption"):
        _caption(tmp_path, assets, _caption_config(4), captioner, "failure")
    # The failure is not swallowed for the assets that could answer, and not retried forever.
    assert captioner.attempts["0002"] == 1


def test_concurrent_caption_calls_leave_a_well_formed_journal(tmp_path):
    assets = _caption_assets(8)
    path = tmp_path / "concurrent"
    tracker = Tracker.create(path)
    captioner = DelayedCaptioner(tracker=tracker, delay=0.001)
    try:
        inventory_module._caption_inventory(
            assets, _caption_images(assets), _caption_config(4), tracker, captioner
        )
    finally:
        tracker.close()

    (journal,) = path.glob("*.jsonl")
    lines = journal.read_text().splitlines()
    events = [json.loads(line) for line in lines]  # every line parses: no interleaved write
    assert len(events) == len(assets) == 8
    assert {event["run_id"] for event in events} == {tracker.run_id}
    assert [event["type"] for event in events] == ["llm_call"] * 8
    assert sorted(event["input_tokens"] for event in events) == [100] * 8
    assert all(line.endswith("}") for line in lines)


def test_caption_concurrency_defaults_to_the_serial_path(tmp_path):
    assert Config().asset_caption.concurrency == 1
    assets = _caption_assets(3)
    captioner = DelayedCaptioner(delay=0.001)

    captioned, _, _ = _caption(tmp_path, assets, Config(), captioner, "default")

    assert captioner.max_active == 1
    assert [asset.caption for asset in captioned] == [
        "caption-0000",
        "caption-0001",
        "caption-0002",
    ]


class ScriptedCaptioner:
    """Truncated empty reply for the scripted figure labels, a usable caption for the rest."""

    def __init__(self, truncated=(), *, finish_reason="length", text=""):
        self.truncated = set(truncated)
        self.finish_reason = finish_reason
        self.text = text
        self.labels = []

    def complete(self, messages, *, purpose, question_id=None, attempt=1):
        label = _captioned_label(messages)
        self.labels.append(label)
        if label in self.truncated:
            return LLMResponse(
                text=self.text,
                model_id="router/glm-5.3-flash",
                usage={
                    "prompt_tokens": 1195,
                    "completion_tokens": 8191,
                    "completion_tokens_details": {"reasoning_tokens": 8191},
                },
                finish_reason=self.finish_reason,
            )
        return LLMResponse(
            text=f"caption-{label}",
            model_id="router/glm-5.3-flash",
            usage={"prompt_tokens": 100, "completion_tokens": 20},
        )


def _figure_item(bbox, content):
    """A picture item whose crop bytes are ``content``, so a fake can script each figure."""

    def save(output, format=None):
        output.write(content)

    return SimpleNamespace(
        label=SimpleNamespace(value="picture"),
        text="",
        prov=[SimpleNamespace(page_no=1, bbox=FakeBBox(*bbox))],
        get_image=lambda document: SimpleNamespace(save=save),
    )


def _two_figure_converter():
    return FakeConverter(
        [_figure_item((72, 700, 200, 680), b"FIG-A"), _figure_item((72, 300, 200, 280), b"FIG-B")],
        pages=1,
    )


TRUNCATED_SKIP = (
    "asset-0001 page 1: Caption provider returned an empty caption, output truncated "
    "(finish_reason=length, reasoning_tokens=8191, content_chars=0)"
)


def test_truncated_empty_caption_is_skipped_and_the_document_still_prepares(tmp_path, monkeypatch):
    monkeypatch.setattr(inventory_module, "_pdf_dimensions", lambda *args: [(612.0, 792.0)])
    captioner = ScriptedCaptioner(truncated={"FIG-A"})

    inventory, meta = docling_inventory(
        tmp_path, _two_figure_converter(), captioner, skip_truncated_captions=True
    )

    # The document prepares, and the skipped figure keeps its asset bytes and its siblings.
    assert [asset.asset_id for asset in inventory.assets] == ["asset-0001", "asset-0002"]
    assert [asset.type for asset in inventory.assets] == ["figure", "figure"]
    assert [asset.caption for asset in inventory.assets] == [None, "caption-FIG-B"]
    assert meta["asset_count"] == 2
    assert meta["caption_count"] == 1
    assert meta["skipped_caption_count"] == 1
    assert meta["skipped_captions"] == [TRUNCATED_SKIP]
    # A caption skip is reported apart from a crop skip, which stayed at zero.
    assert meta["skipped_crop_count"] == 0
    assert captioner.labels == ["FIG-A", "FIG-B"]


def test_truncated_empty_caption_still_fails_the_document_without_the_opt_in(tmp_path, monkeypatch):
    monkeypatch.setattr(inventory_module, "_pdf_dimensions", lambda *args: [(612.0, 792.0)])
    captioner = ScriptedCaptioner(truncated={"FIG-A"})

    # The worker default: no flag, so the same reply still aborts preparation as it does today.
    with pytest.raises(RuntimeError, match="output truncated") as raised:
        docling_inventory(tmp_path, _two_figure_converter(), captioner)

    assert type(raised.value) is RuntimeError
    assert str(raised.value) == TRUNCATED_SKIP.split(": ", 1)[1]


def test_truncated_caption_that_returned_text_is_used_and_never_skipped(tmp_path, monkeypatch):
    monkeypatch.setattr(inventory_module, "_pdf_dimensions", lambda *args: [(612.0, 792.0)])
    captioner = ScriptedCaptioner(truncated={"FIG-A"}, text="Revenue falls from 9 to 3.")

    inventory, meta = docling_inventory(
        tmp_path, _two_figure_converter(), captioner, skip_truncated_captions=True
    )

    assert [asset.caption for asset in inventory.assets] == [
        "Revenue falls from 9 to 3.",
        "caption-FIG-B",
    ]
    assert meta["skipped_caption_count"] == 0
    assert meta["skipped_captions"] == []


def test_empty_caption_without_truncation_is_never_skipped(tmp_path, monkeypatch):
    monkeypatch.setattr(inventory_module, "_pdf_dimensions", lambda *args: [(612.0, 792.0)])
    captioner = ScriptedCaptioner(truncated={"FIG-A"}, finish_reason="stop")

    with pytest.raises(RuntimeError, match="empty caption") as raised:
        docling_inventory(
            tmp_path, _two_figure_converter(), captioner, skip_truncated_captions=True
        )

    assert "output truncated" not in str(raised.value)


def test_provider_error_is_never_treated_as_a_truncated_skip(tmp_path, monkeypatch):
    monkeypatch.setattr(inventory_module, "_pdf_dimensions", lambda *args: [(612.0, 792.0)])

    class FailingCaptioner:
        def complete(self, messages, *, purpose, question_id=None, attempt=1):
            raise LLMRequestError("Caption request failed: 401", retryable=False)

    with pytest.raises(LLMRequestError):
        docling_inventory(
            tmp_path, _two_figure_converter(), FailingCaptioner(), skip_truncated_captions=True
        )


def test_truncated_empty_caption_is_skipped_inside_the_caption_pool_too(tmp_path):
    assets = _caption_assets(3)
    captioner = ScriptedCaptioner(truncated={"0001"})

    captioned, cost, _, skipped = _caption_with_skips(
        tmp_path, assets, _caption_config(2), captioner, "pool-skip", skip_truncated=True
    )

    assert [asset.asset_id for asset in captioned] == ["asset-0000", "asset-0001", "asset-0002"]
    assert [asset.caption for asset in captioned] == ["caption-0000", None, "caption-0002"]
    assert skipped == [
        "asset-0001 page 1: Caption provider returned an empty caption, output truncated "
        "(finish_reason=length, reasoning_tokens=8191, content_chars=0)"
    ]
    # The truncated reply still cost its tokens, so the totals stay honest instead of null.
    normal = (100 * 0.5 + 20 * 2.0) / 1_000_000
    truncated = (1195 * 0.5 + 8191 * 2.0) / 1_000_000
    assert cost == pytest.approx(2 * normal + truncated)


def test_inventory_cache_identity_separates_caption_provider_and_settings():
    config = Config()
    base = _inventory_parser_identity(config)
    changes = (
        replace(config, llm=replace(config.llm, provider="opencode-go")),
        replace(
            config, llm=replace(config.llm, base_url="https://opencode.ai/inference/go/openai/v1")
        ),
        replace(config, llm=replace(config.llm, model="glm-5.3-flash")),
        replace(config, asset_caption=replace(config.asset_caption, max_output_tokens=4096)),
        replace(config, asset_caption=replace(config.asset_caption, temperature=0.5)),
        replace(config, asset_caption=replace(config.asset_caption, extra_body={"x": 1})),
        replace(config, llm=replace(config.llm, temperature=0.7)),
    )
    for changed in changes:
        assert _inventory_parser_identity(changed) != base
    assert "https://" not in base

    non_content = replace(
        config,
        llm=replace(
            config.llm,
            pricing=Pricing(input=1.0, output=2.0),
            timeout_s=5.0,
            api_key_env="OTHER_KEY",
            reported_cost_policy="usd_assumed",
        ),
        asset_caption=replace(config.asset_caption, timeout_s=3.0),
    )
    assert _inventory_parser_identity(non_content) == base


def test_llamaparse_inventory_identity_matches_origin_main_and_reuses_its_cache(
    tmp_path, monkeypatch
):
    pdf = make_pdf(tmp_path)
    config = Config(parser=ParserConfig(provider="llamaparse"))
    expected_identity = (
        f"{parser_signature(config.parser)};inventory=1;caption={_caption_fingerprint(config)}"
    )
    assert _inventory_parser_identity(config) == expected_identity
    changed = Config(
        parser=ParserConfig(
            provider="llamaparse",
            selective_ocr=False,
            visual_fallback_max_pages=0,
        )
    )
    assert _inventory_parser_identity(changed) == expected_identity

    sha256 = hashlib.sha256(pdf.read_bytes()).hexdigest()
    cached = DocumentInventory(
        doc_id=sha256[:12],
        sha256=sha256,
        filename=pdf.name,
        num_pages=1,
        parser_identity=expected_identity,
        expires_at=datetime.now(UTC) + timedelta(hours=1),
        pages=[InventoryPage(page_number=1, markdown="cached page")],
    )
    store = MemoryInventoryStore()
    store.entries[("user-a", sha256, expected_identity)] = cached
    monkeypatch.setattr(inventory_module, "_pdf_dimensions", lambda *args: [(612.0, 792.0)])
    result, _ = make_llama_result()
    client = FakeLlamaClient(result)
    with Tracker.create(tmp_path / "runs") as tracker:
        inventory = process_document(
            pdf,
            "user-a",
            config,
            tracker=tracker,
            store=store,
            llm=TrackingCaptioner(tracker, b"unused"),
            llamaparse_client=client,
        )

    assert inventory == cached
    assert client.uploads == 0
