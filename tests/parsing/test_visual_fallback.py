import hashlib
import json
import threading
from datetime import UTC, datetime

import pytest

from fakes import FakeConverter, item, make_pdf
from kanggraph_rag.config import Config, ParserConfig
from kanggraph_rag.llm import LLMResponse, LLMStreamDone
from kanggraph_rag.parsing import inventory as inventory_module
from kanggraph_rag.parsing.docling_parser import parser_signature
from kanggraph_rag.parsing.inventory import (
    DOCLING_INVENTORY_FORMAT_VERSION,
    VISUAL_FALLBACK_MAX_IMAGE_BYTES,
    VISUAL_FALLBACK_OCR_MAX_CHARS,
    _apply_visual_fallback,
    _caption_fingerprint,
    _inventory_parser_identity,
    _ocr_page_image,
    _run_bounded_process,
    _select_visual_fallback_pages,
    process_document,
)
from kanggraph_rag.tracker import Tracker
from kanggraph_rag.types import DocumentAsset, InventoryBBox, InventoryPage

PAGE_PNG = b"\x89PNG-synthetic-page-render"


class MemoryStore:
    def __init__(self):
        self.entries = {}

    def load_inventory(self, user_id, sha256, parser_identity):
        return self.entries.get((user_id, sha256, parser_identity))

    def save_inventory(self, user_id, sha256, parser_identity, inventory, images):
        assets = []
        for asset in inventory.assets:
            image = images.get(asset.asset_id)
            if image is None:
                assets.append(asset)
                continue
            content, content_type = image
            digest = hashlib.sha256(content).hexdigest()
            assets.append(
                asset.model_copy(
                    update={
                        "object_key": (
                            f"docs/{user_id}/{sha256}/parsers/test/assets/"
                            f"{asset.asset_id}-{digest}.png"
                        ),
                        "content_type": content_type,
                        "image_sha256": digest,
                        "image_size_bytes": len(content),
                    }
                )
            )
        stored = inventory.model_copy(update={"assets": assets})
        self.entries[(user_id, sha256, parser_identity)] = stored
        return stored


class LocalCaptioner:
    def __init__(self):
        self.calls = []

    def complete(self, messages, *, purpose, question_id=None, attempt=1):
        self.calls.append(messages)
        return LLMResponse(text=f"local caption {len(self.calls)}", model_id="fake", usage={})

    def stream(self, messages, *, purpose, question_id=None, attempt=1):
        yield LLMStreamDone(
            LLMResponse(text=f"local caption {len(self.calls)}", model_id="fake", usage={})
        )


def asset_inventory_meta(tracker):
    events = [json.loads(line) for line in tracker.path.read_text().splitlines()]
    stage = next(
        event for event in events if event["type"] == "stage" and event["name"] == "asset_inventory"
    )
    return stage["meta"]


def probe(coverage=1.0, text_chars=0):
    return inventory_module._PageRasterProbe(coverage=coverage, text_chars=text_chars)


def page(number=1, markdown="", width=612.0, height=792.0):
    return InventoryPage(
        page_number=number,
        width_points=width,
        height_points=height,
        markdown=markdown,
    )


def figure(asset_id, *, page_number=1, bbox):
    return DocumentAsset(
        asset_id=asset_id,
        type="figure",
        page_number=page_number,
        bbox=InventoryBBox(x0=bbox[0], y0=bbox[1], x1=bbox[2], y1=bbox[3]),
    )


def process_raster_page(tmp_path, monkeypatch, *, config=None, ocr=(None, "unavailable")):
    monkeypatch.setattr(inventory_module, "_pdf_dimensions", lambda *args: [(612.0, 792.0)])
    monkeypatch.setattr(inventory_module, "_probe_raster_pages", lambda *args: {1: probe()})
    rendered = []
    ocr_inputs = []

    def render(path, page_number, box):
        rendered.append((page_number, box))
        return PAGE_PNG

    def run_ocr(content):
        ocr_inputs.append(content)
        return ocr

    monkeypatch.setattr(inventory_module, "_docling_image", render)
    monkeypatch.setattr(inventory_module, "_ocr_page_image", run_ocr)
    tracker = Tracker.create(tmp_path / "runs")
    captioner = LocalCaptioner()
    inventory = process_document(
        make_pdf(tmp_path),
        "user-a",
        config or Config(parser=ParserConfig(provider="docling")),
        tracker=tracker,
        store=MemoryStore(),
        llm=captioner,
        converter=FakeConverter([], pages=1),
    )
    return inventory, asset_inventory_meta(tracker), rendered, ocr_inputs, captioner


def test_fragment_page_is_selected_while_normal_useful_blank_and_logo_pages_are_not():
    small_fragments = [
        figure(
            f"asset-{index:04d}",
            bbox=(
                50 + index * 40,
                100 + index * 60,
                90 + index * 40,
                140 + index * 60,
            ),
        )
        for index in range(1, 8)
    ]
    pages = [
        page(1, markdown="Redacted by DOI"),
        page(2, markdown="A normal page " + "with plenty of extracted text. " * 12),
        page(3),
        page(4),
        page(5),
        page(6),
    ]
    assets = [
        *small_fragments,
        figure("asset-0010", page_number=4, bbox=(0, 0, 306, 396)),
    ]
    probes = {
        1: probe(1.0, 31),
        2: probe(1.0, 600),
        3: probe(0.0, 0),
        4: probe(1.0, 0),
        5: probe(0.05, 0),
        # Long PDF text means the page is not a raster-only preparation gap even if the parser
        # returned little text.
        6: probe(1.0, 900),
    }

    selected = _select_visual_fallback_pages(pages, assets, probes)

    assert selected == [1]


def test_raster_fallback_adds_full_page_evidence_and_ocr_text_once(tmp_path, monkeypatch):
    inventory, meta, rendered, ocr_inputs, captioner = process_raster_page(
        tmp_path,
        monkeypatch,
        ocr=("Slide title\nMetric Value\n45 percent", None),
    )

    assert inventory.pages[0].markdown == "Slide title\nMetric Value\n45 percent"
    assert [(block.kind, block.text, block.bbox) for block in inventory.pages[0].blocks] == [
        ("ocr_text", "Slide title\nMetric Value\n45 percent", None)
    ]
    assert len(inventory.assets) == 1
    full_page = inventory.assets[0]
    assert full_page.asset_id == "asset-0001"
    assert full_page.type == "figure"
    assert full_page.page_number == 1
    assert full_page.bbox == InventoryBBox(x0=0.0, y0=0.0, x1=612.0, y1=792.0)
    assert full_page.caption == "local caption 1"
    assert full_page.object_key is not None
    assert full_page.image_sha256 == hashlib.sha256(PAGE_PNG).hexdigest()
    assert rendered == [(1, full_page.bbox)]
    assert ocr_inputs == [PAGE_PNG]
    assert len(captioner.calls) == 1
    assert meta["visual_fallback_pages"] == [1]
    assert meta["ocr_pages"] == [1]
    assert "skipped_ocr" not in meta


def test_fragment_page_keeps_fragments_and_adds_full_page_asset_and_ocr(tmp_path, monkeypatch):
    monkeypatch.setattr(inventory_module, "_probe_raster_pages", lambda *args: {1: probe(1.0, 32)})
    monkeypatch.setattr(inventory_module, "_docling_image", lambda *args: PAGE_PNG)
    monkeypatch.setattr(
        inventory_module,
        "_ocr_page_image",
        lambda content: ("CONSUMER COMPLAINT FORM\nMail to: 2501 E. Sahara Ave", None),
    )
    fragment = figure("asset-0007", bbox=(52.9, 81.0, 126.5, 155.8))
    pages = [page(1, markdown="Redacted by DOI")]
    assets = [fragment]

    updated_pages, new_assets, images, meta = _apply_visual_fallback(
        tmp_path / "paper.pdf",
        Config(parser=ParserConfig(provider="docling")),
        [(612.0, 792.0)],
        pages,
        assets,
        {},
    )

    assert [asset.asset_id for asset in new_assets] == ["asset-0007", "asset-0008"]
    assert new_assets[-1].bbox == InventoryBBox(x0=0.0, y0=0.0, x1=612.0, y1=792.0)
    assert images["asset-0008"] == (PAGE_PNG, "image/png")
    assert updated_pages[0].markdown.startswith("Redacted by DOI\n\nCONSUMER COMPLAINT FORM")
    assert [block.kind for block in updated_pages[0].blocks] == ["ocr_text"]
    assert meta == {"visual_fallback_pages": [1], "ocr_pages": [1]}


def test_multiple_flagged_pages_get_distinct_full_page_assets(tmp_path, monkeypatch):
    monkeypatch.setattr(
        inventory_module, "_probe_raster_pages", lambda *args: {1: probe(), 2: probe()}
    )
    monkeypatch.setattr(inventory_module, "_docling_image", lambda *args: PAGE_PNG)
    monkeypatch.setattr(
        inventory_module, "_ocr_page_image", lambda content: ("OCR slide text", None)
    )
    pages = [page(1), page(2, markdown="Existing short text")]

    updated_pages, new_assets, images, meta = _apply_visual_fallback(
        tmp_path / "paper.pdf",
        Config(parser=ParserConfig(provider="docling")),
        [(612.0, 792.0), (612.0, 792.0)],
        pages,
        [],
        {},
    )

    assert [asset.asset_id for asset in new_assets] == ["asset-0001", "asset-0002"]
    assert [asset.page_number for asset in new_assets] == [1, 2]
    assert set(images) == {"asset-0001", "asset-0002"}
    assert [page.markdown for page in updated_pages] == [
        "OCR slide text",
        "Existing short text\n\nOCR slide text",
    ]
    assert meta == {"visual_fallback_pages": [1, 2], "ocr_pages": [1, 2]}


def test_normal_text_page_is_left_unchanged_without_rendering_or_ocr(tmp_path, monkeypatch):
    monkeypatch.setattr(inventory_module, "_pdf_dimensions", lambda *args: [(612.0, 792.0)])
    monkeypatch.setattr(inventory_module, "_probe_raster_pages", lambda *args: {1: probe(1.0, 900)})

    def unexpected(*args):
        raise AssertionError("fallback must not run on a normal text page")

    monkeypatch.setattr(inventory_module, "_docling_image", unexpected)
    monkeypatch.setattr(inventory_module, "_ocr_page_image", unexpected)
    tracker = Tracker.create(tmp_path / "runs")
    inventory = process_document(
        make_pdf(tmp_path),
        "user-a",
        Config(parser=ParserConfig(provider="docling")),
        tracker=tracker,
        store=MemoryStore(),
        llm=LocalCaptioner(),
        converter=FakeConverter([item("text", "x" * 250)], pages=1),
    )

    assert inventory.assets == []
    assert inventory.pages[0].markdown == "x" * 250
    assert "visual_fallback_pages" not in asset_inventory_meta(tracker)


def test_explicit_ocr_disabled_keeps_visual_fallback_without_running_ocr(tmp_path, monkeypatch):
    monkeypatch.setattr(inventory_module, "_ocr_page_image", lambda *args: pytest.fail("OCR ran"))
    inventory, meta, rendered, ocr_inputs, _ = process_raster_page(
        tmp_path,
        monkeypatch,
        config=Config(parser=ParserConfig(provider="docling", selective_ocr=False)),
    )

    assert len(rendered) == 1
    assert ocr_inputs == []
    assert len(inventory.assets) == 1
    assert inventory.assets[0].type == "figure"
    assert inventory.pages[0].blocks == []
    assert inventory.pages[0].markdown == ""
    assert meta["visual_fallback_pages"] == [1]
    assert "ocr_pages" not in meta
    assert "skipped_ocr" not in meta


def test_docling_ocr_enabled_does_not_run_duplicate_local_ocr(tmp_path, monkeypatch):
    monkeypatch.setattr(inventory_module, "_ocr_page_image", lambda *args: pytest.fail("OCR ran"))
    inventory, meta, _, _, _ = process_raster_page(
        tmp_path,
        monkeypatch,
        config=Config(parser=ParserConfig(provider="docling", ocr=True)),
    )

    assert len(inventory.assets) == 1
    assert inventory.pages[0].blocks == []
    assert meta["visual_fallback_pages"] == [1]
    assert "ocr_pages" not in meta
    assert "skipped_ocr" not in meta


def test_missing_tesseract_degrades_gracefully_with_visual_fallback(tmp_path, monkeypatch):
    monkeypatch.setattr(inventory_module.shutil, "which", lambda name: None)
    inventory, meta, _, _, _ = process_raster_page(tmp_path, monkeypatch)

    assert len(inventory.assets) == 1
    assert inventory.pages[0].blocks == []
    assert meta["visual_fallback_pages"] == [1]
    assert meta["skipped_ocr"] == ["page 1: OCR unavailable"]
    assert meta["skipped_ocr_count"] == 1
    assert "ocr_pages" not in meta


@pytest.mark.parametrize(
    ("completed", "expected"),
    [
        (("Slide title\nTable value 45\n", 0), ("Slide title\nTable value 45", None)),
        (("", 0), (None, "empty")),
        (("ok\n", 1), (None, "failed")),
    ],
)
def test_local_ocr_handles_success_empty_and_tool_failure(monkeypatch, completed, expected):
    monkeypatch.setattr(inventory_module.shutil, "which", lambda name: "/usr/bin/tesseract")
    output, returncode = completed

    def run(command, input_bytes, *, timeout_s, max_output_bytes):
        return returncode, output.encode(), None

    monkeypatch.setattr(inventory_module, "_run_bounded_process", run)

    assert _ocr_page_image(b"page-png") == expected


def test_local_ocr_timeout_is_graceful(monkeypatch):
    monkeypatch.setattr(inventory_module.shutil, "which", lambda name: "/usr/bin/tesseract")
    monkeypatch.setattr(
        inventory_module,
        "_run_bounded_process",
        lambda *args, **kwargs: (None, b"", "timeout"),
    )

    assert _ocr_page_image(b"page-png") == (None, "timeout")


def test_local_ocr_oversized_output_is_rejected(monkeypatch):
    monkeypatch.setattr(inventory_module.shutil, "which", lambda name: "/usr/bin/tesseract")
    monkeypatch.setattr(
        inventory_module,
        "_run_bounded_process",
        lambda *args, **kwargs: (0, b"x" * (VISUAL_FALLBACK_OCR_MAX_CHARS + 1), None),
    )

    assert _ocr_page_image(b"page-png") == (None, "oversized")


def test_low_quality_ocr_text_is_not_added(monkeypatch):
    monkeypatch.setattr(inventory_module.shutil, "which", lambda name: "/usr/bin/tesseract")
    noisy = "e P\n=\ns 4\n.;E\nLo\n=]\nall y\nj =\n"
    monkeypatch.setattr(
        inventory_module,
        "_run_bounded_process",
        lambda *args, **kwargs: (0, noisy.encode(), None),
    )

    assert _ocr_page_image(b"page-png") == (None, "low_quality")


def test_inventory_identity_invalidates_changed_fallback_and_preserves_caption_identity():
    base = Config(parser=ParserConfig(provider="docling"))
    enabled = _inventory_parser_identity(base)
    disabled = _inventory_parser_identity(
        Config(parser=ParserConfig(provider="docling", selective_ocr=False))
    )
    docling_ocr = _inventory_parser_identity(
        Config(parser=ParserConfig(provider="docling", ocr=True))
    )

    assert f"inventory={DOCLING_INVENTORY_FORMAT_VERSION}" in enabled
    assert "inventory=2;" not in enabled  # never reuses the historical unbounded R4 identity
    assert ";limits=" in enabled
    assert "fallback=visual-only;" in disabled
    assert enabled != disabled
    assert enabled != docling_ocr
    assert disabled != docling_ocr
    assert (
        _inventory_parser_identity(
            Config(
                parser=ParserConfig(provider="docling"),
                llm=base.llm.__class__(model="different-model"),
            )
        )
        != enabled
    )


def test_non_docling_identity_is_exact_origin_main_and_ignores_docling_settings():
    config = Config(parser=ParserConfig(provider="llamaparse"))
    expected = (
        f"{parser_signature(config.parser)};inventory=1;caption={_caption_fingerprint(config)}"
    )

    assert _inventory_parser_identity(config) == expected
    changed = Config(
        parser=ParserConfig(
            provider="llamaparse",
            selective_ocr=False,
            visual_fallback_max_pages=0,
        )
    )
    assert _inventory_parser_identity(changed) == expected
    assert "fallback=" not in expected


def test_docling_identity_includes_tesseract_scope_and_fallback_limits(monkeypatch):
    monkeypatch.setattr(inventory_module.shutil, "which", lambda name: "/usr/bin/tesseract")
    monkeypatch.setattr(inventory_module, "_tesseract_version", lambda binary: "5.5.5")
    base = Config(parser=ParserConfig(provider="docling"))
    identity = _inventory_parser_identity(base)

    assert "fallback=visual+local-ocr:tesseract-5.5.5;lang=eng;" in identity
    assert "max_pages=25" in identity
    capped = Config(parser=ParserConfig(provider="docling", visual_fallback_max_pages=5))
    assert _inventory_parser_identity(capped) != identity
    disabled = Config(parser=ParserConfig(provider="docling", visual_fallback_max_pages=0))
    disabled_identity = _inventory_parser_identity(disabled)
    assert "fallback=disabled;" in disabled_identity
    monkeypatch.setattr(inventory_module.shutil, "which", lambda name: None)
    unavailable = _inventory_parser_identity(base)
    assert "fallback=visual+local-ocr:tesseract-unavailable;" in unavailable
    assert unavailable != identity


def test_full_page_fallback_asset_is_saved_with_future_expiry(tmp_path, monkeypatch):
    inventory, _, _, _, _ = process_raster_page(
        tmp_path, monkeypatch, ocr=("Slide OCR text\nSecond line", None)
    )

    assert inventory.expires_at > datetime.now(UTC)
    assert inventory.assets[0].image_size_bytes == len(PAGE_PNG)
    assert inventory.assets[0].content_type == "image/png"


def test_visual_fallback_page_cap_bounds_renders_ocr_and_assets(tmp_path, monkeypatch):
    monkeypatch.setattr(
        inventory_module,
        "_probe_raster_pages",
        lambda *args: {1: probe(), 2: probe(), 3: probe()},
    )
    rendered = []
    ocr_inputs = []

    def render(path, page_number, box):
        rendered.append(page_number)
        return PAGE_PNG

    monkeypatch.setattr(inventory_module, "_docling_image", render)
    monkeypatch.setattr(
        inventory_module,
        "_ocr_page_image",
        lambda content: (ocr_inputs.append(content) or "OCR text for page", None),
    )
    pages = [page(1), page(2), page(3)]
    updated_pages, new_assets, images, meta = _apply_visual_fallback(
        tmp_path / "paper.pdf",
        Config(parser=ParserConfig(provider="docling", visual_fallback_max_pages=1)),
        [(612.0, 792.0)] * 3,
        pages,
        [],
        {},
    )

    assert rendered == [1]
    assert ocr_inputs == [PAGE_PNG]
    assert [asset.page_number for asset in new_assets] == [1]
    assert set(images) == {"asset-0001"}
    assert meta["visual_fallback_pages"] == [1]
    assert meta["ocr_pages"] == [1]
    assert meta["skipped_visual_fallback_count"] == 2
    assert meta["skipped_visual_fallbacks"] == [
        "page 2: visual fallback page cap reached (1)",
        "page 3: visual fallback page cap reached (1)",
    ]
    assert [updated.markdown for updated in updated_pages] == [
        "OCR text for page",
        "",
        "",
    ]


def test_explicit_zero_page_cap_disables_visual_fallback_and_captions(tmp_path, monkeypatch):
    monkeypatch.setattr(
        inventory_module,
        "_probe_raster_pages",
        lambda *args: pytest.fail("disabled fallback must not probe or render"),
    )
    monkeypatch.setattr(
        inventory_module, "_docling_image", lambda *args: pytest.fail("render must not run")
    )
    monkeypatch.setattr(
        inventory_module, "_ocr_page_image", lambda *args: pytest.fail("OCR must not run")
    )
    inventory, meta, rendered, ocr_inputs, captioner = process_raster_page(
        tmp_path,
        monkeypatch,
        config=Config(parser=ParserConfig(provider="docling", visual_fallback_max_pages=0)),
    )

    assert rendered == []
    assert ocr_inputs == []
    assert captioner.calls == []
    assert inventory.assets == []
    assert inventory.pages[0].blocks == []
    assert "visual_fallback_pages" not in meta
    assert "skipped_visual_fallbacks" not in meta


@pytest.mark.parametrize("dimensions", [(float("inf"), 792.0), (1e9, 792.0), (0.0, 792.0)])
def test_pathological_fallback_dimensions_are_skipped_before_render(
    tmp_path, monkeypatch, dimensions
):
    monkeypatch.setattr(inventory_module, "_probe_raster_pages", lambda *args: {1: probe()})
    monkeypatch.setattr(
        inventory_module,
        "_docling_image",
        lambda *args: pytest.fail("pathological page must not be rendered"),
    )
    pages = [page(1)]
    _, new_assets, images, meta = _apply_visual_fallback(
        tmp_path / "paper.pdf",
        Config(parser=ParserConfig(provider="docling")),
        [dimensions],
        pages,
        [],
        {},
    )

    assert new_assets == []
    assert images == {}
    assert meta["skipped_visual_fallback_count"] == 1
    assert meta["skipped_visual_fallbacks"][0].startswith("page 1: visual fallback page ")


def test_oversized_fallback_image_is_skipped_and_counted(tmp_path, monkeypatch):
    monkeypatch.setattr(inventory_module, "_probe_raster_pages", lambda *args: {1: probe()})
    monkeypatch.setattr(
        inventory_module,
        "_docling_image",
        lambda *args: b"x" * (VISUAL_FALLBACK_MAX_IMAGE_BYTES + 1),
    )
    monkeypatch.setattr(
        inventory_module, "_ocr_page_image", lambda *args: pytest.fail("OCR must not run")
    )
    _, new_assets, images, meta = _apply_visual_fallback(
        tmp_path / "paper.pdf",
        Config(parser=ParserConfig(provider="docling")),
        [(612.0, 792.0)],
        [page(1)],
        [],
        {},
    )

    assert new_assets == []
    assert images == {}
    assert meta["skipped_visual_fallback_count"] == 1
    assert "encoded limit" in meta["skipped_visual_fallbacks"][0]
    assert "ocr_pages" not in meta


def test_skipped_reasons_are_sanitized_and_counted(tmp_path, monkeypatch):
    monkeypatch.setattr(inventory_module, "_probe_raster_pages", lambda *args: {1: probe()})
    secret = "/tmp/secret/provider-token.pdf"

    def fail_render(*args):
        raise OSError(secret)

    monkeypatch.setattr(inventory_module, "_docling_image", fail_render)
    _, new_assets, images, meta = _apply_visual_fallback(
        tmp_path / "paper.pdf",
        Config(parser=ParserConfig(provider="docling")),
        [(612.0, 792.0)],
        [page(1)],
        [],
        {},
    )

    assert new_assets == []
    assert images == {}
    assert meta["skipped_visual_fallback_count"] == 1
    assert meta["skipped_visual_fallbacks"] == ["page 1: OSError"]
    assert secret not in json.dumps(meta)


class FakePipe:
    def __init__(self, chunks=(), *, block=False):
        self.chunks = list(chunks)
        self.reads = 0
        self.closed = False
        self.block = block
        self.released = threading.Event()

    def read1(self, size):
        self.reads += 1
        if self.block and not self.released.is_set():
            self.released.wait(5)
            return b""
        return self.chunks.pop(0) if self.chunks else b""

    def close(self):
        self.closed = True
        self.released.set()


class FakeStdin:
    def __init__(self):
        self.data = b""
        self.closed = False

    def write(self, data):
        self.data += data
        return len(data)

    def close(self):
        self.closed = True


class FakeProcess:
    def __init__(self, stdout, *, returncode=0):
        self.stdout = stdout
        self.stdin = FakeStdin()
        self.returncode = returncode
        self.killed = False
        self.wait_timeouts = []

    def wait(self, timeout=None):
        self.wait_timeouts.append(timeout)
        return self.returncode

    def kill(self):
        self.killed = True
        self.stdout.released.set()


def test_bounded_process_caps_captured_output_and_kills_child(monkeypatch):
    chunks = [b"a" * 1000] * 100
    stdout = FakePipe(chunks)
    process = FakeProcess(stdout)
    monkeypatch.setattr(
        inventory_module.subprocess,
        "Popen",
        lambda *args, **kwargs: process,
    )

    returncode, output, reason = _run_bounded_process(
        ["fake"], b"input", timeout_s=5, max_output_bytes=1500
    )

    assert (returncode, output, reason) == (None, b"", "oversized")
    assert process.killed is True
    assert stdout.closed is True
    assert stdout.reads == 2  # stopped reading at the first chunk past the cap
    assert process.stdin.closed is True


def test_bounded_process_returns_output_up_to_the_cap(monkeypatch):
    stdout = FakePipe([b"hello ", b"world"])
    process = FakeProcess(stdout, returncode=0)
    monkeypatch.setattr(
        inventory_module.subprocess,
        "Popen",
        lambda *args, **kwargs: process,
    )

    returncode, output, reason = _run_bounded_process(
        ["fake"], b"input", timeout_s=5, max_output_bytes=11
    )

    assert (returncode, output, reason) == (0, b"hello world", None)
    assert process.killed is False
    assert stdout.closed is True


def test_bounded_process_timeout_kills_child(monkeypatch):
    stdout = FakePipe(block=True)
    process = FakeProcess(stdout)
    monkeypatch.setattr(
        inventory_module.subprocess,
        "Popen",
        lambda *args, **kwargs: process,
    )

    returncode, output, reason = _run_bounded_process(
        ["fake"], b"input", timeout_s=0.01, max_output_bytes=100
    )

    assert (returncode, output, reason) == (None, b"", "timeout")
    assert process.killed is True
    assert stdout.released.is_set()
