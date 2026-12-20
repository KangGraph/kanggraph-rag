from __future__ import annotations

from datetime import UTC, datetime

from kanggraph_rag.types import (
    DocumentAsset,
    DocumentInventory,
    InventoryBBox,
    InventoryPage,
    InventorySection,
    InventoryTextBlock,
    StructuredTable,
)

from .build import Claim, SameAs, Semantic

PAGE_W, PAGE_H = 612.0, 792.0
EXPIRES = datetime(2027, 1, 31, tzinfo=UTC)
# A placeholder, not a real provider model ID.
MODEL = "fixture-model"


def box(y: float, height: float = 50.0) -> InventoryBBox:
    return InventoryBBox(x0=72.0, y0=y, x1=540.0, y1=y + height)


def text(kind: str, value: str, y: float) -> InventoryTextBlock:
    return InventoryTextBlock(kind=kind, text=value, bbox=box(y))


def page(number: int, *blocks: InventoryTextBlock) -> InventoryPage:
    return InventoryPage(
        page_number=number, width_points=PAGE_W, height_points=PAGE_H, blocks=list(blocks)
    )


def solar_study() -> tuple[DocumentInventory, Semantic]:
    """Three pages, two section levels, a diagram, a chart and a table.

    Page 3 starts with text that continues the Results section from page 2.
    """
    sha = "a1b2c3d4e5f6" + "0" * 52
    inventory = DocumentInventory(
        doc_id=sha[:12],
        sha256=sha,
        filename="solar-study.pdf",
        num_pages=3,
        parser_identity="sample-fixture",
        expires_at=EXPIRES,
        pages=[
            page(
                1,
                text("heading", "1 Introduction", 60),
                text("text", "Solar panel output drops as cell temperature rises.", 130),
                text("text", "Figure 1 shows the measurement setup used in this study.", 200),
                text("image", "Measurement setup", 280),
                text("text", "Figure 1: Measurement setup with panel, sensor and logger.", 480),
            ),
            page(
                2,
                text("heading", "2 Results", 60),
                text("text", "As Figure 2 shows, efficiency falls about 0.4% per degree.", 130),
                text("chart", "Efficiency against temperature", 210),
            ),
            page(
                3,
                text("text", "The drop holds for both panel types we tested.", 60),
                text("heading", "2.1 Seasonal comparison", 130),
                text("text", "Table 1 compares summer and winter efficiency.", 200),
                text("table", "| season | efficiency |", 270),
            ),
        ],
        sections=[
            InventorySection(title="1 Introduction", level=1, page_number=1, bbox=box(60)),
            InventorySection(title="2 Results", level=1, page_number=2, bbox=box(60)),
            InventorySection(
                title="2.1 Seasonal comparison", level=2, page_number=3, bbox=box(130)
            ),
        ],
        assets=[
            DocumentAsset(
                asset_id="asset-0001",
                type="diagram",
                page_number=1,
                bbox=box(280, 180),
                source_caption="Figure 1: Measurement setup with panel, sensor and logger.",
                caption="A solar panel wired to a temperature sensor and a data logger.",
            ),
            DocumentAsset(
                asset_id="asset-0002",
                type="chart",
                page_number=2,
                bbox=box(210, 180),
                source_caption="Figure 2: Panel efficiency against cell temperature.",
                caption="Line chart: efficiency in percent falls as temperature rises.",
            ),
            DocumentAsset(
                asset_id="asset-0003",
                type="table",
                page_number=3,
                bbox=box(270, 120),
                source_caption="Table 1: Mean efficiency per season.",
                table=StructuredTable(
                    markdown="| season | efficiency |\n|---|---|\n| summer | 17.1 |"
                ),
            ),
        ],
    )
    p11 = "Solar panel output drops as cell temperature rises."
    p21 = "As Figure 2 shows, efficiency falls about 0.4% per degree."
    semantic = Semantic(
        entities={
            "solar-panel": "solar panel",
            "temperature": "temperature",
            "efficiency": "efficiency",
            "data-logger": "data logger",
        },
        claims=[
            Claim("block:p1-1", "mentions", "entity:solar-panel", 1, "block:p1-1", p11,
                  model_id=MODEL, confidence=0.95),
            Claim("block:p1-1", "mentions", "entity:temperature", 1, "block:p1-1", p11,
                  model_id=MODEL, confidence=0.93),
            Claim("block:p1-1", "explains", "entity:temperature", 1, "block:p1-1", p11,
                  model_id=MODEL, confidence=0.71),
            Claim("asset:asset-0001", "depicts", "entity:solar-panel", 1, "asset:asset-0001",
                  "A solar panel wired to a temperature sensor and a data logger.",
                  model_id=MODEL, confidence=0.9),
            Claim("asset:asset-0001", "depicts", "entity:data-logger", 1, "asset:asset-0001",
                  "A solar panel wired to a temperature sensor and a data logger.",
                  model_id=MODEL, confidence=0.88),
            Claim("asset:asset-0002", "depicts", "entity:efficiency", 2, "asset:asset-0002",
                  "Line chart: efficiency in percent falls as temperature rises.",
                  model_id=MODEL, confidence=0.92),
            Claim("asset:asset-0002", "depicts", "entity:temperature", 2, "asset:asset-0002",
                  "Line chart: efficiency in percent falls as temperature rises.",
                  model_id=MODEL, confidence=0.9),
            Claim("block:p2-1", "mentions", "entity:efficiency", 2, "block:p2-1", p21,
                  model_id=MODEL, confidence=0.94),
            Claim("block:p2-1", "explains", "asset:asset-0002", 2, "block:p2-1", p21,
                  model_id=MODEL, confidence=0.86),
        ],
    )  # fmt: skip
    return inventory, semantic


def battery_report() -> tuple[DocumentInventory, Semantic]:
    """A later document of the same user. Its 'efficiency' is linked to the solar study's."""
    sha = "f6e5d4c3b2a1" + "0" * 52
    inventory = DocumentInventory(
        doc_id=sha[:12],
        sha256=sha,
        filename="battery-report.pdf",
        num_pages=2,
        parser_identity="sample-fixture",
        expires_at=EXPIRES,
        pages=[
            page(
                1,
                text("heading", "1 Storage", 60),
                text("text", "Battery round-trip efficiency limits how much output is kept.", 130),
            ),
            page(
                2,
                text("chart", "Efficiency per chemistry", 140),
                text("text", "Lithium cells keep the most energy, see Figure 1.", 420),
            ),
        ],
        sections=[InventorySection(title="1 Storage", level=1, page_number=1, bbox=box(60))],
        assets=[
            DocumentAsset(
                asset_id="asset-0001",
                type="chart",
                page_number=2,
                bbox=box(140, 200),
                source_caption="Figure 1: Round-trip efficiency per battery chemistry.",
                caption="Bar chart of round-trip efficiency for three chemistries.",
            )
        ],
    )
    p11 = "Battery round-trip efficiency limits how much output is kept."
    p21 = "Lithium cells keep the most energy, see Figure 1."
    chart = "Bar chart of round-trip efficiency for three chemistries."
    semantic = Semantic(
        entities={"battery": "battery", "efficiency": "efficiency", "lithium": "lithium"},
        claims=[
            Claim("block:p1-1", "mentions", "entity:battery", 1, "block:p1-1", p11,
                  model_id=MODEL, confidence=0.96),
            Claim("block:p1-1", "mentions", "entity:efficiency", 1, "block:p1-1", p11,
                  model_id=MODEL, confidence=0.93),
            Claim("asset:asset-0001", "depicts", "entity:battery", 2, "asset:asset-0001", chart,
                  model_id=MODEL, confidence=0.91),
            Claim("asset:asset-0001", "depicts", "entity:efficiency", 2, "asset:asset-0001",
                  chart, model_id=MODEL, confidence=0.9),
            Claim("block:p2-1", "mentions", "entity:lithium", 2, "block:p2-1", p21,
                  model_id=MODEL, confidence=0.97),
            Claim("block:p2-1", "explains", "asset:asset-0001", 2, "block:p2-1", p21,
                  model_id=MODEL, confidence=0.84),
        ],
        same_as=[
            SameAs("efficiency", "a1b2c3d4e5f6", "efficiency", confidence=0.91,
                   method="name-embedding-match",
                   snippet="same normalised name 'efficiency', embedding cosine 0.91"),
        ],
    )  # fmt: skip
    return inventory, semantic


def sample_corpus() -> list[tuple[DocumentInventory, Semantic]]:
    return [solar_study(), battery_report()]
