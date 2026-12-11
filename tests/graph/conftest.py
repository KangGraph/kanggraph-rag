"""Inventories built directly, so graph tests need no PDF, no parser run and no model call."""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime

import pytest

from kanggraph_rag.types import (
    DocumentAsset,
    DocumentInventory,
    InventoryBBox,
    InventoryPage,
    InventorySection,
    InventoryTextBlock,
    StructuredTable,
)

EXPIRY = datetime(2030, 1, 1, tzinfo=UTC)
OWNER = "owner-a"


def box(y0: float, y1: float, x0: float = 72.0, x1: float = 500.0) -> InventoryBBox:
    return InventoryBBox(x0=x0, y0=y0, x1=x1, y1=y1)


def block(kind: str, text: str, y0: float, height: float = 20.0) -> InventoryTextBlock:
    return InventoryTextBlock(kind=kind, text=text, bbox=box(y0, y0 + height))


def heading(text: str, y0: float) -> InventoryTextBlock:
    return block("section_header", text, y0)


def make_inventory(
    name: str = "paper.pdf",
    *,
    pages: list[InventoryPage],
    sections: list[InventorySection] | None = None,
    assets: list[DocumentAsset] | None = None,
) -> DocumentInventory:
    digest = hashlib.sha256(name.encode()).hexdigest()
    return DocumentInventory(
        doc_id=digest[:12],
        sha256=digest,
        filename=name,
        num_pages=len(pages),
        parser_identity="test-parser",
        expires_at=EXPIRY,
        pages=pages,
        sections=sections or [],
        assets=assets or [],
    )


def structure_document(name: str = "paper.pdf") -> DocumentInventory:
    """Three pages: a table and a figure that each repeat as a page block, one level-2 section
    that starts on page 1 and continues on page 2, and references that do and do not resolve."""
    table_markdown = "| split | accuracy |\n| test | 0.81 |"
    table = DocumentAsset(
        asset_id="asset-0001",
        type="table",
        page_number=1,
        bbox=box(200.0, 240.0),
        source_caption="Table 1: accuracy per split",
        table=StructuredTable(
            rows=[["split", "accuracy"], ["test", "0.81"]], markdown=table_markdown
        ),
    )
    figure = DocumentAsset(
        asset_id="asset-0002",
        type="figure",
        page_number=2,
        bbox=box(400.0, 600.0),
        source_caption="Figure 1: pipeline overview",
        caption="A pipeline diagram.",
    )
    pages = [
        InventoryPage(
            page_number=1,
            width_points=612.0,
            height_points=792.0,
            markdown="Introduction. The pipeline is shown in Figure 1.",
            blocks=[
                heading("Introduction", 40.0),
                block("text", "The pipeline is shown in Figure 1.", 100.0),
                # The parser repeats a table as a page block with the asset's exact bbox.
                InventoryTextBlock(kind="table", text=table_markdown, bbox=box(200.0, 240.0)),
                heading("Method", 250.0),
                block("text", "Method details are omitted; Table 1 lists the splits.", 300.0),
            ],
        ),
        InventoryPage(
            page_number=2,
            width_points=612.0,
            height_points=792.0,
            markdown="Figure 1 is repeated here.",
            blocks=[
                block("text", "Figure 1 is repeated here.", 60.0),
                InventoryTextBlock(
                    kind="image", text="Figure 1: pipeline overview", bbox=box(400.0, 600.0)
                ),
            ],
        ),
        InventoryPage(
            page_number=3,
            width_points=612.0,
            height_points=792.0,
            markdown='Conclusion. Nothing is shown in Figure 9, called "final".',
            blocks=[
                heading("Conclusion", 40.0),
                block("text", 'Nothing is shown in Figure 9, called "final".', 100.0),
            ],
        ),
    ]
    sections = [
        InventorySection(title="Introduction", level=1, page_number=1, bbox=box(40.0, 60.0)),
        InventorySection(title="Method", level=2, page_number=1, bbox=box(250.0, 270.0)),
        InventorySection(title="Conclusion", level=1, page_number=3, bbox=box(40.0, 60.0)),
    ]
    return make_inventory(name, pages=pages, sections=sections, assets=[table, figure])


def other_document(name: str = "other.pdf") -> DocumentInventory:
    return make_inventory(
        name,
        pages=[
            InventoryPage(
                page_number=1,
                width_points=612.0,
                height_points=792.0,
                markdown="Other page.",
                blocks=[heading("Other", 40.0), block("text", "Unrelated text.", 100.0)],
            )
        ],
    )


@pytest.fixture
def owner() -> str:
    return OWNER


@pytest.fixture
def make_document():
    return make_inventory


@pytest.fixture
def inventory() -> DocumentInventory:
    return structure_document()


@pytest.fixture
def other_inventory() -> DocumentInventory:
    return other_document()
