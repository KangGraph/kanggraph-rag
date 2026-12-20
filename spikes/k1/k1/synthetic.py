from __future__ import annotations

import random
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

FIGURE_TYPES = ["chart", "diagram", "image", "figure"]


def _box(y: float, height: float = 60.0) -> InventoryBBox:
    return InventoryBBox(x0=72.0, y0=y, x1=540.0, y1=y + height)


def synthetic_document(
    index: int,
    pages: int,
    vocab: int,
    rng: random.Random,
    link_to: tuple[str, set[str]] | None = None,
    mentions: int = 2,
) -> tuple[DocumentInventory, Semantic]:
    """A report-shaped document: six text blocks per page, a heading every fourth page, a
    figure every second page, a table every fifth, captions, references, and an LLM-style
    semantic layer with evidence. ``mentions`` entities per text block set the density.
    ``link_to`` (doc ID, entity slugs) links up to 20 shared names to an earlier document."""
    sha = f"{index:012x}" + "0" * 52
    doc_id = sha[:12]
    inv_pages, sections, assets = [], [], []
    semantic = Semantic()
    figure_no = table_no = 0

    def entity() -> str:
        slug = f"e{rng.randrange(vocab)}"
        semantic.entities[slug] = f"entity {slug[1:]}"
        return f"entity:{slug}"

    for number in range(1, pages + 1):
        blocks: list[InventoryTextBlock] = []
        y = 40.0
        if number % 4 == 1:
            title = f"{number // 4 + 1} Section"
            level = 1 if number % 8 == 1 else 2
            blocks.append(InventoryTextBlock(kind="heading", text=title, bbox=_box(y, 20)))
            sections.append(
                InventorySection(title=title, level=level, page_number=number, bbox=_box(y, 20))
            )
            y += 30
        on_page: list[str] = []
        for _ in range(6):
            body = "Body text " + " ".join(rng.choices("abcdefgh", k=60))
            blocks.append(InventoryTextBlock(kind="text", text=body, bbox=_box(y)))
            ref = f"block:p{number}-{len(blocks) - 1}"
            # dict.fromkeys keeps the order, a set would change it between processes.
            for target in dict.fromkeys(entity() for _ in range(mentions)):
                on_page.append(target)
                semantic.claims.append(
                    Claim(ref, "mentions", target, number, ref, body[:120],
                          model_id="synthetic-model", confidence=0.9)
                )  # fmt: skip
            y += 70
        if number % 2 == 0:
            figure_no += 1
            asset_id = f"asset-{len(assets) + 1:04d}"
            caption = f"Figure {figure_no}: synthetic figure."
            assets.append(
                DocumentAsset(
                    asset_id=asset_id,
                    type=FIGURE_TYPES[figure_no % len(FIGURE_TYPES)],
                    page_number=number,
                    bbox=_box(y - 30, 20),
                    source_caption=caption,
                    caption="Generated caption of a synthetic figure.",
                )
            )
            blocks.append(InventoryTextBlock(kind="text", text=caption, bbox=_box(y)))
            text = f"As Figure {figure_no} shows, the values change."
            blocks.append(InventoryTextBlock(kind="text", text=text, bbox=_box(y + 70)))
            ref = f"block:p{number}-{len(blocks) - 1}"
            semantic.claims.append(
                Claim(ref, "explains", f"asset:{asset_id}", number, ref, text,
                      model_id="synthetic-model", confidence=0.8)
            )  # fmt: skip
            # A figure shows something the page text talks about, plus one other entity.
            for target in dict.fromkeys([rng.choice(on_page), entity()]):
                semantic.claims.append(
                    Claim(f"asset:{asset_id}", "depicts", target, number, f"asset:{asset_id}",
                          "Generated caption.", model_id="synthetic-model", confidence=0.85)
                )  # fmt: skip
        if number % 5 == 0:
            table_no += 1
            assets.append(
                DocumentAsset(
                    asset_id=f"asset-{len(assets) + 1:04d}",
                    type="table",
                    page_number=number,
                    bbox=_box(700, 40),
                    source_caption=f"Table {table_no}: synthetic table.",
                    table=StructuredTable(markdown="| a | b |\n|---|---|\n| 1 | 2 |"),
                )
            )
            blocks.append(
                InventoryTextBlock(kind="text", text=f"Table {table_no} lists the numbers.")
            )
        inv_pages.append(
            InventoryPage(page_number=number, width_points=612, height_points=792, blocks=blocks)
        )

    if link_to is not None:
        other_doc, other_slugs = link_to
        for slug in sorted(set(semantic.entities) & other_slugs)[:20]:
            semantic.same_as.append(
                SameAs(slug, other_doc, slug, confidence=round(rng.uniform(0.6, 0.99), 2),
                       method="name-embedding-match", snippet=f"same name {slug}")
            )  # fmt: skip

    inventory = DocumentInventory(
        doc_id=doc_id,
        sha256=sha,
        filename=f"synthetic-{index}.pdf",
        num_pages=pages,
        parser_identity="synthetic",
        expires_at=datetime(2027, 1, 31, tzinfo=UTC),
        pages=inv_pages,
        sections=sections,
        assets=assets,
    )
    return inventory, semantic
