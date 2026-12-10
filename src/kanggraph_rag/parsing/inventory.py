"""Build one parser-independent Pydantic inventory of document text and multimodal assets."""

from __future__ import annotations

import base64
import csv
import io
import ipaddress
import math
import random
import re
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal
from urllib.parse import unquote_to_bytes, urlsplit

import httpx

from ..config import MAX_WORKER_PAGES, MAX_WORKER_PDF_BYTES, Config, ConfigError, LLMConfig
from ..llm import LLMClient, LLMRequestError, LLMResponse, OpenAICompatibleClient
from ..tracker import Tracker, compute_cost, parse_usage, reported_cost
from ..types import (
    DocumentAsset,
    DocumentInventory,
    InventoryBBox,
    InventoryPage,
    InventorySection,
    InventoryTextBlock,
    StructuredTable,
)
from .asset_storage import AssetObjectStore, S3AssetStore
from .docling_parser import (
    _fetch_llamaparse_result,
    build_converter,
    parser_signature,
    pdf_sha256,
)

INVENTORY_FORMAT_VERSION = 1
_PAGE_NAME = re.compile(r"(?:^|[_-])(?:page|p)[_-]?(\d+)(?:[_.-]|$)", re.IGNORECASE)
_IMAGE_TYPES = {"image", "picture", "figure", "chart", "diagram"}

ImageFetcher = Callable[[str], bytes]
ImageData = dict[str, tuple[bytes, str]]
ParsedAssetParts = tuple[
    list[InventoryPage],
    list[InventorySection],
    list[DocumentAsset],
    ImageData,
    list[str],
]


class DoclingCropError(RuntimeError):
    """A figure crop cannot be produced. Its message is built here, so it is log-safe."""


def _get(value: Any, key: str, default: Any = None) -> Any:
    return value.get(key, default) if isinstance(value, Mapping) else getattr(value, key, default)


def _text(value: Any) -> str:
    return value if isinstance(value, str) else "" if value is None else str(value)


def _section_level(item: Any) -> int:
    try:
        return max(1, int(_get(item, "level", 1) or 1))
    except (OverflowError, TypeError, ValueError):
        return 1


def _page_number(value: Any, position: int) -> int:
    valid = isinstance(value, int) and not isinstance(value, bool) and value > 0
    return value if valid else position


def _page_dimension(value: Any, fallback: float) -> float:
    try:
        number = float(value)
    except (OverflowError, TypeError, ValueError):
        return fallback
    return number if math.isfinite(number) and number > 0 else fallback


def _bbox(value: Any) -> InventoryBBox | None:
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        value = value[0] if value else None
    if value is None:
        return None
    x = _get(value, "x", _get(value, "x0", _get(value, "l")))
    y = _get(value, "y", _get(value, "y0", _get(value, "t")))
    width = _get(value, "w")
    height = _get(value, "h")
    x1 = _get(value, "x1", _get(value, "r"))
    y1 = _get(value, "y1", _get(value, "b"))
    try:
        x, y = float(x), float(y)
        if width is not None and height is not None:
            x1, y1 = x + float(width), y + float(height)
        return InventoryBBox(x0=x, y0=y, x1=float(x1), y1=float(y1))
    except (TypeError, ValueError):
        return None


def _bbox_overlap(first: InventoryBBox | None, second: InventoryBBox | None) -> float:
    if first is None or second is None:
        return 0.0
    width = max(0.0, min(first.x1, second.x1) - max(first.x0, second.x0))
    height = max(0.0, min(first.y1, second.y1) - max(first.y0, second.y0))
    intersection = width * height
    smaller = min(
        (first.x1 - first.x0) * (first.y1 - first.y0),
        (second.x1 - second.x0) * (second.y1 - second.y0),
    )
    return intersection / smaller if smaller else 0.0


def _inventory_parser_identity(config: Config) -> str:
    return f"{parser_signature(config.parser)};inventory={INVENTORY_FORMAT_VERSION}"


def _pdf_dimensions(path: Path, max_pdf_bytes: int, max_pages: int) -> list[tuple[float, float]]:
    """The caller supplies the bound: worker HTTP caps or an in-process benchmark limit."""
    if path.stat().st_size > max_pdf_bytes:
        raise ValueError("PDF exceeds the configured file-size limit")
    with path.open("rb") as source:
        if source.read(5) != b"%PDF-":
            raise ValueError("Uploaded content is not a PDF")
    document = None
    try:
        import pypdfium2 as pdfium

        document = pdfium.PdfDocument(str(path))
        count = len(document)
        if count < 1:
            raise ValueError("PDF has no pages")
        if count > max_pages:
            raise ValueError("PDF exceeds the configured page limit")
        dimensions = []
        for position in range(count):
            page = document[position]
            width, height = float(page.get_width()), float(page.get_height())
            page.close()
            if not all(map(lambda number: number > 0, (width, height))):
                raise ValueError("PDF page dimensions are invalid")
            dimensions.append((width, height))
        return dimensions
    except ValueError:
        raise
    except Exception:
        raise ValueError("PDF is not readable") from None
    finally:
        if document is not None:
            document.close()


def _caption_kind(
    raw_type: str, caption: str | None = None
) -> Literal["figure", "image", "chart", "diagram"]:
    value = f"{raw_type} {caption or ''}".lower()
    if "chart" in value or "graph" in value:
        return "chart"
    if "diagram" in value or "flowchart" in value:
        return "diagram"
    if raw_type.lower() == "image":
        return "image"
    return "figure"


def _flatten_items(items: Sequence[Any]) -> list[Any]:
    flattened = []
    for item in items:
        flattened.append(item)
        children = _get(item, "items", []) or []
        if children:
            flattened.extend(_flatten_items(children))
    return flattened


def _table_content(item: Any) -> StructuredTable:
    rows = _get(item, "rows", []) or []
    normalized_rows: list[list[str | int | float | None]] = []
    for row in rows:
        normalized_rows.append(
            [
                cell if cell is None or isinstance(cell, str | int | float) else str(cell)
                for cell in row
            ]
        )
    csv_text = _text(_get(item, "csv")) or None
    if not normalized_rows and csv_text:
        normalized_rows = [[cell for cell in row] for row in csv.reader(io.StringIO(csv_text))]
    return StructuredTable(
        rows=normalized_rows,
        csv=csv_text,
        html=_text(_get(item, "html")) or None,
        markdown=_text(_get(item, "md")) or _text(_get(item, "markdown")) or None,
    )


def _resolve_image_page(
    image: Any,
    dimensions: list[tuple[float, float]],
    page_boxes: Mapping[int, Sequence[InventoryBBox]],
) -> int:
    for key in ("page_number", "page_no"):
        number = _get(image, key)
        if isinstance(number, int) and not isinstance(number, bool):
            if 1 <= number <= len(dimensions):
                return number
            raise RuntimeError("LlamaParse image crop has an invalid page number")
    filename = _text(_get(image, "filename"))
    match = _PAGE_NAME.search(filename)
    if match:
        try:
            number = int(match.group(1))
        except ValueError:
            number = 0
        if 1 <= number <= len(dimensions):
            return number
    image_box = _bbox(_get(image, "bbox"))
    if len(dimensions) == 1:
        return 1
    candidates = [
        page
        for page, boxes in page_boxes.items()
        if any(_bbox_overlap(image_box, box) >= 0.5 for box in boxes)
    ]
    if len(candidates) == 1:
        return candidates[0]
    raise RuntimeError("LlamaParse image crop page could not be resolved")


def _image_bytes(url: str, fetcher: ImageFetcher | None) -> bytes:
    if fetcher is not None:
        try:
            content = fetcher(url)
        except Exception:
            raise RuntimeError("Parser image could not be downloaded") from None
        if not content:
            raise RuntimeError("Parser returned an empty image")
        return content
    if url.startswith("data:image/"):
        header, separator, data = url.partition(",")
        if not separator or ";base64" not in header:
            content = unquote_to_bytes(data)
        else:
            try:
                content = base64.b64decode(data, validate=True)
            except ValueError:
                raise RuntimeError("Parser image data is invalid") from None
        if not content:
            raise RuntimeError("Parser returned an empty image")
        return content

    parsed = urlsplit(url)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
        raise RuntimeError("Parser image URL is invalid")
    try:
        address = ipaddress.ip_address(parsed.hostname)
    except ValueError:
        address = None
    if address is not None and not address.is_global:
        raise RuntimeError("Parser image URL is invalid")
    if parsed.hostname.lower() in {"localhost", "metadata.google.internal"}:
        raise RuntimeError("Parser image URL is invalid")
    try:
        response = httpx.get(url, timeout=30.0, follow_redirects=False)
        response.raise_for_status()
    except Exception:
        raise RuntimeError("Parser image could not be downloaded") from None
    if not response.content:
        raise RuntimeError("Parser returned an empty image")
    return response.content


def _image_type(metadata: Any) -> str:
    value = _text(_get(metadata, "content_type")).lower()
    if value == "image/jpg":
        return "image/jpeg"
    return value


def _parse_llamaparse(
    path: Path,
    config: Config,
    dimensions: list[tuple[float, float]],
    *,
    client: Any | None,
    image_fetcher: ImageFetcher | None,
) -> tuple[
    list[InventoryPage],
    list[InventorySection],
    list[DocumentAsset],
    ImageData,
    Any,
]:
    result = _fetch_llamaparse_result(
        path,
        config.parser,
        client,
        expand=["markdown", "items", "images_content_metadata"],
    )
    markdown_pages = _get(_get(result, "markdown"), "pages", []) or []
    item_pages = _get(_get(result, "items"), "pages", []) or []
    page_state: dict[int, dict[str, Any]] = {}
    markdown_page_numbers: set[int] = set()
    for position, page in enumerate(markdown_pages, start=1):
        number = _page_number(_get(page, "page_number"), position)
        if number in markdown_page_numbers:
            raise RuntimeError("LlamaParse returned duplicate page data")
        markdown_page_numbers.add(number)
        if _get(page, "success", True) is False:
            raise RuntimeError("LlamaParse could not parse every page")
        page_state.setdefault(number, {})["markdown"] = _text(_get(page, "markdown"))
    page_boxes: dict[int, list[InventoryBBox]] = {}
    page_items: dict[int, list[Any]] = {}
    item_page_numbers: set[int] = set()
    for position, page in enumerate(item_pages, start=1):
        number = _page_number(_get(page, "page_number"), position)
        if number in item_page_numbers:
            raise RuntimeError("LlamaParse returned duplicate page data")
        item_page_numbers.add(number)
        if _get(page, "success", True) is False:
            raise RuntimeError("LlamaParse could not parse every page")
        page_state.setdefault(number, {}).update(
            width=_get(page, "page_width"), height=_get(page, "page_height")
        )
        flattened = _flatten_items(_get(page, "items", []) or [])
        page_items[number] = flattened
        page_boxes[number] = [
            box for box in (_bbox(_get(item, "bbox")) for item in flattened) if box
        ]

    expected_pages = set(range(1, len(dimensions) + 1))
    if any(page < 1 or page > len(dimensions) for page in page_state):
        raise RuntimeError("LlamaParse returned an invalid page number")
    if set(page_state) != expected_pages:
        raise RuntimeError("LlamaParse returned an incomplete page inventory")
    pages: list[InventoryPage] = []
    sections: list[InventorySection] = []
    assets: list[DocumentAsset] = []
    visual_urls: dict[str, str] = {}
    next_asset = 0

    def asset_id() -> str:
        nonlocal next_asset
        next_asset += 1
        return f"asset-{next_asset:04d}"

    for page_number, (pdf_width, pdf_height) in enumerate(dimensions, start=1):
        state = page_state.get(page_number, {})
        blocks: list[InventoryTextBlock] = []
        current_section: dict[str, Any] | None = None
        section_content: list[str] = []
        for item in page_items.get(page_number, []):
            kind = _text(_get(item, "type", "text")).lower()
            box = _bbox(_get(item, "bbox"))
            markdown = _text(_get(item, "md"))
            value = _text(_get(item, "value"))
            content = markdown or value
            if kind == "heading":
                if current_section is not None:
                    current_section["content"] = "\n".join(section_content).strip()
                    sections.append(InventorySection(**current_section))
                title = value or markdown
                current_section = {
                    "title": title,
                    "level": _section_level(item),
                    "page_number": page_number,
                    "bbox": box,
                }
                section_content = []
            elif kind == "table":
                table = _table_content(item)
                if not (table.rows or table.csv or table.html or table.markdown):
                    fallback = markdown or value
                    if fallback:
                        table = table.model_copy(update={"markdown": fallback})
                asset = DocumentAsset(
                    asset_id=asset_id(),
                    type="table",
                    page_number=page_number,
                    bbox=box,
                    source_caption=_text(_get(item, "caption")) or None,
                    table=table,
                )
                assets.append(asset)
                content = table.markdown or content
            elif kind in _IMAGE_TYPES:
                caption = _text(_get(item, "caption")) or None
                asset = DocumentAsset(
                    asset_id=asset_id(),
                    type=_caption_kind(kind, caption),
                    page_number=page_number,
                    bbox=box,
                    source_caption=caption,
                )
                assets.append(asset)
                visual_url = _text(_get(item, "url"))
                if visual_url:
                    visual_urls[asset.asset_id] = visual_url
                content = markdown or caption or ""
            if content:
                blocks.append(InventoryTextBlock(kind=kind, text=content, bbox=box))
                if current_section is not None and kind != "heading":
                    section_content.append(content)
        if current_section is not None:
            current_section["content"] = "\n".join(section_content).strip()
            sections.append(InventorySection(**current_section))
        markdown = _text(state.get("markdown")) or "\n\n".join(block.text for block in blocks)
        pages.append(
            InventoryPage(
                page_number=page_number,
                width_points=_page_dimension(state.get("width"), pdf_width),
                height_points=_page_dimension(state.get("height"), pdf_height),
                markdown=markdown,
                blocks=blocks,
            )
        )

    image_metadata = _get(_get(result, "images_content_metadata"), "images", []) or []
    images: dict[str, tuple[bytes, str]] = {}
    for image in image_metadata:
        page_number = _resolve_image_page(image, dimensions, page_boxes)
        box = _bbox(_get(image, "bbox"))
        candidates = [
            asset
            for asset in assets
            if asset.page_number == page_number and _bbox_overlap(asset.bbox, box) >= 0.5
        ]
        target = max(candidates, key=lambda item: _bbox_overlap(item.bbox, box), default=None)
        if target is not None and target.asset_id in images:
            target = None
        if target is None:
            category = _text(_get(image, "category")).lower()
            filename = _text(_get(image, "filename")).lower()
            target = DocumentAsset(
                asset_id=asset_id(),
                type=_caption_kind(category, filename),
                page_number=page_number,
                bbox=box,
            )
            assets.append(target)
        url = _text(_get(image, "presigned_url"))
        if not url:
            raise RuntimeError("LlamaParse image crop has no download URL")
        image_content = _image_bytes(url, image_fetcher)
        content_type = _image_type(image)
        if not content_type.startswith("image/"):
            raise RuntimeError("LlamaParse returned an invalid image type")
        images[target.asset_id] = (image_content, content_type)

    for asset in assets:
        if asset.type != "table" and asset.asset_id not in images:
            url = visual_urls.get(asset.asset_id)
            if not url:
                raise RuntimeError("LlamaParse visual asset has no image bytes")
            images[asset.asset_id] = (_image_bytes(url, image_fetcher), "image/png")
    return pages, sections, assets, images, result


def _docling_rows(item: Any, document: Any) -> list[list[str | int | float | None]]:
    try:
        frame = item.export_to_dataframe(doc=document)
        rows: list[list[str | int | float | None]] = []
        for row in frame.values.tolist():
            rows.append(
                [
                    cell if cell is None or isinstance(cell, str | int | float) else str(cell)
                    for cell in row
                ]
            )
        return rows
    except Exception:
        return []


def _crop_box(box: InventoryBBox, page_number: int, width: float, height: float) -> InventoryBBox:
    """Clamp a figure box to the page rectangle, as Docling itself does.

    Slightly out-of-page boxes are normal in this corpus, so clamping keeps the crop instead of
    losing the document; only a box with no area left inside the page is unusable.
    """
    x0, x1 = min(max(box.x0, 0.0), width), min(max(box.x1, 0.0), width)
    y0, y1 = min(max(box.y0, 0.0), height), min(max(box.y1, 0.0), height)
    if x0 >= x1 or y0 >= y1:
        raise DoclingCropError(
            f"Docling image crop box has no area inside page {page_number} "
            f"(x0={box.x0:.1f}, y0={box.y0:.1f}, x1={box.x1:.1f}, y1={box.y1:.1f}; "
            f"page={width:.1f}x{height:.1f} points)"
        )
    return InventoryBBox(x0=x0, y0=y0, x1=x1, y1=y1)


def _docling_image(path: Path, page_number: int, box: InventoryBBox) -> bytes:
    import pypdfium2 as pdfium

    pdf = None
    try:
        pdf = pdfium.PdfDocument(str(path))
        page = pdf[page_number - 1]
        width, height = float(page.get_width()), float(page.get_height())
        crop = _crop_box(box, page_number, width, height)
        bitmap = page.render(scale=2, crop=(crop.x0, height - crop.y1, width - crop.x1, crop.y0))
        image = bitmap.to_pil()
        output = io.BytesIO()
        image.save(output, format="PNG")
        page.close()
        return output.getvalue()
    except DoclingCropError:
        raise
    except Exception:
        # The generic message is for a genuine renderer failure; a box problem keeps its reason.
        raise DoclingCropError("Docling image crop could not be created") from None
    finally:
        if pdf is not None:
            pdf.close()


def _crop_skip_reason(page_number: int, error: Exception) -> str:
    """One sanitized line for the run log: a page number and a cause, never a path."""
    detail = str(error) if isinstance(error, DoclingCropError) else type(error).__name__
    return f"page {page_number}: {detail}"


def _parse_docling(
    path: Path,
    config: Config,
    dimensions: list[tuple[float, float]],
    *,
    converter: Any | None,
) -> ParsedAssetParts:
    document = (converter or build_converter(config.parser)).convert(str(path)).document
    document_pages = _get(document, "pages", {})
    if len(document_pages) != len(dimensions):
        raise RuntimeError("Docling returned an invalid page count")
    blocks: dict[int, list[InventoryTextBlock]] = {n: [] for n in range(1, len(dimensions) + 1)}
    sections: list[InventorySection] = []
    assets: list[DocumentAsset] = []
    images: dict[str, tuple[bytes, str]] = {}
    skipped: list[str] = []

    for item, _level in document.iterate_items():
        provenance = _get(item, "prov", []) or []
        if not provenance:
            continue
        first = provenance[0]
        page_number = _get(first, "page_no")
        if not isinstance(page_number, int) or not 1 <= page_number <= len(dimensions):
            continue
        page_width, page_height = dimensions[page_number - 1]
        source_box = _get(first, "bbox")
        try:
            top_box = source_box.to_top_left_origin(page_height=page_height)
            box = InventoryBBox(
                x0=float(_get(top_box, "l")),
                y0=float(_get(top_box, "t")),
                x1=float(_get(top_box, "r")),
                y1=float(_get(top_box, "b")),
            )
        except Exception:
            box = None
        label = _text(_get(_get(item, "label"), "value", _get(item, "label"))).lower()
        text = _text(_get(item, "text"))
        if label == "table":
            markdown = _text(item.export_to_markdown(doc=document))
            rows = _docling_rows(item, document)
            if not rows and not markdown.strip():
                markdown = text
            if not rows and not markdown.strip():
                # The schema forbids contentless table assets; inventing content would be worse.
                continue
            assets.append(
                DocumentAsset(
                    asset_id=f"asset-{len(assets) + 1:04d}",
                    type="table",
                    page_number=page_number,
                    bbox=box,
                    source_caption=_text(_get(item, "caption")) or None,
                    table=StructuredTable(rows=rows, markdown=markdown or None),
                )
            )
            blocks[page_number].append(InventoryTextBlock(kind="table", text=markdown, bbox=box))
        elif label in {"picture", "chart", "figure", "diagram"}:
            if box is None:
                raise RuntimeError("Docling visual asset has no bounding box")
            caption = _text(_get(item, "caption")) or None
            try:
                # The recorded bounds and the crop are the same clamped rectangle, so a citation
                # highlight never points outside the page.
                box = _crop_box(box, page_number, page_width, page_height)
                image = _get(item, "get_image")
                original = image(document) if callable(image) else None
                save_image = getattr(original, "save", None)
                if callable(save_image):
                    output = io.BytesIO()
                    save_image(output, format="PNG")
                    content = output.getvalue()
                else:
                    content = _docling_image(path, page_number, box)
            except Exception as error:
                # One unreadable figure must not cost the whole multi-hour run: no crop and no
                # caption is invented, the asset is left out, and the skip is counted and named.
                skipped.append(_crop_skip_reason(page_number, error))
                continue
            asset_id = f"asset-{len(assets) + 1:04d}"
            asset = DocumentAsset(
                asset_id=asset_id,
                type=_caption_kind(label, caption),
                page_number=page_number,
                bbox=box,
                source_caption=caption,
            )
            assets.append(asset)
            images[asset_id] = (content, "image/png")
        else:
            if label in {"section_header", "title"} and text:
                sections.append(
                    InventorySection(
                        title=text,
                        level=_section_level(item),
                        page_number=page_number,
                        bbox=box,
                    )
                )
            if text:
                blocks[page_number].append(
                    InventoryTextBlock(kind=label or "text", text=text, bbox=box)
                )

    pages = [
        InventoryPage(
            page_number=page_number,
            width_points=dimensions[page_number - 1][0],
            height_points=dimensions[page_number - 1][1],
            markdown="\n\n".join(block.text for block in blocks[page_number]),
            blocks=blocks[page_number],
        )
        for page_number in range(1, len(dimensions) + 1)
    ]
    return pages, sections, assets, images, skipped


# Finish reasons that mean the output budget ran out, not that the figure was unreadable.
_TRUNCATED_FINISH = {"length", "max_tokens"}
_SAFE_FINISH = re.compile(r"[a-z0-9_]{1,24}")


def _caption_client_config(config: Config) -> LLMConfig:
    """Captions share the answer model, but take their own thinking setting and output budget."""
    caption = config.asset_caption
    return replace(
        config.llm,
        extra_body=caption.extra_body,
        max_output_tokens=caption.max_output_tokens or config.llm.max_output_tokens,
        temperature=config.llm.temperature if caption.temperature is None else caption.temperature,
        timeout_s=config.llm.timeout_s if caption.timeout_s is None else caption.timeout_s,
    )


def _finish_reason(response: LLMResponse) -> str:
    finish = response.finish_reason.lower() if isinstance(response.finish_reason, str) else ""
    return finish if _SAFE_FINISH.fullmatch(finish) else "unknown"


def _truncated_empty_caption(response: LLMResponse) -> bool:
    """The one rule for a skippable caption: the output budget ran out and no text came back."""
    return _finish_reason(response) in _TRUNCATED_FINISH and not response.text.strip()


def _empty_caption_message(response: LLMResponse) -> str:
    """Name only sanitized provider facts, so no caption text or image bytes reach the log."""
    reasoning = parse_usage(response.usage).reasoning_tokens
    tokens = "unknown" if reasoning is None else reasoning
    detail = (
        f"finish_reason={_finish_reason(response)}, reasoning_tokens={tokens}, "
        f"content_chars={len(response.text)}"
    )
    if _truncated_empty_caption(response):
        return f"Caption provider returned an empty caption, output truncated ({detail})"
    return f"Caption provider returned an empty caption ({detail})"


# One initial caption call plus at most three retries, and only for a transient provider failure: a
# timeout, a dropped connection, a 5xx, or a 429. Every other 4xx (bad parameters, auth, unknown
# model) is the request's own fault and fails immediately, because a retry would only repeat it.
# The ceiling is set by the observed failure rate, not by taste: run 09 failed 8 of 56 attempts
# (~14%) and exhausted a three-attempt ceiling once, and at 14% per attempt that ceiling leaves
# ~0.27% per caption - about 1.6 expected fatal stalls over a run's ~600 captions. A fourth
# attempt takes that to ~0.23 and a fifth to ~0.03; four removes nearly all of the risk for one
# extra 8-16 s window.
_CAPTION_ATTEMPTS = 4

# Jittered wait before retry 2, retry 3 and retry 4. Run 06's outage hit 11 concurrent captions
# inside one second, and immediate retries re-hit the same outage, so retrying later matters more
# than retrying again. The spread keeps the pool from retrying in lockstep and re-creating the
# burst, and every bound is far below the 180 s caption timeout, so a retry still fits inside one
# bounded call.
_CAPTION_RETRY_DELAYS = ((1.0, 2.0), (4.0, 8.0), (8.0, 16.0))
_CAPTION_SLEEP: Callable[[float], None] = time.sleep
_CAPTION_JITTER: Callable[[], float] = random.random


def _caption_backoff(attempt: int) -> float:
    """Jittered seconds to wait before the next attempt, given the attempt that just failed."""
    low, high = _CAPTION_RETRY_DELAYS[attempt - 1]
    return low + (high - low) * _CAPTION_JITTER()


def _caption_response(caption_llm: LLMClient, messages: list[dict[str, Any]]) -> LLMResponse:
    """Bound a stalled caption: every attempt is its own tracked call with its own usage.

    A retryable failure waits a jittered 1-2 s before the second attempt, 4-8 s before the third
    and 8-16 s before the fourth, so a pool-wide outage is not re-hit in lockstep. A caption that
    succeeds first time never waits, and a non-retryable provider error is never delayed.
    """
    attempt = 1
    while True:
        try:
            return caption_llm.complete(messages, purpose="asset_caption", attempt=attempt)
        except LLMRequestError as error:
            if not error.retryable or attempt >= _CAPTION_ATTEMPTS:
                raise
            _CAPTION_SLEEP(_caption_backoff(attempt))
            attempt += 1


def _caption_skip_reason(asset: DocumentAsset, message: str) -> str:
    """One sanitized line for the run log: which figure, on which page, and why."""
    return f"{asset.asset_id} page {asset.page_number}: {message}"


def _caption_inventory(
    assets: list[DocumentAsset],
    images: Mapping[str, tuple[bytes, str]],
    config: Config,
    tracker: Tracker,
    llm: LLMClient | None,
    *,
    skip_truncated: bool = False,
) -> tuple[list[DocumentAsset], float | None, float | None, list[str]]:
    """Caption every visual asset; return the assets, both cost totals and the caption skips.

    ``skip_truncated`` lets one figure whose reply spent the whole output budget on reasoning
    and returned no text be left uncaptioned instead of aborting preparation. It is off by
    default, so the private worker still fails closed; only the evaluation adapter enables it.
    Every other caption failure - a provider error, a bad request, a reply that parsed badly -
    still raises exactly as before.
    """
    targets = [asset for asset in assets if asset.type != "table"]
    if not targets:
        return assets, 0.0, 0.0, []
    caption_llm = llm or OpenAICompatibleClient(_caption_client_config(config), tracker)
    prompt = (
        "Describe only what is visible in this document figure. Preserve exact labels, numbers, "
        "units, legend entries, axes, and relationships; do not infer missing values. If any text "
        "is unreadable, say so. Keep the caption concise."
    )

    def caption_one(
        asset: DocumentAsset,
    ) -> tuple[DocumentAsset, float | None, float | None, str | None]:
        """One caption, retry included: identical whether it runs alone or in the pool."""
        try:
            content, content_type = images[asset.asset_id]
        except KeyError:
            raise RuntimeError("Visual asset image bytes are unavailable") from None
        encoded = base64.b64encode(content).decode("ascii")
        response = _caption_response(
            caption_llm,
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:{content_type};base64,{encoded}"},
                        },
                    ],
                }
            ],
        )
        caption = response.text.strip()
        cost = compute_cost(config.llm.pricing, parse_usage(response.usage))
        reported = reported_cost(response.usage)
        if not caption:
            message = _empty_caption_message(response)
            # A truncated empty reply still fails closed unless the caller opted in; the asset is
            # real and costs the same either way, so a skip keeps its price and names the figure.
            # The caption is cleared, never left stale: a skipped caption means no caption.
            if not (skip_truncated and _truncated_empty_caption(response)):
                raise RuntimeError(message)
            return (
                asset.model_copy(update={"caption": None}),
                cost,
                reported,
                _caption_skip_reason(asset, message),
            )
        return asset.model_copy(update={"caption": caption}), cost, reported, None

    concurrency = config.asset_caption.concurrency
    if concurrency > 1:
        # ``map`` yields in input order, so neither the inventory nor the cost totals depend on
        # which caption finishes first. A failed caption still raises, so preparation still fails;
        # shortcut: the captions already in flight when one fails still finish, upgrade to
        # submit/cancel if a failing preparation's wasted calls ever matter.
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            results = list(pool.map(caption_one, targets))
    else:
        results = [caption_one(asset) for asset in targets]
    # A skipped caption keeps its asset, which stays in the inventory without a caption.
    updated = {asset.asset_id: asset for asset, _, _, _ in results}
    costs = [cost for _, cost, _, _ in results]
    reported = [cost for _, _, cost, _ in results]
    skipped = [skip for _, _, _, skip in results if skip is not None]
    return (
        [updated.get(asset.asset_id, asset) for asset in assets],
        sum(cost for cost in costs if cost is not None)
        if all(cost is not None for cost in costs)
        else None,
        sum(cost for cost in reported if cost is not None)
        if all(cost is not None for cost in reported)
        else None,
        skipped,
    )


def process_document(
    pdf_path: str | Path,
    user_id: str,
    config: Config,
    *,
    tracker: Tracker,
    store: AssetObjectStore | None = None,
    llm: LLMClient | None = None,
    llamaparse_client: Any | None = None,
    converter: Any | None = None,
    image_fetcher: ImageFetcher | None = None,
    enforce_worker_limits: bool = True,
    skip_truncated_captions: bool = False,
) -> DocumentInventory:
    """Parse, caption, cache and return the shared document inventory.

    ``enforce_worker_limits=False`` is for in-process runs that are not HTTP uploads (the
    evaluation benchmark): the configured ``[worker]`` bound still applies, but it may exceed
    the private worker's own hard caps.

    ``skip_truncated_captions=True`` leaves one figure uncaptioned when its caption reply spent
    the whole output budget on reasoning and returned no text, and counts it as a skipped
    caption instead of aborting the document. It defaults to off, so the private worker still
    fails closed; only the evaluation adapter opts in, and no caption setting changes.
    """
    path = Path(pdf_path)
    if not path.is_file():
        raise FileNotFoundError(path)
    max_pdf_bytes = config.worker.max_pdf_bytes
    max_pages = config.worker.max_pages
    if enforce_worker_limits:
        max_pdf_bytes = min(max_pdf_bytes, MAX_WORKER_PDF_BYTES)
        max_pages = min(max_pages, MAX_WORKER_PAGES)
    dimensions = _pdf_dimensions(path, max_pdf_bytes, max_pages)
    sha256 = pdf_sha256(path)
    parser_identity = _inventory_parser_identity(config)
    active_store = store or S3AssetStore.from_config(config.asset_storage)
    with tracker.stage(
        "asset_inventory",
        document_sha256=sha256,
        parser_identity=parser_identity,
        cache_hit=False,
        asset_count=0,
        caption_count=0,
        caption_cost_usd=None,
        caption_reported_cost=None,
        parser_reported_cost=None,
    ) as meta:
        cached = active_store.load_inventory(user_id, sha256, parser_identity)
        if cached is not None and cached.expires_at > datetime.now(UTC):
            meta.update(cache_hit=True, asset_count=len(cached.assets), pages=cached.num_pages)
            return cached

        if config.parser.provider == "llamaparse":
            pages, sections, assets, images, parse_result = _parse_llamaparse(
                path,
                config,
                dimensions,
                client=llamaparse_client,
                image_fetcher=image_fetcher,
            )
            metadata = _get(parse_result, "job_metadata", {}) or {}
            cost = _get(metadata, "cost")
            meta["parser_reported_cost"] = (
                cost if isinstance(cost, int | float) and not isinstance(cost, bool) else None
            )
        elif config.parser.provider == "docling":
            pages, sections, assets, images, skipped_crops = _parse_docling(
                path, config, dimensions, converter=converter
            )
            meta.update(skipped_crop_count=len(skipped_crops), skipped_crops=skipped_crops)
        else:
            raise ConfigError(f"Unsupported parser provider: {config.parser.provider}")

        captions, caption_cost, reported_caption_cost, skipped_captions = _caption_inventory(
            assets,
            images,
            config,
            tracker,
            llm,
            skip_truncated=skip_truncated_captions,
        )
        inventory = DocumentInventory(
            doc_id=sha256[:12],
            sha256=sha256,
            filename=path.name,
            num_pages=len(dimensions),
            parser_identity=parser_identity,
            expires_at=datetime.now(UTC) + timedelta(hours=24),
            pages=pages,
            sections=sections,
            assets=captions,
        )
        stored = active_store.save_inventory(user_id, sha256, parser_identity, inventory, images)
        meta.update(
            asset_count=len(stored.assets),
            caption_count=sum(asset.caption is not None for asset in stored.assets),
            skipped_caption_count=len(skipped_captions),
            skipped_captions=skipped_captions,
            pages=stored.num_pages,
            caption_cost_usd=caption_cost,
            caption_reported_cost=reported_caption_cost,
        )
        return stored
