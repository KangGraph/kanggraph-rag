"""Docling-based PDF parser.

Heavy imports (torch, Docling) happen inside functions, so importing the package stays cheap.

What becomes a chunk:

* text-bearing items (text, headers, list items, code, captions, ...) become ``kind="text"``;
* tables become ``kind="table"`` with markdown text (structured tables are KAN-25);
* pictures and charts become ``kind="figure"`` with their page and bbox but no text, so KAN-25
  can crop and caption them later. They are not indexed until they have text;
* an item that spans pages is attributed to its first page and counted in the stage meta.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from ..config import ParserConfig
from ..tracker import Tracker
from ..types import BBox, Chunk, ParsedDocument

FIGURE_LABELS = {"picture", "chart"}

# Bump when what the parser keeps changes, so old cache entries are never reused.
FORMAT_VERSION = 2


def pdf_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def parser_signature(config: ParserConfig) -> str:
    """Identifies the parser and its settings. A change must never reuse a stale cache entry."""
    version = importlib.metadata.version("docling")
    return f"docling-{version};ocr={config.ocr};format={FORMAT_VERSION}"


def cache_file(cache_dir: str | Path, sha256: str, signature: str) -> Path:
    tag = hashlib.sha256(signature.encode()).hexdigest()[:8]
    return Path(cache_dir) / "parsed" / f"{sha256}-{tag}.json"


def build_converter(config: ParserConfig) -> Any:
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    options = PdfPipelineOptions()
    options.do_ocr = config.ocr
    return DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)}
    )


@contextmanager
def _untracked(**meta: Any) -> Iterator[dict[str, Any]]:
    yield dict(meta)


def parse_pdf(
    path: str | Path,
    config: ParserConfig,
    *,
    tracker: Tracker | None = None,
    cache_dir: str | Path | None = None,
    converter: Any | None = None,
) -> ParsedDocument:
    """Parse ``path`` into chunks with 1-based page numbers and top-left-origin bboxes."""
    path = Path(path)
    sha256 = pdf_sha256(path)
    doc_id = sha256[:12]
    signature = parser_signature(config)
    cached = cache_file(cache_dir, sha256, signature) if cache_dir else None

    meta_args = {"file": path.name, "doc_id": doc_id}
    stage = tracker.stage("parse", **meta_args) if tracker else _untracked(**meta_args)
    with stage as meta:
        if cached is not None and cached.exists():
            meta["cache_hit"] = True
            return ParsedDocument.from_dict(json.loads(cached.read_text(encoding="utf-8")))

        meta["cache_hit"] = False
        parsed, skipped = _convert(path, sha256, doc_id, signature, config, converter)
        meta.update(pages=parsed.num_pages, chunks=len(parsed.chunks), **skipped)
        if cached is not None:
            cached.parent.mkdir(parents=True, exist_ok=True)
            temporary = cached.with_suffix(f".{os.getpid()}.tmp")
            temporary.write_text(json.dumps(parsed.to_dict(), ensure_ascii=False), encoding="utf-8")
            temporary.replace(cached)
        return parsed


def _convert(
    path: Path,
    sha256: str,
    doc_id: str,
    signature: str,
    config: ParserConfig,
    converter: Any | None,
) -> tuple[ParsedDocument, dict[str, int]]:
    document = (converter or build_converter(config)).convert(str(path)).document
    skipped: Counter[str] = Counter()
    per_page: Counter[int] = Counter()
    chunks: list[Chunk] = []

    for item, _level in document.iterate_items():
        provenance = getattr(item, "prov", None) or []
        if not provenance:
            skipped["no_provenance"] += 1
            continue
        label = getattr(item.label, "value", item.label)
        if label in FIGURE_LABELS:
            kind, text = "figure", ""
            skipped["figures"] += 1
        elif label == "table":
            kind, text = "table", item.export_to_markdown(doc=document)
        else:
            kind, text = "text", getattr(item, "text", None) or ""
        text = text.strip()
        if not text and kind != "figure":
            skipped["empty"] += 1
            continue

        first = provenance[0]
        if len({p.page_no for p in provenance}) > 1:
            skipped["multi_page_items"] += 1
        page = first.page_no
        size = document.pages[page].size
        box = first.bbox.to_top_left_origin(page_height=size.height)
        index = per_page[page]
        per_page[page] += 1
        chunks.append(
            Chunk(
                id=f"{doc_id}-p{page}-{index}",
                doc_id=doc_id,
                page=page,
                kind=kind,
                text=text,
                bbox=BBox(box.l, box.t, box.r, box.b),
                page_width=size.width,
                page_height=size.height,
            )
        )

    parsed = ParsedDocument(
        doc_id=doc_id,
        sha256=sha256,
        filename=path.name,
        num_pages=len(document.pages),
        chunks=chunks,
        parser=signature,
    )
    return parsed, dict(skipped)
