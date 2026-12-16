"""Docling-based PDF parser.

Heavy imports (torch, Docling) happen inside functions, so importing the package stays cheap.

What becomes a chunk:

* text-bearing items (text, headers, list items, code, captions, ...) become ``kind="text"``;
* tables become ``kind="table"`` with markdown text;
* pictures and charts become ``kind="figure"`` with their page and bbox but no text, so they can
  be cropped and captioned separately. They are not indexed until they have text;
* an item that spans pages is attributed to its first page and counted in the stage meta.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import logging
import os
import re
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from ..config import ParserConfig
from ..tracker import Tracker
from ..types import BBox, Chunk, ParsedDocument

FIGURE_LABELS = {"picture", "chart"}
_LLAMA_JOB_STATUSES = {"pending", "running", "completed", "failed", "cancelled", "canceled"}
logger = logging.getLogger(__name__)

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
    if config.provider == "docling":
        version = _installed_version("docling")
        return f"docling-{version};ocr={config.ocr};format={FORMAT_VERSION}"
    if config.provider == "llamaparse":
        version = _installed_version("llama-cloud")
        return (
            f"llamaparse-{version};tier={config.tier};version={config.version};"
            f"format={FORMAT_VERSION}"
        )
    raise ValueError(f"Unsupported parser provider: {config.provider}")


def _installed_version(package: str) -> str:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def cache_file(cache_dir: str | Path, sha256: str, signature: str) -> Path:
    tag = hashlib.sha256(signature.encode()).hexdigest()[:8]
    return Path(cache_dir) / "parsed" / f"{sha256}-{tag}.json"


def build_converter(config: ParserConfig) -> Any:
    from importlib import import_module

    InputFormat = import_module("docling.datamodel.base_models").InputFormat
    PdfPipelineOptions = import_module("docling.datamodel.pipeline_options").PdfPipelineOptions
    document_converter = import_module("docling.document_converter")
    DocumentConverter = document_converter.DocumentConverter
    PdfFormatOption = document_converter.PdfFormatOption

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
    client: Any | None = None,
    progress: Callable[[str, int | None, int | None], None] | None = None,
) -> ParsedDocument:
    """Parse ``path`` into chunks with 1-based page numbers and top-left-origin bboxes."""
    path = Path(path)
    sha256 = pdf_sha256(path)
    doc_id = sha256[:12]
    signature = parser_signature(config)
    cached = cache_file(cache_dir, sha256, signature) if cache_dir else None

    meta_args = {
        "file": path.name,
        "doc_id": doc_id,
        "provider": config.provider,
        "tier": config.tier if config.provider == "llamaparse" else None,
        "provider_version": config.version if config.provider == "llamaparse" else None,
        "usage_raw": None,
        "reported_cost": None,
        "cost_usd": None,
    }
    stage = tracker.stage("parse", **meta_args) if tracker else _untracked(**meta_args)
    with stage as meta:
        if cached is not None and cached.exists():
            try:
                parsed = ParsedDocument.from_dict(json.loads(cached.read_text(encoding="utf-8")))
            except (OSError, ValueError, KeyError, TypeError):
                meta["cache_corrupt"] = True
            else:
                meta["cache_hit"] = True
                return parsed

        meta["cache_hit"] = False
        if config.provider == "docling":
            parsed, skipped = _convert(path, sha256, doc_id, signature, config, converter)
        elif config.provider == "llamaparse":
            parsed, skipped = _convert_llamaparse(path, sha256, doc_id, signature, config, client)
        else:
            raise ValueError(f"Unsupported parser provider: {config.provider}")
        meta.update(pages=parsed.num_pages, chunks=len(parsed.chunks), **skipped)
        if progress:
            progress("parse", parsed.num_pages, parsed.num_pages)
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


def _fetch_llamaparse_result(
    path: Path,
    config: ParserConfig,
    client: Any | None,
    *,
    expand: list[str],
) -> Any:
    if client is None:
        from llama_cloud import LlamaCloud

        # Bound individual requests and retries around the 120s parse-poll deadline.
        client = LlamaCloud(api_key=config.api_key(), timeout=10.0, max_retries=0)

    try:
        uploaded = client.files.create(file=str(path), purpose="parse")
    except BaseException as exc:
        raise RuntimeError("LlamaParse could not parse this PDF") from exc
    job = None
    result = None
    primary_error: BaseException | None = None
    try:
        job = client.parsing.create(
            file_id=uploaded.id,
            tier=config.tier,
            version=config.version,
            disable_cache=True,
        )
        client.parsing.wait_for_completion(job.id, timeout=config.timeout_s)
        result = client.parsing.get(job.id, expand=expand)
    except BaseException as exc:
        primary_error = exc
    finally:
        cleanup_error = _delete_llama_resources(client, uploaded.id, job)
        if cleanup_error is not None:
            raise RuntimeError("LlamaCloud data cleanup could not be confirmed") from cleanup_error
    if primary_error is not None:
        raise RuntimeError("LlamaParse could not parse this PDF") from primary_error
    return result


def _convert_llamaparse(
    path: Path,
    sha256: str,
    doc_id: str,
    signature: str,
    config: ParserConfig,
    client: Any | None,
) -> tuple[ParsedDocument, dict[str, int]]:
    result = _fetch_llamaparse_result(path, config, client, expand=["markdown"])
    pages = getattr(getattr(result, "markdown", None), "pages", None) or []
    if not pages:
        raise RuntimeError("LlamaParse returned no page text")

    chunks: list[Chunk] = []
    per_page: Counter[int] = Counter()
    skipped: Counter[str] = Counter()
    for position, page_result in enumerate(pages, start=1):
        reported_page = getattr(page_result, "page_number", None)
        page = reported_page if isinstance(reported_page, int) and reported_page > 0 else position
        text = (getattr(page_result, "markdown", None) or "").strip()
        if not text:
            skipped["empty"] += 1
            continue
        blocks = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
        for block in blocks:
            kind = "table" if _is_markdown_table(block) else "text"
            index = per_page[page]
            per_page[page] += 1
            chunks.append(
                Chunk(
                    id=f"{doc_id}-p{page}-{index}",
                    doc_id=doc_id,
                    page=page,
                    kind=kind,
                    text=block,
                )
            )

    return (
        ParsedDocument(
            doc_id=doc_id,
            sha256=sha256,
            filename=path.name,
            num_pages=len(pages),
            chunks=chunks,
            parser=signature,
        ),
        dict(skipped),
    )


def _is_markdown_table(text: str) -> bool:
    lines = text.splitlines()
    return len(lines) > 1 and any(re.fullmatch(r"\s*\|?\s*:?-{3,}.*", line) for line in lines)


def _llama_job_status(response: Any) -> str | None:
    value = getattr(getattr(response, "job", None), "status", None)
    state = str(getattr(value, "value", value)).lower()
    return state if state in _LLAMA_JOB_STATUSES else None


def _delete_llama_resources(client: Any, file_id: str, job: Any | None) -> BaseException | None:
    cleanup_error = None
    if job is not None:
        try:
            state = _llama_job_status(client.parsing.get(job.id))
            logger.info("LlamaCloud cleanup stage=parse provider_status=%s", state or "unknown")
            if state not in {"completed", "failed", "cancelled", "canceled"}:
                client.parsing.cancel(job.id)
                state = _llama_job_status(client.parsing.get(job.id))
                logger.info("LlamaCloud cleanup stage=parse provider_status=%s", state or "unknown")
            if state in {"completed", "failed", "cancelled", "canceled"}:
                client.parsing.delete(job_id=job.id)
            else:
                cleanup_error = RuntimeError("parse job is still running")
        except BaseException as exc:
            cleanup_error = exc
    try:
        client.files.delete(file_id=file_id)
    except BaseException as exc:
        cleanup_error = cleanup_error or exc
    return cleanup_error
