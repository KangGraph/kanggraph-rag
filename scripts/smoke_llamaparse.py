"""Verify LlamaParse against a generated synthetic PDF."""

from __future__ import annotations

import importlib.metadata
import json
import math
import tempfile
import time
from pathlib import Path
from typing import Any

from llama_cloud import LlamaCloud
from synthetic_document_fixtures import make_multimodal_pdf

from kanggraph_rag.config import load_config
from kanggraph_rag.parsing.docling_parser import parse_pdf, parser_signature, pdf_sha256
from kanggraph_rag.tracker import Tracker

ROOT = Path(__file__).parents[1]
CONFIG = ROOT / "kanggraph-rag.worker-glm-5.3-flash.toml"
DEFAULT_OUTPUT = ROOT / "runs/managed-service-probes/llamaparse.json"
TEXT_MARKER = "SYNTHETIC-TEXT-ALPHA"
TABLE_MARKERS = {"Metric", "Synthetic sample", "17", "Visible circles", "1"}
SYNTHETIC_RASTER_BOUNDS = (72, 144, 200, 272)


def _get(value: Any, key: str, default: Any = None) -> Any:
    return value.get(key, default) if isinstance(value, dict) else getattr(value, key, default)


def _call_safely(label: str, function: Any, *args: Any, **kwargs: Any) -> Any:
    try:
        return function(*args, **kwargs)
    except Exception as exc:
        raise RuntimeError(f"LlamaParse {label} failed ({type(exc).__name__})") from None


def _bbox_summary(boxes: Any) -> list[dict[str, int | float]] | None:
    if not boxes:
        return None
    summary: list[dict[str, int | float]] = []
    for box in boxes:
        values = {key: _get(box, key) for key in ("x", "y", "w", "h")}
        if all(
            isinstance(value, int | float) and math.isfinite(value) for value in values.values()
        ):
            summary.append(values)
    return summary or None


def _bbox_within_synthetic_raster(bbox: dict[str, int | float]) -> bool:
    left, top, right, bottom = SYNTHETIC_RASTER_BOUNDS
    return (
        bbox["x"] >= left
        and bbox["y"] >= top
        and bbox["x"] + bbox["w"] <= right
        and bbox["y"] + bbox["h"] <= bottom
    )


class _FilesProxy:
    def __init__(self, sdk: LlamaCloud) -> None:
        self._sdk = sdk

    def create(self, **kwargs: Any) -> Any:
        return _call_safely("upload", self._sdk.files.create, **kwargs)

    def delete(self, **kwargs: Any) -> Any:
        return _call_safely("file cleanup", self._sdk.files.delete, **kwargs)


class _ParsingProxy:
    def __init__(self, owner: _LlamaCapture, sdk: LlamaCloud) -> None:
        self._owner = owner
        self._sdk = sdk

    def create(self, **kwargs: Any) -> Any:
        kwargs["output_options"] = {"images_to_save": ["layout"]}
        return _call_safely("job creation", self._sdk.parsing.create, **kwargs)

    def wait_for_completion(self, *args: Any, **kwargs: Any) -> Any:
        return _call_safely("job polling", self._sdk.parsing.wait_for_completion, *args, **kwargs)

    def get(self, job_id: str, *, expand: Any = None, **kwargs: Any) -> Any:
        requested = ["markdown", "items", "images_content_metadata"] if expand else None
        result = _call_safely(
            "result retrieval", self._sdk.parsing.get, job_id, expand=requested, **kwargs
        )
        if expand:
            self._owner.provider_result = result
        return result

    def delete(self, **kwargs: Any) -> Any:
        return _call_safely("job cleanup", self._sdk.parsing.delete, **kwargs)

    def cancel(self, *args: Any, **kwargs: Any) -> Any:
        return _call_safely("job cancellation", self._sdk.parsing.cancel, *args, **kwargs)


class _LlamaCapture:
    """Capture structured provider fields while the existing adapter parses markdown."""

    def __init__(self, config: Any) -> None:
        sdk = LlamaCloud(api_key=config.parser.api_key(), timeout=10.0, max_retries=0)
        self.provider_result: Any = None
        self.files = _FilesProxy(sdk)
        self.parsing = _ParsingProxy(self, sdk)


def _provider_summary(provider_result: Any) -> tuple[dict[str, Any], dict[str, int]]:
    item_pages = _get(_get(provider_result, "items"), "pages", []) or []
    pages: list[dict[str, Any]] = []
    kinds: dict[str, int] = {}
    text_marker_found = False
    table_values_found: set[str] = set()
    image_bboxes = 0
    table_bboxes = 0
    all_bbox_count = 0

    for page in item_pages:
        items: list[dict[str, Any]] = []
        page_items = _get(page, "items", []) or []
        for item in page_items:
            kind = str(_get(item, "type", "unknown"))
            kinds[kind] = kinds.get(kind, 0) + 1
            bbox = _bbox_summary(_get(item, "bbox"))
            all_bbox_count += bbox is not None
            if kind == "image":
                image_bboxes += bbox is not None
            if kind == "table":
                table_bboxes += bbox is not None
                for row in _get(item, "rows", []) or []:
                    table_values_found.update(str(cell) for cell in row)
            markdown = ""
            if kind in {"text", "heading", "header", "list_item"}:
                markdown = str(_get(item, "md", "") or _get(item, "value", ""))
                text_marker_found |= TEXT_MARKER in markdown
            items.append(
                {
                    "type": kind,
                    "bbox_page_points": bbox,
                    **({"rows": _get(item, "rows", [])} if kind == "table" else {}),
                    **(
                        {"synthetic_text_marker_present": TEXT_MARKER in markdown}
                        if kind in {"text", "heading", "header", "list_item"}
                        else {}
                    ),
                }
            )
        pages.append(
            {
                "page_number": _get(page, "page_number"),
                "page_width_points": _get(page, "page_width"),
                "page_height_points": _get(page, "page_height"),
                "success": _get(page, "success", True),
                "items": items,
            }
        )

    image_metadata = _get(provider_result, "images_content_metadata")
    images = _get(image_metadata, "images", []) or []
    image_records = [
        {
            "category": _get(image, "category"),
            "content_type": _get(image, "content_type"),
            "size_bytes": _get(image, "size_bytes"),
            "bbox_page_points": _bbox_summary([_get(image, "bbox")]),
        }
        for image in images
    ]
    raster_region_image_count = sum(
        _bbox_within_synthetic_raster(image["bbox_page_points"][0])
        for image in image_records
        if image["bbox_page_points"]
    )
    summary = {
        "pages": pages,
        "item_counts_by_type": kinds,
        "saved_image_metadata_count": _get(image_metadata, "total_count", len(images)),
        "saved_images": image_records,
        "verification": {
            "text_marker_found": text_marker_found,
            "table_values_found": sorted(TABLE_MARKERS & table_values_found),
            "table_values_complete": TABLE_MARKERS <= table_values_found,
            "image_item_count": kinds.get("image", 0),
            "image_item_has_bbox": image_bboxes > 0,
            "table_item_has_bbox": table_bboxes > 0,
            "saved_image_metadata_in_synthetic_raster_region": raster_region_image_count,
            "items_with_bbox": all_bbox_count,
        },
    }
    return summary, kinds


def run() -> dict[str, Any]:
    config = load_config(CONFIG)
    if (
        config.parser.provider != "llamaparse"
        or config.llm.base_url != "https://kiyararouter.web.id/v1"
    ):
        raise RuntimeError("Expected the checked-in worker profile")

    DEFAULT_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="managed-service-probe-") as temporary:
        pdf = Path(temporary) / "synthetic-multimodal.pdf"
        make_multimodal_pdf(pdf)
        digest = pdf_sha256(pdf)
        capture = _LlamaCapture(config)
        with Tracker.create(
            config.paths.runs_dir,
            pricing=config.llm.pricing,
            label="managed-service-llamaparse-verification",
            embedding_pricing=config.embedding.pricing,
        ) as tracker:
            started = time.perf_counter()
            adapted = parse_pdf(pdf, config.parser, tracker=tracker, client=capture)
            elapsed_seconds = time.perf_counter() - started

        raw, provider_kinds = _provider_summary(capture.provider_result)
        adapter_kinds: dict[str, int] = {}
        adapter_bbox_count = 0
        for chunk in adapted.chunks:
            adapter_kinds[chunk.kind] = adapter_kinds.get(chunk.kind, 0) + 1
            adapter_bbox_count += chunk.bbox is not None
        adapter_table_count = adapter_kinds.get("table", 0)
        checks = raw["verification"]
        adapter_text_contains_table_value = any("17" in chunk.text for chunk in adapted.chunks)
        passed = (
            len(raw["pages"]) == 1
            and adapted.num_pages == 1
            and checks["text_marker_found"]
            and checks["table_values_complete"]
            and checks["table_item_has_bbox"]
            and checks["saved_image_metadata_in_synthetic_raster_region"] > 0
        )
        evidence = {
            "status": "passed" if passed else "failed",
            "profile": CONFIG.name,
            "provider": "LlamaParse",
            "library_version": importlib.metadata.version("llama-cloud"),
            "parser_signature": parser_signature(config.parser),
            "configured": {
                "tier": config.parser.tier,
                "version": config.parser.version,
                "worker_poll_timeout_seconds": config.parser.timeout_s,
                "SDK_request_timeout_seconds": 10.0,
                "SDK_retries": 0,
                "worker_max_pdf_bytes": config.worker.max_pdf_bytes,
                "worker_max_pages": config.worker.max_pages,
            },
            "observed": {
                "synthetic_pdf_sha256": digest,
                "synthetic_pdf_bytes": pdf.stat().st_size,
                "provider_pages": len(raw["pages"]),
                "parse_and_cleanup_seconds": round(elapsed_seconds, 4),
                "cleanup": "provider file and job delete calls returned without error",
                "provider_item_counts": provider_kinds,
                "adapter_num_pages": adapted.num_pages,
                "adapter_chunk_count": len(adapted.chunks),
                "adapter_chunk_counts_by_kind": adapter_kinds,
                "adapter_chunks_with_bbox": adapter_bbox_count,
                "adapter_table_chunks": adapter_table_count,
                "adapter_text_contains_table_value_17": adapter_text_contains_table_value,
                "adapter_represents_image_as_figure": adapter_kinds.get("figure", 0) > 0,
            },
            "limits": {
                "documented": {
                    "file_size": "Parse max 512 MB",
                    "page_count": "10,000 pages after selection by default",
                    "per_page": "At most 35 largest images extracted; text beyond 64 KB dropped",
                    "rate": (
                        "500 Parse job creations per 10 seconds per organization; "
                        "50 file uploads per second per project"
                    ),
                    "job_timeout": (
                        "Base up to 7,200 seconds plus up to 300 seconds per page, configurable"
                    ),
                    "source": (
                        "https://developers.llamaindex.ai/llamaparse/general/limitations/; "
                        "https://developers.llamaindex.ai/llamaparse/general/rate_limits/"
                    ),
                },
                "configured": {
                    "file_size": config.worker.max_pdf_bytes,
                    "page_count": config.worker.max_pages,
                    "poll_timeout_seconds": config.parser.timeout_s,
                    "SDK_timeout_seconds": 10.0,
                    "SDK_retries": 0,
                },
                "observed": (
                    "one generated 1-page PDF; no size, rate, or timeout limit was stress-tested"
                ),
            },
            "raw_provider_structured_evidence": raw,
            "worker_adapter": {
                "behavior": (
                    "existing adapter consumes markdown pages; provider table/image structure "
                    "and bboxes are not mapped into table/figure chunks"
                ),
                "chunks": [
                    {
                        "page": chunk.page,
                        "kind": chunk.kind,
                        "bbox_present": chunk.bbox is not None,
                        "synthetic_text_marker_present": TEXT_MARKER in chunk.text,
                        "table_value_17_present": "17" in chunk.text,
                    }
                    for chunk in adapted.chunks
                ],
            },
            "privacy_note": (
                "Synthetic-only content; presigned URLs, raw provider payloads, "
                "and secrets omitted."
            ),
        }
        DEFAULT_OUTPUT.write_text(
            json.dumps(evidence, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        return evidence


def main() -> None:
    evidence = run()
    print(json.dumps(evidence, indent=2, ensure_ascii=False))
    if evidence["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
