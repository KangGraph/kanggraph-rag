"""Regenerate eight synthetic QA cases and a blank three-page PDF; no API calls."""

import json
from pathlib import Path

from pypdf import PdfWriter

HERE = Path(__file__).parent
writer = PdfWriter()
for _ in range(3):
    writer.add_blank_page(width=300, height=400)
writer.write(HERE / "demo.pdf")

cases = [
    ("integer", "8", [1], ["text"], "8", "Integer", [1]),
    ("float", "12.5%", [2], ["table"], "0.125", "Float", [2]),
    ("string", "Revenue", [1, 3], ["chart"], "Revenue", "String", [1, 2, 3]),
    ("list", ["blue", "green"], [3], ["image"], "['green', 'blue']", "List", [2, 3]),
    ("string", "Overview", [2], ["layout"], "Overview", "String", [2]),
    ("integer", "2", [2, 3], ["text", "table"], "3", "Integer", [1, 2]),
    ("unanswerable", "Not answerable", [], [], "Not answerable", "String", []),
    ("unanswerable", "Not answerable", [], [], "42", "Integer", [1]),
]
samples, responses = [], {}
for i, (kind, answer, pages, types, pred, fmt, retrieved) in enumerate(cases):
    sample_id = f"demo-{i}"
    samples.append(
        {
            "sample_id": sample_id,
            "dataset_id": "synthetic-demo",
            "dataset_revision": "v1",
            "source_row_id": str(i),
            "document_ids": ["demo"],
            "question": f"Synthetic contract example {i}; this is not a PDF comprehension task.",
            "reference_answer": answer,
            "answer_kind": kind,
            "is_unanswerable": kind == "unanswerable",
            "gold_pages": [{"document_id": "demo", "page_number": p} for p in pages],
            "evidence_types": types,
            "evidence_status": "not_applicable" if not pages else "valid",
            "page_scope": "unanswerable" if not pages else "single" if len(pages) == 1 else "cross",
        }
    )
    responses[sample_id] = {
        "response_text": f"Extracted answer: {pred}\nAnswer format: {fmt}",
        "retrieved_pages": [{"document_id": "demo", "page_number": p} for p in retrieved],
        "citations": [],
        "usage": [
            {
                "call_id": f"synthetic-{i}",
                "stage": "generation",
                "provider": "fixture",
                "model": "canned-v1",
                "status": "synthetic",
            }
        ],
    }
dataset = {
    "dataset_id": "synthetic-demo",
    "revision": "v1",
    "source_sha256": "filled-by-loader",
    "mode": "fixture",
    "samples": samples,
    "documents": [
        {"document_id": "demo", "pdf_path": "examples/demo.pdf", "source_revision": "v1"}
    ],
}
for name, value in (("dataset.json", dataset), ("responses.json", responses)):
    (HERE / name).write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
