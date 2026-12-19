"""Rebuild the 30-question cross-PDF evaluation set.

usage: uv run python scripts/m3docvqa_30/build.py

The question list and the Wikipedia page versions are pinned in selection.json. Question and answer
text is downloaded from MultimodalQA, and the pages are printed to PDF, both into the ignored
eval/data/ folder. PDFs that are already there are kept.
"""

import gzip
import hashlib
import json
import subprocess
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
EVAL = HERE.parents[1] / "eval"
OUT = EVAL / "data" / "m3docvqa-30"
MMQA_URL = (
    "https://raw.githubusercontent.com/allenai/multimodalqa/"
    "4dd14328c6d02a4daa357cc6032915a0b14602e3/dataset/MMQA_dev.jsonl.gz"
)
MMQA_SHA256 = "2e348ca574b2dc368e84671709689070f943a59f2e08e6b6e374705deb712d31"
DATASET_ID = "mmqa-crosspage-30"
REVISION = "wikipedia-as-of-2021-04-01"


def load_questions(cache: Path) -> dict[str, dict]:
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        request = urllib.request.Request(MMQA_URL, headers={"User-Agent": "dataset-build/1.0"})
        with urllib.request.urlopen(request, timeout=120) as response:
            cache.write_bytes(response.read())
    if hashlib.sha256(cache.read_bytes()).hexdigest() != MMQA_SHA256:
        raise SystemExit(f"{cache} is not the pinned MultimodalQA file; delete it and run again")
    with gzip.open(cache, "rt", encoding="utf-8") as lines:
        return {row["qid"]: row for row in map(json.loads, lines)}


def assemble(selection: dict, rows: dict[str, dict]) -> dict:
    """Join the pinned selection with the question rows, in the harness's canonical format."""
    documents = [
        {
            "document_id": name,
            "pdf_path": f"data/m3docvqa-30/pdfs/{name}.pdf",
            "source_uri": page["url"],
            "source_revision": str(page["revid"]),
        }
        for name, page in selection["pages"].items()
    ]
    samples = []
    for picked in selection["questions"]:
        row = rows[picked["qid"]]
        answers = [answer["answer"] for answer in row["answers"]]
        answer = answers[0] if len(answers) == 1 else answers
        if len(answers) > 1:
            kind = "list"
        else:
            kind = "integer" if str(answer).isdigit() else "string"
        samples.append(
            {
                "sample_id": picked["sample_id"],
                "dataset_id": DATASET_ID,
                "dataset_revision": REVISION,
                "source_row_id": picked["qid"],
                "document_ids": picked["document_ids"],
                "question": row["question"],
                "reference_answer": answer,
                "answer_kind": kind,
                "is_unanswerable": False,
                "gold_pages": [],
                "evidence_types": sorted({c["doc_part"] for c in row["supporting_context"]}),
                "evidence_status": "missing",
                "page_scope": "unknown",
                "raw_metadata": {
                    "gold_documents": picked["gold_documents"],
                    "decoy_documents": picked["decoy_documents"],
                    "question_type": row["metadata"]["type"],
                    "answer_from": row["answers"][0].get("modality"),
                },
            }
        )
    return {
        "dataset_id": DATASET_ID,
        "revision": REVISION,
        "source_sha256": "",
        "documents": documents,
        "samples": samples,
    }


def main() -> None:
    selection_file = HERE / "selection.json"
    selection = json.loads(selection_file.read_text(encoding="utf-8"))
    rows = load_questions(EVAL / "data" / "cache" / "multimodalqa" / "MMQA_dev.jsonl.gz")
    OUT.mkdir(parents=True, exist_ok=True)
    text = json.dumps(assemble(selection, rows), indent=1, ensure_ascii=False)
    (OUT / "dataset.json").write_text(text, encoding="utf-8")

    pdfs = OUT / "pdfs"

    def missing() -> list[str]:
        return [name for name in selection["pages"] if not (pdfs / f"{name}.pdf").exists()]

    if missing():
        render = str(HERE / "render.mjs")
        subprocess.run(["node", render, str(selection_file), str(pdfs)], check=True)
    if missing():
        raise SystemExit(f"pages not rendered: {', '.join(missing())}")
    print(f"{OUT}: {len(selection['questions'])} questions, {len(selection['pages'])} PDFs")


if __name__ == "__main__":
    main()
