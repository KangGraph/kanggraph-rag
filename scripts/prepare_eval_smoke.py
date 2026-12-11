"""Materialize two frozen MMLongBench questions and their one original, complete PDF."""

from pathlib import Path

from kanggraph_rag.eval.io import inside, read_json, write_json
from kanggraph_rag.eval.loaders.mmlongbench_doc import download
from kanggraph_rag.eval.schemas import Dataset

SAMPLE_IDS = {
    "mmlongbench-doc:d73f0dc0be7e:0282:650c60cbd501",
    "mmlongbench-doc:d73f0dc0be7e:0287:7d0468992421",
}


def main():
    root = Path(__file__).resolve().parents[1] / "eval"
    manifest = read_json(root / "snapshots/mmlongbench-doc-200/manifest.json")
    dataset = Dataset.model_validate(manifest["dataset"])
    dataset.samples = [s for s in dataset.samples if s.sample_id in SAMPLE_IDS]
    if {s.sample_id for s in dataset.samples} != SAMPLE_IDS:
        raise ValueError("frozen smoke question IDs no longer match the snapshot")
    doc_ids = {d for sample in dataset.samples for d in sample.document_ids}
    dataset.documents = [d for d in dataset.documents if d.document_id in doc_ids]
    for doc in dataset.documents:
        download(doc.source_uri, inside(root, doc.pdf_path), doc.sha256)
    destination = root / "data/kiyara-smoke/dataset.json"
    write_json(destination, dataset.model_dump())
    print(f"Prepared {len(dataset.samples)} questions, {len(dataset.documents)} complete PDF.")
    print("Selected for small document size and integration coverage; not representative.")


if __name__ == "__main__":
    main()
