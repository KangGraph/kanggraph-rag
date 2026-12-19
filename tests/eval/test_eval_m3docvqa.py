import importlib.util
import json
from pathlib import Path

from pypdf import PdfWriter

from kanggraph_rag.eval.loaders.canonical import CanonicalLoader

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "m3docvqa_30" / "build.py"
SPEC = importlib.util.spec_from_file_location("m3docvqa_build", SCRIPT)
build = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(build)


def test_pinned_selection_builds_a_loadable_cross_pdf_dataset(tmp_path):
    selection = json.loads((build.HERE / "selection.json").read_text(encoding="utf-8"))
    row = {
        "question": "placeholder",
        "answers": [{"answer": "placeholder", "modality": "text"}],
        "metadata": {"type": "Compose"},
        "supporting_context": [{"doc_part": "text"}],
    }
    dataset = build.assemble(selection, {q["qid"]: row for q in selection["questions"]})

    assert len(dataset["samples"]) == 30
    for sample in dataset["samples"]:
        gold = sample["raw_metadata"]["gold_documents"]
        decoys = sample["raw_metadata"]["decoy_documents"]
        assert len(gold) >= 2
        assert len(sample["document_ids"]) == 5
        assert sorted(sample["document_ids"]) == sorted(gold + decoys)

    for document in dataset["documents"]:
        path = tmp_path / document["pdf_path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        writer = PdfWriter()
        writer.add_blank_page(width=612, height=792)
        writer.write(path)
    (tmp_path / "dataset.json").write_text(json.dumps(dataset), encoding="utf-8")
    loader = CanonicalLoader({"source_path": "dataset.json"}, tmp_path)
    loader.load()
    loaded = loader.materialize({d["document_id"] for d in dataset["documents"]})
    assert len(loaded.documents) == len(selection["pages"])
