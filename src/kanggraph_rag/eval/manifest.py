from pathlib import Path

from kanggraph_rag.eval.config import Config
from kanggraph_rag.eval.io import (
    digest,
    file_hash,
    inside,
    plugin,
    read_json,
    write_json,
    write_jsonl,
)
from kanggraph_rag.eval.sampling import select
from kanggraph_rag.eval.schemas import Dataset

SCHEMA_VERSION = 1


def prepare(config: Config, root: Path):
    directory = inside(root, config.manifest_dir)
    if (directory / "manifest.json").exists():
        frozen = read_manifest(directory / "manifest.json")
        saved = frozen["preparation_config"]
        # Schema-1 snapshots retain their original package name and content hash.
        dataset_config = dict(saved["dataset"])
        if dataset_config["factory"].startswith("kg_eval."):
            dataset_config["factory"] = dataset_config["factory"].replace(
                "kg_eval.", "kanggraph_rag.eval.", 1
            )
        if {**saved, "dataset": dataset_config} != preparation_config(config):
            raise ValueError(
                "existing manifest belongs to different preparation settings; use a new directory"
            )
        verify_pdfs(frozen, root)
        return frozen
    loader = plugin(config.dataset.factory)(config.dataset.options, root)
    dataset: Dataset = loader.load()
    materialized = set()
    # Newly inspected documents can reveal out-of-range pages. Recompute the profile
    # and selection until all selected PDFs have been checked. This loop is bounded.
    for _ in range(len(dataset.documents) + 1):
        chosen, distribution = select(dataset.samples, **config.sampling.model_dump())
        doc_ids = sorted({d for s in chosen for d in s.document_ids})
        missing = set(doc_ids) - materialized
        if not missing:
            break
        dataset = loader.materialize(sorted(missing))
        materialized.update(missing)
    else:
        raise ValueError("PDF validation and subset selection did not converge")
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / "distribution.json", distribution)
    issues = [
        {"sample_id": s.sample_id, "issues": s.validation_issues}
        for s in dataset.samples
        if s.validation_issues
    ]
    validation = {
        "population_size": len(dataset.samples),
        "issues": issues,
        "pdfs_validated": len(materialized),
        "population_pdf_validation_complete": len(materialized) == len(dataset.documents),
        "note": (
            "Population profile uses source metadata plus inspected PDFs. "
            "All selected PDFs are validated."
        ),
    }
    write_json(directory / "validation.json", validation)
    if not distribution["passed"]:
        raise ValueError(
            "subset fails proportionality/coverage checks; "
            "see distribution.json; no manifest frozen"
        )
    selected = Dataset(
        dataset_id=dataset.dataset_id,
        revision=dataset.revision,
        source_sha256=dataset.source_sha256,
        mode=dataset.mode,
        samples=chosen,
        documents=[d for d in dataset.documents if d.document_id in doc_ids],
    )
    content = {
        "schema_version": SCHEMA_VERSION,
        "preparation_config": preparation_config(config),
        "dataset": selected.model_dump(),
        "distribution": distribution,
        "validation": validation,
        "page_convention": "physical_pdf_1_based",
    }
    content["manifest_hash"] = digest(content)
    verify_pdfs(content, root)
    write_jsonl(directory / "questions.jsonl", [s.model_dump() for s in chosen])
    write_jsonl(directory / "documents.jsonl", [d.model_dump() for d in selected.documents])
    # The authoritative manifest is written last, only after validation succeeds.
    write_json(directory / "manifest.json", content)
    return content


def preparation_config(config):
    return {"dataset": config.dataset.model_dump(), "sampling": config.sampling.model_dump()}


def read_manifest(path: Path):
    data = read_json(path)
    value = data.pop("manifest_hash")
    if data.get("schema_version") != SCHEMA_VERSION or digest(data) != value:
        raise ValueError("manifest version/hash mismatch")
    data["manifest_hash"] = value
    Dataset.model_validate(data["dataset"])
    return data


def verify_pdfs(manifest, root):
    dataset = Dataset.model_validate(manifest["dataset"])
    for document in dataset.documents:
        if not document.sha256 or not document.page_count:
            raise ValueError(f"document not materialized: {document.document_id}")
        if file_hash(inside(root, document.pdf_path)) != document.sha256:
            raise ValueError(f"document hash mismatch: {document.document_id}")
