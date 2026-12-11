from pathlib import Path

from pypdf import PdfReader

from kanggraph_rag.eval.io import file_hash, inside, read_json
from kanggraph_rag.eval.schemas import Dataset


class CanonicalLoader:
    """Load a locally prepared dataset in the public schema; also used by the demo."""

    def __init__(self, options: dict, root: Path):
        self.path = inside(root, options["source_path"])
        self.root = root

    def load(self):
        self.dataset = Dataset.model_validate(read_json(self.path))
        self.dataset.source_sha256 = file_hash(self.path)
        return self.dataset

    def materialize(self, document_ids):
        for doc in self.dataset.documents:
            if doc.document_id not in document_ids:
                continue
            path = inside(self.root, doc.pdf_path)
            checksum = file_hash(path)
            if doc.sha256 and checksum != doc.sha256:
                raise ValueError(f"PDF checksum mismatch: {doc.document_id}")
            doc.sha256 = checksum
            doc.page_count = len(PdfReader(path).pages)
        docs = {d.document_id: d for d in self.dataset.documents}
        for sample in self.dataset.samples:
            if any(
                docs[p.document_id].page_count is not None
                and p.page_number > docs[p.document_id].page_count
                for p in sample.gold_pages
            ):
                if not sample.is_unanswerable:
                    sample.evidence_status = "invalid"
                    sample.page_scope = "unknown"
                if "invalid_evidence_pages" not in sample.validation_issues:
                    sample.validation_issues.append("invalid_evidence_pages")
        return self.dataset
