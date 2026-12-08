"""Example third-party loader: entirely different input fields, same public contract."""

from kg_eval.io import read_json
from kg_eval.loaders.canonical import CanonicalLoader
from kg_eval.schemas import Dataset, Document, PipelineResult, Sample


class AlternateLoader(CanonicalLoader):
    def load(self):
        raw = read_json(self.path)
        samples = []
        for row in raw["items"]:
            samples.append(
                Sample(
                    sample_id=row["key"],
                    dataset_id="alternate",
                    dataset_revision="1",
                    source_row_id=row["key"],
                    document_ids=["alternate-doc"],
                    question=row["prompt"],
                    reference_answer=row["solution"],
                    answer_kind="string",
                    is_unanswerable=False,
                    gold_pages=[],
                    evidence_types=["text"],
                    evidence_status="missing",
                    page_scope="unknown",
                )
            )
        self.dataset = Dataset(
            dataset_id="alternate",
            revision="1",
            source_sha256="fixture",
            mode="fixture",
            samples=samples,
            documents=[
                Document(document_id="alternate-doc", pdf_path=raw["pdf"], source_revision="1")
            ],
        )
        return self.dataset


class AlternatePipeline:
    mode = "fixture"
    supports_retrieval = False

    def __init__(self, options, root):
        pass

    def prepare(self, documents):
        return []

    def answer(self, request):
        return PipelineResult(response_text="Extracted answer: yes\nAnswer format: String")
