from pathlib import Path

from kanggraph_rag.eval.io import inside, read_json
from kanggraph_rag.eval.schemas import PipelineRequest, PipelineResult


class FixturePipeline:
    mode = "fixture"
    supports_retrieval = True

    def __init__(self, options: dict, root: Path):
        self.records = read_json(inside(root, options["responses_path"]))

    def prepare(self, documents):
        return []

    def answer(self, request: PipelineRequest):
        # Independent canned outputs; no gold dataset is accessible to this adapter.
        return PipelineResult.model_validate(self.records[request.sample_id])
