"""One real backend question, without extraction or benchmark scoring."""

import re
import time

from pydantic import ValidationError

from kanggraph_rag.eval.io import inside, write_json
from kanggraph_rag.eval.manifest import prepare
from kanggraph_rag.eval.pipelines.backend import BackendPipeline
from kanggraph_rag.eval.schemas import Dataset, PipelineRequest
from kanggraph_rag.eval.tracker import Tracker


def backend_smoke(config, root, sample_id, run_id, accept_processing):
    if not accept_processing:
        raise ValueError("backend-smoke requires --accept-processing to upload and process the PDF")
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", run_id):
        raise ValueError("invalid run ID")
    directory = inside(root, config.run.output_dir) / run_id
    if directory.exists():
        raise ValueError("run directory already exists; choose a new run ID")
    if (
        config.pipeline
        and config.pipeline.factory != "kanggraph_rag.eval.pipelines.backend:BackendPipeline"
    ):
        raise ValueError("backend-smoke requires the backend adapter or no pipeline configuration")
    manifest = prepare(config, root)
    dataset = Dataset.model_validate(manifest["dataset"])
    sample = next((s for s in dataset.samples if s.sample_id == sample_id), None)
    if sample is None:
        raise ValueError("sample ID is not in the selected manifest")
    if len(sample.document_ids) != 1:
        raise ValueError("backend smoke requires a single-document question")
    documents = [d for d in dataset.documents if d.document_id in sample.document_ids]
    options = dict(config.pipeline.options) if config.pipeline else {}
    options["accept_processing"] = True
    directory.mkdir(parents=True)
    begin = time.monotonic()
    with Tracker(directory / "tracker.jsonl") as tracker:
        tracker.append(
            "backend_smoke_header",
            sample_id,
            manifest_hash=manifest["manifest_hash"],
            run_id=run_id,
            mode="backend_integration",
            options=options,
        )
        pipeline = None
        try:
            pipeline = BackendPipeline(
                options,
                root,
                event=lambda **data: tracker.append("backend_status", sample_id, **data),
            )
            pipeline.prepare(documents)
            output = pipeline.answer(
                PipelineRequest(sample_id=sample_id, question=sample.question, documents=documents)
            )
            result = {
                "status": "complete",
                "mode": "backend_integration",
                "sample_id": sample_id,
                "manifest_hash": manifest["manifest_hash"],
                "pipeline": output.model_dump(),
                "backend_document_ids": pipeline.backend_ids,
                "backend_chat_ids": pipeline.chat_ids,
                "chat_model_ids": pipeline.chat_model_ids,
                "upload_timings_ms": pipeline.upload_timings_ms,
                "total_ms": (time.monotonic() - begin) * 1000,
                "accuracy": None,
                "f1": None,
                "recall_at_k": None,
                "cost_usd": None,
                "metric_availability": {
                    "accuracy_f1": "not_scored: backend smoke omits extraction/scoring",
                    "recall_at_k": (
                        "unsupported: API exposes citations but no ranked retrieved pages"
                    ),
                    "cost_usd": "unsupported: API exposes no provider usage or cost",
                    "latency": (
                        "measured: upload and combined indexing/answer request; "
                        "internal stages unavailable"
                    ),
                },
                "note": (
                    "Integration only. No answer extraction/scoring; "
                    "retrieval and usage unavailable."
                ),
            }
            tracker.append("backend_smoke_result", sample_id, result=result)
            write_json(directory / "result.json", result)
        except Exception as error:
            # Validation errors can include response inputs. Persist only the type.
            message = (
                str(error)
                if isinstance(error, (RuntimeError, ValueError))
                and not isinstance(error, ValidationError)
                else "invalid backend response or configuration"
            )
            tracker.append(
                "backend_smoke_failed",
                sample_id,
                error_type=type(error).__name__,
                message=message,
                elapsed_ms=(time.monotonic() - begin) * 1000,
            )
            raise RuntimeError(f"backend smoke failed: {message}") from None
        finally:
            if pipeline is not None:
                pipeline.close()
    return directory, result
