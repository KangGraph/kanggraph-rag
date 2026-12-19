import inspect
import re
import time
import uuid
from pathlib import Path

import yaml

from kanggraph_rag.eval import __version__
from kanggraph_rag.eval.io import digest, file_hash, inside, plugin, write_json
from kanggraph_rag.eval.manifest import prepare
from kanggraph_rag.eval.metrics import page_recall
from kanggraph_rag.eval.pipelines.protocol import StageError
from kanggraph_rag.eval.reporting import export
from kanggraph_rag.eval.schemas import (
    Dataset,
    EvaluationResult,
    Extraction,
    PipelineRequest,
    PipelineResult,
    PreparationResult,
)
from kanggraph_rag.eval.scoring import FAILURE, VERSION, score_answer
from kanggraph_rag.eval.tracker import Tracker


def implementation_hash(config, root):
    package = Path(__file__).parent
    sources = {
        p.relative_to(package).as_posix(): file_hash(p)
        for p in sorted(package.rglob("*"))
        if p.suffix in (".py", ".md")
    }
    for spec in (config.dataset, config.pipeline, config.extractor):
        if spec is None:
            continue
        cls = plugin(spec.factory)
        sources[spec.factory] = file_hash(Path(inspect.getfile(cls)))
        for key, value in spec.options.items():
            if key.endswith("_path") and isinstance(value, str):
                sources[f"{spec.factory}/{key}"] = file_hash(inside(root, value))
    return digest(sources)


def run(config, root: Path, run_id=None, resume=None, _checkpoint=lambda stage: None):
    if not config.pipeline or not config.extractor:
        raise ValueError("run requires a pipeline and extractor configuration")
    if run_id and resume:
        raise ValueError("choose either run_id or resume")
    identity = resume or run_id or uuid.uuid4().hex[:12]
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", identity):
        raise ValueError("invalid run ID")
    directory = inside(root, config.run.output_dir) / identity
    if resume and not (directory / "tracker.jsonl").is_file():
        raise ValueError("cannot resume a missing run")
    if not resume and directory.exists():
        raise ValueError("run directory already exists; use --resume or a new ID")
    manifest = prepare(config, root)
    dataset = Dataset.model_validate(manifest["dataset"])
    selected = select_samples(config, dataset)
    pipeline = plugin(config.pipeline.factory)(config.pipeline.options, root)
    extractor = plugin(config.extractor.factory)(config.extractor.options, root)
    expected_dataset = "fixture" if config.run.mode == "fixture" else "benchmark"
    if (
        dataset.mode != expected_dataset
        or pipeline.mode != config.run.mode
        or extractor.mode != config.run.mode
    ):
        raise ValueError("run mode must match dataset, pipeline and extractor modes")
    if config.run.mode == "live" and config.run.max_attempts_per_stage != 1:
        raise ValueError("live runs require max_attempts_per_stage: 1; paid retries are explicit")
    pipeline_metadata = pipeline.describe() if hasattr(pipeline, "describe") else {}
    extractor_metadata = extractor.describe() if hasattr(extractor, "describe") else {}
    frozen_config = config.model_dump()
    fingerprint = digest(
        {
            "config": frozen_config,
            "manifest": manifest["manifest_hash"],
            "implementation": implementation_hash(config, root),
            "scorer": VERSION,
            "pipeline_metadata": pipeline_metadata,
            "extractor_metadata": extractor_metadata,
        }
    )
    directory.mkdir(parents=True, exist_ok=True)
    invocation = time.perf_counter()
    with Tracker(directory / "tracker.jsonl") as tracker:
        if tracker.events:
            header = tracker.events[0]
            if header["event"] != "header" or header["data"]["fingerprint"] != fingerprint:
                raise ValueError("resume configuration, code, resource, or manifest mismatch")
        else:
            tracker.append(
                "header",
                run_id=identity,
                mode=config.run.mode,
                strategy=config.strategy,
                pipeline_metadata=pipeline_metadata,
                extractor_metadata=extractor_metadata,
                comparison_hash=digest(
                    {
                        "manifest": manifest["manifest_hash"],
                        "settings": pipeline_metadata.get("comparison_settings"),
                        "extractor": frozen_config["extractor"],
                        "extractor_metadata": extractor_metadata,
                        "scorer": VERSION,
                        "max_questions": config.run.max_questions,
                        # Only a run that names its questions carries the key, so the hash of
                        # every other run stays what it was.
                        **(
                            {"question_ids": sorted(config.run.question_ids)}
                            if config.run.question_ids is not None
                            else {}
                        ),
                    }
                ),
                manifest=manifest,
                config=frozen_config,
                fingerprint=fingerprint,
                package_version=__version__,
                scorer_version=VERSION,
            )
        write_json(directory / "manifest.json", manifest)
        (directory / "config.resolved.yaml").write_text(
            yaml.safe_dump(frozen_config, sort_keys=True), encoding="utf-8"
        )
        try:
            if hasattr(pipeline, "bind_tracker"):
                pipeline.bind_tracker(
                    tracker,
                    run_id=identity,
                    strategy=config.strategy,
                    manifest_hash=manifest["manifest_hash"],
                )
            selected_ids = {doc_id for sample in selected for doc_id in sample.document_ids}
            documents = [d for d in dataset.documents if d.document_id in selected_ids]
            was_prepared = tracker.last("preparation_done") is not None
            _stage(
                tracker,
                config,
                "preparation",
                None,
                lambda: PreparationResult(usage=pipeline.prepare(documents)),
                PreparationResult,
            )
            if (
                was_prepared
                and hasattr(pipeline, "restore")
                and any(
                    not tracker.last("result", s.sample_id)
                    and not tracker.last("pipeline_done", s.sample_id)
                    for s in selected
                )
            ):
                pipeline.restore(documents)
            docs = {d.document_id: d for d in dataset.documents}
            for sample in selected:
                if tracker.last("result", sample.sample_id):
                    continue
                request = PipelineRequest(
                    sample_id=sample.sample_id,
                    question=sample.question,
                    documents=[docs[d] for d in sample.document_ids],
                )

                def validate_response(request=request, sample=sample):
                    value = PipelineResult.model_validate(pipeline.answer(request))
                    for page in (value.retrieved_pages or []) + value.citations:
                        if page.document_id not in sample.document_ids:
                            raise StageError(
                                "pipeline returned page outside allowed documents",
                                usage=value.usage,
                            )
                        if page.page_number > docs[page.document_id].page_count:
                            raise StageError(
                                "pipeline returned out-of-range PDF page", usage=value.usage
                            )
                    return value

                error = None
                output = None
                extracted = None
                try:
                    output = _stage(
                        tracker,
                        config,
                        "pipeline",
                        sample.sample_id,
                        validate_response,
                        PipelineResult,
                    )
                    _checkpoint("pipeline_done")
                    extracted = _stage(
                        tracker,
                        config,
                        "extraction",
                        sample.sample_id,
                        lambda sample=sample, output=output: Extraction.model_validate(
                            extractor.extract(sample.question, output.response_text)
                        ),
                        Extraction,
                    )
                    _checkpoint("extraction_done")
                except Exception as failure:
                    error = str(failure)
                prediction = extracted.answer if extracted else FAILURE
                score = (
                    score_answer(sample.reference_answer, prediction, sample.answer_kind)
                    if not error
                    else 0.0
                )
                recall, reason = page_recall(
                    sample,
                    output.retrieved_pages if output else None,
                    config.recall_k,
                    pipeline_failed=output is None,
                    supports_retrieval=pipeline.supports_retrieval,
                )
                times = {
                    stage: sum(
                        e["data"].get("elapsed_ms", 0)
                        for e in tracker.events
                        if e["sample_id"] == sample.sample_id
                        and e["event"] in (f"{stage}_done", f"{stage}_failed", f"{stage}_backoff")
                    )
                    for stage in ("pipeline", "extraction")
                }
                result = EvaluationResult(
                    sample_id=sample.sample_id,
                    prediction=prediction,
                    score=score,
                    status="failed" if error else "completed",
                    page_recall=recall,
                    recall_reason=reason,
                    pipeline_ms=times["pipeline"],
                    extraction_ms=times["extraction"],
                    total_ms=sum(times.values()),
                    error=error,
                )
                tracker.append("result", sample.sample_id, result=result.model_dump())
        finally:
            tracker.append("invocation_end", elapsed_ms=(time.perf_counter() - invocation) * 1000)
            metrics = export(tracker.events, directory)
    return directory, metrics


def select_samples(config, dataset):
    """The samples a run answers: the named ones, or else the first ``max_questions``."""
    if config.run.question_ids is None:
        return dataset.samples[: config.run.max_questions]
    wanted = set(config.run.question_ids)
    unknown = sorted(wanted - {sample.sample_id for sample in dataset.samples})
    if unknown:
        raise ValueError(f"run.question_ids are not in the frozen manifest: {unknown[:3]}")
    return [sample for sample in dataset.samples if sample.sample_id in wanted]


def _stage(tracker, config, stage, sample_id, call, result_class):
    done = tracker.last(f"{stage}_done", sample_id)
    if done:
        return result_class.model_validate(done["data"]["output"])
    starts = [
        e
        for e in tracker.events
        if e["event"] == f"{stage}_started" and e["sample_id"] == sample_id
    ]
    for start in starts:
        attempt = start["data"]["attempt_id"]
        if not any(
            e["data"].get("attempt_id") == attempt
            and e["event"] in (f"{stage}_failed", "attempt_outcome_unknown")
            for e in tracker.events
        ):
            tracker.append("attempt_outcome_unknown", sample_id, attempt_id=attempt, stage=stage)
    last_error = "stage attempts exhausted (including interrupted attempts)"
    for _ in range(len(starts), config.run.max_attempts_per_stage):
        attempt = uuid.uuid4().hex
        tracker.append(f"{stage}_started", sample_id, attempt_id=attempt)
        begin = time.perf_counter()
        try:
            output = call()
        except Exception as error:
            last_error = str(error)
            usage = getattr(error, "usage", [])
            tracker.append(
                f"{stage}_failed",
                sample_id,
                attempt_id=attempt,
                error=last_error,
                usage=[u.model_dump() for u in usage],
                elapsed_ms=(time.perf_counter() - begin) * 1000,
            )
            if _ + 1 < config.run.max_attempts_per_stage:
                delay_begin = time.perf_counter()
                time.sleep(config.run.retry_delay_seconds)
                tracker.append(
                    f"{stage}_backoff",
                    sample_id,
                    elapsed_ms=(time.perf_counter() - delay_begin) * 1000,
                )
        else:
            tracker.append(
                f"{stage}_done",
                sample_id,
                attempt_id=attempt,
                output=output.model_dump(),
                usage=[u.model_dump() for u in output.usage],
                elapsed_ms=(time.perf_counter() - begin) * 1000,
            )
            return output
    raise RuntimeError(last_error)
