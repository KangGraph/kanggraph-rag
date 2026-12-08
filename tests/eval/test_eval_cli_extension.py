import os

import pytest
import yaml

from kanggraph_rag.eval.cli import main
from kanggraph_rag.eval.io import native_path, read_json, write_json


def test_same_cli_runs_a_new_loader_and_pipeline_without_core_changes(workspace, config):
    assert (
        main(
            [
                "run",
                "--config",
                str(workspace / "configs/offline-smoke.yaml"),
                "--run-id",
                "canonical",
            ]
        )
        == 0
    )
    write_json(
        workspace / "examples/alternate.json",
        {
            "pdf": "examples/demo.pdf",
            "items": [{"key": "new-1", "prompt": "Agree?", "solution": "yes"}],
        },
    )
    alternate = config.model_dump()
    alternate["dataset"] = {
        "factory": "alternate_plugin:AlternateLoader",
        "options": {"source_path": "examples/alternate.json"},
    }
    alternate["pipeline"] = {"factory": "alternate_plugin:AlternatePipeline"}
    alternate["sampling"]["size"] = 1
    alternate["manifest_dir"] = "data/manifests/alternate"
    path = workspace / "configs/alternate.yaml"
    path.write_text(yaml.safe_dump(alternate))
    assert main(["run", "--config", str(path), "--run-id", "alternate"]) == 0
    metrics = read_json(workspace / "runs/alternate/metrics.json")
    assert metrics["overall"]["accuracy"] == 1
    assert metrics["overall"]["page_recall"]["1"]["value"] is None
    assert main(["report", "--run", str(workspace / "runs/alternate")]) == 0


def test_cli_denies_duplicate_run_directory_and_missing_resume(workspace):
    args = ["run", "--config", str(workspace / "configs/offline-smoke.yaml")]
    assert main(args + ["--run-id", "unique"]) == 0
    assert main(args + ["--run-id", "unique"]) == 1
    assert main(args + ["--resume", "missing"]) == 1


def test_fixture_pipeline_cannot_be_reported_as_a_benchmark_run(workspace):
    path = workspace / "examples/dataset.json"
    source = read_json(path)
    source["mode"] = "benchmark"
    write_json(path, source)
    assert (
        main(
            [
                "run",
                "--config",
                str(workspace / "configs/offline-smoke.yaml"),
                "--run-id",
                "blocked",
            ]
        )
        == 1
    )
    assert not (workspace / "runs/blocked/tracker.jsonl").exists()


@pytest.mark.skipif(os.name != "nt", reason="Windows extended path regression")
def test_cli_supports_long_pdf_paths_without_changing_manifest_paths(workspace):
    relative = "examples/" + "p" * 180 + ".pdf"
    destination = native_path(workspace / relative)
    destination.write_bytes((workspace / "examples/demo.pdf").read_bytes())
    source_path = workspace / "examples/dataset.json"
    source = read_json(source_path)
    source["documents"][0]["pdf_path"] = relative
    write_json(source_path, source)
    assert (
        main(
            [
                "run",
                "--config",
                str(workspace / "configs/offline-smoke.yaml"),
                "--run-id",
                "long-path",
            ]
        )
        == 0
    )
    manifest = read_json(workspace / "runs/long-path/manifest.json")
    assert manifest["dataset"]["documents"][0]["pdf_path"] == relative
