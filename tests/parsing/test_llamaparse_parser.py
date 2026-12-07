import logging
from types import SimpleNamespace

import llama_cloud
import pytest
from llama_cloud.types.parsing_create_response import ParsingCreateResponse
from llama_cloud.types.parsing_get_response import Job, ParsingGetResponse

from fakes import make_pdf
from kanggraph_rag.config import ParserConfig
from kanggraph_rag.parsing.docling_parser import parse_pdf, parser_signature
from kanggraph_rag.tracker import Tracker


class FakeLlamaClient:
    def __init__(self, *, fail=False, cleanup_statuses=None, delete_error=None):
        self.fail = fail
        self.cleanup_statuses = list(cleanup_statuses or ["FAILED" if fail else "COMPLETED"])
        self.delete_error = delete_error
        self.deleted_files = []
        self.deleted_jobs = []
        self.cancelled_jobs = []
        self.files = SimpleNamespace(create=self.create_file, delete=self.delete_file)
        self.parsing = SimpleNamespace(
            create=self.create_job,
            wait_for_completion=self.wait,
            get=self.get,
            delete=self.delete_job,
            cancel=self.cancel,
        )

    def create_file(self, *, file, purpose):
        assert purpose == "parse"
        assert file.endswith("paper.pdf")
        return SimpleNamespace(id="file-id")

    def delete_file(self, *, file_id):
        self.deleted_files.append(file_id)
        if self.delete_error == "file":
            raise RuntimeError("file delete failed")

    def create_job(self, **kwargs):
        assert kwargs == {
            "file_id": "file-id",
            "tier": "agentic",
            "version": "latest",
            "disable_cache": True,
        }
        return ParsingCreateResponse.model_construct(
            id="job-id", project_id="project-id", status="PENDING"
        )

    def wait(self, job_id, *, timeout):
        assert (job_id, timeout) == ("job-id", 30)
        if self.fail:
            raise RuntimeError("provider error details")

    def get(self, job_id, *, expand=None):
        assert job_id == "job-id"
        if expand:
            return ParsingGetResponse.model_construct(
                job=Job.model_construct(id="job-id", project_id="project-id", status="COMPLETED"),
                markdown=SimpleNamespace(
                    pages=[
                        SimpleNamespace(page_number=1, markdown="Intro\n\nFirst paragraph."),
                        SimpleNamespace(markdown="| Item | Count |\n| --- | --- |\n| A | 2 |"),
                    ]
                ),
            )
        status = (
            self.cleanup_statuses.pop(0)
            if len(self.cleanup_statuses) > 1
            else (self.cleanup_statuses[0])
        )
        return ParsingGetResponse.model_construct(
            job=Job.model_construct(id="job-id", project_id="project-id", status=status)
        )

    def delete_job(self, *, job_id):
        self.deleted_jobs.append(job_id)
        if self.delete_error == "job":
            raise RuntimeError("job delete failed")

    def cancel(self, job_id):
        self.cancelled_jobs.append(job_id)


def test_llamaparse_maps_pages_and_deletes_provider_file_and_job(tmp_path):
    pdf = make_pdf(tmp_path)
    client = FakeLlamaClient()
    config = ParserConfig(provider="llamaparse", timeout_s=30)

    parsed = parse_pdf(pdf, config, client=client)

    assert parsed.num_pages == 2
    assert [(chunk.page, chunk.kind) for chunk in parsed.chunks] == [
        (1, "text"),
        (1, "text"),
        (2, "table"),
    ]
    assert [chunk.id for chunk in parsed.chunks] == [
        f"{parsed.doc_id}-p1-0",
        f"{parsed.doc_id}-p1-1",
        f"{parsed.doc_id}-p2-0",
    ]
    assert all(chunk.bbox is None for chunk in parsed.chunks)
    assert client.deleted_files == ["file-id"]
    assert client.deleted_jobs == ["job-id"]
    assert "tier=agentic;version=latest" in parser_signature(config)


def test_sdk_client_bounds_request_timeout_and_retries(tmp_path, monkeypatch):
    client = FakeLlamaClient()
    client_options = {}

    def build_client(**kwargs):
        client_options.update(kwargs)
        return client

    monkeypatch.setattr(llama_cloud, "LlamaCloud", build_client)
    monkeypatch.setenv("LLAMA_TEST_KEY", "test-only-key")

    parse_pdf(
        make_pdf(tmp_path),
        ParserConfig(provider="llamaparse", api_key_env="LLAMA_TEST_KEY", timeout_s=30),
    )

    assert client_options == {
        "api_key": "test-only-key",
        "timeout": 10.0,
        "max_retries": 0,
    }


def test_parse_errors_are_safe_and_provider_artifacts_are_deleted(tmp_path, caplog):
    caplog.set_level(logging.INFO, logger="kanggraph_rag.parsing.docling_parser")
    client = FakeLlamaClient(fail=True)
    with Tracker.create(tmp_path / "runs") as tracker:
        with pytest.raises(RuntimeError, match="could not parse this PDF"):
            parse_pdf(
                make_pdf(tmp_path),
                ParserConfig(provider="llamaparse", timeout_s=30),
                tracker=tracker,
                client=client,
            )

    assert client.deleted_files == ["file-id"]
    assert client.deleted_jobs == ["job-id"]
    assert "provider error details" not in tracker.path.read_text()
    assert "provider_status=failed" in caplog.text
    assert "provider error details" not in caplog.text
    assert "job-id" not in caplog.text


def test_cancelled_sdk_job_is_deleted_with_its_file(tmp_path):
    client = FakeLlamaClient(fail=True, cleanup_statuses=["CANCELLED"])

    with pytest.raises(RuntimeError, match="could not parse this PDF"):
        parse_pdf(
            make_pdf(tmp_path),
            ParserConfig(provider="llamaparse", timeout_s=30),
            client=client,
        )

    assert client.deleted_jobs == ["job-id"]
    assert client.deleted_files == ["file-id"]


def test_running_sdk_job_is_cancelled_then_deleted(tmp_path):
    client = FakeLlamaClient(cleanup_statuses=["RUNNING", "CANCELLED"])

    parse_pdf(make_pdf(tmp_path), ParserConfig(provider="llamaparse", timeout_s=30), client=client)

    assert client.cancelled_jobs == ["job-id"]
    assert client.deleted_jobs == ["job-id"]
    assert client.deleted_files == ["file-id"]


def test_running_sdk_job_after_cancel_fails_cleanup_and_is_not_deleted(tmp_path):
    client = FakeLlamaClient(cleanup_statuses=["RUNNING", "RUNNING"])

    with pytest.raises(RuntimeError, match="data cleanup could not be confirmed"):
        parse_pdf(
            make_pdf(tmp_path),
            ParserConfig(provider="llamaparse", timeout_s=30),
            client=client,
        )

    assert client.cancelled_jobs == ["job-id"]
    assert client.deleted_jobs == []
    assert client.deleted_files == ["file-id"]


@pytest.mark.parametrize("failed_delete", ["job", "file"])
def test_provider_delete_failure_is_not_swallowed(tmp_path, failed_delete):
    client = FakeLlamaClient(delete_error=failed_delete)

    with pytest.raises(RuntimeError, match="data cleanup could not be confirmed"):
        parse_pdf(
            make_pdf(tmp_path),
            ParserConfig(provider="llamaparse", timeout_s=30),
            client=client,
        )

    assert client.deleted_jobs == ["job-id"]
    assert client.deleted_files == ["file-id"]
