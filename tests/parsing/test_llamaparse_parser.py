from types import SimpleNamespace

import pytest

from fakes import make_pdf
from kanggraph_rag.config import ParserConfig
from kanggraph_rag.parsing.docling_parser import parse_pdf, parser_signature
from kanggraph_rag.tracker import Tracker


class FakeLlamaClient:
    def __init__(self, *, fail=False):
        self.fail = fail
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

    def create_job(self, **kwargs):
        assert kwargs == {
            "file_id": "file-id",
            "tier": "agentic",
            "version": "latest",
            "disable_cache": True,
        }
        return SimpleNamespace(id="job-id")

    def wait(self, job_id, *, timeout):
        assert (job_id, timeout) == ("job-id", 30)
        if self.fail:
            raise RuntimeError("provider error details")

    def get(self, job_id, *, expand=None):
        assert job_id == "job-id"
        if expand:
            return SimpleNamespace(
                markdown=SimpleNamespace(
                    pages=[
                        SimpleNamespace(page_number=1, markdown="Intro\n\nFirst paragraph."),
                        SimpleNamespace(markdown="| Item | Count |\n| --- | --- |\n| A | 2 |"),
                    ]
                )
            )
        return SimpleNamespace(status="failed" if self.fail else "completed")

    def delete_job(self, *, job_id):
        self.deleted_jobs.append(job_id)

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


def test_parse_errors_are_safe_and_provider_artifacts_are_deleted(tmp_path):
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
