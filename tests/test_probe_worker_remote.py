import runpy
from pathlib import Path

import pypdfium2
import pytest

_probe = runpy.run_path(
    str(Path(__file__).parents[1] / "scripts" / "probe_worker_remote.py"),
    run_name="probe_worker_remote",
)
_delete_prefix = _probe["_delete_prefix"]
_private_worker_url = _probe["_private_worker_url"]
_synthetic_pdf = _probe["_synthetic_pdf"]


def test_remote_probe_only_accepts_private_worker_urls():
    assert _private_worker_url("http://worker.flycast") == "http://worker.flycast"
    assert _private_worker_url("http://localhost:8080/") == "http://localhost:8080"
    with pytest.raises(ValueError, match="private Flycast"):
        _private_worker_url("https://worker.example.com")
    with pytest.raises(ValueError, match="private Flycast"):
        _private_worker_url("https://token@worker.flycast")


def test_synthetic_pdf_has_two_extractable_pages():
    document = pypdfium2.PdfDocument(_synthetic_pdf())
    pages = []
    for index in range(len(document)):
        page = document[index]
        text_page = page.get_textpage()
        pages.append(text_page.get_text_range())
        text_page.close()
        page.close()
    document.close()

    assert len(pages) == 2
    assert "Synthetic page one" in pages[0]
    assert "train arrives every 60 minutes" in pages[1]


def test_cleanup_paginates_and_deletes_only_exact_prefix():
    class FakeS3:
        def __init__(self):
            self.pages = iter(
                [
                    {
                        "Contents": [
                            {"Key": "rag/a/doc/index.json"},
                            {"Key": "rag/a/doc-old/source.pdf"},
                        ],
                        "IsTruncated": True,
                        "NextContinuationToken": "next",
                    },
                    {
                        "Contents": [{"Key": "rag/a/doc/crops/1.png"}],
                        "IsTruncated": False,
                    },
                ]
            )
            self.list_calls = []
            self.deleted = []

        def list_objects_v2(self, **kwargs):
            self.list_calls.append(kwargs)
            return next(self.pages)

        def delete_objects(self, **kwargs):
            self.deleted.extend(item["Key"] for item in kwargs["Delete"]["Objects"])
            return {}

    client = FakeS3()
    _delete_prefix(client, "private-bucket", "rag/a/doc")

    assert [call["ContinuationToken"] for call in client.list_calls[1:]] == ["next"]
    assert client.deleted == ["rag/a/doc/index.json", "rag/a/doc/crops/1.png"]
