import boto3
import pytest

from kanggraph_rag.config import ConfigError
from kanggraph_rag.object_storage import ObjectTooLarge, S3ObjectStore

RAG_SETTINGS = {
    "RAG_S3_BUCKET": "rag-documents",
    "RAG_S3_ACCESS_KEY_ID": "rag-access",
    "RAG_S3_SECRET_ACCESS_KEY": "rag-secret",
    "RAG_S3_ENDPOINT_URL": "https://rag-storage",
    "RAG_S3_REGION": "auto",
}


def test_storage_uses_explicit_rag_settings_not_attachment_aliases(monkeypatch):
    for name, value in RAG_SETTINGS.items():
        monkeypatch.setenv(name, value)
    for name, value in {
        "BUCKET_NAME": "attachments-bucket",
        "AWS_ACCESS_KEY_ID": "attachment-access",
        "AWS_SECRET_ACCESS_KEY": "attachment-secret",
        "AWS_ENDPOINT_URL_S3": "https://attachments-storage",
        "AWS_REGION": "attachments-region",
    }.items():
        monkeypatch.setenv(name, value)

    calls = {}

    def fake_client(service_name, **kwargs):
        calls["service"] = service_name
        calls.update(kwargs)
        return object()

    monkeypatch.setattr(boto3, "client", fake_client)
    store = S3ObjectStore.from_env()

    assert store.bucket == "rag-documents"
    assert calls == {
        "service": "s3",
        "endpoint_url": "https://rag-storage",
        "region_name": "auto",
        "aws_access_key_id": "rag-access",
        "aws_secret_access_key": "rag-secret",
    }


def test_storage_never_falls_back_to_attachment_aliases(monkeypatch):
    for name in RAG_SETTINGS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("BUCKET_NAME", "attachments-bucket")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "attachment-access")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "attachment-secret")

    with pytest.raises(ConfigError, match="RAG_S3_.*not fully configured"):
        S3ObjectStore.from_env()


@pytest.mark.parametrize("missing", RAG_SETTINGS)
def test_storage_requires_each_explicit_rag_setting(monkeypatch, missing):
    for name, value in RAG_SETTINGS.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv(missing, raising=False)

    with pytest.raises(ConfigError, match="RAG_S3_.*not fully configured"):
        S3ObjectStore.from_env()


def test_limited_get_stops_after_limit_plus_one_byte():
    class Body:
        def __init__(self):
            self.data = b"more-than-the-limit"
            self.read_sizes = []
            self.closed = False

        def read(self, amount):
            self.read_sizes.append(amount)
            result, self.data = self.data[:amount], self.data[amount:]
            return result

        def close(self):
            self.closed = True

    body = Body()

    class Client:
        def get_object(self, **_kwargs):
            return {"ContentLength": 1, "Body": body}

    store = S3ObjectStore("rag-documents", Client())

    with pytest.raises(ObjectTooLarge):
        store.get_limited("source.pdf", 4)

    assert body.read_sizes == [5]
    assert body.closed
