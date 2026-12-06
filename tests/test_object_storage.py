import boto3
import pytest

from kanggraph_rag.config import ConfigError
from kanggraph_rag.object_storage import S3ObjectStore


@pytest.mark.parametrize(
    ("explicit", "expected"),
    [
        (
            True,
            (
                "rag-explicit",
                "explicit-access",
                "explicit-secret",
                "https://explicit",
                "explicit-region",
            ),
        ),
        (
            False,
            ("rag-fly", "fly-access", "fly-secret", "https://fly", "fly-region"),
        ),
    ],
)
def test_storage_config_prefers_explicit_rag_vars_then_fly_aliases(monkeypatch, explicit, expected):
    names = {
        "RAG_S3_BUCKET": "rag-explicit",
        "RAG_S3_ACCESS_KEY_ID": "explicit-access",
        "RAG_S3_SECRET_ACCESS_KEY": "explicit-secret",
        "RAG_S3_ENDPOINT_URL": "https://explicit",
        "RAG_S3_REGION": "explicit-region",
        "BUCKET_NAME": "rag-fly",
        "AWS_ACCESS_KEY_ID": "fly-access",
        "AWS_SECRET_ACCESS_KEY": "fly-secret",
        "AWS_ENDPOINT_URL_S3": "https://fly",
        "AWS_REGION": "fly-region",
    }
    for name, value in names.items():
        if name.startswith("RAG_") and not explicit:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)

    calls = {}

    def fake_client(service_name, **kwargs):
        calls["service"] = service_name
        calls.update(kwargs)
        return object()

    monkeypatch.setattr(boto3, "client", fake_client)
    store = S3ObjectStore.from_env()

    assert store.bucket == expected[0]
    assert calls == {
        "service": "s3",
        "endpoint_url": expected[3],
        "region_name": expected[4],
        "aws_access_key_id": expected[1],
        "aws_secret_access_key": expected[2],
    }


def test_storage_requires_bucket_and_credentials(monkeypatch):
    for name in (
        "RAG_S3_BUCKET",
        "RAG_S3_ACCESS_KEY_ID",
        "RAG_S3_SECRET_ACCESS_KEY",
        "BUCKET_NAME",
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
    ):
        monkeypatch.delenv(name, raising=False)

    with pytest.raises(ConfigError, match="RAG S3 storage is not configured"):
        S3ObjectStore.from_env()
