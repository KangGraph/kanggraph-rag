"""Run the private worker over loopback HTTP with disposable local object storage."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import resource
import secrets
import socket
import sys
import threading
import time
from datetime import UTC, datetime, timedelta
from io import BytesIO
from urllib.parse import urlsplit

import boto3
import httpx
import uvicorn
from botocore.exceptions import BotoCoreError, ClientError
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from kanggraph_rag import service
from kanggraph_rag.config import Config, ParserConfig, PathsConfig, WorkerConfig
from kanggraph_rag.parsing.inventory import _inventory_parser_identity
from kanggraph_rag.types import DocumentInventory, InventoryPage

_OWNER = "smoke-owner"


def _local_storage() -> tuple[str, str, str, str]:
    names = (
        "RAG_ASSET_S3_ENDPOINT_URL",
        "RAG_ASSET_S3_ACCESS_KEY_ID",
        "RAG_ASSET_S3_SECRET_ACCESS_KEY",
        "RAG_ASSET_S3_REGION",
    )
    values = tuple(os.environ.get(name, "") for name in names)
    if not all(values):
        raise SystemExit("Set the local S3 endpoint, credentials, and region in the environment")
    parsed = urlsplit(values[0])
    if (
        parsed.hostname not in {"localhost", "127.0.0.1", "::1"}
        or parsed.scheme not in {"http", "https"}
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
    ):
        raise SystemExit("The smoke test refuses non-loopback object storage")
    return values[0], values[1], values[2], values[3]


def _pdf() -> bytes:
    buffer = BytesIO()
    document = canvas.Canvas(buffer, pagesize=letter)
    document.drawString(72, 720, "Synthetic worker smoke evidence")
    document.save()
    return buffer.getvalue()


def _peak_rss_mb() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    divisor = 1024 * 1024 if sys.platform == "darwin" else 1024
    return round(peak / divisor, 2)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def _delete_bucket(client, bucket: str) -> None:
    try:
        response = client.list_objects_v2(Bucket=bucket)
        while True:
            objects = response.get("Contents", [])
            if objects:
                client.delete_objects(
                    Bucket=bucket,
                    Delete={"Objects": [{"Key": item["Key"]} for item in objects]},
                )
            if not response.get("IsTruncated"):
                break
            response = client.list_objects_v2(
                Bucket=bucket,
                ContinuationToken=response["NextContinuationToken"],
            )
        client.delete_bucket(Bucket=bucket)
    except (BotoCoreError, ClientError):
        raise RuntimeError("Could not remove the disposable local storage bucket") from None


def main() -> None:
    endpoint, access_key, secret_key, region = _local_storage()
    bucket = f"rag-worker-smoke-{secrets.token_hex(12)}"
    bucket_env = "RAG_ASSET_S3_BUCKET"
    previous_bucket = os.environ.get(bucket_env)
    previous_token = os.environ.get(service.SERVICE_TOKEN_ENV)
    previous_overrides = service.app.dependency_overrides.copy()
    original_process = service.process_document
    token = secrets.token_urlsafe(32)
    object_client = boto3.client(
        "s3",
        endpoint_url=endpoint,
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        region_name=region,
    )
    created_bucket = False
    sock = None
    server = None
    thread = None

    try:
        os.environ[bucket_env] = bucket
        os.environ[service.SERVICE_TOKEN_ENV] = token
        object_client.create_bucket(Bucket=bucket)
        created_bucket = True
        config = Config(
            paths=PathsConfig("/tmp/worker-smoke-cache", "/tmp/worker-smoke-runs"),
            parser=ParserConfig(provider="llamaparse"),
            worker=WorkerConfig(),
        )
        service.app.dependency_overrides[service.get_runtime] = lambda: config
        parser_calls = 0

        def fake_hosted_parser(path, owner_id, _config, *, tracker, store):
            nonlocal parser_calls
            parser_calls += 1
            content = path.read_bytes()
            digest = hashlib.sha256(content).hexdigest()
            inventory = DocumentInventory(
                doc_id=digest[:12],
                sha256=digest,
                filename="synthetic.pdf",
                num_pages=1,
                parser_identity=_inventory_parser_identity(_config),
                expires_at=datetime.now(UTC) + timedelta(hours=1),
                pages=[
                    InventoryPage(
                        page_number=1,
                        markdown="Synthetic evidence only; no factual answer is produced.",
                    )
                ],
            )
            with tracker.stage("smoke_managed_parser"):
                return store.save_inventory(
                    owner_id, digest, inventory.parser_identity, inventory, {}
                )

        # Swap the provider fake before serving and restore it only after the server thread exits.
        service.process_document = fake_hosted_parser
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.bind(("127.0.0.1", 0))
        sock.listen()
        port = sock.getsockname()[1]
        server = uvicorn.Server(
            uvicorn.Config(
                service.app,
                host="127.0.0.1",
                port=port,
                log_level="critical",
                access_log=False,
            )
        )
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        ready_wait = threading.Event()
        for _ in range(200):
            if server.started:
                break
            if not thread.is_alive():
                raise RuntimeError("Local worker HTTP server failed to start")
            ready_wait.wait(0.025)
        else:
            raise RuntimeError("Local worker HTTP server did not become ready")

        with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=20.0) as caller:
            health = caller.get("/healthz")
            unauthorized = caller.post("/v1/ask", json={})
            source = _pdf()
            document_id = hashlib.sha256(source).hexdigest()
            headers = {"Authorization": f"Bearer {token}"}
            started = time.perf_counter()
            indexed = caller.post(
                "/v1/index",
                headers=headers,
                json={
                    "owner_id": _OWNER,
                    "document_id": document_id,
                    "strategy": "kg",
                    "pdf_base64": base64.b64encode(source).decode(),
                },
            )
            index_ms = (time.perf_counter() - started) * 1000
            ask_payload = {
                "owner_id": _OWNER,
                "document_ids": [document_id],
                "strategy": "kg",
                "question": "What is in this synthetic fixture?",
            }
            ask_times = []
            asks = []
            for _ in range(2):
                started = time.perf_counter()
                asks.append(caller.post("/v1/ask", headers=headers, json=ask_payload))
                ask_times.append((time.perf_counter() - started) * 1000)
            error = caller.post(
                "/v1/ask", headers=headers, json={**ask_payload, "strategy": "vector"}
            )

        _require(health.status_code == 200 and health.json() == {"ok": True}, "Health check failed")
        _require(unauthorized.status_code == 401, "Unauthenticated request was not rejected")
        _require(indexed.status_code == 200 and indexed.json()["cached"] is False, "Index failed")
        _require(all(response.status_code == 200 for response in asks), "Ask request failed")
        events = [json.loads(response.text) for response in asks]
        _require(all(event["type"] == "answer" for event in events), "Ask stream was not typed")
        _require(
            all(event["data"]["answer"] == "Not answerable" for event in events),
            "The KG stub returned an ungrounded answer",
        )
        _require(
            all(event["data"]["citations"] == [] for event in events),
            "The KG stub manufactured citations",
        )
        _require(
            error.status_code == 501 and error.json()["error"]["code"] == "strategy_unavailable",
            "Unsupported strategy error was not predictable",
        )
        _require(parser_calls == 1, "Repeat asks unexpectedly reprocessed the PDF")
        expected_keys = {
            f"docs/{_OWNER}/{document_id}/source.pdf",
            f"docs/{_OWNER}/{document_id}/chunks.json",
            f"docs/{_OWNER}/{document_id}/worker.json",
        }
        stored_keys = {
            item["Key"] for item in object_client.list_objects_v2(Bucket=bucket).get("Contents", [])
        }
        _require(expected_keys <= stored_keys, "Canonical worker artifacts were not stored")
        print(
            json.dumps(
                {
                    "health_status": health.status_code,
                    "unauthenticated_status": unauthorized.status_code,
                    "index_ms": round(index_ms, 2),
                    "ask_ms": [round(value, 2) for value in ask_times],
                    "ask_event_count": [len(response.text.splitlines()) for response in asks],
                    "unsupported_strategy_status": error.status_code,
                    "parse_calls_for_index_and_repeat_asks": parser_calls,
                    "peak_worker_process_rss_mb": _peak_rss_mb(),
                    "measurement": (
                        "loopback HTTP + local S3; synthetic PDF; managed parser fake; "
                        "no provider or model calls; RSS excludes the S3 server"
                    ),
                },
                sort_keys=True,
            )
        )
    finally:
        if server is not None:
            server.should_exit = True
        if thread is not None:
            thread.join(timeout=10)
        if sock is not None:
            sock.close()
        service.app.dependency_overrides.clear()
        service.app.dependency_overrides.update(previous_overrides)
        service.process_document = original_process
        if previous_token is None:
            os.environ.pop(service.SERVICE_TOKEN_ENV, None)
        else:
            os.environ[service.SERVICE_TOKEN_ENV] = previous_token
        if created_bucket:
            _delete_bucket(object_client, bucket)
        if previous_bucket is None:
            os.environ.pop(bucket_env, None)
        else:
            os.environ[bucket_env] = previous_bucket


if __name__ == "__main__":
    main()
