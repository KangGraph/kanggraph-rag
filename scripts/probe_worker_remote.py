"""Run a synthetic-only smoke against a private worker and private S3-compatible bucket."""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from urllib.parse import urlsplit

import httpx

from kanggraph_rag.object_storage import S3ObjectStore


def _synthetic_pdf() -> bytes:
    page_one = b"BT /F1 12 Tf 72 720 Td (Synthetic page one: the capital is Jakarta.) Tj ET"
    page_two = (
        b"BT /F1 12 Tf 72 720 Td (Synthetic page two: the train arrives every 60 minutes.) Tj ET"
    )
    newline = b"\n"
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R 5 0 R] /Count 2 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources "
        b"<< /Font << /F1 7 0 R >> >> /Contents 4 0 R >>",
        b"<< /Length "
        + str(len(page_one)).encode()
        + b" >>"
        + newline
        + b"stream"
        + newline
        + page_one
        + newline
        + b"endstream",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources "
        b"<< /Font << /F1 7 0 R >> >> /Contents 6 0 R >>",
        b"<< /Length "
        + str(len(page_two)).encode()
        + b" >>"
        + newline
        + b"stream"
        + newline
        + page_two
        + newline
        + b"endstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    parts = [b"%PDF-1.4" + newline]
    offsets = [0]
    for number, obj in enumerate(objects, start=1):
        offsets.append(sum(map(len, parts)))
        parts.append(
            str(number).encode() + b" 0 obj" + newline + obj + newline + b"endobj" + newline
        )
    xref_offset = sum(map(len, parts))
    parts.extend(
        [
            b"xref" + newline + b"0 " + str(len(offsets)).encode() + newline,
            b"0000000000 65535 f " + newline,
        ]
    )
    parts.extend(f"{offset:010d} 00000 n ".encode() + newline for offset in offsets[1:])
    parts.extend(
        [
            b"trailer" + newline,
            b"<< /Size " + str(len(offsets)).encode() + b" /Root 1 0 R >>" + newline,
            b"startxref" + newline,
            str(xref_offset).encode() + newline,
            b"%%EOF" + newline,
        ]
    )
    return b"".join(parts)


def _private_worker_url(value: str) -> str:
    parsed = urlsplit(value)
    host = (parsed.hostname or "").lower()
    private_host = (
        host in {"localhost", "127.0.0.1", "::1"}
        or host.endswith(".flycast")
        or host.endswith(".internal")
    )
    if (
        parsed.scheme not in {"http", "https"}
        or not private_host
        or parsed.username
        or parsed.password
        or parsed.path not in {"", "/"}
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("Worker URL must be a private Flycast/internal or loopback URL")
    return value.rstrip("/")


def _delete_prefix(client, bucket: str, object_prefix: str) -> None:
    continuation = None
    while True:
        request = {"Bucket": bucket, "Prefix": f"{object_prefix}/"}
        if continuation:
            request["ContinuationToken"] = continuation
        page = client.list_objects_v2(**request)
        exact_prefix = f"{object_prefix}/"
        keys = [
            item["Key"] for item in page.get("Contents", []) if item["Key"].startswith(exact_prefix)
        ]
        if keys:
            result = client.delete_objects(
                Bucket=bucket,
                Delete={"Objects": [{"Key": key} for key in keys], "Quiet": True},
            )
            if result.get("Errors"):
                raise RuntimeError("Synthetic prefix cleanup failed")
        if not page.get("IsTruncated"):
            return
        continuation = page["NextContinuationToken"]


def main() -> None:
    worker_url = _private_worker_url(os.environ.get("RAG_WORKER_URL", "http://127.0.0.1:8080"))
    service_token = os.environ.get("RAG_SERVICE_TOKEN")
    if not service_token:
        raise SystemExit("RAG_SERVICE_TOKEN is not configured")
    storage = S3ObjectStore.from_env()
    bucket = storage.bucket
    pdf = _synthetic_pdf()
    uploaded = False
    object_prefix: str | None = None
    index_inflight = False
    terminal = None
    summary: dict[str, object] = {"ok": False, "synthetic_pdf_bytes": len(pdf)}

    try:
        headers = {"Authorization": f"Bearer {service_token}"}
        timeout = httpx.Timeout(1900.0, connect=10.0)
        with httpx.Client(
            base_url=worker_url, headers=headers, timeout=timeout, trust_env=False
        ) as client:
            config_response = client.get("/v1/config")
            config_response.raise_for_status()
            fingerprint = config_response.json()["fingerprint"]
            object_prefix = (
                f"rag/{uuid.uuid4()}/{hashlib.sha256(pdf).hexdigest()}/{fingerprint}/{uuid.uuid4()}"
            )
            uploaded = True
            storage._client.put_object(
                Bucket=bucket,
                Key=f"{object_prefix}/source.pdf",
                Body=pdf,
                ContentType="application/pdf",
            )
            index_inflight = True
            with client.stream(
                "POST",
                "/v1/index",
                json={"object_prefix": object_prefix, "max_pages": 10},
            ) as response:
                if response.status_code != 200:
                    index_inflight = False
                response.raise_for_status()
                if "application/x-ndjson" not in response.headers.get("content-type", ""):
                    raise ValueError("Index endpoint did not return NDJSON")
                for line in response.iter_lines():
                    if line:
                        event = json.loads(line)
                        if event["status"] in {"ready", "failed"}:
                            terminal = event
            index_inflight = terminal is None
            if terminal is None or terminal["status"] != "ready":
                summary["worker_status"] = terminal["status"] if terminal else "missing-terminal"
                summary["worker_error"] = terminal.get("error") if terminal else None
            else:
                answer_response = client.post(
                    "/v1/ask",
                    json={
                        "object_prefix": object_prefix,
                        "question": "How often does the train arrive?",
                    },
                )
                answer_response.raise_for_status()
                answer = answer_response.json()
                page_two = next(
                    (citation for citation in answer["citations"] if citation["page"] == 2),
                    None,
                )
                if page_two is not None:
                    crop_response = client.post(
                        "/v1/crop",
                        json={"object_prefix": object_prefix, "chunk_id": page_two["chunk_id"]},
                    )
                    crop_ok = (
                        crop_response.status_code == 200
                        and crop_response.headers.get("content-type") == "image/png"
                        and crop_response.content.startswith(b"\x89PNG\r\n\x1a\n")
                    )
                else:
                    crop_ok = False
                summary.update(
                    worker_status="ready",
                    page_count=terminal["total_pages"],
                    citation_pages=[citation["page"] for citation in answer["citations"]],
                    crop_png=crop_ok,
                    answer_present=bool(answer["answer"].strip()),
                )
                summary["ok"] = page_two is not None and crop_ok and summary["answer_present"]
    except Exception:
        summary["ok"] = False
    finally:
        if uploaded and object_prefix is not None and not index_inflight:
            try:
                _delete_prefix(storage._client, bucket, object_prefix)
                summary["prefix_cleaned"] = True
            except Exception:
                summary["prefix_cleaned"] = False
        elif uploaded:
            summary["prefix_cleaned"] = False
            summary["cleanup_deferred_until_worker_quiescent"] = True
        else:
            summary["prefix_cleaned"] = False
        print(json.dumps(summary, sort_keys=True))

    if not summary["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
