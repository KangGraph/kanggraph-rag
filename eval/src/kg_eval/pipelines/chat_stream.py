"""Parse the backend's AI SDK UI-message SSE contract, including terminal markers."""

import codecs
import json
import re
import time


def parse_chat_stream(chunks, document_id, page_count, *, deadline, clock=time.monotonic):
    decoder = codecs.getincrementaldecoder("utf-8")("strict")
    buffer = ""
    size = 0
    started = ended = finished = done = False
    text_id = None
    pieces, pages = [], []

    def consume(frame):
        nonlocal started, ended, finished, done, text_id
        data = "\n".join(
            line[5:].removeprefix(" ") for line in frame.split("\n") if line.startswith("data:")
        )
        if not data:
            return
        if done:
            raise ValueError("unexpected data after stream completion")
        if data == "[DONE]":
            if not finished:
                raise ValueError("stream ended without a successful finish")
            done = True
            return
        event = json.loads(data)
        if not isinstance(event, dict):
            raise ValueError("invalid stream event")
        kind = event.get("type")
        if kind in ("error", "abort"):
            raise ValueError("backend stream reported failure")
        if finished:
            raise ValueError("unexpected event after finish")
        if kind == "start" and not started:
            started = True
        elif not started:
            raise ValueError("missing stream start")
        elif kind == "source-url":
            match = re.fullmatch(
                r"/api/v1/files/" + re.escape(document_id) + r"#page=([1-9][0-9]*)",
                event.get("url", ""),
            )
            if not match or event.get("sourceId") != f"{document_id}:page:{match[1]}":
                raise ValueError("citation does not reference the uploaded document")
            page = int(match[1])
            if page > page_count:
                raise ValueError("backend citation is outside the PDF")
            if page not in pages:
                pages.append(page)
        elif kind == "text-start" and text_id is None and isinstance(event.get("id"), str):
            text_id = event["id"]
        elif (
            kind == "text-delta"
            and text_id is not None
            and event.get("id") == text_id
            and not ended
        ):
            if not isinstance(event.get("delta"), str):
                raise ValueError("invalid answer text delta")
            pieces.append(event["delta"])
        elif (
            kind == "text-end" and text_id is not None and event.get("id") == text_id and not ended
        ):
            ended = True
        elif kind == "finish" and ended and event.get("finishReason") == "stop":
            finished = True
        elif kind not in ("start-step", "finish-step"):
            raise ValueError("unexpected event or invalid stream ordering")

    for chunk in chunks:
        if clock() > deadline:
            raise RuntimeError("backend answer stream deadline exceeded")
        size += len(chunk)
        if size > 2 * 1024 * 1024:
            raise ValueError("backend event stream exceeds size limit")
        buffer = (buffer + decoder.decode(chunk)).replace("\r\n", "\n")
        while "\n\n" in buffer:
            frame, buffer = buffer.split("\n\n", 1)
            consume(frame)
    buffer += decoder.decode(b"", final=True)
    if buffer.strip() or not done or not "".join(pieces).strip():
        raise ValueError("incomplete or empty backend answer stream")
    return "".join(pieces), pages
