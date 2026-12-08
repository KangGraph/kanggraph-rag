import pytest
from test_eval_backend import IDENTITY, encode_events, stream_events

from kanggraph_rag.eval.pipelines.chat_stream import parse_chat_stream


def parse(data):
    # Split at every byte, including UTF-8 code points and CRLF boundaries.
    return parse_chat_stream(
        (data[i : i + 1] for i in range(len(data))), IDENTITY, 3, deadline=1, clock=lambda: 0
    )


def test_fragmented_utf8_crlf_and_duplicate_citations():
    events = stream_events()
    events[3]["delta"] = "Revenue €125"
    events.insert(2, events[1].copy())
    assert parse(encode_events(events).replace(b"\n", b"\r\n")) == ("Revenue €125", [2])


@pytest.mark.parametrize(
    "failure",
    [
        "truncated",
        "missing_finish",
        "error",
        "abort",
        "wrong_doc",
        "external_url",
        "out_of_range",
        "wrong_text_id",
        "length_finish",
        "after_done",
        "empty",
    ],
)
def test_invalid_stream_cannot_be_a_successful_answer(failure):
    events = stream_events()
    if failure == "missing_finish":
        events.pop()
    if failure in ("error", "abort"):
        events.insert(4, {"type": failure, "errorText": "private diagnostic"})
    if failure == "wrong_doc":
        events[1]["sourceId"] = "other:page:2"
    if failure == "external_url":
        events[1]["url"] = "https://example.com/api/v1/files/" + IDENTITY + "#page=2"
    if failure == "out_of_range":
        events = stream_events(999)
    if failure == "wrong_text_id":
        events[3]["id"] = "other"
    if failure == "length_finish":
        events[-1]["finishReason"] = "length"
    if failure == "empty":
        events[3]["delta"] = " "
    data = encode_events(events)
    if failure == "truncated":
        data = data[:-4]
    if failure == "after_done":
        data += b'data: {"type":"start"}\n\n'
    with pytest.raises(ValueError):
        parse(data)


def test_stream_deadline_and_size_limits():
    with pytest.raises(RuntimeError, match="deadline"):
        parse_chat_stream([b"x"], IDENTITY, 3, deadline=1, clock=lambda: 2)
    with pytest.raises(ValueError, match="size"):
        parse_chat_stream([b"x" * (2 * 1024 * 1024 + 1)], IDENTITY, 3, deadline=1, clock=lambda: 0)
