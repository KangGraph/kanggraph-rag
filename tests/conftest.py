import json
from pathlib import Path
from types import SimpleNamespace

import pytest


class _Usage:
    def __init__(self, data):
        self._data = data

    def model_dump(self):
        return dict(self._data)


@pytest.fixture
def make_sdk():
    """Build a fake OpenAI-style SDK client. Returns ``(sdk, calls)``; ``calls`` records kwargs."""

    def factory(
        *,
        text="ok",
        model="provider/real-model-v2",
        usage=None,
        message_extra=None,
        choices=True,
        error=None,
        finish_reason="stop",
    ):
        calls = []

        def create(**kwargs):
            calls.append(kwargs)
            if error is not None:
                raise error
            message = SimpleNamespace(content=text, model_extra=message_extra or {})
            return SimpleNamespace(
                model=model,
                usage=_Usage(usage) if usage is not None else None,
                choices=[SimpleNamespace(message=message, finish_reason=finish_reason)]
                if choices
                else [],
            )

        sdk = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        return sdk, calls

    return factory


def read_events(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]
