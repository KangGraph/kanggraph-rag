import json
from types import SimpleNamespace

import numpy as np

from kanggraph_rag.config import EmbeddingConfig, Pricing
from kanggraph_rag.indexing.embedder import OpenAICompatibleEmbedder
from kanggraph_rag.tracker import Tracker


class FakeEmbeddingAPI:
    def __init__(self):
        self.calls = []

    def create(self, *, model, input):
        self.calls.append((model, input))
        vector = [3.0, 4.0] if len(self.calls) == 1 else [0.0, 2.0]
        return SimpleNamespace(
            model="provider-reported-model",
            data=[SimpleNamespace(index=0, embedding=vector)],
            usage=SimpleNamespace(model_dump=lambda: {"prompt_tokens": 2, "total_tokens": 2}),
        )


class FakeClient:
    def __init__(self):
        self.embeddings = FakeEmbeddingAPI()


def test_hosted_embeddings_are_normalized_and_usage_is_tracked(tmp_path):
    config = EmbeddingConfig(provider="openai", model="configured-model", batch_size=1)
    client = FakeClient()
    with Tracker.create(tmp_path / "runs", embedding_pricing=Pricing(input=1.0)) as tracker:
        vectors = OpenAICompatibleEmbedder(config, tracker, client=client).embed(
            ["first", "second"]
        )

    np.testing.assert_allclose(vectors, [[0.6, 0.8], [0.0, 1.0]])
    assert client.embeddings.calls == [
        ("configured-model", ["first"]),
        ("configured-model", ["second"]),
    ]
    events = [json.loads(line) for line in tracker.path.read_text(encoding="utf-8").splitlines()]
    assert [event["model_id"] for event in events] == [
        "provider-reported-model",
        "provider-reported-model",
    ]
    assert [event["input_tokens"] for event in events] == [2, 2]
    assert [event["cost_usd"] for event in events] == [2e-6, 2e-6]
