"""Hybrid benchmark adapter: Configuration B vector ranking fused with Configuration C's graph."""

from __future__ import annotations

from kanggraph_rag.eval.pipelines import config_b
from kanggraph_rag.eval.pipelines.config_c import ConfigCPipeline
from kanggraph_rag.worker_retrieval import HybridKnowledgeGraphStrategy
from kanggraph_rag.worker_vector import load_document_vectors, require_hosted_embedding

STRATEGY = "config-hybrid"


class ConfigHybridPipeline(ConfigCPipeline):
    """Share B/C preparation and answer handling; only replace the retrieval seam."""

    strategy = STRATEGY
    uses_vectors = True
    vector_artifact_limit = config_b._VECTOR_LIMIT

    def __init__(self, options, root) -> None:
        super().__init__(options, root)
        require_hosted_embedding(self.config.vector_embedding)
        self.embedder = None

    def describe(self):
        metadata = super().describe()
        metadata["strategy"] = self.strategy
        settings = metadata["comparison_settings"]
        settings.update(
            retrieval="vector-and-knowledge-graph-fusion",
            embedding_calls="document vectors plus one query embedding per question",
            question_analysis=(
                "deterministic; no analysis model call for hybrid KG-native evidence"
            ),
            seed_source=(
                "top-k Configuration B vector results plus deterministic name/alias, heading, "
                "explicit anchor and FTS graph seeds"
            ),
            fusion="deduplicated best-rank chunk ranking across vector and graph streams",
            # The graph rerank setting does not apply to the fused order.
            rerank="none",
            answer_context_deviation=(
                "Hybrid uses Configuration C's original-image context cap; Configuration B is "
                "text-only"
            ),
        )
        return metadata

    def _prepare_document(self, document):
        worker = super()._prepare_document(document)
        if self.frozen_inventory:
            load_document_vectors(
                self.artifacts, [worker], self.config, self.tracker, config_b._VECTOR_LIMIT
            )
            return worker
        # B's artifact builder and identity are shared; no second vector format or model path.
        self.embedder = config_b._ensure_vectors(
            self.artifacts,
            self.owner_id,
            worker,
            self.config,
            self.tracker,
            self.embedder,
        )
        return worker

    def restore(self, documents):
        super().restore(documents)
        load_document_vectors(
            self.artifacts,
            list(self.documents.values()),
            self.config,
            self.tracker,
            config_b._VECTOR_LIMIT,
        )

    def _retrieve(self, question, workers, store, question_id):
        strategy = HybridKnowledgeGraphStrategy(
            self.artifacts,
            self.config,
            self.tracker,
            embedder=self.embedder,
            embedder_loader=config_b.load_embedder,
            max_vector_bytes=config_b._VECTOR_LIMIT,
        )
        retrieved, retriever = strategy.retrieve(
            question, workers, graph_store=store, question_id=question_id
        )
        self.embedder = strategy.embedder
        return retrieved, retriever
