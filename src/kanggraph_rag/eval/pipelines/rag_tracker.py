"""Route the Python pipeline's telemetry into the evaluator's one locked journal."""

import threading
from contextlib import contextmanager
from datetime import UTC, datetime

from kanggraph_rag.eval.provider_cost import cost_policy, provider_cost_fields
from kanggraph_rag.eval.schemas import Usage
from kanggraph_rag.tracker import Tracker as PipelineTracker


class JournalTracker(PipelineTracker):
    def __init__(
        self, journal, run_id, config, reported_cost_policy="unknown", embedding_pricing=None
    ):
        # Do not call super(): the evaluator already owns the file and its lock.
        self.journal = journal
        self.path = journal.path
        self.run_id = run_id
        self.pricing = config.llm.pricing
        # A pipeline chooses which embedding profile prices its retrieval calls; the legacy
        # [embedding] stanza is only the default.
        self.embedding_pricing = (
            config.embedding.pricing if embedding_pricing is None else embedding_pricing
        )
        self.answer_provider = config.llm.base_url
        self.question_id = None
        self.phase = "preparation"
        self.records = []
        self.usage = []
        self.reported_cost_policy = cost_policy(reported_cost_policy)
        # A caption pool logs from several threads at once, so the usage id is minted from a
        # monotonic counter under a lock: two calls can never share an id, which is what lets
        # ``metrics.costs()`` price them instead of rejecting a duplicate as conflicting. The id
        # is minted once per logged call, so the same record repeated in a ``*_failed`` payload
        # keeps its id and still collapses to one charge.
        self._lock = threading.Lock()
        # Seed from the journal so a resumed run mints ids above every id already written: each
        # logged call appends an event, so the journal length is always >= the last serial.
        self._call_serial = len(journal.events)

    def _next_call_id(self) -> str:
        with self._lock:
            self._call_serial += 1
            serial = self._call_serial
        return f"{self.run_id}:pipeline:{serial}"

    @contextmanager
    def scope(self, phase, question_id=None):
        previous = self.phase, self.question_id
        self.phase, self.question_id = phase, question_id
        try:
            yield
        finally:
            self.phase, self.question_id = previous

    def log(self, event_type, **fields):
        question_id = fields.get("question_id") or self.question_id
        event = {
            "ts": datetime.now(UTC).isoformat(),
            "run_id": self.run_id,
            "type": event_type,
            **fields,
            "question_id": question_id,
        }
        usage = self._usage(event)
        self.journal.append(
            "pipeline_event",
            question_id,
            pipeline_event=event,
            usage=[usage.model_dump()] if usage else [],
        )
        self.records.append(event)
        if usage:
            self.usage.append(usage)
        return event

    def _usage(self, event):
        kind = event["type"]
        meta = event.get("meta", {})
        # LlamaParse exposes neither its invoice nor token usage here. Preserve that gap.
        remote_parse = (
            kind == "stage"
            and event.get("name") == "parse"
            and meta.get("provider") == "llamaparse"
            and not meta.get("cache_hit", False)
        )
        if kind not in {"llm_call", "embedding_call"} and not remote_parse:
            return None
        stage = (
            "preparation"
            if self.phase == "preparation"
            else "generation"
            if kind == "llm_call"
            else "retrieval"
        )
        charge = {
            "cost_usd": event.get("cost_usd"),
            "cost_basis": "token_rates" if event.get("cost_usd") is not None else None,
            "status": "estimated" if event.get("cost_usd") is not None else "unknown",
        }
        # This policy applies to the answer provider, not unrelated embedding/parser services.
        charge.update(
            provider_cost_fields(
                event.get("reported_cost"),
                self.reported_cost_policy if kind == "llm_call" else "unknown",
            )
        )
        input_tokens = event.get("input_tokens")
        cached_tokens = event.get("cached_tokens")
        if (
            isinstance(input_tokens, int)
            and isinstance(cached_tokens, int)
            and cached_tokens > input_tokens
        ):
            # A provider can report more cached tokens than input tokens. Clamp instead of raising
            # so one odd usage row cannot fail a question, and keep what it reported in the raw
            # fields the journal already carries; real input tokens are never reduced.
            event["usage_raw"] = {
                **(event.get("usage_raw") or {}),
                "cached_tokens_clamped": cached_tokens,
            }
            event["cached_tokens"] = cached_tokens = input_tokens
        return Usage(
            call_id=self._next_call_id(),
            stage=stage,
            provider="llamaparse" if remote_parse else event.get("provider", self.answer_provider),
            model=event.get("model_id"),
            model_requested=event.get("model_requested"),
            input_tokens=input_tokens,
            output_tokens=event.get("output_tokens"),
            cached_input_tokens=cached_tokens,
            reasoning_tokens=event.get("reasoning_tokens"),
            **charge,
        )

    def close(self):
        # The runner, not this bridge, owns the journal lifecycle.
        pass
