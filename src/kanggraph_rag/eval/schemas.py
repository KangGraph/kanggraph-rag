from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

EvidenceType = Literal["text", "table", "chart", "image", "layout"]
AnswerKind = Literal["integer", "float", "string", "list", "unanswerable"]


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Page(Record):
    document_id: str
    page_number: int = Field(gt=0, strict=True)

    def key(self) -> tuple[str, int]:
        return self.document_id, self.page_number


class Document(Record):
    document_id: str
    pdf_path: str
    source_uri: str = ""
    source_revision: str
    sha256: str | None = None
    page_count: int | None = Field(default=None, gt=0)


class Sample(Record):
    sample_id: str
    dataset_id: str
    dataset_revision: str
    source_row_id: str
    document_ids: list[str] = Field(min_length=1)
    question: str = Field(min_length=1)
    reference_answer: Any
    answer_kind: AnswerKind
    is_unanswerable: bool
    gold_pages: list[Page] = Field(default_factory=list)
    evidence_types: list[EvidenceType] = Field(default_factory=list)
    evidence_status: Literal["valid", "missing", "invalid", "not_applicable"]
    page_scope: Literal["single", "cross", "unknown", "unanswerable"]
    raw_metadata: dict[str, Any] = Field(default_factory=dict)
    validation_issues: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def coherent(self):
        if len(set(self.document_ids)) != len(self.document_ids):
            raise ValueError("duplicate document IDs")
        if any(p.document_id not in self.document_ids for p in self.gold_pages):
            raise ValueError("gold page references a different document")
        if self.is_unanswerable != (self.answer_kind == "unanswerable"):
            raise ValueError("answer kind and unanswerable flag disagree")
        if self.is_unanswerable and self.reference_answer != "Not answerable":
            raise ValueError("unanswerable references must use the canonical sentinel")
        if self.evidence_status == "valid" and not self.gold_pages:
            raise ValueError("valid evidence requires pages")
        self.gold_pages = list({p.key(): p for p in self.gold_pages}.values())
        self.evidence_types = sorted(set(self.evidence_types))
        expected = (
            "unanswerable"
            if self.is_unanswerable
            else "unknown"
            if self.evidence_status != "valid"
            else "single"
            if len(self.gold_pages) == 1
            else "cross"
        )
        if self.page_scope != expected:
            raise ValueError("page_scope inconsistent with evidence and answerability")
        return self


class Dataset(Record):
    dataset_id: str
    revision: str
    source_sha256: str
    documents: list[Document]
    samples: list[Sample]
    mode: Literal["benchmark", "fixture"] = "benchmark"

    @model_validator(mode="after")
    def unique(self):
        ids = [s.sample_id for s in self.samples]
        docs = [d.document_id for d in self.documents]
        if len(set(ids)) != len(ids) or len(set(docs)) != len(docs):
            raise ValueError("sample and document IDs must be unique")
        for sample in self.samples:
            if sample.dataset_id != self.dataset_id or sample.dataset_revision != self.revision:
                raise ValueError("sample dataset identity mismatch")
            if not set(sample.document_ids) <= set(docs):
                raise ValueError("sample references an unknown document")
        return self


class PipelineRequest(Record):
    """Deliberately excludes answers, evidence labels, and answerability."""

    sample_id: str
    question: str
    documents: list[Document]


class Usage(Record):
    call_id: str
    stage: Literal["preparation", "retrieval", "generation", "extraction"]
    provider: str
    model: str | None
    model_requested: str | None = None
    reported_cost: float | None = Field(default=None, ge=0)
    cost_basis: Literal["provider_usd", "provider_usd_assumed", "token_rates"] | None = None
    input_tokens: int | None = Field(default=None, ge=0)
    cached_input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    # Reasoning tokens, if supplied, are INCLUDED in output_tokens.
    reasoning_tokens: int | None = Field(default=None, ge=0)
    cost_usd: float | None = Field(default=None, ge=0)
    status: Literal["reported", "estimated", "unknown", "synthetic"] = "unknown"

    @model_validator(mode="after")
    def token_totals(self):
        if self.input_tokens is not None and (self.cached_input_tokens or 0) > self.input_tokens:
            # One router reported more cached tokens than input tokens in run 08, and raising here
            # failed the whole question. The cached count is a subset of the input, so clamp it and
            # leave the reported value visible in the raw usage fields instead of losing the call.
            self.cached_input_tokens = self.input_tokens
        if self.output_tokens is not None and (self.reasoning_tokens or 0) > self.output_tokens:
            raise ValueError("reasoning tokens exceed output tokens")
        return self


class PreparationResult(Record):
    usage: list[Usage] = Field(default_factory=list)


class PipelineResult(Record):
    response_text: str
    # None means unsupported; [] means retrieval ran and found no pages.
    retrieved_pages: list[Page] | None = None
    citations: list[Page] = Field(default_factory=list)
    usage: list[Usage] = Field(default_factory=list)
    timings_ms: dict[str, float] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def positive_timings(self):
        if any(value < 0 for value in self.timings_ms.values()):
            raise ValueError("stage durations must be nonnegative")
        return self


class Extraction(Record):
    answer: str
    answer_format: Literal["Integer", "Float", "String", "List"]
    raw_response: str
    usage: list[Usage] = Field(default_factory=list)


class EvaluationResult(Record):
    sample_id: str
    prediction: str
    score: float = Field(ge=0, le=1)
    status: Literal["completed", "failed"]
    page_recall: dict[str, float | None]
    recall_reason: str | None = None
    pipeline_ms: float = Field(ge=0)
    extraction_ms: float = Field(ge=0)
    total_ms: float = Field(ge=0)
    error: str | None = None
