# Integration contract

The evaluator calls the current `kanggraph-rag` Python API through `RagPipeline`. This contract keeps dataset loaders and retrieval strategies independent of scoring. Verification uses fakes, not live providers.

## Dataset loader

Instantiate the class given by `dataset.factory` with `(options: dict, root: pathlib.Path)`.

- `load() -> Dataset`: return the entire metadata population, stable unique sample IDs, and document references.
- `materialize(document_ids: list[str]) -> Dataset`: obtain/verify the specified PDFs and return the updated population with checksum/page counts and revised evidence validation. Preserve previously materialized documents across calls.

The public Pydantic schemas live in `kanggraph_rag.eval.schemas`. Source adapters map to five evidence labels (`text`, `table`, `chart`, `image`, `layout`); an empty list explicitly means unknown. Multiple labels are allowed. Answer kinds are `integer`, `float`, `string`, `list`, and `unanswerable`. For unanswerable samples the reference sentinel is exactly `Not answerable`; absence of gold pages alone does not imply abstention.

Use source-native IDs, or a stable source-row identifier plus a content hash and revision. A list answer is one structured answer, not a collection of alternative references. Missing or corrupt page labels must be reported in `evidence_status` and `validation_issues`; do not silently shrink an invalid gold set to make recall easier.

All PDF paths are relative to the configured workspace. Gold pages use physical PDF numbers starting at 1. Preserve any original page labels and answer format in `raw_metadata` for audit. The runner checks manifest and PDF hashes before execution.

## Pipeline adapter

Instantiate the class given by `pipeline.factory` with `(options, root)`. Implement the `Pipeline` protocol in `kanggraph_rag.eval.pipelines.protocol`:

- `mode`: `fixture` or `live`; it must agree with the runner and extractor. Live requires a benchmark-mode dataset.
- `supports_retrieval`: whether ranked page retrieval is implemented.
- `prepare(documents) -> list[Usage]`: prepare/open the corpus and return preparation usage once.
- `answer(PipelineRequest) -> PipelineResult`: process the question against only its supplied documents.

The request contains **only** `sample_id`, `question`, and document descriptors. It contains no reference answer, evidence labels, gold pages or unanswerable flag. Indexing consumes PDF contents only. Per-question document scope is fixed for the current benchmark mode.

Example result:

```json
{
  "response_text": "The reported increase is 12.5%, supported by page 2.",
  "retrieved_pages": [
    {"document_id": "report.pdf", "page_number": 2},
    {"document_id": "report.pdf", "page_number": 4}
  ],
  "citations": [{"document_id": "report.pdf", "page_number": 2}],
  "usage": [{
    "call_id": "provider-request-id",
    "stage": "generation",
    "provider": "provider-name",
    "model": "exact-model-version",
    "input_tokens": 1000,
    "cached_input_tokens": 200,
    "output_tokens": 100,
    "reasoning_tokens": 0,
    "cost_usd": null,
    "status": "unknown"
  }],
  "timings_ms": {"retrieval": 20, "generation": 500}
}
```

List order defines retrieval rank. The adapter must collapse chunks into a ranked page list using a documented rule (for example maximum chunk score), before top-k. The evaluator additionally removes duplicate page identities while preserving order. `retrieved_pages: null` means unsupported; `[]` means a supported retrieval found nothing. Citations are separate and never used as a substitute ranking. Out-of-document/out-of-range results are contract failures.

Call IDs must uniquely identify actual external calls. Repeating the same event must not create new billing; retries that really call a provider again need new IDs. Input token totals include cached tokens, output totals include reasoning tokens. Attach known usage to `StageError` if a stage fails after billable activity. Never invent usage or zero cost. Provider prices need an `as_of` date and per-million input/output rates, plus cached-input rates when relevant.

Only the evaluator knows the reference. The LLM extractor receives question and response text, then produces the official `Extracted answer` / `Answer format` fields. It must not receive gold labels or rewrite a failed document read as correct abstention. Configure and calibrate its exact model before real runs. Requested settings and the prompt are fingerprinted; usage/model IDs come from the response. The configured question limit is not a hard USD cap.

## Python integration and resume

Optional pipeline hooks are `describe() -> dict` (fingerprinted settings),
`bind_tracker(journal, *, run_id, strategy)` (one journal), and `restore(documents)`
(reopen prepared state on resume without repeating provider work). Pipelines without hooks still
implement the original two-method protocol. `PipelineResult.metadata` holds actual model ID and
retrieved chunk identity/rank/score; it must never hold credentials.

`RagPipeline` uses `index_pdf` and `ask`, one answer client per batch, and the existing Retriever
protocol. A custom retriever factory takes keyword arguments `index`, `config`, `tracker`, `options`.
The shared wrapper applies chunk and formatted-context limits before `ask` builds its prompt.
Cross-document retrieval needs a future pipeline contract; this adapter explicitly supports one PDF.

`describe()` records a comparison recipe with answer/embedding/parser/chunk settings, caption model
(currently null), prompt hash, chunk top-k and context character budget. The run records strategy,
recipe/manifest comparison hash, adapter/pipeline code hash, and the resolved config. A changed
TOML, implementation, resource, or manifest prevents resuming the same run.

Extractors can also implement `describe() -> dict` for resolved, non-secret settings. The runner
includes this metadata in the run fingerprint, comparison hash, journal header and report.
`OpenAICompatibleExtractor` records the resolved endpoint's digest, requested model, effective
request parameters, prompt hash, cost policy and its stable explicit extractor
`policy_version`. It does not record the raw endpoint or API key; changing the endpoint or policy
version blocks resume, while key rotation at the same endpoint is allowed. Custom extractors
that resolve external settings should implement this hook; otherwise only their configured
options and code are fingerprinted.

A response with malformed token usage fails extraction with a `StageError` carrying the call.
Its valid response model, call ID and provider charge are retained when available. Malformed usage
stays terminal and is never retried. Missing usage is allowed but remains unknown. Valid usage
survives an answer-format parsing failure. An empty/non-text reply, a strict parse failure or a
truncated reply (`finish_reason` `length` or `max_tokens`, even when the visible fields parse)
earns at most one additional evaluator response attempt inside the shared four-attempt transport
ceiling; retries never nest. Transient transport failures and the router safety preamble keep
their existing bounded retry behavior. Each question makes at most four paid extraction calls,
and every attempt keeps its own call ID, reported model, token counts and provider charge when
present, including safety and parse failures. All attempt usage rows are retained on recovery and
terminal failure, so a recovered question can cost more than a first-attempt success. Valid
answers are never retried based on score or gold labels, and provider replies accepted in one run
can still vary in another. Reports keep known costs and count unknown calls, including after
report regeneration or resume. A started
attempt without a done, failed, or unknown event also counts as unknown at export, so an interrupted
invocation cannot report complete cost. Live runs allow one paid attempt per stage, so a stopped
preparation or in-flight attempt may stay terminal on resume; recovering means a new, paid run
rather than an automatic re-buy.

Usage model IDs and cached/reasoning counts can be null. Unknown provider model IDs are never
replaced with the requested ID. Raw pipeline telemetry retains requested IDs and provider fields.
`Usage.model_requested` and `Usage.model` distinguish requested and provider-reported models.
`Usage.reported_cost` preserves a finite nonnegative numeric `usage.cost`, including zero.
By default its currency is unknown. Set `reported_cost_policy` separately in pipeline/extractor
options to `usd_assumed` or `usd_verified` to populate `cost_usd`. Assumed USD is marked
`cost_basis: provider_usd_assumed`, `status: estimated`, and `usd_currency_assumed: true` in reports.
Verified USD uses `provider_usd`/`reported`; configured pipeline token estimates use `token_rates`.
The answer provider's currency policy does not affect another embedding or parsing provider.
The report's cost `status: complete` means all recorded charges are covered; check the separate
currency-assumption flag before treating the number as verified USD. Model summaries contain
both requested and reported IDs; missing reported IDs stay null.
Remote parsing without known charges makes preparation cost incomplete. Known calls remain in
the journal even when a later step fails.

See [verification](verification.md) for manual smoke and extractor checks. Full B/C runs remain
separate; a small extractor check does not establish agreement across the full benchmark.

## Optional HTTP integration

`BackendPipeline` remains available through `backend-smoke`. It uploads, creates a chat and consumes
the answer stream, with indexing inside that request. Backend main `5f11e9c` and worker main
`dfc1060` do not expose retrieved-page rankings or provider usage through HTTP; Python does.
Backend smoke keeps unsupported metrics null. This HTTP telemetry gap does not block the direct
Python evaluator. See [metrics handoff](metrics-handoff.md).
