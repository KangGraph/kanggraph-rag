# KangGraph evaluation foundation

Dataset-independent document QA evaluation in `src/kanggraph_rag/eval/`, migrated from
backend branch `feature/evaluation-backend-integration` at `49a587a`.

Available: pinned MMLongBench-Doc loader, reproducible proportional subsets, official answer
extraction/rule scoring, page recall, cost/latency reports, evidence breakdowns and resumable runs.
`RagPipeline` calls this repository's **`index_pdf` and `ask` Python API**. It does not use the
backend chat API for benchmark measurements. The optional `backend-smoke` command remains an
application integration check.

Automated verification uses fakes and HTTP mocks. Manual Kiyara smoke and extraction checks
are documented in [verification](docs/verification.md); full B/C runs belong to their final-run tickets.

## Setup

From the repository root (Python 3.12 or 3.13):

```sh
uv sync
uv run kg-eval --help
```

The root Python package and `uv.lock` cover the evaluator and pipeline. Evaluation dependencies are in the
development group and excluded by `uv sync --no-dev` in the production worker.
All commands below run from the repository root.

```text
src/kanggraph_rag/eval/  # loaders, metrics, runner, adapters and extraction prompt
tests/eval/              # evaluator tests alongside other stage tests
eval/                    # configs, examples, snapshots, docs and ignored local data/runs
```

There is one `pyproject.toml` and one package; `kg-eval` remains the CLI command.
Plugin factories now use `kanggraph_rag.eval.*` (update any private YAML configs).
Existing frozen schema-1 manifests with `kg_eval.*` loader metadata remain readable without
changing their content hash or sample selection. Fresh manifests use the new module name,
so their hash differs from the historical snapshot even with the same selected questions.
Existing run logs remain on disk; changed code/config fingerprints require a new run ID.


## Prepare the real dataset without model inference

```powershell
uv run kg-eval prepare --config eval/configs/mmlongbench-doc.yaml
```

This downloads the pinned official annotations and PDFs needed for a 200-question subset (seed 42), validates PDF bytes against Git blob IDs, counts pages, and freezes:

```text
data/manifests/mmlongbench-doc-200/
  manifest.json
  questions.jsonl
  documents.jsonl
  distribution.json
  validation.json
```

The manifest is the authoritative source and includes the selected samples, document paths, SHA-256 hashes, dataset revision, sampler parameters, distribution and validation. The other files are convenient exports. All selected PDFs must exist and pass checksum validation before the manifest is written. Cached files are reused; a different subset configuration needs a different `manifest_dir`. Paths are relative to `workspace`, which is resolved relative to the YAML file.

The source is `mayubo2333/MMLongBench-Doc` at revision `d73f0dc0be7e0a2ff6a403d5fe65fcd96461f384`: 1,082 questions over 135 PDFs. It is deliberately not mixed with the 1,091-row Hugging Face variant. The annotations SHA-256 is checked before parsing. PDFs and generated results are gitignored; preserve/copy the manifest together with the PDFs for an exact experiment snapshot.

Selection uses exact largest-remainder quotas for single-page, cross-page, unknown-page and unanswerable questions, then deterministic swaps to match overlapping evidence-type marginals and scope/type pairs. Tolerance is `max(1, ceil(0.02 * N))` questions per marginal. Missing evidence types have an explicit `unknown` group. Insufficient coverage or excessive deviation causes prepare to fail with a diagnostic distribution instead of claiming a representative subset.

Only selected PDFs and any PDFs inspected during sampling convergence are downloaded. The population profile uses raw annotations plus those inspected PDFs; the validation report explicitly states whether every population PDF has been checked. This is not a claim that all benchmark annotations have been corrected. Pages with missing/invalid labels remain answer-evaluable and are excluded from page recall. Source metadata is preserved; no automatic repairs to page `0` or `1418` are made.

A separate 30-question cross-PDF set has its own [build guide](docs/m3docvqa-30.md).

## Run the offline smoke demonstration

```powershell
uv run kg-eval run --config eval/configs/offline-smoke.yaml --run-id offline-demo
uv run kg-eval run --config eval/configs/offline-smoke.yaml --resume offline-demo
uv run kg-eval report --run eval/runs/offline-demo
```

The first command also prepares the fixture manifest if absent. It processes eight synthetic questions with independently canned pipeline outputs and an official-format parser, without API credentials or network inference. There are deliberately incorrect answers and incomplete retrievals. `examples/demo.pdf` is a blank synthetic PDF; these examples test the contract, not document understanding.

Run outputs: `config.resolved.yaml`, `manifest.json`, **one `tracker.jsonl`**, `results.jsonl`, `metrics.json`, `breakdown.csv`, and `report.md`. Synthetic costs are `null`/`synthetic`, never represented as actual zero-cost inference. Latencies describe fixture execution. A question limit below manifest size yields a partial run, and the CLI returns nonzero for partial/failed runs.

Resume checks configuration, manifest, code, and plugin resource fingerprints. A stored pipeline response is reused after an interruption before extraction; a stored extraction is reused before scoring. Completed/terminal-failed questions are skipped. Retrying a terminal failure requires a new run in this version. Each question contributes one final result; unique call IDs retain all known retry costs. An interrupted in-flight call is recorded as having an unknown outcome, and an attempt that started without a terminal event already counts as unknown when the interrupted invocation exports its report. Exactly-once external billing is not promised. Live runs allow one paid attempt per stage, so a stopped preparation or in-flight answer/extraction attempt may be terminal: resume marks it unknown and does not rebuy it automatically, and recovery needs a new run. Only one process can write a run tracker; an incomplete last line can be recovered, but corruption in a complete line is rejected.

The OpenAI-compatible extractor also fingerprints its resolved endpoint, requested model,
effective generation parameters, prompt, cost policy and explicit extractor `policy_version`.
Changing the endpoint environment variable or policy version requires a new run, even if the YAML
is unchanged. Only an endpoint digest is stored; raw endpoint values and API keys are excluded
from extractor metadata. Rotating the API key does not invalidate resume.

## Metrics and provenance

- **Accuracy and F1** follow the [official MMLongBench-Doc scorer](https://github.com/mayubo2333/MMLongBench-Doc/blob/d73f0dc0be7e0a2ff6a403d5fe65fcd96461f384/eval/eval_score.py). Accuracy averages per-answer scores, including fractional ANLS scores. F1 uses correct answer credit and abstention-aware denominators, not token overlap. Numerical tolerance and list handling are retained. Safe literal parsing replaces `eval`; malformed/empty lists score zero.
- **Page recall@k** is the intersection of unique retrieved `(document_id, physical_page_number)` pairs with gold pages, divided by the gold count, then averaged over eligible questions. This is an added retrieval diagnostic, not the benchmark's answer F1. Missing labels and unsupported ranking yield `null` with reasons; an actual empty retrieval yields zero.
- **Costs** preserve the provider's raw `usage.cost` as `reported_cost`. Both the Python adapter
  and extractor accept `reported_cost_policy`: `unknown` (default, no USD conversion),
  `usd_assumed` (explicit assumption), or `usd_verified` (use only with provider confirmation).
  Reports flag assumed currency with `usd_currency_assumed` and per-call `cost_basis`.
  Otherwise costs can use configured token rates (record their source/date). Missing charges
  and prices produce incomplete costs. A valid provider charge survives malformed token metadata.
  Retrieval/generation, extraction and preparation are separate. Reasoning tokens are included
  in output totals, not added twice. Local CPU/model-download costs are excluded.
- **Latencies** report mean, p50 and p95, with active invocation wall time separate. Checkpointed stage times and retry/backoff times are retained on resume. Time spent offline between invocations is excluded.
- **Breakdowns** cover evidence type, page scope, and answerability. Counts and recall denominators accompany metrics; evidence groups overlap, so their counts/costs are not additive. Standard page scope uses unique valid pages and does not pretend to reproduce the upstream raw-list scope breakdown.

The official extraction prompt is pinned in `../src/kanggraph_rag/eval/resources/extraction_prompt.md`.
`OpenAICompatibleExtractor` has mock transport coverage and a separate manual calibration script.
Malformed usage records a failed extraction while retaining any valid reported charge and is
never retried. Usage logs separate `model_requested` from the actual response `model`;
`metrics.json` summarizes both. An empty/non-text reply, strict parse failure or truncated reply
(`finish_reason` `length`/`max_tokens`, even if the visible fields parse) gets at most one
additional evaluator response attempt inside the existing four-attempt ceiling, with no nested
retries; transient and router-safety retries keep their existing behavior. Each question makes
at most four paid extraction calls, and each attempt keeps its own call ID, reported model, tokens
and charge when present. All attempt rows remain on recovery and terminal failure, so a retry adds
cost even when it recovers the answer. Valid answers are never retried or rejected based on score
or gold labels, so accepted outputs and final accuracy can still vary between runs.
An inexpensive extractor must be configured, checked, and identified in live reports; using
DeepSeek differs from the original GPT-4o protocol. Operational errors are scored zero and never
treated as successful abstention. Passing eight checks is not broad benchmark validation.

## Reproduce the bounded Kiyara checks

Keep `AI_API_KEY` in the ignored root `.env`. The following config explicitly assumes that
Kiyara's `usage.cost` is USD; the currency has not been independently confirmed. The policy
applies separately to answer and extraction calls, not unrelated embedding/parser providers.

```powershell
$env:KG_EVAL_EXTRACTOR_URL = 'https://kiyararouter.web.id/v1'
uv run python scripts/prepare_eval_smoke.py
uv run --env-file .env kg-eval run --config eval/configs/kiyara-smoke.yaml --run-id kiyara-dataset-smoke-NEW
uv run --env-file .env python scripts/calibrate_eval_extractor.py --config eval/configs/kiyara-smoke.yaml --run-id kiyara-calibration-NEW
```

The preparation script takes two fixed questions and one complete 10-page PDF from the existing
200-question snapshot, checks the PDF hash, and saves a separate canonical dataset. This is a
small integration sample, not a representative subset or a final B/C run. The main frozen subset
is unchanged. PDF parsing and BGE embeddings run locally; initial model downloads can be large.

Calibration uses eight predefined question/response pairs with expected outputs stored in
`examples/extractor-calibration.json`. Only questions and responses enter extractor requests.
It checks official rule-score agreement and output format, including preserving an incorrect
response and recognizing abstention. Calibration is not training or document QA evaluation.
Each run has one journal. The calibration script refuses reuse of a run journal; inspect its
`result.json` and `tracker.jsonl` before choosing a new run ID that makes new paid calls.

### OpenCode Go (opt-in)

The Go provider is opt-in and leaves the Kiyara profiles above unchanged. Answer, caption and
graph extraction use `glm-5.3-flash` through Go's OpenAI-compatible endpoint
(`https://opencode.ai/inference/go/openai/v1`) with `OPENCODE_API_KEY`; the evaluator uses
`deepseek-v4.1-flash`. The Go profiles keep the same benchmark prompts, temperature, output caps,
chunking, retrieval, graph settings, manifest/sampling and Cloudflare EmbeddingGemma 2 embedding
stanza as the Kiyara profiles:

- `configs/config-opencode-go-eval.toml` (matching repository root `kanggraph-rag.opencode-go.toml`)
- `configs/mmlongbench-doc-config-c-opencode-go.yaml`

Set only the public base URL and let the existing secret stay in the environment; never put keys
in YAML, TOML or `.env` copies:

```fish
# OPENCODE_API_KEY is already in the environment.
set -gx KG_GO_EXTRACTOR_URL https://opencode.ai/inference/go/openai/v1
uv run python scripts/smoke_opencode_go.py   # 4 synthetic calls, hard cap 6, no benchmark corpus
# After review and cap approval only:
# uv run kg-eval run --config eval/configs/mmlongbench-doc-config-c-opencode-go.yaml --run-id opencode-go-NEW
```

Official Go terms and limits are documented at
`https://opencode.ai/docs/console/go` and `https://opencode.ai/docs/console/api/inference`. Go is
designed for OpenCode and similar coding agents; clients must send their own truthful user agent
and a stable `x-opencode-session` per conversation. This client sends `User-Agent:
kanggraph-rag/0.1.0` and stable per-conversation sessions (no impersonation or bypass); because
RAG traffic is not a validated coding harness, confirm suitability before a wider run. Go plans
share rolling 5-hour, weekly and monthly allowances; the smoke and implementation do not fall back
to pay-as-you-go balance. The smoke aborts unless the usage meter is `ok` and every response
reports `opencode.billing_source: "go"`.

Go is a flat-rate subscription: the Go profiles set no token pricing and keep
`reported_cost_policy` at `unknown`, so Go's `usage.cost` ($0 balance charge within the plan) is
kept as raw `reported_cost`/`usage_raw.opencode` (including `allowance` and `list_cost`) while
`cost_usd` stays null rather than being misreported as pay-as-you-go spend or zero cost. Cache and
provider fingerprints are separated: extraction cache keys include provider + endpoint digest, and
inventory/caption identities include the caption provider, endpoint, model, prompt and settings.
The evaluator fingerprints provider/endpoint separately and omits keys. This implementation was
verified only by local fake tests and a bounded synthetic Go smoke; no full benchmark or private
corpus was sent through Go here.

The approved R4 Go selective-OCR baseline (`ca70690`) across C, Hybrid and B, including its
recorded vs supplemental-recovered results, hashes, offline validation and deferred ranking/
abstention changes, is documented in [R4 baseline](docs/r4-baseline.md). Its ignored local freeze
and offline verifier live under `eval/runs/series-go-ca70690-r4/baseline/`.

The final merged-#50 Go R5 benchmark (`7730bbc`, top_k=10/24,000-char context) across C, Hybrid
and B, including recorded vs 22/22 evaluator-recovered results, comparison against R4 recovered,
denominators, cost/latency and limitations, is documented in [R5 final](docs/r5-final.md). Its
ignored local reports, config snapshots and fixtures live under `eval/runs/series-go-7730bbc-r5/`
and the isolated `r5` artifact/cache paths.

## Extend and integrate

See [the pipeline/loader contract](docs/contracts.md). Add a loader class and point `dataset.factory` at its `module:Class`; the CLI and metric code do not branch on dataset names. The tests demonstrate a second input format and a second adapter through the same command.

## Run a small evaluation through the Python pipeline

1. Prepare the frozen subset using the command above. The current source remains the pinned
   **GitHub 1,082-row** revision; it has not silently switched to Hugging Face's 1,091 rows.
2. Review `eval/configs/rag-eval.toml`: answer provider/model, parser, embedding, chunk limit and
   prices. This starts from the evaluation baseline, not the production worker profile.
3. In `eval/configs/mmlongbench-doc-live.yaml`, replace the extractor model placeholder with the
   team's approved inexpensive exact model ID. Set `KG_EVAL_EXTRACTOR_URL`,
   `KG_EVAL_EXTRACTOR_KEY`, and the answer key named in the TOML in your process environment.
   Add dated extraction prices for `evaluation-extractor/<actual response model>` when known.
4. Run from the repository root:

```sh
uv run kg-eval run --config eval/configs/mmlongbench-doc-live.yaml --run-id python-smoke-01
uv run kg-eval run --config eval/configs/mmlongbench-doc-live.yaml --resume python-smoke-01
uv run kg-eval report --run eval/runs/python-smoke-01
```

The example evaluates **two questions** from the same frozen 200-question subset, so the report
is intentionally `partial` and the CLI exits 2. It indexes only documents needed by those two
questions. Preparing the manifest may download/validate all selected PDFs; it does not embed them.
The question limit and one stage attempt bound work, **not USD spending**. Unknown prices prevent
complete cost reporting; there is no hard monetary cap. Configure and approve actual providers
before running. A live run sends question/context and answer-extraction prompts to those providers;
a remote parser also receives PDFs. No live run has been executed as part of migration.

One answer client is reused across questions. Pipeline stages and provider calls are written into
**the same `tracker.jsonl`** as evaluator checkpoints, nested under `pipeline_event`. The journal
records actual response model IDs, ranked retrieved pages/chunks, citations, cache events, usage,
and per-stage latency. The run config separately records requested models.

On resume, completed answers/extractions are reused. For remaining questions the adapter reopens
prepared indexes from the cache; a missing cache fails explicitly instead of silently repeating
preparation. Keep `eval/.cache` with the run. Terminal failures are not retried on resume. Live
runs require `max_attempts_per_stage: 1`; this controls evaluator attempts, not SDK retry policies.

### Strategies and comparability

`strategy: vector` uses the shared vector retriever. `strategy: config-c` runs pure KG retrieval;
`strategy: config-hybrid` fuses B's top-k vector ranking with Configuration C's KG-native evidence.
The hybrid adapter reuses B's vector artifact, query prefix, C's graph retriever, shared inventory,
caption/extraction paths, answer prompt and image handling; it does not copy or fall back between
retrievers. Hybrid runs the deterministic question analysis with no model call for name/alias,
heading, explicit anchor and FTS seeds, merges them with the validated vector seed nodes in one
bounded graph expansion under the existing node/hop caps, resolves graph nodes to canonical chunks
deduplicated with the vector chunks, and fuses the two ranked chunk lists by best rank (ties keep
vector order, except an explicit anchor/heading seed wins an equal-rank tie). Vector seed nodes are
not counted twice as graph hits; vector-seeded graph neighbors remain candidates and can rank
anywhere, while vector order is preserved when graph adds no independent evidence.
If graph-only evidence displaces a hit from a full vector list, the last slot can go to the
highest-ranked vector-expanded neighbor on a document page not yet represented in the selection.
Its graph trace is stored at `data.output.metadata.kg_trace` in each question's
`pipeline_done` event in `tracker.jsonl`; it records deterministic question analysis, seed sources
(vector chunk IDs/scores plus KG names, keyword hits and anchors), seed IRIs, each expansion
template/hop, node ranking and the `fusion` section's vector/graph rankings and final fused order.
Use `data.output.metadata.retrieved_evidence` for the actual context after the character budget.
`metrics.json` and `report.md` include page recall, answer scores, latency and known/unknown costs.
All strategies share `retrieval.top_k` and the same formatted-excerpt character budget.

The reproducible hybrid entry point is
`eval/configs/mmlongbench-doc-hybrid.yaml`. It selects the same frozen 200-question seed-42
manifest and the local Docling config used by B/C, limits the run to its first 20 questions, and
shares B's `data/config-b-artifacts` preparation scope. The shared `config-c-eval.toml` keeps the
answer model, caption model/settings, extraction settings, prompt, chunking and context budget
aligned with B and pure KG. It uses Cloudflare vectors and live answer/extraction providers, so this
is a teammate command, **not** an offline test or a cost cap. No revised live experiment was run
for the fusion change.

From the repository root, with approved provider credentials/caps and prepared dataset files:

```sh
uv sync --locked
uv run kg-eval prepare --config eval/configs/mmlongbench-doc.yaml
uv run kg-eval run --config eval/configs/mmlongbench-doc-config-b.yaml --run-id kan32-b-20
uv run kg-eval report --run eval/runs/kan32-b-20
uv run kg-eval run --config eval/configs/mmlongbench-doc-config-c.yaml --run-id kan32-c-20
uv run kg-eval report --run eval/runs/kan32-c-20
uv run kg-eval run --config eval/configs/mmlongbench-doc-hybrid.yaml --run-id kan32-hybrid-20
uv run kg-eval report --run eval/runs/kan32-hybrid-20
```

Use a new run ID after a terminal failure. Preserve `eval/.cache` and `eval/data/config-b-artifacts`
for resume and cross-strategy artifact reuse. Compare identical manifest hashes and review each
`tracker.jsonl` trace plus `metrics.json` cost completeness; successful fixture tests do not claim
benchmark quality.

Every strategy goes through the same `ask` function, answer prompt and context limiter.
`context_max_chars` caps formatted excerpts including IDs/page labels and separators, excluding
the system prompt and question; it is not a token budget. Whole chunks are admitted in rank order
until the first chunk would exceed the limit. `retrieval.top_k` additionally limits chunk count.
`comparison_hash` covers the manifest, question limit, extraction config, answer/embedding/parser/
chunk settings, prompt hash and context limits. It excludes strategy. Check it together with
recorded implementation hashes and actual model IDs before comparing runs; it is not proof of
identical provider internals.

**Recall k means unique retrieved pages**, ranked by first occurrence in chunk rank order, after
the shared context limit. Five chunks can yield four pages. `recall@5` then uses those four;
the adapter does not retrieve extra chunks to reach five pages. This is a documented convention
for the harness, not a claim that `top_k=5` requests five pages. Counts and chunk limits are logged.

Current limitations: one PDF per question; no figure captioning/image embedding in the baseline
(`caption_model: null`); supplied custom retrievers must return chunks for that PDF and log any
provider calls through the tracker. Unknown LlamaParse charges remain incomplete. Cached indexes
are not charged again; historical preparation cost and local CPU/RAM costs are not included.
The production HTTP limits of 5 MiB/10 pages do not apply to the direct Python interface.

## Backend upload, indexing and question smoke

This command requires the configured backend and its real RAG service, database and file storage. It sends one PDF and one question, which may incur server-side processing costs. It performs no answer extraction or benchmark scoring. Authentication uses an existing signed-in user's `kg_session` cookie supplied through an environment variable; the adapter validates it through `GET /api/v1/auth/session`. It does not register accounts or persist credentials.

From the repository root, set `KG_EVAL_BACKEND_URL` to the backend origin (for example `http://localhost:3001`, without `/api/v1`), and supply `KG_EVAL_BACKEND_SESSION` securely in the process environment. Remote origins require HTTPS. Then select a question ID from `data/manifests/mmlongbench-doc-200/questions.jsonl`:

```powershell
uv run kg-eval backend-smoke --config eval/configs/mmlongbench-doc.yaml --sample-id '<selected sample_id>' --run-id backend-check-01 --accept-processing
```

Use the actual sample ID in place of the placeholder. The command checks the existing manifest/PDF hashes, authenticates, reads `/documents/config`, and rejects disabled RAG or a PDF over the configured byte/page limits before uploading. It does not truncate the PDF or silently replace the selected question. The current backend caps uploads at 5 MiB and pages at 10 (configuration can lower either limit). Many MMLongBench-Doc PDFs therefore remain ineligible for this API.

The adapter uploads with multipart processing consent, receives `{id, name}`, creates a fresh chat, then posts one user message to `/chats/:id/stream` with `ragDocumentId`, `modelId`, and `acceptProcessing: true`. The current API has no status-polling or direct document-question endpoint. Indexing happens during the first question; the backend may reuse an index on subsequent requests. The adapter parses UI-message SSE text and source URL events, verifies citation document/page identities, and requires a successful finish plus `[DONE]`. Incomplete, errored, oversized or invalid streams fail the run.

No upload or question is automatically retried. Upload idempotency and automatic expiry are not guaranteed by the current API. PDFs and created chats remain in backend storage; their IDs are recorded in the tracker for follow-up. A timeout may leave server processing running. Each smoke command sends only one PDF/question; it is not a cost cap.

Outputs are `runs/backend-check-01/tracker.jsonl` and `result.json`. The result includes the answer, citations mapped to manifest document IDs and physical pages, backend document/chat IDs, selected chat model ID, upload duration, combined indexing/answer request duration and total elapsed time. The selected chat model is not evidence of which model the external RAG worker actually used.

**HTTP smoke limitations:** accuracy/F1, retrieval recall and cost remain `null`, with explicit reasons in `metric_availability`. Backend smoke deliberately omits extraction/scoring. Scored evaluation uses the Python runner above. Recall@k requires the ranked pages retrieved before generation, which the API does not expose. Cost requires model usage/provider costs, also absent from the API. Citations cannot substitute for retrieval rankings, and absent usage cannot be reported as zero cost. Internal indexing/retrieval/generation durations are unavailable; client request timing combines these stages with backend and network overhead. See [the Python/HTTP distinction and optional API handoff](docs/metrics-handoff.md).

The one-question integration run refuses an existing run ID and has no resume; inspect its result directly, rather than using the fixture `report` command. Optional adapter settings use `pipeline.factory: kanggraph_rag.eval.pipelines.backend:BackendPipeline` and `pipeline.options`: `base_url_env`, `session_env`, `model_id`, `request_timeout_seconds`, and `answer_timeout_seconds` (default 300 seconds, to allow indexing before stream headers). Without `model_id`, the adapter uses the newly created chat's model. HTTP timeouts bound individual blocking operations; the stream parser additionally checks an elapsed deadline between received chunks. Removed options `poll_seconds` and `indexing_timeout_seconds` now fail configuration validation.

Store only environment variable names, never credentials, in YAML. `--accept-processing` is required for every backend-smoke invocation. The fixture evaluator and its resume behavior remain available through `run`. Verification uses HTTP mocks; a successful real-service smoke has not yet been claimed. Full B/C experiments remain separate.

## Checks

```powershell
uv run ruff check .
uv run ruff format --check .
uv run pytest
```

Tests are offline. They cover official scorer golden cases, annotation defects, proportional sampling, recall edge cases, tracker locking/recovery, retries, interruption/resume, fingerprint mismatches, and loader-only extension. Golden scorer cases identify the upstream revision and file hash. See [third-party attribution](THIRD_PARTY_NOTICES.md).

### Reusing frozen inputs for B, C and Hybrid

To evaluate a different answer provider on existing documents, set
`pipeline.options.frozen_inventory` to a mapping with the original `source_run`,
`manifest_hash`, `parser_identity` and `caption_model`. Use the same mapping in all three
profiles. After binding the tracker, copy the original `docs/<owner>/<sha256>/parsers`
directories and `vectors.json` files to the same relative paths under the new
`pipeline.artifacts.root`. Exclude graphs and extraction caches. Verify the copied
files against the original run before starting. The adapter checks the manifest,
requires the original inventories and validates Hybrid vectors without rebuilding
them. Missing inputs stop preparation. Source labels are supplied by the operator.
Keep the original Vector scores as historical results when generation or evaluation
settings differ. Compare new C and Hybrid runs separately. The `parser_identity` value must
name the frozen scope explicitly and is checked verbatim; do not edit or relabel an old
identity to bypass a miss. The bounded Docling parser uses a newer identity than historical
R4 (`inventory=2`, unbounded fallback), so R4 frozen inventories remain historical inputs and
need an explicit new preparation scope/run (with approved caps) before reuse; no preparation
runs automatically and no live rebuild is triggered by deploying or documenting this code.
LlamaParse's legacy cache identity is unchanged, so its stored inventories remain usable.

### Freezing a graph extraction cache for C then Hybrid

`frozen_inventory` shares prepared inventories and vectors only; it deliberately excludes graph
extraction caches, and Configuration C still retries missing units when a cache entry has residual
skips. To freeze exactly C's extraction results for a following Hybrid run, opt in through the
Configuration C/Hybrid adapter option `pipeline.options.frozen_extraction_cache: true`.
The option is off by default and is not a TOML/RAG setting, so normal CLI, worker and evaluation
runs keep retrying skipped units. A frozen read takes the existing cache entry for the same
extraction key (inventory, parser, prompt, provider, endpoint, model and content settings); it
reuses recorded valid units and residual skip metadata with zero model calls and never rewrites
the cache. A missing, invalid, incomplete or mismatched entry fails preparation closed.

Use an isolated cache for both runs by copying the profile TOML and changing only
`[paths].cache_dir` (prices, timeouts and concurrency already stay out of the extraction key, and
`cache_dir` is not part of the identity either). Then point both configuration files at that
profile TOML:

```toml
# eval/configs/config-c-eval-r3.toml (copied from config-c-eval.toml)
[paths]
cache_dir = ".cache-r3"
```

```yaml
# eval/configs/mmlongbench-doc-config-c-r3.yaml
pipeline:
  factory: kanggraph_rag.eval.pipelines.config_c:ConfigCPipeline
  options:
    rag_config_path: configs/config-c-eval-r3.toml
    artifact_dir: data/config-b-artifacts
    # omitted / false: C retries units missing from the cache once and updates it
```

```yaml
# eval/configs/mmlongbench-doc-hybrid-r3.yaml
pipeline:
  factory: kanggraph_rag.eval.pipelines.config_hybrid:ConfigHybridPipeline
  options:
    rag_config_path: configs/config-c-eval-r3.toml
    artifact_dir: data/config-b-artifacts
    frozen_extraction_cache: true
```

Copy the existing `eval/.cache/graph-extraction` entries into the isolated
`<workspace>/.cache-r3/graph-extraction` first, run Configuration C to completion so its retries
are recorded there, then run Hybrid with `frozen_extraction_cache: true`. Hybrid's preparation
prints/records `extraction_cache: frozen (...)` in its comparison settings and reuses C's units
and residual skips without new extraction. Do not enable this option in normal profiles or point
it at an older pre-run cache; the option trusts the configured isolated cache directory and only
validates the entry against its content key and the requested inventory. Leave `frozen_inventory`
and the model/parser/chunking/extraction TOML settings unchanged between the two runs so both use
the same extraction key.
