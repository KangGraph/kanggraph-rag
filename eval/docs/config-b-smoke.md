# Configuration B bounded live smoke

A 20-question run of the real Configuration B path through `kg-eval`: the shared worker
inventory (page text, table structure, captioned figures with asset IDs and crops), document and
query prefixes, native Cloudflare EmbeddingGemma 2 vectors, `VectorRetriever` ranking, and the
shared answer prompt/model/budget. It reuses the frozen KAN-11 subset and its manifest identity.

**Status: not run.** Do not execute this until the coordinator/team agrees on the provider, cost
and data bounds below. It makes paid external calls and leaves the machine. A full KAN-23 run is
out of scope. Live image-input support for figure captions has not been verified.

## What is configured

| File | Purpose |
| --- | --- |
| `configs/mmlongbench-doc-config-b.yaml` | dataset, frozen manifest, 20-question bound, extractor |
| `configs/config-b-eval.toml` | answer/caption model, Cloudflare embedding profile and price, parser, shared context budget |

The run selects `strategy: config-b`, which `ConfigBPipeline` requires; the legacy `vector`
baseline cannot be labeled as B. The first 20 questions of the frozen seed-42 subset run because
`run.max_questions: 20`; per the pinned manifest they span 11 PDFs and 425 pages. That is a
question count, not a spend cap, and the report is `partial` (exit code 2) by design.

The answer profile mirrors the private worker
(`kanggraph-rag.worker-glm-5.3-flash.toml`): `z-ai/glm-5.3-flash`, temperature 1.0 and a
2,048-token output cap. Captions share the model and prompt but use `reasoning_effort: low` and an
8,192-token budget, because GLM-5.3-Flash cannot disable reasoning and reasoning tokens count
against the cap (one heavy crop filled 4,096 entirely with reasoning and returned no caption); the
worker's `thinking: disabled` switch is silently ignored by this gateway.
Captions also run at temperature 0 in this profile so caption text, and therefore the indexed
text, is reproducible between runs; the deployed worker keeps its own sampling settings, and
Configs B and C must share this caption setting for their comparison to be meaningful. A stalled
caption is retried at most three times - four attempts in total, 1 + 3 - and only for a transient
provider failure: a timeout, a dropped connection, a 5xx response, or a 429. A 5xx means the provider
was momentarily unable to serve and a 429 means it asked for a slower pace, so either can clear on
its own; any other 4xx (bad parameters, an auth failure, an unknown model) is the request's own fault
and fails immediately with no retry, because trying again would repeat it. Each attempt is recorded
as its own `llm_call` event carrying `attempt`, its own usage and the failure class with its numeric
status (`InternalServerError:503`, `RateLimitError:429`), so a retry names its trigger; the
embedding request and the answer extractor follow the same bounded rule below, and no other call in the run retries. The retries are spaced, not stacked: a jittered 1-2 s wait before the second
attempt, 4-8 s before the third and 8-16 s before the fourth. Run 06 showed why - its outage hit 11
concurrent captions inside the same second and the immediate retries re-hit the same outage - and run
07 showed the same shape with five 5xx responses inside one second, so two captions would otherwise
burn every attempt and abort preparation. Jitter also keeps the pool from retrying in lockstep and
re-creating the burst, and every bound is far below the 180 s caption timeout, so a retry still fits
inside one bounded call; a caption that succeeds first time waits for nothing. The ceiling is set by
the observed failure rate: run 09 failed 8 of 56 attempts (~14%) and exhausted the old three-attempt
ceiling once, and at 14% per attempt that ceiling leaves ~0.27% per caption, about 1.6 expected fatal
stalls over a run's ~600 captions. Four attempts takes that to ~0.23 and five to ~0.03, so the
fourth attempt removes almost all of the risk for one extra window. Captions carry their own 180 s
timeout, above the observed caption p95, while the answer timeout is unchanged. Configs B
and C share this model, prompt, parser and context budget. The parser stays the explicit local
Docling path, and the answer extractor is KAN-11's separate calibrated model, not the answer model.

### Embedding retries

The native Cloudflare Workers AI embedding request carries the same bounded rule, because it is the
other paid stage that fans out across a document and used to have no retry at all: run 08 lost
preparation to one transport failure after 40.9 s even though its captions were healthy. A
transport failure or timeout, a 5xx and a 429 are retried at most three times - four attempts in
total - with the same jittered wait windows (1-2 s before the second attempt, 4-8 s before the
third, 8-16 s before the fourth). A 5xx means the provider was momentarily unable to serve and a 429
asks for a slower pace, so either can clear on its own; any other 4xx repeats on a retry and fails
immediately, and a 200 whose body is malformed is a logic error rather than an outage, so it is not
retried either. Each attempt is its own tracked `embedding_call` carrying `attempt`, its own usage
and the sanitized classification (`status=503, type=http_error`, `status=none, type=transport`), so
cost accounting stays per attempt and the final message keeps its unchanged shape. The 30 s request
timeout is unchanged, so four attempts plus their jittered waits still fit in a bounded step, and a
request that succeeds first time never waits.

### Extraction output budget

The extractor's output cap in the B profile is 2048 tokens, up from 256. The cap is a ceiling, not
a charge: only generated tokens are billed, so a budget the reply does not use costs nothing. The
extractor is a reasoning model and reasoning counts against the same cap, so 256 was less than
reasoning alone consumed: in run 08's full subset 10 of 200 questions came back with
`finish_reason=length`, 256 reasoning tokens and an empty reply, which the parser could only report
as `LLM extraction output was not parseable, output truncated`. Run 08 measured reasoning on the
extractor at p90 170 tokens with the tail censored by the old cap, and completed replies at a
median 82 output tokens, so 2048 leaves eight times the highest observed reasoning plus room for
the two-field reply, and matches the budget the answer call already completes within. The cap stays
a comparison setting: `request_parameters` is part of `extractor_metadata` and therefore of the
comparison hash, while the preparation identity is untouched, so cached preparation is still
reused.

Together with the caption rule above, all four paid call paths - caption, answer, embedding and
extraction - share one retry policy and one ceiling of four attempts. The answer call takes the
same transient classification inside the shared `ask` pipeline, so every answer caller inherits it:
run 08 lost 20 of 200 questions to a single transient provider error each, because the answer path
retried nothing. `run.max_attempts_per_stage: 1` still means the runner never re-runs a whole
stage; the bounded retry happens inside one stage attempt, and every answer attempt is its own
tracked `llm_call` with `attempt` set, so a retry cannot hide a paid call. The evaluator's answer
extractor makes up to four attempts on a timeout, dropped connection, 5xx or 429 (any other HTTP
status is fatal on the first attempt) with the same 1-2 s, 4-8 s and 8-16 s windows; run 10 lost 5 of
20 questions to one transport error each because it retried nothing. An empty/non-text reply, strict
parse failure or truncated reply earns one additional response attempt inside that same ceiling, so
there are no nested retries and no fifth paid extraction call. Malformed usage stays terminal with
no retry. Every attempt enriches its own call ID, model, tokens and reported charge when present,
and each attempt is journaled as its own `usage` row; recovery and terminal failure both retain all
attempt rows, so a recovered question can cost more than a first-attempt success. A valid reply is
never retried or rejected by score or gold answer, so accepted outputs and final accuracy can still
vary between runs. The extractor `policy_version` in `describe()` is part of `extractor_metadata`,
the comparison hash and the resume fingerprint; changing it requires a new run ID.

### Caption concurrency (opt-in)

A caption call is network- and token-bound rather than CPU-bound, at a measured median of about
15-33 s per visual asset. Serially that puts the 20-question gate near 5.5 hours and makes the
full subset run impractical, so `[asset_caption].concurrency` fans the caption calls out over a
bounded thread pool: **default 1**, which keeps the serial path exactly as before. Suggested
starting value is **4**; raise it only while watching the run log. The router may rate-limit a
fan-out, which appears as a provider status error and fails preparation (a failed caption is never
dropped), so treat repeated failures as a signal to lower the value rather than raise it. Per-call
behaviour is unchanged at any value: same prompt, same request, the same bounded transient retry,
and the same usage and cost recording per attempt. Results are applied by asset ID, so the
inventory is identical for any pool size or completion order.

Concurrency cannot change prepared content, so it is not part of the preparation identity (see the
`Local` note below) and it never forks the artifact scope. Any value used for an experiment must
still be recorded in the run comparison settings metadata - `caption_settings` carries it
automatically via `describe()` - so a fan-out run is distinguishable from a serial one in the
comparison, and B and C must use the same value to stay comparable.

## Data and external providers involved

- **Dataset**: the pinned public MMLongBench-Doc revision `d73f0dc0…` (1,082 rows). `prepare` may
  maintain the frozen sampling profile and download/validate the whole frozen subset, while only
  the PDFs selected for the 20 questions are parsed, captioned and embedded by the B path. Public
  benchmark PDFs, not user documents.
- **Local**: Docling parses the selected PDFs; no PDF leaves the machine. Inventories, crops and
  vectors live in `eval/data/config-b-artifacts` (gitignored disposable storage, never the
  production S3 bucket), scoped to the preparation identity: the frozen manifest plus the settings
  that change prepared content (parser identity, chunking, caption model, prompt and settings,
  embedding provider and model, worker limits; caption `concurrency` is deliberately excluded
  because it cannot change prepared content). A fresh run ID with an unchanged preparation
  identity reuses the prepared artifacts with zero provider calls; changing any of those settings
  forks a new scope instead of merging, and run output stays per run ID.
- **Cloudflare Workers AI**: document excerpts and question text are embedded by
  `@cf/google/embeddinggemma-2` through the native `/ai/run` route. Needs
  `CLOUDFLARE_ACCOUNT_ID` and the token named by `vector_embedding.api_key_env`.
- **Answer/caption model** (`llm.base_url` / `llm.model`): receives excerpts and the question for
  each answer, and each figure crop as an image for captioning during preparation. Needs the key
  named by `llm.api_key_env`. Confirm the approved model accepts image input; if it does not,
  agree an approved caption-capable model and record it — that changes the comparison settings
  and requires a new run ID.
- **Answer extractor** (`extractor`): receives only the question and the answer text. Needs the
  variables named by `base_url_env` and `api_key_env`. The configured model is the extractor
  profile already used in the Kiyara checks; replace it with the exact approved ID if different.

No backend, production storage, database, deployment or KG/hybrid path is touched. For the
20-question bound, exactly one answer call happens per question plus at most three more for a
transient failure, and one query embedding; each question's extraction makes one attempt plus at
most three more under the shared four-attempt ceiling, including at most one response retry for an
empty/non-text, strict parse failure or truncated reply. Caption
calls equal the number of visual assets (images, charts, diagrams; tables
are not captioned) in the selected PDFs, and embedding requests equal the text/table/caption
chunks summed per document and split by `vector_embedding.batch_size` — so both depend on document
content and chunking, not one call per PDF. `max_attempts_per_stage: 1` means the runner never
retries a whole stage; the only retries are the explicit bounded per-call ones above, which
include the answer call, and the answer/caption client constructs the OpenAI SDK with
`max_retries=0`, so the SDK adds no hidden retries of its own. Each document's
vector artifact is capped at 64 MiB, the evaluation-only bound that replaces the private worker's
8 MiB HTTP artifact cap, and fails closed rather than truncating.

## Commands

From the repository root, after the frozen manifest exists:

```sh
uv run kg-eval prepare --config eval/configs/mmlongbench-doc-config-b.yaml
uv run --env-file .env kg-eval run --config eval/configs/mmlongbench-doc-config-b.yaml --run-id config-b-smoke-01
uv run --env-file .env kg-eval run --config eval/configs/mmlongbench-doc-config-b.yaml --resume config-b-smoke-01
uv run kg-eval report --run eval/runs/config-b-smoke-01
```

Use `--resume` only with the same run ID; a new ID is a new paid preparation and run. Keep `.env`
gitignored and never print, copy or commit its values. The first Docling run may download local
parser models; that is existing behaviour, not a Cloudflare fallback.

## Sanitized aggregate evidence only

Share aggregate numbers and status values only. Never post `tracker.jsonl`, `results.jsonl`,
`manifest.json`, `config.resolved.yaml`, `metrics.json` itself, or any sample/document/run IDs,
filenames, paths, crop keys, prompt/excerpt text, raw responses, endpoints or credentials. Do not
copy `pipeline_metadata.comparison_settings`, `cost.models` or `extractor_metadata`: provider
fields can be endpoint URLs and the settings blocks include paths. This whitelist keeps numeric
aggregates, statuses and reproducibility hashes:

```sh
jq '{mode, strategy, status, manifest_hash, comparison_hash,
     planned: .overall.planned, completed: .overall.completed, failures: .overall.failures,
     accuracy: .overall.accuracy, f1: .overall.f1,
     recall: (.overall.page_recall | with_entries(.value |= {value, n_scored})),
     latency_ms: .overall.latency_ms,
     cost: {status: .cost.status, total_usd: .cost.total_cost_usd,
            known_usd: .cost.known_cost_usd, unknown_attempts: .cost.unknown_attempts,
            usd_assumed: .cost.usd_currency_assumed,
            by_stage: (.cost.by_stage
                       | with_entries(.value |= {known_cost_usd, calls, unknown_calls}))}}' \
  eval/runs/config-b-smoke-01/metrics.json
```

Report model IDs separately, as literal strings, only after checking them against the run:
answer/caption `z-ai/glm-5.3-flash`, embeddings `@cf/google/embeddinggemma-2`, extractor the
approved exact ID. `null` cost fields are honest gaps (unknown extraction price or missing
usage), not zero spend.

## Bounded fake reproduction (safe to run any time)

```sh
uv run pytest tests/eval/test_eval_config_b.py -q
```

This is the credential-free reproduction of the same plugin/runner boundary: a 12-page synthetic
PDF above the worker demo cap, caption/table/crop evidence, Cloudflare pricing in the one
journal, retrieved-versus-cited recall, and fresh-run isolation versus same-ID resume reuse. It
makes no network or provider calls.

## Gate conditions before running

1. Team approves the 20-question bound, the Cloudflare embedding price, and the answer, caption
   and extraction models (including image input for captions).
2. The frozen manifest identity matches the expected snapshot; a changed manifest/config/code
   fingerprint blocks resume rather than mixing runs.
3. The Cloudflare and answer credentials are provided through the named environment variables.
4. A run counts as evidence only if all 20 questions complete and cost status is explained.
   Any failure is a bug to diagnose; rerunning the same questions is a new paid run.

Recall@k is computed from the ranked `retrieved_pages` recorded before generation, not from the
model's citations. The journal keeps both lists, plus per-question latency, asset IDs/crop
provenance, usage and the priced embedding calls in the evaluator's single journal.
