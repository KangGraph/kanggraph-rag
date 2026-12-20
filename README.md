# kanggraph-rag

Document-QA pipeline and experiment harness for KangGraph: a PDF and a question in, an answer with the source pages out.

## Quick start

```sh
uv sync
uv run pytest
uv run --env-file .env kanggraph-rag ask paper.pdf "What does the paper conclude?"
```

- `.env` holds `AI_API_KEY=...` and is gitignored.
- Python is 3.12 or 3.13. Torch is the CPU-only build (see `pyproject.toml`).
- Tests use fakes and need no API keys or model downloads.
- The first real run downloads Docling's layout models and bge-m3 (about 2 GB). A Hugging Face "unauthenticated requests" notice while loading models is harmless.

## How it works

1. **Parse.** Docling reads the PDF into text, tables and figure regions, each with a page and a bbox. Cached by PDF hash and parser settings.
2. **Chunk.** Small items on the same page are merged into chunks of up to `chunking.max_chars`.
3. **Embed.** bge-m3 turns each chunk into a vector. The index is cached too.
4. **Retrieve.** The question is embedded the same way and the `retrieval.top_k` closest chunks are taken.
5. **Answer.** The LLM sees those chunks tagged with their IDs and cites the IDs it used. Cited pages come only from IDs that were really in the context.

## CLI and Python API

The CLI is a thin wrapper over a Python API, so the eval harness can import it or shell out to it.

### CLI

```sh
kanggraph-rag ask <pdf> "<question>" [--config PATH] [--json]
```

`--json` prints `AskResult`.

### Python API

```python
from kanggraph_rag.config import load_config
from kanggraph_rag.pipeline import ask, index_pdf
from kanggraph_rag.tracker import Tracker

config = load_config()
with Tracker.create(config.paths.runs_dir, pricing=config.llm.pricing, label="run-b") as tracker:
    index = index_pdf(pdf_path, config, tracker=tracker)  # parse, chunk, embed; cached
    result = ask(index, question, config=config, tracker=tracker, question_id="q42")  # AskResult
```

Indexing and asking are separate so one document can answer many questions. The index cache key is the PDF hash plus the parser, chunking, embedding and retrieval-backend settings, so a config change never reuses stale vectors. `ask` also accepts `retriever=`, `llm=` and `embedder=` to swap parts. For a batch, build the LLM client once (`OpenAICompatibleClient(config.llm, tracker)`) and pass it with `llm=`.

### `AskResult`

Defined in `src/kanggraph_rag/types.py`:

| Field | Meaning |
|---|---|
| `answer` | Answer text. The literal `Not answerable` when the document does not contain the answer, or has no extractable text. |
| `cited_chunk_ids`, `cited_pages` | What the model cited. Pages are derived from chunk IDs that were really in the context, not from page numbers the model wrote. |
| `retrieved`, `retrieved_pages` | What retrieval returned: chunk, score, rank. `retrieved_pages` is ranked and deduplicated. **Recall@k uses this, not `cited_pages`.** |
| `model_id` | Model ID from the API response. |
| `run_log_path` | The tracker file for this run. |
| `question_id` | Echo of the harness's ID, so log lines can be joined to questions. |
| `extra` | Extra facts, for example `{"reason": "no_chunks"}`. |

### Conventions

- Pages are 1-based. `retrieval.top_k` counts chunks, not pages, so `top_k` chunks can cover fewer pages.
- The parser keeps text, headers, list items, code and tables (as markdown). Pictures and charts are kept in the parse result as `figure` chunks with their page and bbox but no text. They are not embedded, so they are not in the index. An item that spans two pages is attributed to its first page.
- Tables stay on their own when chunks are merged. Chunk IDs are `<doc_id>-p<page>-<index>` and are numbered after merging.
- `bbox` is in PDF points, origin top-left, y downward, with `page_width` and `page_height` stored beside it.

## Configuration

Copy `kanggraph-rag.example.toml` to `kanggraph-rag.toml`. Provider, model, embedding model, chunk size, top-k and prices live there, not in code. The API key is read from the environment variable named by `llm.api_key_env` (default `AI_API_KEY`). Never put it in a file.

The default config switches model thinking off for the default router. That setting is provider-specific, so set `llm.extra_body` again when you change the provider or model, and check `reasoning_tokens` in the run log.

### OpenCode Go (opt-in)

OpenCode Go is an opt-in OpenAI-compatible route; Kiyara stays the built-in default and the existing
Kiyara profiles are unchanged. The Go profiles add `[llm].provider = "opencode-go"`, use
`https://opencode.ai/inference/go/openai/v1`, request `glm-5.3-flash` for the answer, caption and graph
extraction paths, and read the key named by `api_key_env = "OPENCODE_API_KEY"`. The evaluator profile
uses `deepseek-v4.1-flash` on the same Go route. Do not put a key in a config file.

- `kanggraph-rag.opencode-go.toml` (and the matching
  `eval/configs/config-opencode-go-eval.toml`) carries the Go answer/caption/extraction route with
the same benchmark temp/caps, prompts, chunking, retrieval and unchanged Cloudflare
`[vector_embedding]` stanza. `eval/configs/mmlongbench-doc-config-c-opencode-go.yaml` runs the
Configuration C adapter with the Go evaluator and keeps the same dataset, manifest, sampling and
recall settings as the Kiyara profile.
- Official Go requirements: the service is designed for OpenCode and other coding agents producing
similar traffic, and its docs ask clients to identify themselves with their own user agent and a
stable `x-opencode-session` per conversation (`https://opencode.ai/docs/console/go`). The Go
clients here send the truthful `User-Agent: kanggraph-rag/0.1.0` and a stable session header
(one per `extract()` conversation or per pipeline question/request); they never impersonate a
coding agent or bypass traffic rules. Confirm this RAG workload is acceptable under your Go
subscription before broader use: traffic is monitored, and the validated list covers coding
clients, not this application.
- Plan usage is shared across paid Go models with rolling 5-hour, weekly and monthly limits. Do
not enable or rely on pay-as-you-go balance fallback. The synthetic smoke aborts if the usage
meter is not `ok` or the response `opencode.billing_source` is not `go`.
- Subscription cost is not pay-as-you-go USD. The Go profiles deliberately set no prices and keep
`reported_cost_policy = "unknown"`: Go reports `usage.cost` as the balance charge ($0 within the
plan) and `usage.opencode.allowance`/`list_cost` as subscription usage. `Tracker` therefore leaves
`cost_usd` null (incomplete, never zero) while preserving the raw `opencode` fields in
`usage_raw`; do not add token list prices as if they were cash spend.
- Provider/cache separation: the extraction cache identity includes provider and endpoint digest;
the shared inventory/caption identity includes caption provider, endpoint, model, prompt and
content-affecting caption settings. Switching between Kiyara and Go forks these caches/fingerprints
instead of reusing another provider's replies or captions; prices, timeouts and keys do not fork
content identities.

Use environment variables only (Fish or another shell); never write the key to a file:

```fish
# OPENCODE_API_KEY is already provided by the environment.
set -gx KG_GO_EXTRACTOR_URL https://opencode.ai/inference/go/openai/v1
uv run python scripts/smoke_opencode_go.py   # bounded synthetic: 4 calls, hard cap 6
# Only after the smoke passes and usage/caps are approved:
# uv run kg-eval run --config eval/configs/mmlongbench-doc-config-c-opencode-go.yaml --run-id opencode-go-NEW
```

The smoke covers synthetic text JSON, a synthetic orange-circle image caption, graph extraction
JSON and the evaluator; it uses no private corpus and no benchmark run. See the evaluation guide
for the profile command and caveats.

### Cloudflare Workers AI embeddings (opt-in)

`provider = "cloudflare"` embeds text with EmbeddingGemma 2 on Cloudflare's native route, [`POST /accounts/{account_id}/ai/run/@cf/google/embeddinggemma-2`](https://developers.cloudflare.com/api/resources/ai/methods/run/), instead of the local bge-m3 model. Nothing is enabled by default; keep the profile in an untracked config:

```toml
# kanggraph-rag.cloudflare.toml
[embedding]
provider = "cloudflare"
model = "@cf/google/embeddinggemma-2"
api_key_env = "CLOUDFLARE_API_TOKEN"
batch_size = 8

[embedding.pricing]
input = 0.0017   # USD per 1M input tokens
```

The price comes from the model page, which documents $0.0017 per million input tokens: [embeddinggemma-2](https://developers.cloudflare.com/workers-ai/models/embeddinggemma-2/).

```sh
uv run --env-file .env kanggraph-rag ask paper.pdf "What does the paper conclude?" \
  --config kanggraph-rag.cloudflare.toml
```

This CLI profile is for the evaluation pipeline only. The private worker's Configuration B uses a separate `[vector_embedding]` stanza in the committed worker profile and needs no separate opt-in (see [Configuration B](#configuration-b-vector-baseline)).

Set `CLOUDFLARE_ACCOUNT_ID` and the token named by `embedding.api_key_env` in the environment; `.env` can hold both and the command prints neither. The account ID is read only from `CLOUDFLARE_ACCOUNT_ID`, and the token only through `embedding.api_key_env`. `embedding.base_url` is ignored by this provider: the host is fixed, the account ID and model are validated path segments, and requests use a 30-second timeout, TLS verification, no redirects and no proxy environment. They go through `urllib` because `httpx` logs full request URLs at INFO and this URL contains the account ID. Transport failures, timeouts, 5xx responses and 429 responses retry through the shared policy (at most three retries, four attempts total); other 4xx responses and unusable 200 bodies fail immediately.

The native route is deliberate and there is no fallback: a measured probe of the OpenAI-compatible `/ai/v1/embeddings` route with the same model and credentials returned HTTP 400 (provider code 5006), so the OpenAI adapter is not used for this model.

Caveats:

- Document chunks and questions leave the machine and go to Cloudflare. Add a user-facing disclosure before enabling this beyond the team.
- The model page recommends task prefixes (`task: search result | query: ...` for questions, `title: ... | text: ...` for documents) for retrieval quality. This provider sends text unchanged: no prefix is added automatically. The private Configuration B strategy applies those prefixes itself (see [Configuration B](#configuration-b-vector-baseline)); retrieval quality against the bge-m3 baseline has not been measured.
- Only text is embedded. A successful request proves the transport and response envelope, not multimodal input support, retrieval quality, or production document processing.

## Run log (tracker)

One JSONL file per run in `runs/` (gitignored). One run can cover many questions. Every line has `ts`, `run_id`, `type`, and `question_id` (null outside a question).

- `type: "stage"`: `name` (`index_cache_lookup`, `parse`, `load_embedder`, `embed`, `retrieve`), `status`, `error`, `latency_s`, `max_rss_mb`, `meta`. Stages do not nest, so summing latency by name does not double count.
- `type: "llm_call"`: `purpose`, `status`, `error`, `attempt`, `model_requested`, `model_id` (from the response), `latency_s`, `input_tokens`, `output_tokens`, `cached_tokens`, `reasoning_tokens`, `reasoning_chars`, `cost_usd`, `cost_basis`, `reported_cost`, `usage_raw`.
- `type: "embedding_call"`: `provider`, `attempt`, `status`, `error`, `model_requested`, `model_id`, `latency_s`, `input_tokens`, `cached_tokens`, `cost_usd`, `reported_cost`, `usage_raw`.

Fields a provider does not report are `null`, never guessed. `cost_usd` is computed from the prices in the config and is `null` until they are set, with `cost_basis = "price_table"`. A config can set `[llm].reported_cost_policy` to `"usd_verified"` or `"usd_assumed"` to prefer the router's reported USD `cost` (`cost_basis = "provider_usd"` or `"provider_usd_assumed"`) and fall back to the price table when the response has no usable reported cost; the default `"unknown"` ignores it. `reported_cost` is the provider's own `cost` field, copied as is, in the provider's unit.

## Evaluation

Dataset loaders, reproducible subsets, scoring, run tracking and the optional backend smoke adapter live in `src/kanggraph_rag/eval/`; see the [evaluation guide](eval/README.md). Scored evaluation calls `index_pdf`/`ask` directly, using retrieved pages and pipeline telemetry in one evaluator journal. Requested/returned models and provider costs are recorded, with an explicit policy for assumed USD. See the [manual Kiyara checks](eval/docs/kiyara-checks.md) for smoke/calibration coverage and limitations.

The tools share the root uv development environment:

```sh
uv run kg-eval run --config eval/configs/offline-smoke.yaml --run-id fixture-check
```

`uv run pytest` includes evaluator tests. The production `--no-dev` install excludes evaluation-only dependencies.

## Shared document asset inventory

`DocumentInventory` in `kanggraph_rag.types` is the parser-independent Pydantic output for text, sections, 1-based pages, PDF-point bboxes, tables, and visual assets. `kanggraph_rag.parsing.inventory.process_document` returns this same inventory regardless of whether LlamaParse or the local Docling evaluation parser is configured. LlamaParse structured items and saved-image metadata are used together; actual crop bytes are captioned through the configured LLM route, and structured table rows are preserved.

Run the standalone inventory command with the private worker profile and environment-provided provider/storage settings:

```sh
uv run --env-file .env kanggraph-rag assets paper.pdf --user-id <opaque-user-id> --config kanggraph-rag.worker-glm-5.3-flash.toml
```

The command prints the inventory as JSON, including captions and object keys, and writes its run-log path to stderr. Configure only environment-variable names in TOML; set `RAG_ASSET_S3_ENDPOINT_URL`, `RAG_ASSET_S3_BUCKET`, `RAG_ASSET_S3_ACCESS_KEY_ID`, `RAG_ASSET_S3_SECRET_ACCESS_KEY`, and `RAG_ASSET_S3_REGION` in the environment. Use a private S3-compatible bucket; local HTTP endpoints are accepted only for loopback storage tests. Presigned parser image URLs are downloaded in memory and never included in the inventory or object keys.

Objects live below `docs/{userId}/{sha256}/parsers/{parser-identity-hash}/`. Cache reuse is isolated by owner, the PDF's computed SHA-256, and parser/caption identity: the identity includes the parser/version, inventory format, and the caption provider, endpoint, model, prompt and content-affecting settings, while prices, timeouts and credential names stay out. LlamaParse (and every non-Docling provider) keeps the origin/main identity exactly (`parser_signature;inventory=1;caption=...`), with no Docling fallback segment or version change, so existing worker inventories remain valid. Docling uses its own inventory format version and a fallback scope that records `selective_ocr`/Docling OCR mode, tesseract availability/version when local OCR is active, and all fallback limits including `visual_fallback_max_pages`; changing any of those forks the Docling cache scope instead of reusing prepared text. A complete manifest is written last, and cache reads validate every image object's digest and size, so incomplete writes are misses. Completed inventory cache entries expire logically after 24 hours, and expired entries are never reused. This CLI and Neon lifecycle rules do not provide physical object deletion; integrate S3 deletion with the document owner's retention path before enabling this storage path for production user uploads.

Docling inventory preparation adds a selective visual fallback for raster-dominated pages whose parsed text and assets are missing or fragmentary. It is bounded per document by `[parser].visual_fallback_max_pages` (default 25; `0` explicitly disables the fallback, including local OCR and full-page assets) and keeps existing page text, tables, sections and original Docling assets intact. A fallback page render is checked for finite page dimensions, maximum edge/pixel counts and an encoded PNG byte limit before its bytes enter the inventory; local tesseract OCR runs with a 30-second timeout, kills an oversized/failed/timeout subprocess, and bounds both captured output bytes and normalized text length. Skipped counts and sanitized reasons are recorded in the `asset_inventory` tracker meta (`skipped_visual_fallbacks`/`skipped_visual_fallback_count`, `skipped_ocr`/`skipped_ocr_count`); page paths, image/text content and provider details are never logged. Local tesseract is optional: the production worker image uses LlamaParse and installs neither Docling nor tesseract, and a Docling environment without tesseract still produces the full-page visual asset while logging `OCR unavailable`. Adding/changing tesseract or any fallback limit changes the Docling cache identity, so prepared inventories/artifacts must be re-prepared in an explicit new preparation scope/run; no deploy, merge or documentation change triggers a live rebuild.

The `asset_inventory` tracker stage records document processing time, cache status, parser-reported cost when provided, and caption cost from configured prices/provider usage. Missing prices or provider-reported values remain `null`; no cost is estimated. The private index/ask endpoints reuse this inventory, and Configuration B stores its vectors below the same document prefix; the private KG route runs the stored graph retrieval and fails closed without a graph. Streaming answer calls log one `llm_call` with provider-reported model/usage when present and never log token text or provider error bodies.

## Private worker

`kanggraph-rag.worker-glm-5.3-flash.toml` is the private worker profile; it does not change the evaluation baseline. It requests `z-ai/glm-5.3-flash` from `https://kiyararouter.web.id/v1`, uses FastEmbed 0.9.1 with the multilingual MiniLM-L12-v2 CPU model, and reads provider keys from `AI_API_KEY` and `LLAMA_INDEX`. The profile carries `[llm.pricing]` (USD per 1M tokens, input 0.01, output 0.125, cached input 0.002) from the router's public price list and sets `llm.reported_cost_policy = "usd_verified"`, so calls log the router-reported USD `cost` when present and fall back to these prices when it is absent; calls whose usage the provider omits still log `null`. The user-approved `cb/glm-5.3-flash` identifier remains a manual alternative only; the worker never fails over automatically. BGE-M3 remains unchanged for evaluation. FastEmbed truncates embedding input at 128 tokens, so long chunks may lose late text during retrieval; retrieval quality has not been benchmarked against the evaluation baseline.

Use only non-sensitive PDFs: the worker sends the complete PDF to LlamaParse and the question plus retrieved text to the configured answer provider. Do not promise immediate or complete provider-side deletion. Provider calls and secrets are not needed for local tests; use the configured environment-variable names for any separately approved run.

For the locked `llama-cloud` SDK, parsing uses [`disable_cache=True`](https://developers.llamaindex.ai/reference/python/resources/parsing/methods/create/) to bypass cached results, then calls [`files.delete(file_id=...)`](https://developers.llamaindex.ai/reference/python/resources/files/methods/delete/) and deletes a terminal parse job with [`parsing.delete(job_id=...)`](https://developers.llamaindex.ai/reference/python/resources/parsing/methods/delete/) (cancelling a still-running job first). Cleanup failure is surfaced rather than claimed as success. LlamaParse documentation reports 48-hour source-file and cache retention, but does not publish job-result or presigned-URL retention; a timed-out upload may also have no returned file ID to delete. These are provider-side limits, not an app deletion guarantee. See [LlamaParse retention](https://developers.llamaindex.ai/llamaparse/general/data_retention/).

The worker requires `Authorization: Bearer $RAG_SERVICE_TOKEN` on `/v1/*` and `/openapi.json`; only `/healthz` is unauthenticated. The legacy `GET /v1/config` and `POST /v1/answer` remain unchanged. Legacy PDF requests are limited to 5 MiB and 50 actual pages before provider parsing; the question is limited to 4,000 characters and its reusable JSON index to 8 MiB.

### Private document routes

The additive private document routes are `POST /v1/index`, `POST /v1/index/progress`, `POST /v1/pages`, `POST /v1/ask` and `POST /v1/crop`. Index accepts `{owner_id, document_id, strategy, pdf_base64}` with optional `max_pages` (integer 1..50); the effective limit is the smaller of `max_pages`, `[worker].max_pages` and 50, and the actual PDF page count is checked before any provider call (`too_many_pages`). The upload stays capped at 5 MiB. Progress accepts `{owner_id, document_id}` and returns `{stage, processed_pages, total_pages}` for the active indexing job, or 404 when none is running; page counts are only reported when known (the actual PDF page count is known before parsing, incremental page counts are not invented). Pages is the backend's page-count preflight: it accepts the same JSON as `/v1/index` (`strategy: "kg"`, optional `max_pages`) and returns `{"pages": n}` only. It reuses the same request/upload limits, digest check and bounded actual PDF validation/error codes (`invalid_pdf`, `pdf_too_large`, `too_many_pages`, `document_id_mismatch`) without provider calls, storage, tracker files or the heavy indexing gate, so it remains available while indexing runs; a separate single-flight preflight gate bounds concurrent PDF reads (another overlapping preflight gets 429 `worker_busy`). Ask accepts `{owner_id, document_ids, strategy, question}` with one to five unique document IDs (the demo cap; six or more are rejected as `invalid_request`), optional `strategy` (default `kg`) and optional `stream` (boolean, default false). On this worker wire, each document ID is the full lowercase SHA-256 of the actual PDF bytes. The worker recomputes the digest and rejects mismatches before storage or providers. Backend database IDs remain backend-only: the backend must authorize its own document IDs against owner, status, and expiry, then map them to the stored content digests before calling the worker. The worker does not read backend records or authorize browser callers.

`strategy: "kg"` and `strategy: "vector"` are accepted by `/v1/index`; `/v1/ask` accepts those plus `strategy: "hybrid"`. The index route deliberately remains KG/vector-only: index each owner/hash once with `kg` and once with `vector` before a hybrid ask. KG is the real Configuration C graph retriever (stored graph only, fail-closed when missing); vector is Configuration B; hybrid fuses B's top-k vector ranking with the graph retriever's KG-native evidence. Hybrid builds KG seeds from deterministic question analysis (no analysis model call) - exact names/aliases, section headings, explicit page/figure/table anchors and FTS keyword search - alongside B's validated vector hits, expands the combined seeds once under the existing node/hop caps and scoped parameterized SPARQL, then fuses deduplicated vector and graph chunk rankings by best rank. Equal ranks keep vector order, except an explicit anchor/heading seed wins a rank tie. Hybrid reads and validates both current artifacts for every requested document and never falls back to either pure strategy. Unknown strategy names return `unsupported_strategy`. All asks return `application/x-ndjson`, one typed JSON event per line, with document IDs and stable citations containing the full `document_id`, 1-based `page`, `chunk_id`, and optional `asset_id`. With `stream: false` or omitted, the response is one `answer` event. With `stream: true`, the first event is `{type: "retrieval", data: {sources: PrivateCitation[]}}` before answer generation, followed by provider-token `delta` events and the terminal validated `answer` or typed `error`. Errors before streaming use `{error: {code, message}}` JSON; failures after streaming starts are terminal typed error events. OpenAPI describes this wire format and remains bearer-protected.

The index route requires the configured hosted parser and reuses the shared asset inventory. A KG index extracts and stores the graph but does not create embeddings or load a local model; a vector index embeds the stored excerpts with the configured hosted provider (see Configuration B). Indexing the same owner/hash first as `kg` and then as `vector` (or the reverse) reuses the stored document and shared inventory, parses the PDF once, preserves the other strategy's artifacts, and only builds the missing graph or vectors. Canonical artifacts live below `docs/{owner_id}/{sha256}/`: `source.pdf`, `chunks.json`, `worker.json`, the shared inventory and crop objects below `parsers/{parser-hash}/`, `graph.ttl`, and `vectors.json`. Repeated asks load stored chunks and the validated inventory (including crop keys); KG asks load the graph, vector asks load vectors, and hybrid asks validate both before retrieving. They never re-parse the PDF. Graph reads are capped at 4 MiB and 100,000 triples; vector reads share the 8 MiB artifact cap. Hybrid keeps B's caption/text/structured-table chunks and asset citations, uses the graph retriever's deterministic KG-native seeds and single node/hop expansion, then fuses the vector and graph chunk rankings before applying the same `retrieval.top_k`, answer prompt, and formatted-context character budget as B/C; graph-selected visual assets can include the same capped original crops as KG. `POST /v1/crop` accepts `{owner_id, document_id, page, chunk_id}`, verifies the scoped stored document, chunk and exact 1-based page, and returns `image/png` (max 4 MiB): stored asset crops are validated and returned as PNG, table assets render their validated bbox from the stored PDF, and page-text chunks fall back to rendering the stored PDF page. Misscoped artifacts, page/chunk mismatches and missing geometry fail closed. The worker exposes no deletion endpoint. The backend expiry sweeper must delete the entire canonical `docs/{owner_id}/{sha256}/` prefix, including all crops, graph and vectors; if multiple backend records reference one owner/hash prefix, the backend must handle that shared-prefix expiry safely. Stored inventory and worker manifests use the existing 24-hour retention window.

### Concurrency, expiry and telemetry

Legacy PDF indexing, private indexing, private graph loading, streaming asks and crops share one process-local heavy-job gate; overlapping work receives 429 with `error.code: worker_busy` without queueing. A streaming ask holds the gate until its stream cleanup finishes, and a crop is rejected with `worker_busy` while any heavy job runs. An exhausted upstream provider quota/rate limit returns 429 with the distinct `error.code: provider_quota_exceeded`.

Each private index or ask request (including streaming ask) writes one tracker JSONL under the configured `paths.runs_dir`, with `owner_id` plus `document_id` (index) or `document_ids` (ask) on every event and a final `worker_telemetry` event. Missing provider usage, model IDs, reported costs, computed costs and token counts stay `null`, never guessed. Local worker tracker files are pruned to the newest 100 and files older than 24 hours, and the same safe summary is emitted as one `kanggraph_rag.service` INFO JSON log line per request (safe fields only: run and document IDs, route, strategy, status/error code, latency, costs and tokens; no PDF text, question, answer, provider error body or credentials). `serve()` configures INFO logging for that logger.

Stored manifests enforce their 24-hour expiry on every PDF, chunks, graph, vector and crop read: expired artifacts fail closed with 410 `document_expired`, expired writes are refused, and reindexing writes a fresh 24-hour manifest. Keep one private worker machine. The LlamaParse polling deadline is 120 seconds with 10-second SDK request timeouts and retries disabled. Legacy answer calls have a finite 120-second timeout and a 2,048-token output limit. Object-store and provider credentials are read only from configured environment-variable names; no API keys or signed URLs are returned or logged.

### Deployment

The production Docker build uses `uv sync --locked --no-dev`. PyOxigraph is a runtime dependency for bounded Turtle reads, while Docling, Torch, sentence-transformers, tests and evaluation dependencies stay out of the image. The worker imports no Docling, Torch or sentence-transformers modules; `uv sync --locked --no-dev --dry-run` excludes the dev evaluation stack. FastEmbed remains used by the legacy pipeline and stores any downloaded model under `FASTEMBED_CACHE_PATH`.

The `Dockerfile` copies only `pyproject.toml`, `uv.lock`, `README.md`, `src/` and the private worker profile, runs as uid `10001`, and `.dockerignore` excludes env files, tests, data, PDFs, caches and runs. `fly.toml` keeps the existing private app `kanggraph-rag-worker-private`, port 8080, Flycast URL `http://kanggraph-rag-worker-private.flycast`, and unauthenticated `/healthz` check (`{"ok": true}`); its 1 shared CPU / 1 GB memory setting remains a candidate whose headroom must be verified before demo enablement.

The image and deployment use the existing private worker profile, which now also carries the `[vector_embedding]` Configuration B stanza; no profile switch, new flag or Dockerfile/Fly change is needed. A running machine picks up profile changes only on a normal redeploy. Build and deploy with `docker build -t kanggraph-rag-worker .` and `fly deploy --app kanggraph-rag-worker-private --config fly.toml`. Deployment still requires the existing app secrets and private storage configuration; the vector strategy additionally needs the Cloudflare credentials described above and is not activated publicly.

### Demo deploy gates

- **Private-only, single machine:** keep `kanggraph-rag-worker-private` reachable only on Flycast/internal port 8080, assign no public IPs, and run exactly one machine. The heavy-job gate, index progress map and in-process pruning assume one process; `/healthz` is the only unauthenticated route.
- **Provider cap approval before enable:** do not enable real provider-backed index/ask for the demo until provider spending/usage caps are approved. Provider calls need the named Fly secrets/environment variables (`RAG_SERVICE_TOKEN`, `AI_API_KEY`, `LLAMA_INDEX`, `CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_API_TOKEN`, private `RAG_ASSET_S3_*`); tests and local checks must stay on fakes.
- **No baked corpus:** the Docker image contains no PDFs, corpus, `data/`, `runs/`, caches, `.env`, `tests/` or evaluation profiles. Documents enter only through private object storage below `docs/{owner_id}/{sha256}/` with the 24-hour manifest expiry.
- **Backend-owned boundaries:** the backend owns per-user upload/ask limits, the daily per-user page budget (initial 100 pages), the 24-hour expiry sweep (delete the entire `docs/{owner_id}/{sha256}/` prefix, including crops, graph and vectors; handle shared owner/hash records safely), and provider cap acknowledgement. The backend calls `POST /v1/pages`, then atomically reserves pages so concurrent uploads, deletions, retries and the `kg` + `vector` indexing pair cannot overspend or double-charge; the worker revalidates actual pages before any paid parse. The worker exposes no delete endpoint and does not enforce user quotas.
- **Demo PDF limits and rollout (KAN-36):** the demo profile sets `[worker] max_pdf_bytes = 5242880` (5 MiB) and `max_pages = 50`; these are also the built-in defaults and hard ceilings. Existing 5 active documents, 10 uploads per day and 24-hour retention stay backend-owned; the worker independently caps `/v1/ask` at five unique document IDs per request. Roll out **worker first**, then backend (page preflight, atomic daily page budget, rejection/retry messaging), then frontend copy. An older worker lacks `/v1/pages` and rejects 11-50 page PDFs, so deploying backend or frontend first breaks uploads. The LlamaParse demo profile and Docling evaluation baseline/benchmarks are unchanged.
- **Timeout and memory assessment:** page-count preflight is bounded by the 5 MiB upload/request caps, 50-page validation and its single-flight gate, and makes no provider calls. Private indexing keeps the existing 120-second LlamaParse polling deadline (10-second SDK requests, no retries) and 120-second LLM timeout; a dense 50-page PDF may approach that parse deadline depending on provider latency, so the deadline remains a candidate to verify/tune only after an approved live run. The single-machine 1 shared CPU / 1 GB memory setting is unchanged and unverified at 50 pages. Local tests use synthetic PDFs and fakes and prove limit/error behavior only, not real-provider latency or worker peak RSS; verify those with an approved disposable run before demo enablement.

### Configuration B: vector baseline

Configuration B is the vector retriever behind the same private worker routes. Selecting `strategy: "vector"` reuses the shared inventory (page text, visual captions for images/charts/diagrams, and structured table representations), embeds those excerpts with the native Cloudflare EmbeddingGemma 2 adapter, and answers with the same answer model, prompt and `retrieval.top_k` context budget as the pipeline. It embeds the shared text representations, not raw image bytes; captions are the visual representation.

`kanggraph-rag.worker-glm-5.3-flash.toml` is the only worker profile, and it carries the B-only `[vector_embedding]` stanza: `provider = "cloudflare"`, `model = "@cf/google/embeddinggemma-2"`, `api_key_env = "CLOUDFLARE_API_TOKEN"` and the documented input price. Choosing `strategy: "vector"` selects that stanza automatically; there is no second flag, profile switch or environment-file swap. The private worker's legacy `[embedding]` stanza stays on FastEmbed. Standalone evaluation defaults are unchanged, and the KG route never reads or loads `[vector_embedding]`. If the stanza is absent or names any provider other than Cloudflare, a vector request returns `hosted_embedding_required` before a model is constructed; missing credentials return `embedding_unavailable`. Either way it fails closed: the strategy never downloads a local model and never falls back to BGE-M3. `CLOUDFLARE_ACCOUNT_ID` and the token named by `vector_embedding.api_key_env` are read from the environment only.

`POST /v1/index` with `strategy: "vector"` embeds the stored excerpts and writes `docs/{owner_id}/{sha256}/vectors.json` beside `source.pdf`, `chunks.json`, `worker.json` and the shared inventory. Vectors stay a file loaded into memory: there is no separate vector database. The artifact carries the owner, SHA-256, parser identity, expiry, embedding model, an embedding/prefix fingerprint and one unit-normalised vector per stored chunk with its stable `chunk_id`, page and optional `asset_id`; reads use the same 8 MiB artifact cap as the legacy index. A repeated index reuses current vectors; missing or stale vectors are rebuilt from the stored inventory. `POST /v1/ask` with `strategy: "vector"` loads each requested document's vectors, checks them against the stored manifest, chunks and inventory assets, embeds the question, searches in memory and returns the same NDJSON answer event with `document_id`, `page`, `chunk_id` and `asset_id` citations. Missing, unreadable or mismatched vectors and provider errors fail closed with a safe error instead of an answer; a vector ask never parses or re-embeds the PDF and never loads a KG graph. As in the existing pipeline, `Not answerable` cites nothing and an answer without evidence is rejected.

The documented model retrieval prefixes are applied at this strategy seam only: documents are embedded as `title: <filename> | text: <excerpt>` and questions as `task: search result | query: <question>`. The general Cloudflare adapter still sends text unchanged. Retrieval and answer stages plus hosted embedding/LLM calls go through the existing `Tracker`; token counts and costs stay `null` when the provider reports none.

Pending verification and scope: the live 20-question hybrid gate measured the earlier vector-seeded implementation before this fusion change; no new live experiment was run for this fusion revision, so no revised benchmark result or quality claim is made and no corpus content was sent to a provider by this implementation task. `eval/configs/mmlongbench-doc-hybrid.yaml` is the reproducible Docling entry point; follow its commands in `eval/README.md` only after provider caps are approved. Also not done here: FE/BE work to display asset crops from citation IDs, the user-facing disclosure for sending document text to Cloudflare, a worker redeploy, or KAN-18. The existing LlamaParse demo/profile was not changed. Offline tests cover hybrid fusion retrieval and artifact failures; real-provider and deployment behavior remain unverified.

### Tests and local smoke

Deterministic tests use synthetic PDFs and fakes; they need no API keys or model downloads. Run:

```sh
uv run pytest tests/test_worker_service.py tests/test_private_worker_service.py tests/test_private_worker_storage.py tests/test_worker_vector.py tests/test_worker_demo_deploy.py
```

For the socket-level local smoke, start a disposable loopback S3-compatible service, set the endpoint and local test credentials in the `RAG_ASSET_S3_*` environment, then run `uv run python scripts/worker_contract_smoke.py`. The smoke creates and removes a uniquely named temporary bucket, makes real loopback HTTP calls with a backend-style bearer token, uses a parser fake, and prints latency and worker-process peak RSS. It does not call real providers, backend services, or Fly.
