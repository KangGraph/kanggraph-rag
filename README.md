# kanggraph-rag

Document-QA pipeline and experiment harness for KangGraph: a PDF and a question in, an answer with the source pages out.

```sh
uv sync
uv run pytest
uv run --env-file .env kanggraph-rag ask paper.pdf "What does the paper conclude?"
```

`.env` holds `AI_API_KEY=...` and is gitignored. Python is 3.12 or 3.13, and torch is the CPU-only build (see `pyproject.toml`). The first real run downloads Docling's layout models and bge-m3 (about 2 GB). A Hugging Face "unauthenticated requests" notice while loading models is harmless.

## How it works

1. **Parse.** Docling reads the PDF into text, tables and figure regions, each with a page and a bbox. Cached by PDF hash and parser settings.
2. **Chunk.** Small items on the same page are merged into chunks of up to `chunking.max_chars`.
3. **Embed.** bge-m3 turns each chunk into a vector. The index is cached too.
4. **Retrieve.** The question is embedded the same way and the `retrieval.top_k` closest chunks are taken.
5. **Answer.** The LLM sees those chunks tagged with their IDs and cites the IDs it used. Cited pages come only from IDs that were really in the context.

## Python API

The CLI is a thin wrapper over a Python API, so the eval harness can import it or shell out to it.

```python
from kanggraph_rag.config import load_config
from kanggraph_rag.pipeline import ask, index_pdf
from kanggraph_rag.tracker import Tracker

config = load_config()
with Tracker.create(config.paths.runs_dir, pricing=config.llm.pricing, label="run-b") as tracker:
    index = index_pdf(pdf_path, config, tracker=tracker)  # parse, chunk, embed; cached
    result = ask(index, question, config=config, tracker=tracker, question_id="q42")  # AskResult
```

```sh
kanggraph-rag ask <pdf> "<question>" [--config PATH] [--json]   # --json prints AskResult
```

Indexing and asking are separate so one document can answer many questions. The index cache key is the PDF hash plus the parser, chunking and embedding settings, so a config change never reuses stale vectors. `ask` also accepts `retriever=`, `llm=` and `embedder=` to swap parts. For a batch, build the LLM client once (`OpenAICompatibleClient(config.llm, tracker)`) and pass it with `llm=`.

`AskResult` (`src/kanggraph_rag/types.py`):

| Field | Meaning |
|---|---|
| `answer` | Answer text. The literal `Not answerable` when the document does not contain the answer, or has no extractable text. |
| `cited_chunk_ids`, `cited_pages` | What the model cited. Pages are derived from chunk IDs that were really in the context, not from page numbers the model wrote. |
| `retrieved`, `retrieved_pages` | What retrieval returned: chunk, score, rank. `retrieved_pages` is ranked and deduplicated. **Recall@k uses this, not `cited_pages`.** |
| `model_id` | Model ID from the API response. |
| `run_log_path` | The tracker file for this run. |
| `question_id` | Echo of the harness's ID, so log lines can be joined to questions. |
| `extra` | Extra facts, for example `{"reason": "no_chunks"}`. |

Conventions:

- Pages are 1-based. `retrieval.top_k` counts chunks, not pages, so `top_k` chunks can cover fewer pages.
- The parser keeps text, headers, list items, code and tables (as markdown). Pictures and charts are kept in the parse result as `figure` chunks with their page and bbox but no text. They are not embedded, so they are not in the index. An item that spans two pages is attributed to its first page.
- Tables stay on their own when chunks are merged. Chunk IDs are `<doc_id>-p<page>-<index>` and are numbered after merging.
- `bbox` is in PDF points, origin top-left, y downward, with `page_width` and `page_height` stored beside it.

## Run log (tracker)

One JSONL file per run in `runs/` (gitignored). One run can cover many questions. Every line has `ts`, `run_id`, `type`, and `question_id` (null outside a question).

- `type: "stage"`: `name` (`index_cache_lookup`, `parse`, `load_embedder`, `embed`, `retrieve`), `status`, `error`, `latency_s`, `max_rss_mb`, `meta`. Stages do not nest, so summing latency by name does not double count.
- `type: "llm_call"`: `purpose`, `status`, `error`, `model_requested`, `model_id` (from the response), `latency_s`, `input_tokens`, `output_tokens`, `cached_tokens`, `reasoning_tokens`, `reasoning_chars`, `cost_usd`, `reported_cost`, `usage_raw`.

Fields a provider does not report are `null`, never guessed. `cost_usd` is computed from the prices in the config and is `null` until they are set. `reported_cost` is the provider's own `cost` field, copied as is, in the provider's unit.

## Configuration

Copy `kanggraph-rag.example.toml` to `kanggraph-rag.toml`. Provider, model, embedding model, chunk size, top-k and prices live there, not in code. The API key is read from the environment variable named by `llm.api_key_env` (default `AI_API_KEY`). Never put it in a file.

The default config switches model thinking off for the default router. That setting is provider-specific, so set `llm.extra_body` again when you change the provider or model, and check `reasoning_tokens` in the run log.

## Private worker (KAN-27 / KAN-26)

`kanggraph-rag.worker-glm-5.3-flash.toml` is the deploy profile, not the evaluation baseline. It requests `z-ai/glm-5.3-flash` from `https://kiyararouter.web.id/v1`, with thinking enabled, and reads `AI_API_KEY` and `LLAMA_INDEX` from the environment. The user-approved `cb/glm-5.3-flash` identifier is a manual alternative only; this worker does not fail over automatically, and either route requires the same privacy/provider review. Its CPU embedder is FastEmbed 0.9.1 with the multilingual MiniLM-L12-v2 model (384 dimensions, Apache-2.0, about 0.22 GB per FastEmbed's catalog); it uses ONNX Runtime CPU and needs no embedding key. FastEmbed truncates input at 128 tokens, so long chunks can lose late text in retrieval; retrieval quality has not been benchmarked against the BGE-M3 evaluation baseline. BGE-M3 remains unchanged and stays in the eval group. A hosted OpenAI-compatible embedding provider remains available for other profiles.

**Provider privacy gate: closed until the coordinator verifies the exact route and terms.** The worker sends the full PDF to LlamaParse and sends the question plus retrieved PDF text to `https://kiyararouter.web.id/v1`. No verifiable prompt-retention policy was found for that Kiyara route; model IDs alone do not establish the upstream processor or its retention. Do not run a live provider smoke or send user/shared PDFs until the coordinator has approved the route, reviewed provider data handling, and approved the secret injection. The smoke is a paid external call and requires that approval:

```sh
uv run python scripts/smoke_glm.py
```

The current request remains `z-ai/glm-5.3-flash`; `cb/glm-5.3-flash` is a user-approved manual alternative, not an automatic fallback. The worker profile reads `AI_API_KEY` and `LLAMA_INDEX`; it needs no embedding key.

For the locked `llama-cloud` SDK, parsing uses [`disable_cache=True`](https://developers.llamaindex.ai/reference/python/resources/parsing/methods/create/) to bypass cached results, then calls [`files.delete(file_id=...)`](https://developers.llamaindex.ai/reference/python/resources/files/methods/delete/) and deletes a terminal parse job with [`parsing.delete(job_id=...)`](https://developers.llamaindex.ai/reference/python/resources/parsing/methods/delete/) (cancelling a still-running job first). Cleanup failure is surfaced rather than claimed as success. LlamaIndex documents 48-hour Parse source-file and cache retention, but does not publish job-result or presigned-URL retention; a timed-out upload may also have no returned file ID to delete. These are provider-side limits, not an app deletion guarantee. See [LlamaParse retention](https://developers.llamaindex.ai/llamaparse/general/data_retention/). Do not promise immediate or complete provider-side deletion.

The HTTP app is an internal worker API, not the user-facing `/api/v1` API. It requires `Authorization: Bearer $RAG_SERVICE_TOKEN` on `/v1/*`, `/docs`, and `/openapi.json`; only `/healthz` is unauthenticated. It supports:

- `GET /v1/config` for the stable parser/chunk/embed fingerprint.
- `POST /v1/index` with `{object_prefix, max_pages}`; it streams NDJSON progress and a terminal `ready`/`failed` event. `source.pdf` is read from the exact validated private object prefix, verified against its SHA-256, and held only in scratch storage while processing.
- `POST /v1/ask` with `{object_prefix, question}`; it requires a ready index and returns valid chunk IDs with 1-based page citations.
- `POST /v1/crop` with `{object_prefix, chunk_id}`; it returns a private/no-store PNG, using a full-page image when the source has no honest bbox.
- `GET /v1/metrics` for measured process uptime and RSS.

The worker requires all five dedicated storage settings: `RAG_S3_BUCKET`, `RAG_S3_ENDPOINT_URL`, `RAG_S3_REGION`, `RAG_S3_ACCESS_KEY_ID`, and `RAG_S3_SECRET_ACCESS_KEY`. It deliberately ignores `AWS_*` and `BUCKET_NAME`; those may belong to normal attachments and must never select the RAG bucket or credentials. The backend and worker use the same isolated private bucket with separate scoped identities where supported; scope keys to `rag/`. The backend owns authentication, owner scoping, queues, expiry, and exact-prefix cleanup. Worker limits are 5 MiB, 10 pages, one indexing job per process, a 120-second LlamaParse polling deadline with 10-second request timeouts and no SDK retries, a per-page render cap of 4 million pixels/4096 pixels per side, and a 40-million-pixel document crop-output budget. Keep one worker machine/process; the semaphore is process-local, not distributed.

The production Docker build uses `uv sync --locked --no-dev`; Docling, Torch, torchvision, sentence-transformers, tests and eval dependencies stay out of the image. FastEmbed's CPU ONNX runtime is a production dependency; model files are cached under `FASTEMBED_CACHE_PATH` on machine-local scratch storage and may need downloading again after replacement. `fly.toml` names the private app `kanggraph-rag-worker-private`, serves port 8080 with `force_https = false`, and health-checks `/healthz`; its Flycast endpoint is `http://kanggraph-rag-worker-private.flycast`. The coordinator owns the app and dedicated temporary bucket; this worktree has not deployed or modified them. Release prerequisites: private Flycast IPv6, no public IPs (`fly ips list`), deployment with `fly deploy --flycast`, explicit dedicated `RAG_S3_*` secrets, approved provider privacy gate, and exactly one worker machine/process. Verify both Flycast connectivity and private-only IP state before connecting the backend. Rollback must disable new intake/queries in the backend while leaving the isolated bucket and expiry sweeper available until all accepted documents are deleted; do not remove credentials or drop storage before checking cleanup. See Fly's [private Flycast guidance](https://fly.io/changelog/long-running-tasks-flycast-guides/). The 1 GB VM setting is a candidate, not a measured capacity claim; do not increase it without measurements.

Run the no-network synthetic pipeline/worker probe with:

```sh
uv run python tests/probe_worker.py
```

It prints measured in-process TestClient startup/index/ask timings, embedding dimension, model-cache size and current/peak RSS using a synthetic PDF, fake parser/storage/LLM, and the real local ONNX embedder. It makes no LLM or parser API calls. This is a local measurement, not a Fly cold-start or production-capacity claim. It never reads `.env` and needs no provider credentials; the first run downloads the model. See [the exact local and private Flycast probe procedure](docs/worker-probe.md) for container health and synthetic-only S3 steps.

The local run measured a 240.5 MiB unique model cache and 384-dimensional vectors. A cold first index (including download) took 29.7 s with 755.8 MiB process peak RSS; a warm synthetic index took 2.57 s, followed by 34 ms for the fake-LLM ask, with 724.7 MiB peak RSS. The local production-shaped Docker image measured about 748 MB (713 MiB uncompressed), without model weights; this is not a registry-transfer or Fly pull-time measurement. These measurements do not establish Fly capacity or retrieval quality beyond the synthetic page-2 citation check.
