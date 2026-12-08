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

## Private worker

`kanggraph-rag.worker-glm-5.3-flash.toml` is the private worker profile; it does not change the evaluation baseline. It requests `z-ai/glm-5.3-flash` from `https://kiyararouter.web.id/v1`, uses FastEmbed 0.9.1 with the multilingual MiniLM-L12-v2 CPU model, and reads provider keys from `AI_API_KEY` and `LLAMA_INDEX`. The user-approved `cb/glm-5.3-flash` identifier remains a manual alternative only; the worker never fails over automatically. BGE-M3 remains unchanged for evaluation. FastEmbed truncates embedding input at 128 tokens, so long chunks may lose late text during retrieval; retrieval quality has not been benchmarked against the evaluation baseline.

Use only non-sensitive PDFs: the worker sends the complete PDF to LlamaParse and the question plus retrieved text to the configured answer provider. Do not promise immediate or complete provider-side deletion. Provider calls and secrets are not needed for local tests; use the configured environment-variable names for any separately approved run.

For the locked `llama-cloud` SDK, parsing uses [`disable_cache=True`](https://developers.llamaindex.ai/reference/python/resources/parsing/methods/create/) to bypass cached results, then calls [`files.delete(file_id=...)`](https://developers.llamaindex.ai/reference/python/resources/files/methods/delete/) and deletes a terminal parse job with [`parsing.delete(job_id=...)`](https://developers.llamaindex.ai/reference/python/resources/parsing/methods/delete/) (cancelling a still-running job first). Cleanup failure is surfaced rather than claimed as success. LlamaParse documentation reports 48-hour source-file and cache retention, but does not publish job-result or presigned-URL retention; a timed-out upload may also have no returned file ID to delete. These are provider-side limits, not an app deletion guarantee. See [LlamaParse retention](https://developers.llamaindex.ai/llamaparse/general/data_retention/).

The private worker API requires `Authorization: Bearer $RAG_SERVICE_TOKEN` on `/v1/*` and `/openapi.json`; only `/healthz` is unauthenticated. It provides `GET /v1/config` for the parser/chunk/embed fingerprint and one `POST /v1/answer` accepting exactly one of `{question, pdf_base64}` or `{question, index}`. PDF requests are limited to 5 MiB and 10 actual pages before provider parsing. The question is limited to 4,000 characters; a versioned JSON index is limited to 8 MiB and contains chunks plus finite vectors, not the PDF or local storage paths. PDF requests return the answer, distinct 1-based citation pages, and the reusable index; index requests return the answer and citations without another index. Stale indexes return 409. Only one PDF may be indexed at a time; concurrent PDF intake receives 429, with no worker queue or polling. There are no worker storage credentials, database access, expiry jobs, or crop endpoints. Each request uses temporary local scratch space, which is removed when processing ends.

The LlamaParse polling deadline is 120 seconds with 10-second SDK request timeouts and retries disabled. Answer calls have a finite 120-second timeout and a 2,048-token output limit. The worker has no object-storage or database integration; the backend owns file access and index persistence. Keep one private worker machine because the indexing gate is process-local.

The production Docker build uses `uv sync --locked --no-dev`; Docling, Torch, sentence-transformers, tests, and evaluation dependencies stay out of the image. FastEmbed uses ONNX Runtime CPU and stores model files under `FASTEMBED_CACHE_PATH` on machine-local scratch storage. `fly.toml` names the private app `kanggraph-rag-worker-private`, serves port 8080 with `force_https = false`, and health-checks `/healthz`; its private Flycast endpoint is `http://kanggraph-rag-worker-private.flycast`. No deploy or provider call is part of local implementation checks.

Tests use synthetic PDFs and fakes; they need no API keys, network, or model downloads. Check the local worker API contract with `uv run pytest tests/test_worker_service.py`.

## Shared document asset inventory

`DocumentInventory` in `kanggraph_rag.types` is the parser-independent Pydantic output for text, sections, 1-based pages, PDF-point bboxes, tables, and visual assets. `kanggraph_rag.parsing.inventory.process_document` returns this same inventory regardless of whether LlamaParse or the local Docling evaluation parser is configured. LlamaParse structured items and saved-image metadata are used together; actual crop bytes are captioned through the configured LLM route, and structured table rows are preserved.

Run the standalone inventory command with the private worker profile and environment-provided provider/storage settings:

```sh
uv run --env-file .env kanggraph-rag assets paper.pdf --user-id <opaque-user-id> --config kanggraph-rag.worker-glm-5.3-flash.toml
```

The command prints the inventory as JSON, including captions and object keys, and writes its run-log path to stderr. Configure only environment-variable names in TOML; set `RAG_ASSET_S3_ENDPOINT_URL`, `RAG_ASSET_S3_BUCKET`, `RAG_ASSET_S3_ACCESS_KEY_ID`, `RAG_ASSET_S3_SECRET_ACCESS_KEY`, and `RAG_ASSET_S3_REGION` in the environment. Use a private S3-compatible bucket; local HTTP endpoints are accepted only for loopback storage tests. Presigned parser image URLs are downloaded in memory and never included in the inventory or object keys.

Objects live below `docs/{userId}/{sha256}/parsers/{parser-identity-hash}/`. Cache reuse is isolated by owner, the PDF's computed SHA-256, and parser identity/version. A complete manifest is written last, and cache reads validate every image object's digest and size, so incomplete writes are misses. Completed inventory cache entries expire logically after 24 hours, and expired entries are never reused. This CLI and Neon lifecycle rules do not provide physical object deletion; integrate S3 deletion with the document owner's retention path before enabling this storage path for production user uploads.

The `asset_inventory` tracker stage records document processing time, cache status, parser-reported cost when provided, and caption cost from configured prices/provider usage. Missing prices or provider-reported values remain `null`; no cost is estimated. Production worker request limits and HTTP contracts are unchanged.
