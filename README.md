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
