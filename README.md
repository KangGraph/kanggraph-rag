# kanggraph-rag

Document-QA pipeline and experiment harness for KangGraph (Linear KAN-6): a PDF and a question in, an answer with source pages out. Local project for now, not yet pushed anywhere.

```sh
uv sync
uv run pytest
uv run --env-file .env kanggraph-rag ask paper.pdf "What does the paper conclude?"
```

`.env` holds `AI_API_KEY=...` and is gitignored. The first real run downloads Docling's layout models and bge-m3 (about 2 GB). Python is pinned to 3.12 or 3.13 (`requires-python`) because the parsing and embedding libraries may lack wheels for newer versions. Torch is the CPU-only build (see `pyproject.toml`).

## Status

KAN-6's four acceptance criteria are met and were run for real on course PDFs: one command from PDF and question to an answer with source pages, page and bbox on every parsed element, every stage and LLM call in the run log, and the provider taken from config.

| Piece | State |
|---|---|
| Result types, config, tracker, LLM client | done |
| Docling parsing with a parse cache | done |
| Chunk merging, bge-m3 embeddings, on-disk index cache | done |
| Vector retrieval (config B), answer prompt, citations | done |
| `kanggraph-rag ask` | done |
| Tests | 67, all with fakes (no network, no model downloads) |

Not done: captions and crops for figures, and structured tables (KAN-25). Figures are located (page and bbox) but not described or embedded. Also not done: the knowledge graph and anything in the eval harness (KAN-11). Only a few questions on three course PDFs of 5 to 20 pages have been run. Nothing here has been measured on MMLongBench-Doc.

Measured on this machine (CPU only, no OCR), one data point each, so treat them as rough:

- Parsing takes 2 to 4 seconds per page and is cached by PDF hash, so a repeat is milliseconds.
- Embedding 19 chunks took 16 seconds. Loading bge-m3 takes about 14 seconds per process once it is downloaded, so a long-lived process (the eval harness) pays it once.
- Retrieval took 0.1 to 1.6 seconds. An answer call took 4 to 6 seconds.
- Peak memory was about 3.3 GB with parsing and embedding in one process.

## Contract for the eval harness (KAN-11)

The CLI is a thin wrapper over a Python API, so the harness can import it or shell out to it.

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

Indexing and asking are separate so one document can answer many questions. The index cache key is the PDF hash plus the parser, chunking and embedding settings, so a config change never reuses stale vectors. `ask` also accepts `retriever=`, `llm=` and `embedder=` to swap parts, which is how config C will plug in.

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

- Pages are 1-based, which matches Docling's output. Still to confirm against MMLongBench-Doc `evidence_pages`.
- The parser keeps text, headers, list items, code and tables (as markdown). Pictures and charts are kept in the parse result as `figure` chunks with their page and bbox but no text, ready for KAN-25's crops and captions. They are not embedded, so they are not in the index yet. An item that spans two pages is attributed to its first page.
- Consecutive same-page text items are merged into chunks of up to `chunking.max_chars`. Tables stay on their own. Chunk IDs are `<doc_id>-p<page>-<index>` and are numbered after merging.
- `bbox` is in PDF points, origin top-left, y downward, with `page_width` and `page_height` stored beside it.

Two things to agree with whoever owns KAN-11:

- `retrieval.top_k` counts chunks, not pages. In a real run 5 chunks covered only 4 distinct pages. Page-level recall@k needs an agreed meaning of k: either fetch chunks until k distinct pages, or define k as chunks.
- For a batch, build the LLM client once and pass it in with `llm=OpenAICompatibleClient(config.llm, tracker)`. Otherwise every `ask` creates a new client. The embedder is already cached per process.

## Run log (tracker)

One JSONL file per run in `runs/` (gitignored). One run can cover many questions. Every line has `ts`, `run_id`, `type`, and `question_id` (null outside a question).

- `type: "stage"`: `name` (`index_cache_lookup`, `parse`, `load_embedder`, `embed`, `retrieve`), `status`, `error`, `latency_s`, `max_rss_mb`, `meta`. Stages do not nest, so summing latency by name does not double count.
- `type: "llm_call"`: `purpose`, `status`, `error`, `model_requested`, `model_id` (from the response), `latency_s`, `input_tokens`, `output_tokens`, `cached_tokens`, `reasoning_tokens`, `reasoning_chars`, `cost_usd`, `reported_cost`, `usage_raw`.

Fields a provider does not report are `null`, never guessed. `cost_usd` is computed from the prices in the config and is `null` until they are set. `reported_cost` is the router's own `cost` field, copied as is, and its unit has not been verified.

## Configuration

Copy `kanggraph-rag.example.toml` to `kanggraph-rag.toml`. Provider, model, embedding model, chunk size, top-k and prices live there, not in code. The API key is read from the environment variable named by `llm.api_key_env` (default `AI_API_KEY`). Never put it in a file.

## Notes on the default router (Kiyara Router, checked 2026-11-30)

- The response names the model `cb/deepseek-v4.1-flash`, not the requested `deepseek-ai/deepseek-v4.1-flash`. Log the response's ID, as the tracker does.
- The model thinks by default: 17 to 39 reasoning tokens on a small puzzle, 93 of 147 output tokens on a real answer. Three `extra_body` switches turned it off on both tries each: `thinking: {type: "disabled"}`, `reasoning_effort: "none"` and `enable_thinking: false`. Two others had no effect. The default config uses the first one. Small samples, so re-check `reasoning_tokens` in the run log after any provider or model change.
- `usage.total_tokens` is exactly `prompt_tokens + completion_tokens + 59` on all 17 logged calls. The router seems to add a fixed 59 input tokens that `prompt_tokens` does not count. Decide which count the cost analysis (KAN-23, KAN-24) trusts. `reported_cost` is logged to help with that.
