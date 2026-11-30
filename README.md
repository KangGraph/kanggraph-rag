# kanggraph-rag

Document-QA pipeline and experiment harness for KangGraph (Linear KAN-6): a PDF and a question in, an answer with source pages out. Local project for now, not yet pushed anywhere.

```sh
uv sync
uv run pytest
```

Python is pinned to 3.12 or 3.13 (`requires-python`) because the parsing and embedding libraries may lack wheels for newer versions.

## Status

| Piece | State |
|---|---|
| Result types, config, tracker, LLM client | done, tested with fakes; the client has not yet run against the real provider |
| PDF parsing (Docling) with an on-disk parse cache | done; checked on three course PDFs of 5 to 20 pages |
| Chunk merging, embeddings, retrieval, answer, `ask` CLI | not started |

Parsing measured on this machine (CPU, no OCR): about 2 to 4 seconds per page, peak memory about 2 GB, and a cache hit takes milliseconds. It is a one-time cost per document and PDF.

## Contract for the eval harness (KAN-11)

The CLI is a thin wrapper over a Python API, so the harness can import it or shell out to it.

```python
# planned, not implemented yet
index = index_pdf(pdf_path, config=cfg, tracker=tracker)  # parse, chunk, embed; cached
result = ask(index, question, config=cfg, tracker=tracker, question_id="q42")  # -> AskResult
```

```sh
kanggraph-rag ask <pdf> "<question>" [--config PATH] [--json]   # --json prints AskResult
```

Indexing and asking are separate so one document can answer many questions. The cache key is the PDF hash plus the parser and embedding settings, so a config change never reuses stale vectors.

`AskResult` (`src/kanggraph_rag/types.py`):

| Field | Meaning |
|---|---|
| `answer` | Answer text. The literal `Not answerable` when the document does not contain the answer. |
| `cited_chunk_ids`, `cited_pages` | What the model cited. Pages are derived from chunk IDs that were really in the context, not from page numbers the model wrote. |
| `retrieved`, `retrieved_pages` | What retrieval returned: chunk, score, rank. `retrieved_pages` is ranked and deduplicated. **Recall@k uses this, not `cited_pages`.** |
| `model_id` | Model ID from the API response. |
| `run_log_path` | The tracker file for this run. |
| `question_id` | Echo of the harness's ID, so log lines can be joined to questions. |

Conventions:

- Pages are 1-based, which matches Docling's output. Still to confirm against MMLongBench-Doc `evidence_pages`.
- The parser keeps text, headers, list items, code and tables (as markdown). Pictures and charts are skipped and counted in the run log until captions exist (KAN-25). An item that spans two pages is attributed to its first page.
- `bbox` is in PDF points, origin top-left, y downward, with `page_width` and `page_height` stored beside it.
- Chunk IDs are stable: `<doc_id>-p<page>-<index>`.

## Run log (tracker)

One JSONL file per run in `runs/` (gitignored). One run can cover many questions. Every line has `ts`, `run_id`, `type`, and `question_id` (null outside a question).

- `type: "stage"`: `name`, `status`, `error`, `latency_s`, `max_rss_mb`, `meta`.
- `type: "llm_call"`: `purpose`, `status`, `error`, `model_requested`, `model_id` (from the response), `latency_s`, `input_tokens`, `output_tokens`, `cached_tokens`, `reasoning_tokens`, `reasoning_chars`, `cost_usd`, `usage_raw`.

Fields a provider does not report are `null`, never guessed. `cost_usd` is `null` until prices are set in the config.

## Configuration

Copy `kanggraph-rag.example.toml` to `kanggraph-rag.toml`. Provider, model, embedding model, top-k and prices live there, not in code. The API key is read from the environment variable named by `llm.api_key_env` (default `AI_API_KEY`). Never put it in a file.

To turn model thinking off, set `llm.extra_body` and then check `reasoning_tokens` and `reasoning_chars` in the run log to confirm it worked.
