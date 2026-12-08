# kanggraph-rag instructions

Python pipeline and experiment harness for KangGraph: a PDF and a question in, an answer with source pages out (Linear KAN-6, then the experiment tickets). The repo is `KangGraph/kanggraph-rag` (private) and pull requests target `main`. There is no CI or deploy yet.

Project context lives in Linear. Read the document "Konteks Project KangGraph (baca ini dulu)" before starting a ticket. Tickets are written in Indonesian. Do not make final stack decisions without the team; write them as a recommendation on a spike ticket.

## Commands

Run all three before committing. Python is pinned to 3.12 or 3.13.

```sh
uv sync
uv run pytest
uv run ruff check . && uv run ruff format --check .
uv run --env-file .env kanggraph-rag ask <pdf> "<question>"   # real run; needs AI_API_KEY in .env
```

`.env` is gitignored. Never print, log or commit its values. Real runs download about 2 GB of models the first time. A git worktree starts without `.env`, `data/`, `.cache/` and `.venv/`: run `uv sync` there (tests need nothing else) and copy `.env` from the main checkout only for a real run.

## Layout

```
src/kanggraph_rag/
  types.py config.py tracker.py llm.py    shared leaves, depend on nothing else here
  parsing/ indexing/ retrieval/ answering/   one package per pipeline stage
  pipeline.py                             index_pdf and ask: the only orchestration
  cli.py                                  argparse wrapper over pipeline.py
tests/                                    mirrors src; stage tests go in tests/<stage>/
tests/fakes.py                            shared fakes (converter, embedder, LLM)
```

The `types.py` leaf also holds the `Embedder` protocol and `DocIndex`, so stages never import each other. Only `pipeline.py` composes them.

Evaluation (KAN-11) lives in `eval/`, a uv workspace member with package `kg_eval`.
Its development dependencies are installed by the root `uv sync` and excluded from worker
`--no-dev` installs. `uv run pytest` includes `eval/tests`; test names are unique across both
suites. Evaluation calls the shared Python pipeline, not the private worker HTTP interface.
Planned: `graph/` (KAN-12, 15, 17). Add a folder when its ticket starts, not before.

## Rules

- Stages depend on the shared leaves and talk to each other through `types.py`. Entry points (the CLI, later HTTP) call only `index_pdf` and `ask`.
- Configs B and C are interchangeable retrievers behind one interface. They share assets, answer model, caption model and prompt, which the experiment requires. Do not fork the pipeline per config. Do not add config A.
- Provider, model, embedding model and prices live in the TOML config, never in code. API keys come from the environment variable named by `llm.api_key_env`, never from a file, a log or a test.
- Every stage and every LLM call goes through the tracker. Log what a provider reports and `null` for what it does not. Never guess a model ID, token count or cost.
- Pages are 1-based. `BBox` is in PDF points with a top-left origin. Chunk IDs are `<doc_id>-p<page>-<index>`. Recall@k uses `retrieved_pages`, never `cited_pages`.
- Tests use fakes: no network and no model downloads. Real-model runs are manual smoke runs.
- Commits follow Conventional Commits.
