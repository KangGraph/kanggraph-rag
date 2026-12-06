# Worker validation and private synthetic smoke

This procedure uses synthetic text only. Do not point it at production storage, real user PDFs, a public worker URL, or the production BE/FE. The remote probe makes one metered LlamaParse indexing request and one Kiyara GLM answer request; run it only under the coordinator's explicit gate.

## Local: real CPU embedder, fake parser/storage/LLM

```sh
uv sync --locked
uv run pytest
uv run python tests/probe_worker.py
```

The local probe exercises the FastAPI worker, actual FastEmbed/ONNX indexing and retrieval, and a synthetic two-page PDF. Parser, object storage, and answer-model calls are faked. It downloads the pinned model on first use into `FASTEMBED_CACHE_PATH` (default `/tmp/kanggraph-fastembed-cache`) and prints measured cold/warm timing, cache bytes, embedding dimension, and RSS. It does not read `.env` or call any provider API.

## Production-shaped image: health only

```sh
docker build -t kanggraph-rag-worker:local .
docker run --rm --name kanggraph-rag-worker-local \
  -e RAG_BIND_HOST=0.0.0.0 -e PORT=8080 \
  -p 127.0.0.1:8080:8080 kanggraph-rag-worker:local
```

In another terminal, request `http://127.0.0.1:8080/healthz`. This local-only port mapping does not expose the container publicly. The Docker build excludes `.env`, PDFs, tests and eval dependencies, and does not bundle model weights. Stop the container with Ctrl-C. This checks the production dependency graph and process boot, not indexing against S3. The locally built image measured about 748 MB (713 MiB uncompressed); this is not a registry-transfer or Fly pull-time measurement. First model use separately adds the 240.5 MiB FastEmbed cache under `/tmp`.

## Remote: private Flycast plus synthetic-only S3 prefix

The coordinator provisions/controls the worker and any shared resources. Before running this step, confirm the app has a Flycast address and **no public IPv4/IPv6** (`fly ips list`). Deploy with the private Flycast option only (`fly deploy --flycast`). Do not run `fly launch`, create a bucket, or change shared resources from this worktree.

Configure secrets through the approved secret manager—never put values in shell arguments, this repository, or output. On the worker, stage `RAG_SERVICE_TOKEN`, the approved `AI_API_KEY` and `LLAMA_INDEX`, and either explicit `RAG_S3_*` values or rely on Fly's `BUCKET_NAME`, `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_ENDPOINT_URL_S3`, and `AWS_REGION` aliases. Explicit `RAG_S3_*` values take precedence. The worker uses those same environment values to access the dedicated temporary Tigris bucket; do not extract or copy Tigris credentials. FastEmbed is local, so no `OPENAI_API_KEY` is needed.

For the direct worker smoke, connect to the private app via the coordinator's Fly SSH procedure and run inside the worker container:

```sh
python /app/probe_worker_remote.py
```

The script defaults to `http://127.0.0.1:8080` and obtains storage settings from `S3ObjectStore.from_env`, so it needs no workstation S3 credentials or `RAG_WORKER_URL`. It refuses non-private worker hostnames if you explicitly override the URL. It gets the worker fingerprint, creates a fresh owner/document UUID and PDF SHA-256 prefix, uploads only a generated two-page synthetic PDF, waits for a terminal NDJSON event, asks once (“How often does the train arrive?”), verifies a page-2 citation, and checks that the crop response is a PNG. After a terminal event it deletes only that generated object prefix. If the stream ends without a terminal event or disconnects ambiguously, it leaves the prefix in place and reports deferred cleanup; wait for the worker to quiesce before deleting that exact synthetic prefix. It prints only a summary, never credentials or the service token. This direct smoke exercises worker endpoints, not BE authentication/ownership; keep the disposable BE/WireGuard integration check separate.

Expected successful output has `ok: true`, `worker_status: "ready"`, page 2 in `citation_pages`, `crop_png: true`, and `prefix_cleaned: true`. Keep the output as measured evidence; do not substitute estimated timings or RSS. The remote measurement includes real provider latency/cost and is distinct from the local FastEmbed-only probe.
