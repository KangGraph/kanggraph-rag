# KAN-30 managed-services verification spike

**Run date:** 2026-12-08 UTC

**Scope:** Synthetic-only verification. No product/runtime integration, frontend/backend changes, worker-limit changes, deployment, or production data access.

## Summary

- **LlamaParse:** one synthetic one-page PDF produced structured text/table items and page-point bounding boxes. Saved-image metadata included a crop whose bbox falls inside the synthetic raster region. The current worker adapter emitted only text chunks and did not preserve typed table/image items or bboxes.
- **GLM through the configured KiyaraRouter profile:** the synthetic image question and JSON-mode request both passed content checks. The router returned different model IDs for the two calls; its internal routing is opaque. JSON Schema response mode was not tested.
- **Neon Object Storage:** one synthetic object was written and read byte-for-byte using Neon CLI account-authenticated commands. This is **CLI-auth evidence**, not a test using a branch-scoped S3 credential.
- **Oxigraph:** 50,000 synthetic triples loaded and queried successfully in-process.
- **Validation:** `uv sync --locked`, Ruff lint/format checks, and `uv run pytest` passed (102 tests).

The evidence files are `llamaparse.json`, `glm.json`, `neon.json`, and `oxigraph.json` in this directory. They contain synthetic data only; no keys, signed URLs, provider file IDs, or raw provider payloads are included.

## Safety and Neon target

The Neon target was **project** `kanggraph-rag-prod-sg` (`dark-surf-44257809`), **region** `aws-ap-southeast-1`, **branch** `main` (`br-small-shadow-bibk63rq`), and private bucket `kanggraph-rag-documents`. Although the project name contains `prod`, the coordinator's provisioning/handoff record identified this bucket as a dedicated RAG target not wired into the deployed stack. A source search found no reference to this exact bucket in checked-out application code; the backend's current default attachment bucket remains `kanggraph-files`. No Neon production deployment environment values or existing objects were inspected, so this is evidence of no known connection—not an inspection of deployed configuration.

The CLI reported two existing branch-scoped credential entries before and after the round trip: one with `storage:read` and `storage:write`, and one with `ai_gateway:invoke`. The metadata was unchanged. No credential was created, revealed, rotated, or revoked. Neon documents `storage:read` for `GetObject`, `HeadObject`, `ListObjects`, and `ListBuckets`; `storage:write` adds `PutObject` and `DeleteObject`. Credentials are anchored to a branch and its descendants. The object operation used the Neon CLI account session and did not reveal or explicitly use those S3 credentials.

Exactly one unique key was written and read; no object listing or deletion was performed. The object remains in the bucket:

`docs/kan30-synthetic-b31e2cbb72144e8aa9d98f3555434e66/2693ea0f08a0543f5e6e13cb25c3832890dc4598e258fdc90d56a8bb5a1f2291/probe.txt`

Neon documents GA availability, a 5 GiB single-request object limit, 10 GiB multipart limit, and 5 GB per-project storage on the Free plan. Heavy use may receive `503 SlowDown`; no numeric rate threshold or request timeout was found in the cited docs. This probe used a 42-byte object and made no rate/timeout or quota test. The documented S3 gaps include ACL/policy writes, notifications, server-side logging, encryption configuration, replication, website hosting, transfer acceleration, S3 Select, Glacier restore, and BitTorrent retrieval; lifecycle/versioning settings are stored but not enforced. See `neon.json` for the complete source list and recorded measurements.

## LlamaParse

**Tooling/config:** `llama-cloud` 2.20.0; profile `kanggraph-rag.worker-glm-5.3-flash.toml`; parser signature `llamaparse-2.20.0;tier=agentic;version=latest;format=2`. The worker remains configured for 5 MiB and 10 pages; no limits were changed. SDK request timeout was 10 seconds, worker polling timeout 120 seconds, SDK retries 0.

**Observed:** the generated PDF was 3,312 bytes, one page, and took 9.6326 seconds including cleanup. Provider items included one heading, three text items, and one table. The text marker and all five synthetic table values were present; all five provider items had bboxes, including the table bbox. `images_content_metadata` returned two JPEG layout-crop records; one bbox was inside the fixture's raster bounds. The provider item list itself contained **zero `image`-typed items** and no image-item bbox. Image metadata `size_bytes` was not reported. Provider job/file cleanup returned without error.

The adapter produced five `text` chunks, zero typed table/figure chunks, and zero bboxes. Whether the table value `17` appeared in a plain-text adapter chunk was not captured in this run and is left unknown. The initial probe predicate incorrectly combined a raw-provider `image`-typed-item requirement with a `table`-typed adapter-chunk requirement, so its first status was `failed` despite populated table and image-layout metadata. The predicate and sanitized evidence were corrected to separate provider output from adapter behavior; **no second LlamaParse request was made**. The final `passed` status means the raw provider checks passed, not that the adapter preserves that structure.

LlamaParse's official docs list Parse max file size 512 MB, 10,000 pages by default after page selection, up to 35 largest images per page, and text beyond 64 KB per page dropped. Documented rates include 500 Parse job creations per 10 seconds per organization and 50 file uploads per second per project. Parse timeout is configurable: up to 7,200 seconds base plus up to 300 seconds per page. This run tested none of those limits; its observed input was one 3,312-byte page and one 9.6326-second parse/cleanup.

## GLM and JSON mode

**Tooling/config:** OpenAI SDK 3.60.0; configured alias `z-ai/glm-5.3-flash` through `https://kiyararouter.web.id/v1`; request timeout 120 seconds; output cap 2,048 tokens; SDK retry ceiling 2. The application made two completion calls (one image, one JSON); the router does not expose its underlying HTTP attempt count.

**Observed:** the 1,324-byte synthetic PNG (1,790-byte data URI) was answered `orange` in 27.7452 seconds. The JSON-mode call returned valid JSON with exactly `{"marker":"KAN30-SYNTHETIC","count":3}` in 4.7343 seconds. The router-reported response model IDs were `zai/glm-5.3-flash` and `cb/glm-5.3-flash`, respectively; the router's internal provider selection/fallback was not established. Usage values are preserved as reported. For JSON mode, `total_tokens` was 138 while prompt plus completion fields sum to 79; this discrepancy was not normalized or investigated.

The official Z.AI Chat Completion docs list `GLM-5.3-Flash` as supporting `response_format` types `text` and `json_object`. This run observed `json_object` success through KiyaraRouter and locally validated the parsed object. No `json_schema` response-format request was made; the cited docs do not list that response format, and router pass-through was not established. No router-specific request-size or numeric rate limit was verified, and no size/rate stress test was performed. The configured timeout/output cap and observed image size/latencies are recorded separately in `glm.json`.

## Oxigraph

`pyoxigraph` 0.5.13 on Python 3.12.13 loaded 50,000 synthetic triples (5,000 assets × 10 triples) from 6,387,541 serialized bytes. Load took 0.107271 seconds; the targeted SPARQL query took 0.008750 seconds and returned the expected synthetic page/snippet/bbox. Peak process RSS was 69.1 MiB. This is an in-process benchmark, not a hosted-service or quota test; no rate or timeout was configured or inferred.

## Validation and recommendation

- `uv run --env-file .env python scripts/spike_kan30.py` — one live synthetic PDF parse; cleanup succeeded.
- `uv run --env-file .env python scripts/smoke_glm.py` — one image and one JSON-mode completion through the configured router.
- `uv run python scripts/benchmark_oxigraph.py` — local benchmark passed.
- `uv sync --locked` — passed.
- `uv run ruff check .` — passed.
- `uv run ruff format --check .` — passed.
- `uv run pytest` — 102 passed.
- The Oxigraph result assertions passed; all four evidence JSON files parse.

Recommendation only: before any runtime integration, decide whether the RAG adapter must preserve LlamaParse's typed table/image items and bboxes. Also confirm KiyaraRouter's model-routing contract if stable provider attribution is required. The Neon round trip does not establish branch-scoped S3 SDK behavior; that would need a separately approved credential-based test. No final stack decision is made by this spike.
