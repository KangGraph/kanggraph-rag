# Kiyara checks — 9 December 2026

## Recorded provider information

Both answer generation and extraction now record the requested model separately from the
provider-returned model, raw `usage.cost`, the USD amount used for aggregation, and its basis.
No API keys are written to the tracker or configs. Costs are deduplicated by call ID.

These runs explicitly use `reported_cost_policy: usd_assumed`, as requested. Kiyara's accessible
documentation/model listing did not establish the currency of the response field. The amounts
below are therefore **USD under that assumption**, not a verified invoice. The report exposes
`usd_currency_assumed: true`; cost completeness describes recorded-call coverage only.

Requested model: `deepseek-ai/deepseek-v4.1-flash`.
Returned model: `cb/deepseek-v4.1-flash`.
This is provider-reported identity, not independent verification of the router's underlying model.

## Extractor calibration

Run: `kiyara-calibration-01`. Eight predefined cases passed official rule-score and format checks.
Cases cover two integers (including preserving an intentionally incorrect response), percentage,
currency, a city name, string and numeric lists, and abstention. Expected outputs were frozen in
`eval/examples/extractor-calibration.json` before calls and never sent to the extractor.

- Provider-reported cost sum: **0.00009584425 USD assumed**; all eight calls reported costs.
- Official pinned extraction prompt; temperature 0; max output tokens 512.
- Individual request durations: approximately 4.3–21.4 seconds.
- One reused HTTP client; one journal; no automatic extraction retries.
- Local artifacts: `eval/runs/kiyara-calibration-01/{tracker.jsonl,result.json}`.

This establishes a small sanity check across answer formats. It does not establish agreement
with GPT-4o over the benchmark, robustness to every long/ambiguous response, or dataset accuracy.
Changing model, prompt, endpoint or parameters warrants repeating the checks. Full B/C runs
must share extractor settings and keep their actual returned model IDs.

## Real dataset smoke

Run `kiyara-dataset-smoke-01` completed two questions from `2310.07609v1.pdf` (10 pages)
with zero execution failures. Initial downloads, parsing, indexing and inference took about
24.95 minutes. Mean question time after preparation was 16.39 seconds, including extraction.
The baseline used Docling, CPU BGE-M3, five retrieved chunks and a 12,000-character context limit.

| Measure | Result |
| --- | ---: |
| Rule accuracy / benchmark F1 | 0 / 0 |
| Page recall@1 / @3 / @5 / @10 | 0 / 0.25 / 0.75 / 0.75 |
| Generation cost, USD assumed | 0.00002 |
| Extraction cost, USD assumed | 0.00002 |
| Total recorded provider cost, USD assumed | 0.00004 |

Both calls returned `cb/deepseek-v4.1-flash`, as did both extraction calls. Model and cost
records are present for all four calls. Local compute and downloads are excluded from cost.
Together with the eight calibration calls, these checks reported 0.00013584425 USD assumed.

The image/color question produced `Not answerable` against reference `0`. The prompt-count
question produced `10` against reference `4`; its citation pointed to page 3. Inspection confirmed
the extractor faithfully retained both responses. These are answer-quality failures, not extractor
or evaluator execution failures. The text baseline does not embed figure images, and the second
question retrieved only one of its two gold pages. Two questions cannot establish general quality.

Resume completed without new generation/extraction calls: two unique results and four unique
charged calls remained, with the same cost and scores. Local artifacts are in
`eval/runs/kiyara-dataset-smoke-01/`, including the manifest, tracker, metrics and report.
Smoke manifest hash: `b5cb7e6741c6a5394993452850f09e9a60c71a01d286a2fa0904ce535809d353`.
The representative 200-question snapshot was not changed. Full B/C runs remain pending.

## Reproduction and limits

Use the [README commands](../README.md#reproduce-the-bounded-kiyara-checks) with new run IDs.
Do not rerun successful paid calls just to regenerate a report. A calibration journal refuses
reuse; dataset runs use the existing runner's checkpoint/resume and code/config fingerprints.

Raw logs and PDFs are ignored by Git and remain local. The saved IDs and PDF checksum in the
frozen snapshot, preparation script, checked-in config and calibration cases provide inputs
for another manual run; remote model responses need not be deterministic.
