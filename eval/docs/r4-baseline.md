# R4 Go selective-OCR baseline (ca70690)

Approved R4 benchmark baseline for the 200-question frozen MMLongBench-Doc subset (100 PDFs,
seed 42) across Configuration C, Hybrid and B. R4 adds selective local OCR/visual fallback (P0),
table-aware context budgeting (P1), a new parser/inventory identity and rebuilt prepared
artifacts/caches, plus the extractor response-retry policy. Retrieval retains five chunks
(`top_k=5`) and the 12,000-character context budget, and answer-abstention/ranking rules are
unchanged. Full data, raw outputs, logs, credentials and machine-specific paths are not stored
here; the ignored local freeze records hashes and small source provenance only.

Historical note: these R4 scores were recorded on the `ca70690` baseline tree before `main`
advanced to `efbcf8d` with #45 opt-in BM25 graph rerank, #46 hybrid per-document context slots,
and #48/#49 evaluation additions. They do not benchmark the merged tree; the merged tree combines
R4 tracing/fallback/extraction changes with those later upstream changes and needs a separate
run with new run IDs and approved caps to measure. The R4 freeze remains the `ca70690` snapshot.
Later bounded-fallback code deliberately has a different Docling parser identity (it adds
per-document page/caption caps, render pixel/byte limits and OCR output bounds) and must not
reuse or relabel this historical R4 identity or its frozen artifacts; no live rebuild is
triggered, and any re-preparation needs an explicit new scope/run with approved caps. The
LlamaParse identity is unchanged from `origin/main`.

## Provenance and reproducibility

- Worktree: `fix/evaluator-extraction-consistency`, HEAD
  `ca706901116f25b52418458fddd17de1cbcda770`; R4 worktree diff SHA-256
  `cd859297853fad71b3153230012266b890ff53225a1642e90fa155ed825bb32a`; status SHA-256
  `2a0af8c70363854266769f65c0320f36cb40b7d78113881e06848a68015f9d0b`.
- Manifest hash `23d3b447d926eed17ed3847251c83ccb68fce6f8a26e3e0a7ed0f590f936b307`
  (`manifest.json` `cf0d948fd37254a0304cd4aa69cd7169beda368348afb4ed08a4e4f27e61ad1b`,
  `questions.jsonl` `82758a406a82935ff020453f27c08ce3764c9495a42abd01a1bb20cc64197fbd`);
  scorer `mmlongbench-doc-d73f0dc-safe-v1` (`src/kanggraph_rag/eval/scoring.py`
  `afa35fc8822fa435df1d019d67a4c33e2291751cd4320bc1dd2c76e40f15ba42`); policy
  `extractor-response-retry-v1`.
- Parser identity
  `docling-2.154.0;ocr=False;format=2;inventory=2;fallback=visual+local-ocr:tesseract-5.5.5;lang=eng;caption=73774a43ba21ff315908ff7548685df9f9bd0a2ec4c1f7f701eb2ecd92146b95`,
  prep scope `prep-5bc2f22afab9237b`, tesseract `5.5.5`. R4 configs: `eval/data/r4-b.yaml`
  `37703f0b3caf773364aadde34daba735b63fb89e8722b8e99ca76091660ec4a4`, `r4-c.yaml`
  `0912bade5d72c5a50060bc99d667667d63c85b34f721957ae88095cd013dfff1`, `r4-hybrid.yaml`
  `9505e8c94c3ee39cd0370e72d59372dc706c2b3002790835b251b5ad1b1ca3d9`,
  `r4-config-opencode-go-eval.toml` `3801606b1bad5a9137213e306e4dbf77fe15e004ca4a5e5b2de888c2c94ebdae`
  (prep copies and all other manifest entries in the freeze).
- Final trackers: C `4fd7ab81d1362c212c8cf72ca47d682449aef6ef9fab53a653e966b6b68d9dc4`
  (2,203 lines), Hybrid `badbb5b18a432c0da44ad778a6efe91339fee6829f56258c74d1a3ffe5123922`
  (2,605 lines), B `a75e65523933932da4bb7049c038079e72e230cafbe60a42b2b0b2b9ba26446f`
  (2,104 lines); B pre-resume prefix `889d73441f609bfbcc2327bc1f239e9a63355e254853b40067508384e5f63e65`.
- Preparation, offline verification, dry-run and live command recipes are documented in
  `eval/runs/series-go-ca70690-r4/prep/README.md`. The ignored freeze at
  `eval/runs/series-go-ca70690-r4/baseline/` contains the exact worktree patch, four untracked
  tests, per-file SHA-256 manifests and tree hashes for inputs, code, tools, prepared artifacts/
  cache and original/supplemental results. Verify offline from the repo root with
  `python3 eval/runs/series-go-ca70690-r4/baseline/verify.py` (no network/model calls).
  Reproducing live scores requires approved provider credentials/caps and new run IDs; provider
  outputs can vary between runs, so original results are frozen by hash rather than claimed
  bit-reproducible.
- Prepared trees: artifacts `eval/data/r4-artifacts/prep-5bc2f22afab9237b` 6,729 files /
  1,391,099,327 bytes, tree SHA-256
  `b1a177878c4bacf0005cd9b09e21df06a7dd0f21fbfd7fc3630917dd9b70f45d` (excluding generated
  `graph.ttl`: 6,629 files / 1,245,210,931 bytes,
  `431b836089f4014415899237ee7139b5c79231d0775a060829a1d446ba7bf7fc`); cache `eval/.cache-r4`
  100 files / 8,276,828 bytes,
  `f915c3ac12287d5249413268f15950315b5856372d94aa3f22cf26a471ce887b`.

## R4 recorded vs supplemental-recovered results

R4 recorded metrics are the original C/Hybrid/B runs with all 200 rows scored and terminal
failures retained at zero. A separate bounded supplemental recovery retried only failed rows:
33 rows attempted (C 10, Hybrid 9, B 14), 32 recovered, 1 unresolved (`B 0034`). Nonfailed rows
were byte-identical; supplemental metrics update only failed-row scoring/coverage, while retry
inference usage/cost is reported separately.

| Method | Recorded status completed/failed | Recorded Acc / F1 / P / R | Recorded R@1 / R@3 / R@5 / R@10 |
|---|---:|---|---|
| C | 190 / 10 | 0.436021 / 0.394105 / 0.479316 / 0.334617 | 0.301557 / 0.484427 / 0.632458 / 0.632458 |
| Hybrid | 191 / 9 | 0.484985 / 0.441260 / 0.508173 / 0.389919 | 0.324733 / 0.577269 / 0.664769 / 0.664769 |
| B | 186 / 14 | 0.489612 / 0.466588 / 0.555848 / 0.402028 | 0.342361 / 0.555306 / 0.615349 / 0.615349 |

| Method | Counts: eligible / recovered / unresolved | Recovered Acc / F1 / P / R | Recovered R@1 / R@3 / R@5 / R@10 |
|---|---:|---|---|
| C | 10 / 10 / 0 | 0.456021 / 0.424182 / 0.530228 / 0.353485 | 0.301557 / 0.484427 / 0.632458 / 0.632458 |
| Hybrid | 9 / 9 / 0 | 0.509985 / 0.469293 / 0.550823 / 0.408787 | 0.324733 / 0.577269 / 0.664769 / 0.664769 |
| B | 14 / 13 / 1 | 0.534300 / 0.513881 / 0.631743 / 0.433082 | 0.348771 / 0.561717 / 0.621759 / 0.621759 |

**Denominators (both views, per method):** 200 result rows (159 answerable, 41 unanswerable);
accuracy is over all 200 rows including failed zeros; F1 answer-recall denominator is 159
answerable rows, while precision uses predictions that are not exactly `Not answerable`
(recorded 111 / 122 / 115; recovered 106 / 118 / 109 — failed `Fail to answer` rows contribute
zero but stay in that denominator); page recall has `n_scored = n_eligible = 156` because 41
unanswerable + 1 invalid + 2 missing are excluded. `metrics.json` `completed` counts emitted rows
(all 200), so status-completed/failed are listed separately above. C/Hybrid recovered page recall
is unchanged from recorded; B recall rises only from the recovered B `0868` pipeline row (n stays
156).

## Retry policy, DNS `0868`, and residual `0034`

- Built-in policy `extractor-response-retry-v1`: at most four paid extraction calls per question
  and at most one additional evaluator response attempt for empty/non-text, strict parse failure
  or truncated replies inside that ceiling (no nested retries; transient/router retries unchanged).
  Valid answers are never retried or rejected based on score or gold labels. Live runs use
  `max_attempts_per_stage: 1`; guarded caps cover the 4-attempt ceiling (800 evaluator attempts
  per method, C answer + question-analysis shared 800).
- Supplemental recovery retried failed rows only with an evaluator cap of 2 requests per row:
  35 evaluator requests total (C 11, Hybrid 9, B 15). The 32 confirmed evaluator parse failures
  (C 10, Hybrid 9, B 13 excluding `0868`) were evaluator-only retries on saved original
  `response_text`; no answer/retrieval was regenerated and no replacement run IDs or tracked code
  changes were used. Retry usage is separate from supplemental metrics cost blocks (Go reported
  charge 0, known cost 0; B's extra query embedding/answer adds known cost `0.0000000527` USD;
  Go flat-rate USD cost stays null/incomplete with `unknown_attempts = 1`).
- **DNS `B 0868`** (`mmlongbench-doc:d73f0dc0be7e:0868:af17d0428c64`): original vector load,
  query embedding, retrieval and context delivery succeeded, then the answer call timed out after
  120.10 s and the `opencode.ai` DNS outage stopped the guard (exit 77). The original attempt
  stays an unknown attempt in recorded/supplemental cost blocks. Recovery restored frozen B
  artifacts read-only, ran the original B pipeline once for this sample (1 query embedding + 1
  answer) and then the bounded evaluator; recovered context delivery matched saved metadata.
  Supplemental score is `0.9375` with page recall@1/3/5/10 = `1.0`. Published B recall@5
  `0.621759` includes it (`n = 156`); without `0868` recall@5 is `0.619319` (`n = 155`,
  contribution `0.002440`).
- **Residual `B 0034`** (`mmlongbench-doc:d73f0dc0be7e:0034:b5b887d7e5f5`): remains `failed`
  after the evaluator retry (unparseable evaluator reply, `refusal=missing_answer`), prediction
  `Fail to answer`, score `0.0`, page recall@5 `1.0`. Published B accuracy `0.534300` and
  `failures = 1` include this residual zero; excluding it gives accuracy `0.536985` and F1
  `0.517745`. It is never reclassified as a success or imputed.

## Comparison with recovered R2/R3 (supplemental)

From `eval/runs/series-go-ca70690-r4/recovered-comparison/REPORT.md` (all 9 result/metrics pairs
recomputed with the pinned scorer, 0 mismatches; same-200 rows with failures at zero; R3
unresolved failures stay failed at zero: C 2, Hybrid 1, B 1; R4 residual: B 1):

| Method | R2 Acc / F1 / R@5 | R3 Acc / F1 / R@5 | R4 Acc / F1 / R@5 | R4−R2 | R4−R3 |
|---|---|---|---|---:|---:|
| C | 0.437271 / 0.409993 / 0.576547 | 0.435199 / 0.406692 / 0.594709 | 0.456021 / 0.424182 / 0.632458 | +1.88 / +1.42 / +5.59 pp | +2.08 / +1.75 / +3.77 pp |
| Hybrid | 0.476517 / 0.438372 / 0.602981 | 0.453680 / 0.422242 / 0.602981 | 0.509985 / 0.469293 / 0.664769 | +3.35 / +3.09 / +6.18 pp | +5.63 / +4.71 / +6.18 pp |
| B | 0.466272 / 0.432109 / 0.580734 | 0.473751 / 0.444232 / 0.581161 | 0.534300 / 0.513881 / 0.621759 | +6.80 / +8.18 / +4.10 pp | +6.05 / +6.96 / +4.06 pp |

The recovered comparison recommends **parking/deferring both P2 (retrieval ranking/fusion) and P3
(answer-abstention calibration) for now**; the post-recovery R4 supplemental results are broadly
positive against both R2 and R3 across all three methods, so P0–P1 alone is sufficient for the
current decision. R4 supplemental metrics record more evaluator calls than R2/R3 (219 / 217 / 218
vs 200 each), B `0868` reran the pipeline once, and R4 bundles parser/fallback/table-budget/
artifact/extraction-retry changes plus normal answer/evaluator run-to-run variation. These
deltas are therefore descriptive, not a single-change causal attribution; no ranking or
abstention changes are part of this baseline. The separate recorded-R4 paired analysis predates
supplemental recovery and must not be mixed with the recovered comparison.

## Offline validation and limitations

- Offline prep applied local fallback on frozen R3 base inventories: 100 docs / 4,796 pages; 597
  flagged raster pages across 32 docs; 597 new full-page assets; 533 pages received appended
  tesseract OCR text and 64 skipped (31 empty, 33 low_quality); 6,696 existing assets preserved
  (5,832 crops copied unchanged; tables have no crop), 6,429 asset files in R4 scope.
- Workload/caps: 10,094 of 11,225 graph extraction units reused exactly; 1,131 pending Go calls
  (597 new assets + 533 OCR-changed pages + 1 residual skip) against cap 1,200 (headroom 69); 68
  reuse-only docs, 32 partial pending. Embedding: 10,031 of 10,217 R3 chunks reused (410
  renumbered), 678 known pending chunks, upper bound 1,194 unique inputs / 150 batches against
  cap 200 (headroom 50). Captions: 597 / cap 597 (zero retry headroom by design).
- Offline verification (`prep/reports/verify.json`) ok=true: R3 originals unchanged, parser diff
  audited fallback/inventory-version only, config/source/untracked hashes unchanged. Dry-run
  (`prep/reports/dryrun.json`, ~164 s, deterministic fakes, isolated temp tree) ok=true with
  bounds fit: captions 597, embedding batches 149, graph 1,131; validation verified 100
  inventories, 100 vectors, 11,306 chunks and 10,094 reused units; residual-skip frozen read made
  0 calls; B/C/Hybrid prepare+restore loaded 100 docs with 0 provider prep calls; real artifacts
  and cache were byte-unchanged and the temp tree was removed. Live prep ledger has 1,878 lines
  SHA-256 `6f0cfefbd1dc3d4e5fc8b287ada2d6cde255fa614435ae2a7a7318cdb1476977`.
- Limits: offline prep uses frozen R3 base inventories (Docling not re-parsed); the parser source
  diff is audited as selective-OCR/fallback-only and `docling_parser.py` is unchanged; 64 skipped
  OCR pages keep R3 text but receive a full-page asset; 145 chunks with ambiguous R3 duplicate
  vector inputs were conservatively re-embedded; the single R3 residual extraction skip was
  re-extracted; caption cap has zero retry headroom and extraction checkpoints per document, not
  per unit. Fakes validate orchestration/reuse/artifacts/caps, not provider quality, latency or
  cost. Supplemental recovery cannot remove the original B unknown attempt, retry costs remain
  separate, and recovered evaluator scores may still be zero (valid replies are never retried by
  score). Go subscription usage is flat-rate (`billing_source=go`, reported cost 0, allowance
  reported; USD total null/incomplete by design). Only 156 rows are page-recall eligible, and no
  failures are imputed as successes.

## Local ignored paths

- Freeze: `eval/runs/series-go-ca70690-r4/baseline/`
- Prep and reports: `eval/runs/series-go-ca70690-r4/prep/README.md`, `prep/provenance/`,
  `prep/reports/{verify,dryrun,audit}.json`, `prep/state/`, `prep/config/`
- Series and lock/guard records: `eval/runs/series-go-ca70690-r4/REPORT.md`, `audit.json`,
  `preflight.json`, `guard/`, `recovery/pre-resume/`
- Original runs: `eval/runs/{c,hybrid,b}-go-ca70690-200-r4/{tracker.jsonl,results.jsonl,metrics.json,report.md}`
- Supplemental recovery: `eval/runs/series-go-ca70690-r4/evaluator-recovery/REPORT.md`,
  `summary.json`, `audit.json`, `{c,hybrid,b}/`, `guard/`, `originals-verify.json`
- Comparisons: `eval/runs/series-go-ca70690-r4/recovered-comparison/{REPORT.md,summary.json,analyze.py}`,
  `paired-analysis/{REPORT.md,summary.json,analyze.py}`
- Prepared data/cache/configs: `eval/data/r4-artifacts/prep-5bc2f22afab9237b/`,
  `eval/.cache-r4/`, `eval/data/r4-{b,c,hybrid}.yaml`, `eval/data/r4-config-opencode-go-eval.toml`
- Comparison baselines: `eval/runs/{c,hybrid,b}-go-*-200-r2`, `...-r3` and
  `eval/runs/series-go-*-r2`, `...-r3`.
