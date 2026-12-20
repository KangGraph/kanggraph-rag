# R5 merged-#50 Go final benchmark (7730bbc, 10/24K)

Final R5 benchmark record for the 200-question frozen MMLongBench-Doc subset (100 PDFs,
seed 42) across Configuration C, Hybrid and B on the merged `main` tree
`7730bbc412cec064059d4fdf2585b57f07884abf` (tree
`347ca82ff0110637fe71bfd6ed8dfc2c4d96f58c`; the recorded worktree commit
`9fcb70eba60a1f5f54b2fba09600df75ad8f6bed` has that identical tree). R5 keeps R4 models,
prompts, scorer and Go settings, changes the approved retrieval arm to `top_k=10` and
`context_max_chars=24000` (`min(max_nodes=40, top_k)=10` effective C/Hybrid context/graph cap,
Hybrid vector/final cap 10, at most 10 delivered unique pages), and explicitly reuses the
historical R4 `inventory=2` frozen fixtures under an isolated R5 scope and cache. The merged
tree includes upstream changes R4's `ca70690` predates, notably PR #46 hybrid context slots
(#45 BM25 rerank remains off), #48/#49 evaluation additions and #50 bounded fallback.
Raw data/outputs, credentials and machine-specific paths are not stored here; ignored local
directories retain the full artifacts and reports. No default is changed by this record.

## Provenance and versioned frozen fixtures

- Worktree branch `fix/evaluator-extraction-consistency`, HEAD
  `9fcb70eba60a1f5f54b2fba09600df75ad8f6bed`, tree
  `347ca82ff0110637fe71bfd6ed8dfc2c4d96f58c`, identical to merged #50 `7730bbc`; tracked
  worktree clean before launch and after completion. Runs executed sequentially C → Hybrid → B
  with fixed IDs `c-go-7730bbc-200-r5`, `hybrid-go-7730bbc-200-r5`, `b-go-7730bbc-200-r5`.
- Manifest hash `23d3b447d926eed17ed3847251c83ccb68fce6f8a26e3e0a7ed0f590f936b307`
  (`manifest.json` `cf0d948fd37254a0304cd4aa69cd7169beda368348afb4ed08a4e4f27e61ad1b`,
  `questions.jsonl` `82758a406a82935ff020453f27c08ce3764c9495a42abd01a1bb20cc64197fbd`;
  100 documents / 200 samples; dataset revision `d73f0dc0be7e0a2ff6a403d5fe65f96461f384`);
  scorer `mmlongbench-doc-d73f0dc-safe-v1` (`src/kanggraph_rag/eval/scoring.py`
  `afa35fc8822fa435df1d019d67a4c33e2291751cd4320bc1dd2c76e40f15ba42`); policy
  `extractor-response-retry-v1`.
- R5 configs: local canonical `eval/data/r5-b.yaml`, `r5-c.yaml`, `r5-hybrid.yaml` and
  `r5-config-opencode-go-eval.toml`, with byte-identical versioned snapshots under
  `eval/runs/series-go-7730bbc-r5/inputs/configs/` and machine-readable
  `inputs/frozen_contract.json` (`aa5faa7a552032e6aba0d306ac70b1245cefbcacc2a5fb3d6102b162b250ee48`).
  SHA-256: TOML `c1f28004ff896f4070b9713e0fc8a978509dcc787d93fddc64c0e2f9ff7643b4`,
  C YAML `9e09a15033e1d41f6a8a5e768380886d6d24ea27303fc2483c8ae0714219ffe0`,
  Hybrid YAML `4ac88071dc24476fe531bdecdb4a82c6f23ad0f0a9ff2d72bcb8855623921686`,
  B YAML `a4e25ce40c9c7a5b24a287bc6d350063684beaab403727cb4c681ceed6287117`.
  The TOML differs from R4 only in `retrieval.top_k` 5→10, `retrieval.context_max_chars`
  12000→24000 and `paths.cache_dir` `.cache-r4`→`.cache-r5`; all models, prompts, Go settings,
  caption/extraction/graph settings and chunking are unchanged, BM25 is off, image cap is 3 and
  `graph.max_nodes` remains 40. C/Hybrid set `frozen_extraction_cache: true`; B has no such option.
- Versioned frozen fixtures: all three YAMLs pass an explicit `frozen_inventory` for the
  historical R4 parser identity `inventory=2`
  `docling-2.154.0;ocr=False;format=2;inventory=2;fallback=visual+local-ocr:tesseract-5.5.5;lang=eng;caption=73774a43ba21ff315908ff7548685df9f9bd0a2ec4c1f7f701eb2ecd92146b95`
  (caption model `glm-5.3-flash`, source R4 `ca70690` scope `prep-5bc2f22afab9237b`).
  R5 preparation scope is `prep-9577519bccd33746`: artifacts
  `eval/data/r5-artifacts/prep-9577519bccd33746` 6,729 files / 1,391,099,327 bytes, tree SHA-256
  `b1a177878c4bacf0005cd9b09e21df06a7dd0f21fbfd7fc3630917dd9b70f45d`; cache `eval/.cache-r5`
  100 files / 8,276,828 bytes, `f915c3ac12287d5249413268f15950315b5856372d94aa3f22cf26a471ce887b`.
  The copy is isolated with zero shared inodes and matches R4 content hashes; offline checks
  validated 100 inventories (historical `inventory=2`), 6,429 assets, 100 vector artifacts /
  11,306 entries and 100 frozen extraction keys (11,224 units + 1 recorded skip). The current
  merged-tree production parser identity `inventory=3` (bounded fallback limits) is recorded only
  and is never used or relabelled. All runs had zero preparation calls/usage.
- Run hashes (200 unique rows per method; trackers have 200 unique `result` rows equal to
  `results.jsonl` and final `invocation_end` after the last result):

| Method | Run ID | Tracker lines / SHA-256 | Results SHA-256 | Metrics SHA-256 |
|---|---|---|---|---|
| C | `c-go-7730bbc-200-r5` | 2,103 / `cbbead36b7fc0cc2a74ec936348cdc3764afe0f7e54af6c68799df47db7451f8` | `dc26f7117e8fafe47be662ec98625d5da50c2ea044c4dbbf658fcc40635475d0` | `2b8e2e6cb1da5f8648cc29102dec1a6ff21dcd1e6672d2260342af69ace05fe4` |
| Hybrid | `hybrid-go-7730bbc-200-r5` | 2,605 / `1674a8e3f3945f9e76d73ec2d2e7cf5d63603e0b2571f1d743f0e952f0bd656d` | `c595b21998f42fa5cdc9ad595665d5abd22d4d375f5435c3a7533c74a481c2e1` | `4965b0b91b6b1f2279a55b976c97835309502d6b5564e9bf6d09014324c751e1` |
| B | `b-go-7730bbc-200-r5` | 2,005 / `a708680a80a05a39ff755893ca8ff862648ddca5fa530bcf838b9904dcc9ef3e` | `6fbddf52e9f371db318645f6799ff7f10928139079aad03585782359d954a0b6` | `2a6683318321a587bc61446d81d6a58071048fb06a1dccb6de11ad2dcb330818` |

## R5 recorded vs final recovery (22/22 resolved)

R5 recorded runs finished `complete_with_failures` with 200 rows each. All 22 failures (C 6,
Hybrid 6, B 10) were terminal extraction-stage parse failures after the bounded response retry;
there were 0 pipeline failures. Supplemental evaluator-only recovery retried only failed rows
using their saved original question and non-empty `response_text` with the same frozen evaluator,
prompt, settings, strict parser and actual scorer. It made 24 evaluator requests (C 7, Hybrid 7,
B 10; at most 2 per row, hard ceiling 44; one C and one Hybrid row used 2 requests, B max 1),
attempted 22 and **recovered 22/22 with 0 unresolved**; it made 0 query embeddings, answers,
preparation, retrieval or benchmark reruns. Nonfailed predictions and all page recall values are
unchanged. The final recovered metrics status is `complete` with 200 completed / 0 failed; valid
recovered replies scoring 0.0 are retained and never retried by score.

| Method | Recorded rows completed/failed | Recorded Acc / F1 / P / R | Final recovery rows | Final Acc / F1 / P / R | Recovery requests |
|---|---:|---|---:|---|---:|
| C | 194 / 6 | 0.466927 / 0.448068 / 0.533785 / 0.386071 | 200 / 0 | 0.490780 / 0.467822 / 0.568973 / 0.397208 | 7 |
| Hybrid | 194 / 6 | 0.516165 / 0.477469 / 0.528496 / 0.435427 | 200 / 0 | 0.526165 / 0.496397 / 0.556507 / 0.448006 | 7 |
| B | 190 / 10 | 0.524540 / 0.481617 / 0.552098 / 0.427095 | 200 / 0 | 0.559540 / 0.522638 / 0.607567 / 0.458541 | 10 |

Page recall is unchanged by evaluator-only recovery (recorded = final; all values n=156):

| Method | R@1 | R@3 | R@5 | Full delivered (=R@10) | Full delivered − R@5 |
|---|---:|---:|---:|---:|---:|
| C | 0.305474 | 0.491550 | 0.642786 | 0.728332 | +0.085546 (24 samples) |
| Hybrid | 0.321528 | 0.567654 | 0.666318 | 0.751048 | +0.084730 (27 samples) |
| B | 0.348771 | 0.561717 | 0.665410 | 0.770716 | +0.105306 (32 samples) |

`retrieved_pages` are unique post-budget delivered pages (never `cited_pages`), capped by
`top_k=10`; full delivered equals fixed Recall@10 and was verified per row against non-dropped
delivered context chunks. Fixed Recall@5 truncates to the first five unique pages.

## Comparison against R4 recovered (post-recovery view)

The correct score comparison for the final record is R5 final recovered against **R4 recovered**
(R4's supplemental evaluator-only recovery: 33 rows attempted, 32 recovered, 1 unresolved
`B 0034` retained failed at zero; 35 evaluator requests C 11 / Hybrid 9 / B 15, plus for B `0868`
one query embedding and one answer pipeline rerun after its DNS failure). Do not compare R5
recorded (22 failures at zero) with R4 recovered as the final score comparison; their recovery
states differ. Both views here are post-recovery and page recall is evaluator-recovery invariant:

| Method | R4 recovered Acc / F1 / P / R | R5 final Acc / F1 / P / R | Δ Acc / F1 / P / R (pp) | R4 rec R@1 / 3 / 5 / 10 | R5 final R@1 / 3 / 5 / 10 | Δ R@1 / 3 / 5 / 10 (pp) | Failed R4→R5 |
|---|---|---|---|---|---|---|---|
| C | 0.456021 / 0.424182 / 0.530228 / 0.353485 | 0.490780 / 0.467822 / 0.568973 / 0.397208 | +3.48 / +4.36 / +3.87 / +4.37 | 0.301557 / 0.484427 / 0.632458 / 0.632458 | 0.305474 / 0.491550 / 0.642786 / 0.728332 | +0.39 / +0.71 / +1.03 / +9.59 | 0→0 |
| Hybrid | 0.509985 / 0.469293 / 0.550823 / 0.408787 | 0.526165 / 0.496397 / 0.556507 / 0.448006 | +1.62 / +2.71 / +0.57 / +3.92 | 0.324733 / 0.577269 / 0.664769 / 0.664769 | 0.321528 / 0.567654 / 0.666318 / 0.751048 | −0.32 / −0.96 / +0.15 / +8.63 | 0→0 |
| B | 0.534300 / 0.513881 / 0.631743 / 0.433082 | 0.559540 / 0.522638 / 0.607567 / 0.458541 | +2.52 / +0.88 / −2.42 / +2.55 | 0.348771 / 0.561717 / 0.621759 / 0.621759 | 0.348771 / 0.561717 / 0.665410 / 0.770716 | 0.00 / 0.00 / +4.37 / +14.90 | 1→0 |

R4's delivered set is capped at five pages so its full delivered equals fixed R@5; R5's extra
pages drive large full-delivery gains while first-five ranking is flat/mixed. Accuracy, F1 and
answer recall improve over R4 recovered for all methods, while B answer precision is lower
(−2.42 pp) alongside stronger accuracy/F1/recall, reflecting changed predictions and precision
denominators (below). This comparison is descriptive, not single-change causal: recovery effort
differed (R4 35 evaluator requests plus B `0868` pipeline rerun and 1 residual failure at zero;
R5 24 requests, 0 unresolved, no pipeline rerun), R5 includes upstream code changes (PR #46
affects Hybrid), and provider responses vary run to run. `B 0034` remains failed in R4 recovered;
R5's failure IDs are disjoint and all 22 were recovered, so it is not claimed R5 recovered that
R4 residual.

### Separate equal-policy recorded view

The saved paired analysis also compares R4 recorded (`ca70690`, 5/12K) against R5 recorded
(`7730bbc`, 10/24K), both with only the bounded in-run retry policy and failures at zero, on all
200 matched IDs. It reports full-200 Acc deltas +3.09 / +3.12 / +3.49 pp, F1 +5.40 / +3.62 /
+1.50 pp, full delivered page recall +9.59 / +8.63 / +15.54 pp and failures 33→22 (C / Hybrid /
B); paired accuracy CIs cross zero for all three methods (F1 C CI is above zero, Hybrid/B cross
zero), while full-delivery CIs are above zero and fixed R@5 is robust only for B (+5.01 pp, 12
wins/0 losses, p=0.00049; C +1.03 pp p=0.25, Hybrid +0.15 pp p=0.804). The paired report
recommends the 10/24K arm over 5/12K conditioned on accepting its latency and prompt-token cost. That recorded view is not a clean isolation of 5/12K→10/24K: R5's
tree is not R4 plus that knobs-only change (PR #46 changes Hybrid context slots; #45 rerank is
off; #50 changes parser/fallback identity), and generation/evaluator outputs vary between runs.
No default change is made here.

## Denominators

- 200 result rows per method, 200 unique IDs equal to the manifest; 159 answerable and 41
  unanswerable. Accuracy is over all 200 rows (recorded failures at zero; final recovered 200
  completed). F1 answer-recall denominator is 159 answerable rows; precision uses predictions
  that are not exactly `Not answerable`: R5 recorded C/Hybrid/B 115/131/123 (the 6/6/10 failed
  `Fail to answer` rows contribute zero and remain in that denominator), R5 final recovered
  111/128/120, and R4 recovered 106/118/109. Recovery can turn a failed row into an answer or
  `Not answerable`, which changes the precision denominator as well as the score.
- Page recall has `n_scored = n_eligible = 156` for every method and view because 41 unanswerable
  + 1 invalid + 2 missing are excluded; failed rows with valid gold and pipeline output remain in
  the denominator at their recorded retrieval. `metrics.json` `completed` counts emitted rows
  (200 for recorded and recovered); status-completed/failed row counts are reported separately.

## Cost and latency

Latency is from recorded `metrics.json` (`n=200`, milliseconds); supplemental recovery retains
original tracker timings and costs and reports its retry usage separately. Active wall is each
run's tracker window.

| Method | Pipeline mean / p50 / p95 | Extraction mean / p50 / p95 | Total mean / p50 / p95 | Active wall |
|---|---|---|---:|---:|
| C | 6367.5 / 6195.3 / 9987.3 | 2651.4 / 2244.1 / 4501.7 | 9018.9 / 8594.6 / 14201.8 | 30.49 min |
| Hybrid | 6504.0 / 6153.7 / 10802.3 | 2589.8 / 2205.1 / 4690.6 | 9093.9 / 8507.3 / 13795.6 | 30.80 min |
| B | 4341.4 / 3887.0 / 8089.8 | 2570.5 / 2248.9 / 4685.3 | 6911.9 / 6343.0 / 11469.4 | 23.21 min |

Provider-reported usage from tracker records, deduplicated by `call_id` (input / output / cached
input / reasoning tokens; `n/a` means the provider returned null, not inferred as zero):

| Method / stage (model) | Calls | Input | Output | Cached input | Reasoning |
|---|---:|---:|---:|---:|---:|
| C generation (`glm-5.3-flash`; 200 QA + 199 answer) | 399 | 1,073,447 | 20,822 | 5,600 | 5,280 |
| C extraction (`deepseek-v4.1-flash`) | 215 | 180,034 | 20,820 | 132,688 | 11,114 |
| Hybrid retrieval (`@cf/google/embeddinggemma-2`) | 200 | 6,044 | n/a | n/a | n/a |
| Hybrid generation (`glm-5.3-flash`) | 200 | 1,045,592 | 15,617 | 0 | 4,911 |
| Hybrid extraction (`deepseek-v4.1-flash`) | 210 | 177,571 | 20,049 | 139,356 | 12,215 |
| B retrieval (`@cf/google/embeddinggemma-2`) | 200 | 6,044 | n/a | n/a | n/a |
| B generation (`glm-5.3-flash`) | 200 | 646,941 | 15,412 | 0 | 4,903 |
| B extraction (`deepseek-v4.1-flash`) | 216 | 182,401 | 19,010 | 143,324 | 11,264 |

R5 totals: C 614 calls / 1,253,481 input / 41,642 output / 138,288 cached / 16,394 reasoning;
Hybrid 610 calls / 1,229,207 / 35,666 / 139,356 / 17,126; B 616 calls / 835,386 / 34,422 /
143,324 / 16,167. One C sample delivered zero chunks and abstained without an answer call (199
answer calls vs 200 question-analysis calls; C generation mixes both). Go subscription calls
report cost 0 under `reported_cost_policy=unknown`/flat-rate (`billing_source=go`), so
`total_cost_usd=null`/incomplete and Go cost is unknown by design; the only priced calls are
Cloudflare query embeddings, known **$0.0000102748** each for Hybrid and B (C known
**$0.000000**). All requested/reported model IDs matched, `unknown_attempts=0`, and there were 0
preparation calls/cost. Recorded-vs-recorded paired analysis measures R5 answer-call input
tokens +55.2% / +61.1% / +96.0% and mean total latency +0.81 / +2.51 / +1.27 s over R4
(R4 B's known input total is a lower bound because its timed-out `0868` call returned null;
Hybrid's latency/magnitude also includes PR #46).

Recovery retry usage is separate from supplemental metrics cost (24 evaluator requests total;
no query embedding, answer or pipeline calls; reported charge 0, known cost 0):

| Method | Requests | Input | Output | Reasoning | Total tokens | Allowance | List cost |
|---|---:|---:|---:|---:|---:|---:|---:|
| C | 7 | 5,834 | 487 | 267 | 6,321 | 0.00045200 | 0.00075334 |
| Hybrid | 7 | 5,884 | 471 | 374 | 6,355 | 0.00045074 | 0.00075124 |
| B | 10 | 8,466 | 795 | 452 | 9,261 | 0.00071138 | 0.00118566 |
| **Total** | **24** | **20,184** | **1,753** | **1,093** | **21,937** | **0.00161412** | **0.00269024** |

## Offline validation and limitations

- Offline fixture validation (`inputs/validate_r5.py`, saved `reports/validation.json`) is
  ok=true with `blockers=[]` (~107.7 s): provenance/tree match, config audit (TOML diff only
  `top_k`, `context_max_chars`, `cache_dir`; YAMLs keep R4 settings plus explicit
  `frozen_inventory`), R4/R5 tree hashes and isolation, 100 inventories/assets/vector artifacts/
  frozen extraction keys, real adapter prepare/restore with 0 provider calls and blocked network
  paths, and deterministic fake effective limits (top_k=10, context 24,000, BM25 off, image cap
  3, graph max_nodes 40). Original R4 data and frozen caches were verified unchanged.
- Recorded series audit/preflight/summary report 200 unique result rows per method, tracker
  `result` rows equal to `results.jsonl`, guard counters matching tracker calls, no guard stops,
  no preparation role/usage, and 0 preparation calls. Paired analysis recomputed all 9
  recorded/R4-supplemental result/metrics pairs with the pinned scorer with 0 mismatches,
  verified `n_scored=n_eligible=156`, the recall unit and full-delivered equality per row.
  Recovery integrity checks record 200 rows per method, nonfailed predictions and page recall
  unchanged, actual scorer recomputation, and originals verification unchanged (869 files plus
  R4/R5 frozen artifact/cache tree hashes). All post-run verification was offline; only the
  series, pre-launch quota check and evaluator recovery made live provider requests, with no
  independent live rerun.
- Limitations: final vs R4 recovered is a descriptive post-recovery comparison with unequal
  recovery histories (extra retries; R4 B `0868` pipeline rerun and residual `B 0034` at zero);
  recovery retries are supplemental beyond the bounded in-run policy (up to 2 fresh evaluator
  requests per failed row, 44 hard ceiling) and their usage is separate from metrics cost, while
  original timings/costs are retained. Valid recovered replies can still score 0.0 and are never
  retried by score. R4 vs R5 recorded analysis bundles top_k/context with merged-tree changes
  (PR #46 for Hybrid, #45 off, #50 fallback identity) and model run-to-run variation, so small
  score/F1 differences are not clean causal estimates; fixed R@5 changes are small/noisy for
  C/Hybrid. Frozen fixtures deliberately use historical `inventory=2` artifacts via
  `frozen_inventory`; the current merged-tree `inventory=3` bounded-fallback identity is not used
  or relabelled, no live reparse/preparation was performed, and preparation calls were zero. Go
  subscription costs are flat-rate null/incomplete by design (only Cloudflare embedding cost is
  known). Full delivered recall is capped by top_k=10 and equals Recall@10, not an unbounded page
  set; only 156 rows are page-recall eligible, and recorded failures remain zeros in recorded
  metrics.

## Local ignored paths

- Series and guard/input reports: `eval/runs/series-go-7730bbc-r5/REPORT.md`, `audit.json`,
  `preflight.json`, `summary.json`, `inputs/README.md`, `inputs/frozen_contract.json`,
  `inputs/configs/`, `reports/{validation,provenance}.json`, `guard/`, `tools/`
- Original runs: `eval/runs/{c,hybrid,b}-go-7730bbc-200-r5/{tracker.jsonl,results.jsonl,metrics.json,report.md,config.resolved.yaml,manifest.json}`
- Supplemental recovery: `eval/runs/series-go-7730bbc-r5/evaluator-recovery/REPORT.md`,
  `summary.json`, `audit.json`, `paired.jsonl`, `usage.jsonl`, `originals-baseline.json`,
  `originals-verify.json`, `guard/`, `{c,hybrid,b}/`
- Paired analysis: `eval/runs/series-go-7730bbc-r5/paired-analysis/{REPORT.md,summary.json,analyze.py,samples.jsonl}`
- Frozen fixtures/configs: `eval/data/r5-artifacts/prep-9577519bccd33746/`, `eval/.cache-r5/`,
  `eval/data/r5-{b,c,hybrid}.yaml`, `eval/data/r5-config-opencode-go-eval.toml`
- R4 recovered comparison baseline: `eval/runs/{c,hybrid,b}-go-ca70690-200-r4/`,
  `eval/runs/series-go-ca70690-r4/evaluator-recovery/`, `eval/runs/series-go-ca70690-r4/recovered-comparison/`
