# CQ4: cross-document evidence checks

`cq4-cross-document.jsonl` contains 15 manually written Indonesian questions and expected answers. The frozen MMLongBench-Doc gate contains single-document questions, so these checks are separate from the benchmark. Do not add them to the manifest or count them toward recall@k.

Each row specifies a pair of inventory `doc_id` values, a normalized concept, and one expected evidence path. Use only `source_doc`, `target_doc` and `entity` as query inputs, within the same verified owner scope. Check that the results include the source page and the target asset on the specified target page. Pages are 1-based; asset IDs are local to their document. Other matching paths may also be valid. `answer` is a human reference, not a model prediction or an input to retrieval.

The checks use text in A → `mentions` → entity in A → `sameAs` → entity in B ← `depicts` ← figure in B. For example, the watch manual identifies the platform without message replies, while the market report supplies its percentage. Matching names alone do not prove that two concepts are identical. The examples were checked against the source text and target crops; ambiguous name collisions were excluded. Repeated concepts deliberately test different evidence pages or figures. A passing path check demonstrates connectivity, not answer accuracy.

Source: the 11 prepared documents from the first 20 questions of the seed-42 manifest `23d3b447d926eed17ed3847251c83ccb68fce6f8a26e3e0a7ed0f590f936b307`. Reuse the corresponding cached inventories and extractions: regenerating them can change asset IDs or extracted mentions. No source PDFs or crops are included here.
