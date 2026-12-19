# Third-party material

`../src/kanggraph_rag/eval/scoring.py` adapts the evaluation rules of **MMLongBench-Doc**, by Yubo Ma and the MMLongBench-Doc authors, from `eval/eval_score.py` at commit `d73f0dc0be7e0a2ff6a403d5fe65fcd96461f384`:

https://github.com/mayubo2333/MMLongBench-Doc

The code is distributed under Apache License 2.0. The upstream license is included at `licenses/MMLongBench-Doc-Apache-2.0.txt`. Changes include safe literal parsing instead of `eval`, removing printing, typed interfaces, and explicit handling of malformed/empty lists. Normalization and numeric/list scoring for supported inputs retain upstream behavior.

`../src/kanggraph_rag/eval/resources/extraction_prompt.md` is the unmodified upstream prompt at the same revision. `../tests/eval/fixtures/upstream_scores.json` contains test inputs and expected scores generated from that pinned scorer; its source hash is included.

Dataset PDFs/annotations are downloaded to the ignored `data/` directory and are not part of this code distribution. Their original source attribution and revision are retained in the manifest. Consult the upstream dataset terms when distributing data.

`../scripts/m3docvqa_30/` pins question IDs of **MultimodalQA** (Talmor et al., 2021, https://github.com/allenai/multimodalqa, commit `4dd14328c6d02a4daa357cc6032915a0b14602e3`) and names and revision IDs of Wikipedia pages. It contains no question text, answer fields or page content. The builder downloads that content into the ignored `data/` directory. The MultimodalQA repository states no licence; Wikipedia text is CC BY-SA and pictures carry their own licences.
