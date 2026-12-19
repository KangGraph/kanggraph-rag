# Cross-PDF evaluation set (30 questions)

Thirty questions that need two or more PDFs, taken from the MultimodalQA development set. The PDFs are
Wikipedia pages as they were on 1 April 2021. Each question searches 5 PDFs: the pages it needs plus
unrelated pages from the other questions. The method follows M3DocVQA, but these are not their files.

It is separate from the 200-question MMLongBench-Doc sample, which it does not change.

## Build

Needs `uv`, Node 22+, Chrome or Chromium, and network access.

```sh
uv sync --locked
uv run python scripts/m3docvqa_30/build.py
```

This writes `eval/data/m3docvqa-30/` (`dataset.json` and `pdfs/`). Set `CHROME` if the browser is not
`google-chrome`.

The team's private Kaggle dataset holds the exact PDFs of the original build. To use them, copy them to
`eval/data/m3docvqa-30/pdfs/` before building; existing PDFs are kept. A new render gives the same
questions and page revisions, but not the same files: Wikipedia shows an old revision with today's
templates and pictures. Cached parsing is keyed by file hash, so it is only reused with the original PDFs.

## Check and run

```sh
uv run kg-eval prepare --config eval/configs/m3docvqa-30.yaml
```

This makes no model call and should keep all 30 questions. To run a B or C configuration, use the same
`dataset` block in its run config and allow 30 questions. Runs make paid model calls.

## What is committed

`scripts/m3docvqa_30/selection.json` pins the question IDs, the 5 documents of each question and the
page revision IDs. `rejected.json` lists the candidates that were removed by hand or by an automatic
check, with a short reason. Question text, answer fields and page content are not committed. Page names
are Wikipedia article titles, so they can hint at an answer.

## Limits

- No gold page numbers, so page recall is not computed.
- Curated, not random: broken or guessable questions and questions with lost pictures were removed.
- Many answers are well-known facts, so check that the needed PDFs were retrieved, not only accuracy.
- MultimodalQA states no licence, Wikipedia text is CC BY-SA and pictures carry their own licences.
  Keep the downloaded data out of git and do not share it outside the team.
