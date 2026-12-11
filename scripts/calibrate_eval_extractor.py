"""Manual paid extractor checks. Expected answers never enter model requests.

Refuses an existing run journal so rerunning cannot accidentally repeat billed calls.
This small predefined set measures extraction fidelity, not document QA quality.
"""

import argparse
import time
from pathlib import Path

import httpx

from kanggraph_rag.eval.config import load_config
from kanggraph_rag.eval.extraction import OpenAICompatibleExtractor
from kanggraph_rag.eval.io import digest, inside, read_json, write_json
from kanggraph_rag.eval.metrics import costs
from kanggraph_rag.eval.pipelines.protocol import StageError
from kanggraph_rag.eval.scoring import score_answer
from kanggraph_rag.eval.tracker import Tracker


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    config, root = load_config(args.config)
    directory = inside(inside(root, config.run.output_dir), args.run_id)
    cases = read_json(root / "examples/extractor-calibration.json")
    with Tracker(directory / "tracker.jsonl") as tracker:
        if tracker.events:
            raise ValueError("Existing calibration journal; choose a new run ID for new calls.")
        extractor_config = config.extractor
        if (
            extractor_config is None
            or extractor_config.factory != "kanggraph_rag.eval.extraction:OpenAICompatibleExtractor"
        ):
            raise ValueError("This manual check requires the live OpenAI-compatible extractor.")
        with httpx.Client(timeout=60) as client:
            extractor = OpenAICompatibleExtractor(extractor_config.options, root, client=client)
            tracker.append(
                "calibration_header",
                run_id=args.run_id,
                cases=cases,
                cases_sha256=digest(cases),
                extractor_metadata=extractor.describe(),
            )
            rows = []
            for case in cases:
                started = time.perf_counter()
                tracker.append("calibration_attempt", case["id"])
                try:
                    result = extractor.extract(case["question"], case["response"])
                    score = score_answer(case["expected"], result.answer, case["kind"])
                    row = {
                        "answer": result.answer,
                        "answer_format": result.answer_format,
                        "rule_score": score,
                        "passed": score == 1 and result.answer_format == case["format"],
                        "usage": [u.model_dump() for u in result.usage],
                    }
                except StageError as error:
                    row = {
                        "passed": False,
                        "error": str(error),
                        "usage": [u.model_dump() for u in error.usage],
                    }
                row.update(id=case["id"], elapsed_ms=(time.perf_counter() - started) * 1000)
                tracker.append("calibration_result", case["id"], **row)
                rows.append(row)
                print(f"{case['id']}: {'PASS' if row['passed'] else 'FAIL'}", flush=True)
            summary = {
                "run_id": args.run_id,
                "passed": sum(r["passed"] for r in rows),
                "total": len(rows),
                "extractor_metadata": extractor.describe(),
                "cost": costs(tracker.events, config.pricing, "live"),
                "results": rows,
                "note": "Small predefined extraction check; not a benchmark accuracy estimate.",
            }
            write_json(directory / "result.json", summary)
            print(f"Passed {summary['passed']}/{summary['total']}; results: {directory}")
            return 0 if all(r["passed"] for r in rows) else 2


if __name__ == "__main__":
    raise SystemExit(main())
