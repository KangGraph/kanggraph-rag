import argparse
import json
import sys
from pathlib import Path

from kanggraph_rag.eval.backend_smoke import backend_smoke
from kanggraph_rag.eval.config import load_config
from kanggraph_rag.eval.manifest import prepare
from kanggraph_rag.eval.reporting import regenerate
from kanggraph_rag.eval.runner import run


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="KangGraph document QA evaluation and backend integration"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare", help="load, validate and freeze a proportional subset")
    prep.add_argument("--config", type=Path, required=True)
    prep.add_argument("--size", type=int)
    prep.add_argument("--seed", type=int)
    execute = commands.add_parser(
        "run", help="evaluate the configured dataset, pipeline strategy and extractor"
    )
    execute.add_argument("--config", type=Path, required=True)
    execute.add_argument("--run-id")
    execute.add_argument("--resume")
    report = commands.add_parser("report", help="rebuild outputs from one tracker")
    report.add_argument("--run", type=Path, required=True)
    smoke = commands.add_parser(
        "backend-smoke", help="upload one PDF and ask one question through the backend"
    )
    smoke.add_argument("--config", type=Path, required=True)
    smoke.add_argument("--sample-id", required=True)
    smoke.add_argument("--run-id", required=True)
    smoke.add_argument("--accept-processing", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.command == "report":
            metrics = regenerate(args.run.resolve())
            print(json.dumps({"run_id": metrics["run_id"], "status": metrics["status"]}))
        else:
            config, root = load_config(args.config)
            if args.command == "backend-smoke":
                path, result = backend_smoke(
                    config, root, args.sample_id, args.run_id, args.accept_processing
                )
                print(
                    json.dumps(
                        {"run_dir": str(path), "status": result["status"], "mode": result["mode"]}
                    )
                )
            elif args.command == "prepare":
                if args.size is not None:
                    config.sampling.size = args.size
                if args.seed is not None:
                    config.sampling.seed = args.seed
                manifest = prepare(config, root)
                print(
                    json.dumps(
                        {
                            "manifest_hash": manifest["manifest_hash"],
                            "questions": len(manifest["dataset"]["samples"]),
                            "documents": len(manifest["dataset"]["documents"]),
                            "proportionality_passed": manifest["distribution"]["passed"],
                        }
                    )
                )
            else:
                path, metrics = run(config, root, args.run_id, args.resume)
                print(
                    json.dumps(
                        {
                            "run_dir": str(path),
                            "mode": metrics["mode"],
                            "status": metrics["status"],
                            "overall": metrics["overall"],
                        }
                    )
                )
                if metrics["status"] != "complete":
                    return 2
        return 0
    except (ValueError, RuntimeError, OSError, KeyError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
