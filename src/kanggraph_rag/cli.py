"""Command line entry point. A thin wrapper over the Python API (``index_pdf`` and ``ask``)."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from .config import ConfigError, load_config
from .parsing.inventory import process_document
from .pipeline import ask, index_pdf
from .tracker import Tracker


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kanggraph-rag",
        description="Answer questions about a PDF, citing the source pages.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    ask_parser = commands.add_parser("ask", help="Answer one question about one PDF.")
    ask_parser.add_argument("pdf", help="Path to the PDF.")
    ask_parser.add_argument("question", help="The question to answer.")
    ask_parser.add_argument(
        "--config", help="Path to a TOML config (default: ./kanggraph-rag.toml)."
    )
    ask_parser.add_argument("--json", action="store_true", help="Print the full AskResult as JSON.")

    assets_parser = commands.add_parser(
        "assets", help="Parse a PDF and print its shared document-asset inventory."
    )
    assets_parser.add_argument("pdf", help="Path to the PDF.")
    assets_parser.add_argument("--user-id", required=True, help="Opaque owner identifier.")
    assets_parser.add_argument(
        "--config", help="Path to a TOML config (default: ./kanggraph-rag.toml)."
    )
    return parser


def _pages(pages: list[int]) -> str:
    return ", ".join(str(p) for p in pages) if pages else "none"


def _run_ask(args: argparse.Namespace) -> int:
    try:
        config = load_config(args.config)
        label = Path(args.pdf).stem
        with Tracker.create(
            config.paths.runs_dir,
            pricing=config.llm.pricing,
            label=label,
            embedding_pricing=config.embedding.pricing,
        ) as tracker:
            index = index_pdf(args.pdf, config, tracker=tracker)
            result = ask(index, args.question, config=config, tracker=tracker)
    except (ConfigError, FileNotFoundError) as exc:
        print(f"kanggraph-rag: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
    else:
        print(result.answer)
        print(f"\nCited pages: {_pages(result.cited_pages)}")
        print(f"Retrieved pages: {_pages(result.retrieved_pages)}")
        print(f"Run log: {result.run_log_path}")
    return 0


def _run_assets(args: argparse.Namespace) -> int:
    try:
        config = load_config(args.config)
        with Tracker.create(
            config.paths.runs_dir,
            pricing=config.llm.pricing,
            label="document-assets",
        ) as tracker:
            inventory = process_document(args.pdf, args.user_id, config, tracker=tracker)
            run_log = tracker.path
        print(inventory.model_dump_json(indent=2))
        print(f"Run log: {run_log}", file=sys.stderr)
    except (ConfigError, FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"kanggraph-rag: {exc}", file=sys.stderr)
        return 1
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "ask":
        return _run_ask(args)
    if args.command == "assets":
        return _run_assets(args)
    return 2
