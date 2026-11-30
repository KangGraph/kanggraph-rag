"""Command line entry point. A thin wrapper over the Python API (``index_pdf`` and ``ask``)."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kanggraph-rag",
        description="Answer questions about a PDF, citing the source pages.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    ask = commands.add_parser("ask", help="Answer one question about one PDF.")
    ask.add_argument("pdf", help="Path to the PDF.")
    ask.add_argument("question", help="The question to answer.")
    ask.add_argument("--config", help="Path to a TOML config (default: ./kanggraph-rag.toml).")
    ask.add_argument("--json", action="store_true", help="Print the full AskResult as JSON.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "ask":
        print("kanggraph-rag ask: not implemented yet (KAN-6 in progress).", file=sys.stderr)
        return 2
    return 2
