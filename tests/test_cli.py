import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from kanggraph_rag import cli
from kanggraph_rag.cli import build_parser, main
from kanggraph_rag.config import ConfigError
from kanggraph_rag.types import AskResult, DocumentInventory, InventoryPage


def test_ask_parses_pdf_question_and_flags():
    args = build_parser().parse_args(["ask", "a.pdf", "What is X?", "--json", "--config", "c.toml"])
    assert (args.pdf, args.question, args.json, args.config) == (
        "a.pdf",
        "What is X?",
        True,
        "c.toml",
    )


def test_a_command_is_required():
    with pytest.raises(SystemExit):
        build_parser().parse_args([])


def test_assets_command_parses_owner_and_prints_the_inventory(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    inventory = DocumentInventory(
        doc_id="a" * 12,
        sha256="a" * 64,
        filename="paper.pdf",
        num_pages=1,
        parser_identity="parser-v1",
        expires_at=datetime.now(UTC) + timedelta(hours=24),
        pages=[InventoryPage(page_number=1)],
    )

    def process(pdf, user_id, config, *, tracker):
        assert (pdf, user_id) == ("paper.pdf", "user-a")
        return inventory

    monkeypatch.setattr(cli, "process_document", process)

    assert main(["assets", "paper.pdf", "--user-id", "user-a"]) == 0
    out, err = capsys.readouterr()
    assert json.loads(out)["sha256"] == "a" * 64
    assert "Run log:" in err


@pytest.fixture
def wired(monkeypatch, tmp_path):
    """Run the CLI in a temp dir with the pipeline replaced by canned results."""
    monkeypatch.chdir(tmp_path)
    result = AskResult(
        question="q",
        answer="Every hour [d-p1-0].",
        cited_chunk_ids=["d-p1-0"],
        cited_pages=[1],
        retrieved=[],
        retrieved_pages=[1, 4],
        model_id="router/real-id",
        run_log_path="runs/x.jsonl",
    )
    monkeypatch.setattr(cli, "index_pdf", lambda pdf, config, *, tracker: object())
    monkeypatch.setattr(cli, "ask", lambda index, question, *, config, tracker: result)
    return result


def test_plain_output_shows_the_answer_pages_and_log_path(wired, capsys):
    assert main(["ask", "a.pdf", "q"]) == 0
    out = capsys.readouterr().out
    assert "Every hour [d-p1-0]." in out
    assert "Cited pages: 1" in out
    assert "Retrieved pages: 1, 4" in out
    assert "Run log: runs/x.jsonl" in out


def test_json_output_is_the_full_ask_result(wired, capsys):
    assert main(["ask", "a.pdf", "q", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["cited_pages"] == [1]
    assert data["model_id"] == "router/real-id"


def test_each_run_writes_its_own_log_file_named_after_the_pdf(wired, tmp_path):
    main(["ask", "papers/My Paper.pdf", "q"])
    logs = list(Path(tmp_path, "runs").glob("*.jsonl"))
    assert len(logs) == 1
    assert logs[0].name.endswith("-My-Paper.jsonl")


def test_a_missing_api_key_is_a_clear_error_not_a_traceback(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)

    def no_key(*args, **kwargs):
        raise ConfigError("Environment variable AI_API_KEY is not set")

    monkeypatch.setattr(cli, "index_pdf", lambda pdf, config, *, tracker: object())
    monkeypatch.setattr(cli, "ask", no_key)
    assert main(["ask", "a.pdf", "q"]) == 1
    assert "AI_API_KEY is not set" in capsys.readouterr().err


def test_a_missing_pdf_is_a_clear_error(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    assert main(["ask", "nope.pdf", "q"]) == 1
    assert "nope.pdf" in capsys.readouterr().err
