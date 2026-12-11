from pathlib import Path

from kanggraph_rag import cli
from kanggraph_rag.cli import build_parser, main
from kanggraph_rag.types import DocumentInventory


def test_graph_command_parses_the_inventory_or_a_pdf():
    args = build_parser().parse_args(["graph", "--inventory", "inv.json", "--user-id", "u"])
    assert (args.inventory, args.pdf, args.user_id) == ("inv.json", None, "u")
    args = build_parser().parse_args(["graph", "paper.pdf", "--user-id", "u", "--out", "g.ttl"])
    assert (args.pdf, args.out, args.inventory) == ("paper.pdf", "g.ttl", None)


def test_graph_command_writes_turtle_from_a_stored_inventory(
    monkeypatch, tmp_path, inventory: DocumentInventory, capsys
):
    monkeypatch.chdir(tmp_path)
    stored = tmp_path / "inventory.json"
    stored.write_text(inventory.model_dump_json(), encoding="utf-8")

    assert main(["graph", "--inventory", str(stored), "--user-id", "owner-a"]) == 0

    written = Path(f"docs/owner-a/{inventory.sha256}/graph.ttl")
    assert written.is_file()
    out = capsys.readouterr().out
    assert out.startswith(f"Wrote {written}: ")
    assert out.strip().endswith("triples")
    turtle = written.read_text(encoding="utf-8")
    assert "kg:Document" in turtle
    assert f"{inventory.doc_id}/block/p1-1" in turtle


def test_graph_command_parses_a_pdf_then_writes_the_graph(
    monkeypatch, tmp_path, inventory: DocumentInventory, capsys
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "process_document", lambda pdf, user_id, config, *, tracker: inventory)

    assert main(["graph", "paper.pdf", "--user-id", "owner-a", "--out", "custom.ttl"]) == 0

    assert Path("custom.ttl").read_text(encoding="utf-8").startswith("@prefix kg:")
    assert "Run log:" in capsys.readouterr().err


def test_graph_command_needs_exactly_one_source(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)

    assert main(["graph", "--user-id", "owner-a"]) == 1
    assert "exactly one of <pdf> or --inventory" in capsys.readouterr().err
    assert main(["graph", "paper.pdf", "--inventory", "i.json", "--user-id", "owner-a"]) == 1
    assert "exactly one of <pdf> or --inventory" in capsys.readouterr().err


def test_graph_command_reports_a_missing_inventory(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)

    assert main(["graph", "--inventory", "nope.json", "--user-id", "owner-a"]) == 1
    assert "nope.json" in capsys.readouterr().err
