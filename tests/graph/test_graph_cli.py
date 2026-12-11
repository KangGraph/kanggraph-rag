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


def test_graph_command_extract_needs_an_images_directory(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)

    assert main(["graph", "paper.pdf", "--user-id", "owner-a", "--extract"]) == 1
    assert "--extract needs --images" in capsys.readouterr().err


def test_graph_command_extracts_entities_and_prints_their_counts(
    monkeypatch, tmp_path, inventory: DocumentInventory, capsys
):
    from kanggraph_rag.graph.extract import DocumentExtraction, ExtractedEntity, UnitExtraction

    monkeypatch.chdir(tmp_path)
    stored = tmp_path / "inventory.json"
    stored.write_text(inventory.model_dump_json(), encoding="utf-8")
    crops = tmp_path / "crops"
    crops.mkdir()

    def fake_extract(inventory_arg, images, config, tracker, **kwargs):
        assert images == {}
        return DocumentExtraction(
            doc_id=inventory_arg.doc_id,
            units=(
                UnitExtraction(
                    unit="page/1",
                    page=1,
                    kind="text",
                    excerpt="The pipeline is shown in Figure 1.",
                    entities=(ExtractedEntity(name="Pipeline", confidence=0.9),),
                    model_id="test/model-returned",
                ),
            ),
            calls=1,
            cost_usd=0.5,
            model_ids=("test/model-returned",),
        )

    monkeypatch.setattr(cli, "extract_semantics", fake_extract)

    argv = ["graph", "--inventory", str(stored), "--user-id", "owner-a", "--extract"]
    assert main([*argv, "--images", str(crops)]) == 0

    turtle = Path(f"docs/owner-a/{inventory.sha256}/graph.ttl").read_text(encoding="utf-8")
    assert "kg:Entity" in turtle and "kg:depicts" not in turtle
    out = capsys.readouterr()
    assert "Entities: 1, semantic edges: 1, co-occurrences: 0" in out.out
    assert "Extraction: 1 calls, cost_usd=0.5" in out.out
    assert "Run log:" in out.err


def test_graph_command_reads_each_crop_by_asset_id(monkeypatch, tmp_path, inventory):
    monkeypatch.chdir(tmp_path)
    crops = tmp_path / "crops"
    crops.mkdir()
    (crops / "asset-0002.png").write_bytes(b"figure-bytes")
    (crops / "asset-0001.jpg").write_bytes(b"table-bytes")

    images = cli._crop_images(str(crops), inventory)

    assert images == {
        "asset-0001": (b"table-bytes", "image/jpeg"),
        "asset-0002": (b"figure-bytes", "image/png"),
    }
