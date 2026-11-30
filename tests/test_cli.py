import pytest

from kanggraph_rag.cli import build_parser, main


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


def test_ask_is_not_wired_up_yet_and_says_so(capsys):
    assert main(["ask", "a.pdf", "q"]) == 2
    assert "not implemented" in capsys.readouterr().err
