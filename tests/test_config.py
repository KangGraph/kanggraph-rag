import tomllib
from pathlib import Path

import pytest

from kanggraph_rag.config import (
    Config,
    ConfigError,
    LLMConfig,
    Pricing,
    load_config,
    parse_config,
)

EXAMPLE = Path(__file__).parents[1] / "kanggraph-rag.example.toml"
WORKER_PROFILE = Path(__file__).parents[1] / "kanggraph-rag.worker-glm-5.3-flash.toml"
GO_PROFILE = Path(__file__).parents[1] / "kanggraph-rag.opencode-go.toml"
GO_EVAL_PROFILE = Path(__file__).parents[1] / "eval" / "configs" / "config-opencode-go-eval.toml"
GO_YAML = (
    Path(__file__).parents[1] / "eval" / "configs" / "mmlongbench-doc-config-c-opencode-go.yaml"
)


def test_default_config_switches_thinking_off_for_the_default_router():
    assert Config().llm.extra_body == {"thinking": {"type": "disabled"}}
    assert Config().llm.provider == "openai-compatible"


def test_worker_profile_uses_verified_glm_route_without_changing_eval_defaults():
    worker = load_config(WORKER_PROFILE)

    assert worker.llm.model == "z-ai/glm-5.3-flash"
    assert worker.llm.base_url == "https://kiyararouter.web.id/v1"
    assert worker.llm.api_key_env == "AI_API_KEY"
    assert worker.llm.extra_body == {"thinking": {"type": "enabled", "clear_thinking": False}}
    assert worker.llm.reported_cost_policy == "usd_verified"
    assert Config().llm.reported_cost_policy == "unknown"
    assert worker.parser.provider == "llamaparse"
    assert worker.parser.api_key_env == "LLAMA_INDEX"
    assert worker.parser.timeout_s == 120.0
    assert worker.worker.max_pdf_bytes == 5 * 1024 * 1024
    assert worker.worker.max_pages == 50
    assert Config().worker.max_pdf_bytes == 5 * 1024 * 1024
    assert Config().worker.max_pages == 50
    assert worker.embedding.provider == "fastembed"
    assert worker.embedding.model == "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    assert worker.embedding.version == "fastembed-0.9.1"
    assert worker.embedding.max_seq_length == 128
    assert worker.vector_embedding.provider == "cloudflare"
    assert worker.vector_embedding.model == "@cf/google/embeddinggemma-2"
    assert worker.vector_embedding.api_key_env == "CLOUDFLARE_API_TOKEN"
    assert worker.vector_embedding.pricing.input == 0.0017
    assert worker.vector_embedding.pricing.output is None
    assert Config().vector_embedding.provider == "sentence-transformers"
    assert Config().vector_embedding != worker.vector_embedding
    assert Config().embedding.model == "BAAI/bge-m3"
    assert worker.retrieval.backend == "llamaindex"
    assert Config().llm.model == "deepseek-ai/deepseek-v4.1-flash"


def test_opencode_go_profile_is_opt_in_and_preserves_kiyara_defaults_and_benchmark_settings():
    default = Config()
    go = load_config(GO_PROFILE)
    go_eval = load_config(GO_EVAL_PROFILE)
    benchmark_b = load_config(Path(__file__).parents[1] / "eval/configs/config-b-eval.toml")
    benchmark_c = load_config(Path(__file__).parents[1] / "eval/configs/config-c-eval.toml")

    # Kiyara defaults are untouched unless the opt-in provider is selected.
    assert default.llm.provider == "openai-compatible"
    assert default.llm.base_url == "https://kiyararouter.web.id/v1"
    assert default.llm.model == "deepseek-ai/deepseek-v4.1-flash"
    assert default.llm.api_key_env == "AI_API_KEY"
    assert default.llm.pricing == Pricing()
    assert default.llm.reported_cost_policy == "unknown"

    assert go == go_eval
    assert go.llm.provider == "opencode-go"
    assert go.llm.base_url == "https://opencode.ai/inference/go/openai/v1"
    assert go.llm.model == "glm-5.3-flash"
    assert go.llm.api_key_env == "OPENCODE_API_KEY"
    # Subscription usage must not be priced as pay-as-you-go cash.
    assert go.llm.pricing == Pricing()
    assert go.llm.reported_cost_policy == "unknown"
    assert go.extraction.pricing == Pricing()
    # Captions and extraction inherit the Go route and model without new overrides.
    assert go.asset_caption == benchmark_c.asset_caption
    assert go.extraction == benchmark_c.extraction
    assert go.graph == benchmark_c.graph
    assert go.chunking == benchmark_c.chunking
    assert go.retrieval == benchmark_c.retrieval
    assert go.parser == benchmark_c.parser
    assert go.worker == benchmark_c.worker
    assert go.llm.temperature == benchmark_c.llm.temperature
    assert go.llm.max_output_tokens == benchmark_c.llm.max_output_tokens
    assert go.llm.timeout_s == benchmark_c.llm.timeout_s
    # Cloudflare embeddings and their documented pricing stay unchanged.
    assert go.vector_embedding == benchmark_b.vector_embedding
    assert go.vector_embedding == benchmark_c.vector_embedding
    assert go.vector_embedding.provider == "cloudflare"
    assert go.vector_embedding.model == "@cf/google/embeddinggemma-2"
    assert go.vector_embedding.api_key_env == "CLOUDFLARE_API_TOKEN"
    assert go.vector_embedding.pricing.input == 0.0017
    assert go.embedding == benchmark_c.embedding


def test_opencode_go_evaluation_profile_uses_deepseek_v41_flash_for_the_evaluator():
    from kanggraph_rag.eval.config import load_config as load_eval_config

    config, _root = load_eval_config(GO_YAML)
    assert config.strategy == "config-c"
    assert config.pipeline is not None
    assert config.pipeline.options["rag_config_path"] == "configs/config-opencode-go-eval.toml"
    assert config.extractor is not None
    assert config.extractor.options["provider"] == "opencode-go"
    assert config.extractor.options["model"] == "deepseek-v4.1-flash"
    assert config.extractor.options["api_key_env"] == "OPENCODE_API_KEY"
    assert config.extractor.options["base_url_env"] == "KG_GO_EXTRACTOR_URL"
    assert config.extractor.options["request_parameters"] == {
        "temperature": 0,
        "max_tokens": 2048,
    }
    assert "reported_cost_policy" not in config.extractor.options
    assert config.pricing == {}
    assert config.run.max_questions == 20
    assert config.recall_k == [1, 3, 5, 10]


def test_no_file_gives_defaults(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert load_config() == Config()


def test_example_file_matches_built_in_defaults():
    with EXAMPLE.open("rb") as handle:
        assert parse_config(tomllib.load(handle)) == Config()


def test_explicit_missing_file_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "nope.toml")


def test_values_and_nested_pricing_are_parsed(tmp_path):
    path = tmp_path / "c.toml"
    path.write_text(
        '[llm]\nmodel = "other/model"\ntemperature = 0.2\n'
        "[llm.pricing]\ninput = 0.5\noutput = 1.5\n"
        "[retrieval]\ntop_k = 9\n"
    )
    config = load_config(path)
    assert config.llm.model == "other/model"
    assert config.llm.pricing.input == 0.5
    assert config.llm.pricing.cached_input is None
    assert config.retrieval.top_k == 9


def test_unknown_key_and_section_are_rejected():
    with pytest.raises(ConfigError, match="Unknown key"):
        parse_config({"llm": {"modle": "typo"}})
    with pytest.raises(ConfigError, match="Unknown section"):
        parse_config({"llmm": {}})


@pytest.mark.parametrize("policy", ["unknown", "usd_assumed", "usd_verified"])
def test_llm_reported_cost_policy_accepts_the_supported_values(policy):
    config = parse_config({"llm": {"reported_cost_policy": policy}})
    assert config.llm.reported_cost_policy == policy


@pytest.mark.parametrize("policy", ["usd", "USD_VERIFIED", "", 1, None, ["usd_verified"]])
def test_llm_reported_cost_policy_rejects_invalid_values(policy):
    with pytest.raises(ConfigError, match="reported_cost_policy must be"):
        parse_config({"llm": {"reported_cost_policy": policy}})


def test_api_key_comes_from_the_named_env_var(monkeypatch):
    llm = LLMConfig(api_key_env="KG_TEST_KEY")
    monkeypatch.delenv("KG_TEST_KEY", raising=False)
    with pytest.raises(ConfigError, match="KG_TEST_KEY"):
        llm.api_key()
    monkeypatch.setenv("KG_TEST_KEY", "secret")
    assert llm.api_key() == "secret"


def test_parser_visual_fallback_max_pages_accepts_zero_and_rejects_negative_values():
    assert Config().parser.visual_fallback_max_pages == 25
    assert (
        parse_config({"parser": {"visual_fallback_max_pages": 0}}).parser.visual_fallback_max_pages
        == 0
    )
    assert (
        parse_config({"parser": {"visual_fallback_max_pages": 5}}).parser.visual_fallback_max_pages
        == 5
    )
    for value in (-1, -10, True, 1.5, "5", None):
        with pytest.raises(ConfigError, match="visual_fallback_max_pages"):
            parse_config({"parser": {"visual_fallback_max_pages": value}})


def test_caption_concurrency_defaults_to_serial_and_rejects_a_pool_below_one():
    assert Config().asset_caption.concurrency == 1
    assert parse_config({"asset_caption": {"concurrency": 4}}).asset_caption.concurrency == 4
    with pytest.raises(ConfigError, match=r"\[asset_caption\] concurrency must be at least 1"):
        parse_config({"asset_caption": {"concurrency": 0}})


def test_extraction_section_defaults_to_low_reasoning_and_the_answer_model():
    extraction = Config().extraction

    assert extraction.model is None
    assert extraction.extra_body == {"reasoning_effort": "low"}
    assert extraction.max_output_tokens == 8192
    assert extraction.temperature is None
    assert extraction.timeout_s is None
    assert extraction.concurrency == 1
    assert extraction.pricing == Pricing()

    parsed = parse_config(
        {
            "extraction": {
                "model": "cheaper/model",
                "extra_body": {"reasoning_effort": "low"},
                "max_output_tokens": 4096,
                "temperature": 0.0,
                "timeout_s": 90.0,
                "concurrency": 2,
                "pricing": {"input": 0.01, "output": 0.125},
            }
        }
    ).extraction
    assert parsed.model == "cheaper/model"
    assert (parsed.max_output_tokens, parsed.temperature, parsed.concurrency) == (4096, 0.0, 2)
    assert parsed.pricing == Pricing(input=0.01, output=0.125)


# Every file the pipeline itself loads through ``parse_config``; ``pyproject.toml``, ``fly.toml``
# and the evaluation runner's own TOML have their own schemas.
SHIPPED_TOML = sorted(
    {
        *Path(__file__).parents[1].glob("kanggraph-rag*.toml"),
        *(Path(__file__).parents[1] / "eval" / "configs").glob("config-*.toml"),
        Path(__file__).parents[1] / "eval" / "configs" / "rag-eval.toml",
    }
)


@pytest.mark.parametrize("path", SHIPPED_TOML, ids=lambda path: path.name)
def test_every_shipped_toml_still_parses_unaffected_by_the_extraction_section(path: Path):
    with path.open("rb") as handle:
        config = parse_config(tomllib.load(handle))

    if path.name in {"config-c-eval.toml", "config-opencode-go-eval.toml"} or path in {
        GO_PROFILE,
    }:
        # Configuration C and the opt-in Go profile own those two sections.
        assert config.graph.question_analysis == "llm"
        assert config.extraction.temperature == 0.0
        return
    # The new sections default everywhere, so no existing profile changes meaning.
    assert config.extraction == Config().extraction
    assert config.graph == Config().graph


def test_graph_section_defaults_and_its_bounds_are_enforced():
    graph = Config().graph

    assert graph.hops == 2
    assert graph.max_seeds == 12
    assert graph.max_nodes == 40
    assert graph.max_image_assets == 3
    assert graph.question_analysis == "llm"
    assert graph.fts_limit == 20
    assert graph.rerank == "none"

    parsed = parse_config(
        {
            "graph": {
                "hops": 1,
                "max_seeds": 4,
                "max_nodes": 8,
                "max_image_assets": 0,
                "question_analysis": "deterministic",
                "fts_limit": 5,
                "rerank": "bm25",
            }
        }
    ).graph
    assert parsed.hops == 1
    assert parsed.max_image_assets == 0
    assert parsed.question_analysis == "deterministic"
    assert parsed.rerank == "bm25"
    for section, message in (
        ({"hops": -1}, "hops must be an integer"),
        ({"max_seeds": 0}, "max_seeds must be an integer"),
        ({"max_nodes": "many"}, "max_nodes must be an integer"),
        ({"max_image_assets": -1}, "max_image_assets must be an integer"),
        ({"fts_limit": 0}, "fts_limit must be an integer"),
        ({"question_analysis": "fuzzy"}, "question_analysis"),
        ({"rerank": "tfidf"}, "rerank"),
        ({"unknown": 1}, "Unknown key"),
    ):
        with pytest.raises(ConfigError, match=message):
            parse_config({"graph": section})


def test_the_configuration_c_profile_shares_preparation_with_b():
    c = load_config(Path(__file__).parents[1] / "eval" / "configs" / "config-c-eval.toml")
    b = load_config(Path(__file__).parents[1] / "eval" / "configs" / "config-b-eval.toml")

    # Identical preparation and answer settings: A/B/C differ only in retrieval.
    assert c.llm == b.llm
    assert c.asset_caption == b.asset_caption
    assert c.chunking == b.chunking
    assert c.parser == b.parser
    assert c.retrieval == b.retrieval
    assert c.worker == b.worker
    # Inherited only so the preparation identity matches B's; C never embeds.
    assert c.vector_embedding == b.vector_embedding
    assert c.graph.question_analysis == "llm"
    assert c.graph.max_image_assets == 3
    assert c.extraction.model is None  # keeps [llm].model, the same answer model B uses
    assert c.extraction.temperature == 0.0


def test_the_configuration_b_profile_keeps_its_measured_settings():
    config = load_config(Path(__file__).parents[1] / "eval" / "configs" / "config-b-eval.toml")

    assert config.llm.model == "z-ai/glm-5.3-flash"
    assert config.llm.max_output_tokens == 2048
    assert config.llm.pricing == Pricing(input=0.01, output=0.125, cached_input=0.002)
    assert config.asset_caption.extra_body == {"reasoning_effort": "low"}
    assert config.asset_caption.max_output_tokens == 8192
    assert config.asset_caption.concurrency == 4
    assert config.asset_caption.timeout_s == 180.0
    assert config.retrieval.context_max_chars == 12000
