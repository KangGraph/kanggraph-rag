import tomllib
from pathlib import Path

import pytest

from kanggraph_rag.config import Config, ConfigError, LLMConfig, load_config, parse_config

EXAMPLE = Path(__file__).parents[1] / "kanggraph-rag.example.toml"
WORKER_PROFILE = Path(__file__).parents[1] / "kanggraph-rag.worker-glm-5.3-flash.toml"


def test_default_config_switches_thinking_off_for_the_default_router():
    assert Config().llm.extra_body == {"thinking": {"type": "disabled"}}


def test_worker_profile_uses_verified_glm_route_without_changing_eval_defaults():
    worker = load_config(WORKER_PROFILE)

    assert worker.llm.model == "z-ai/glm-5.3-flash"
    assert worker.llm.base_url == "https://kiyararouter.web.id/v1"
    assert worker.llm.api_key_env == "AI_API_KEY"
    assert worker.llm.extra_body == {"thinking": {"type": "enabled", "clear_thinking": False}}
    assert worker.parser.provider == "llamaparse"
    assert worker.parser.api_key_env == "LLAMA_INDEX"
    assert worker.parser.timeout_s == 120.0
    assert worker.worker.max_pdf_bytes == 5 * 1024 * 1024
    assert worker.worker.max_pages == 10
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


def test_api_key_comes_from_the_named_env_var(monkeypatch):
    llm = LLMConfig(api_key_env="KG_TEST_KEY")
    monkeypatch.delenv("KG_TEST_KEY", raising=False)
    with pytest.raises(ConfigError, match="KG_TEST_KEY"):
        llm.api_key()
    monkeypatch.setenv("KG_TEST_KEY", "secret")
    assert llm.api_key() == "secret"


def test_caption_concurrency_defaults_to_serial_and_rejects_a_pool_below_one():
    assert Config().asset_caption.concurrency == 1
    assert parse_config({"asset_caption": {"concurrency": 4}}).asset_caption.concurrency == 4
    with pytest.raises(ConfigError, match=r"\[asset_caption\] concurrency must be at least 1"):
        parse_config({"asset_caption": {"concurrency": 0}})
