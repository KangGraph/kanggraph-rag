import shutil
from pathlib import Path

import pytest
from kg_eval.config import load_config
from kg_eval.loaders.canonical import CanonicalLoader


@pytest.fixture
def workspace(tmp_path):
    repo = Path(__file__).parents[1]
    shutil.copytree(repo / "examples", tmp_path / "examples")
    shutil.copytree(repo / "configs", tmp_path / "configs")
    return tmp_path


@pytest.fixture
def config(workspace):
    return load_config(workspace / "configs/offline-smoke.yaml")[0]


@pytest.fixture
def dataset(workspace):
    loader = CanonicalLoader({"source_path": "examples/dataset.json"}, workspace)
    value = loader.load()
    return loader.materialize([d.document_id for d in value.documents])
