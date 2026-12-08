import pytest

from kanggraph_rag.eval.sampling import select


def test_determinism_and_multilabel_marginals(dataset):
    samples = [
        s.model_copy(update={"sample_id": f"{i:03d}:{s.sample_id}"})
        for i in range(20)
        for s in dataset.samples
    ]
    first, report = select(samples, 80, 42)
    second, other = select(list(reversed(samples)), 80, 42)
    assert [s.sample_id for s in first] == [s.sample_id for s in second]
    assert report == other
    assert report["passed"]
    assert len({s.sample_id for s in first}) == 80
    assert sum(s.is_unanswerable for s in first) == 20
    assert sum(len(s.evidence_types) for s in first) > sum(bool(s.evidence_types) for s in first)


def test_small_subset_reports_infeasible_coverage(dataset):
    chosen, report = select(dataset.samples, 1, 42)
    assert len(chosen) == 1
    assert not report["passed"]


@pytest.mark.parametrize("size", [0, 9, -1])
def test_invalid_subset_size(dataset, size):
    with pytest.raises(ValueError):
        select(dataset.samples, size, 42)
