"""Deterministic stratified sampling with multilabel marginal balancing."""

import math
import random
from collections import Counter, defaultdict

from kanggraph_rag.eval.schemas import Sample

VERSION = "quota-multilabel-swap-v1"


def features(sample: Sample) -> set[str]:
    types = sample.evidence_types or ["unknown"]
    return {f"type:{t}" for t in types} | {f"scope_type:{sample.page_scope}:{t}" for t in types}


def select(samples: list[Sample], size: int, seed: int, tolerance_fraction=0.02):
    if not 1 <= size <= len(samples):
        raise ValueError("subset size must be between 1 and population size")
    ordered = sorted(samples, key=lambda s: s.sample_id)
    random.Random(seed).shuffle(ordered)
    groups = defaultdict(list)
    signatures = {}
    population = Counter()
    for s in ordered:
        groups[s.page_scope].append(s)
        signatures[s.sample_id] = frozenset(features(s))
        population.update(features(s))
    targets = {f: count * size / len(samples) for f, count in population.items()}
    exact = {g: len(rows) * size / len(samples) for g, rows in groups.items()}
    quotas = {g: math.floor(n) for g, n in exact.items()}
    for g in sorted(groups, key=lambda g: (-(exact[g] - quotas[g]), g))[
        : size - sum(quotas.values())
    ]:
        quotas[g] += 1
    selected = {s.sample_id for g, rows in groups.items() for s in rows[: quotas[g]]}
    counts = Counter(f for s in ordered if s.sample_id in selected for f in features(s))

    def penalty(f, count):
        # Strongly prefer coverage of available evidence types, then match marginals.
        return (count - targets[f]) ** 2 + (10000 if f.startswith("type:") and count == 0 else 0)

    for _ in range(1000):
        best = None
        best_delta = -1e-9
        for rows in groups.values():
            ins, outs = {}, {}
            for s in rows:
                pool = ins if s.sample_id in selected else outs
                pool.setdefault(signatures[s.sample_id], s.sample_id)
            for a, aid in ins.items():
                for b, bid in outs.items():
                    lost, gained = a - b, b - a
                    delta = sum(
                        penalty(f, counts[f] - 1) - penalty(f, counts[f]) for f in sorted(lost)
                    )
                    delta += sum(
                        penalty(f, counts[f] + 1) - penalty(f, counts[f]) for f in sorted(gained)
                    )
                    delta = round(delta, 10)  # deterministic ties across PYTHONHASHSEED values
                    if delta < best_delta:
                        best_delta, best = delta, (aid, bid, lost, gained)
        if best is None:
            break
        aid, bid, lost, gained = best
        selected.remove(aid)
        selected.add(bid)
        counts.subtract(lost)
        counts.update(gained)
    chosen = sorted((s for s in samples if s.sample_id in selected), key=lambda s: s.sample_id)
    tolerance = max(1, math.ceil(tolerance_fraction * size))
    rows = {
        f: {
            "population_count": population[f],
            "target_count": targets[f],
            "selected_count": counts[f],
            "deviation_count": counts[f] - targets[f],
            "deviation_percentage_points": (counts[f] / size - population[f] / len(samples)) * 100,
        }
        for f in sorted(targets)
    }
    coverage = all(counts[f] > 0 for f in targets if f.startswith("type:"))
    if "unanswerable" in groups:
        coverage &= quotas["unanswerable"] > 0
    passed = coverage and all(abs(counts[f] - targets[f]) <= tolerance for f in targets)
    report = {
        "algorithm": VERSION,
        "seed": seed,
        "population_size": len(samples),
        "size": size,
        "scope_quotas": quotas,
        "tolerance_count": tolerance,
        "coverage_passed": coverage,
        "passed": passed,
        "marginals": rows,
        "note": "Multilabel groups overlap; counts must not be summed.",
    }
    return chosen, report
