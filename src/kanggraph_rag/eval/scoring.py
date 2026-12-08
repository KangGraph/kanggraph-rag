"""Rules adapted from MMLongBench-Doc eval/eval_score.py (Apache-2.0).

Pinned revision: d73f0dc0be7e0a2ff6a403d5fe65fcd96461f384.
Changes: safe literal parsing, no stdout, defined zero score for malformed/empty lists.
See THIRD_PARTY_NOTICES.md. Do not silently 'improve' compatibility normalization.
"""

import ast
import math
import re

VERSION = "mmlongbench-doc-d73f0dc-safe-v1"
ABSTENTION = "Not answerable"
FAILURE = "Fail to answer"


def clean(value):
    value = str(value).lower().strip()
    value = re.sub(r"\s*\([^)]*\)", "", value).strip()
    value = re.sub(r"^['\"]|['\"]$", "", value).strip()
    return value.lstrip("$").strip().rstrip("%").strip()


def exact_required(s):
    return (
        "https://" in s
        or s.endswith((".py", "ipynb"))
        or s.startswith("page")
        or "a.m." in s
        or "p.m." in s
        or bool(re.fullmatch(r"\b\d+(-\d+|\s\d+)?\b", s))
        or bool(re.fullmatch(r"\b\d{4}[-\s]\d{2}([-\s]\d{2})?\b", s))
        or bool(re.fullmatch(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}", s))
    )


def anls(a, b):
    previous = list(range(len(b) + 1))
    for i, ac in enumerate(a, 1):
        current = [i]
        for j, bc in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[-1] + 1, previous[j - 1] + (ac != bc)))
        previous = current
    length = max(len(a.upper()), len(b.upper()))
    value = 1 - previous[-1] / length if length else 1.0
    return value if value > 0.5 else 0.0


def float_equal(gt, pred):
    def precision(n):
        return len(str(n).split(".")[-1]) if "." in str(n) else 3

    for item in (gt / 100, gt, gt * 100):
        if math.isclose(item, pred, rel_tol=0.01):
            return True
        digits = max(min(precision(pred), precision(item)), 2)
        if round(pred, digits) == round(item, digits):
            return True
    return False


def list_value(value):
    if isinstance(value, str) and value.startswith("["):
        value = ast.literal_eval(value)
    return value if isinstance(value, list) else [value]


def score_answer(reference, prediction: str, kind: str) -> float:
    try:
        if kind == "integer":
            return float(int(reference) == int(float(prediction)))
        if kind == "float":
            return float(float_equal(float(clean(reference)), float(clean(prediction))))
        if kind in ("string", "unanswerable"):
            a, b = clean(reference), clean(prediction)
            return float(a == b) if exact_required(a) else anls(a, b)
        if kind != "list":
            raise ValueError("unsupported answer kind")
        a, b = list_value(reference), list_value(prediction)
        if len(a) != len(b) or not a:
            return 0.0
        a, b = sorted(map(clean, a)), sorted(map(clean, b))
        try:
            float(a[0])
            numeric = True
        except ValueError:
            numeric = False
        if numeric or exact_required(a[0]):
            return float("-".join(a) == "-".join(b))
        return min(anls(x, y) for x, y in zip(a, b, strict=True))
    except (ValueError, TypeError, SyntaxError, OverflowError, RecursionError):
        return 0.0


def accuracy_f1(rows):
    """Rows: (score, is_unanswerable, exact extracted prediction)."""
    if not rows:
        return {"accuracy": None, "f1": None, "answer_precision": None, "answer_recall": None}
    credit = sum(s for s, unanswerable, _ in rows if not unanswerable)
    answerable = sum(not u for _, u, _ in rows)
    predicted = sum(p != ABSTENTION for _, _, p in rows)
    recall = credit / answerable if answerable else 0.0
    precision = credit / predicted if predicted else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "accuracy": sum(s for s, _, _ in rows) / len(rows),
        "f1": f1,
        "answer_precision": precision,
        "answer_recall": recall,
    }
