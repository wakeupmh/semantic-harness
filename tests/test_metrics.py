from __future__ import annotations

from semantic_harness.eval.metrics import compute_metrics


def test_perfect_classifier():
    outcomes = [(True, True), (True, True), (False, False), (False, False)]
    m = compute_metrics(outcomes)
    assert m.precision == 1.0
    assert m.recall == 1.0
    assert m.f1 == 1.0
    assert m.hit_rate == 0.5


def test_all_miss():
    outcomes = [(False, True), (False, True), (False, False)]
    m = compute_metrics(outcomes)
    assert m.precision == 0.0
    assert m.recall == 0.0
    assert m.f1 == 0.0
    assert m.hit_rate == 0.0


def test_some_false_positives():
    # 3 true positives, 1 false positive, 1 false negative, 1 true negative
    outcomes = [
        (True, True),
        (True, True),
        (True, True),
        (True, False),
        (False, True),
        (False, False),
    ]
    m = compute_metrics(outcomes)
    assert m.true_positive == 3
    assert m.false_positive == 1
    assert m.false_negative == 1
    assert m.true_negative == 1
    assert m.precision == 0.75
    assert m.recall == 0.75
    assert round(m.f1, 4) == 0.75


def test_metrics_dict_has_expected_keys():
    m = compute_metrics([(True, True), (False, False)])
    d = m.as_dict()
    assert {"hit_rate", "precision", "recall", "f1", "total"} <= set(d.keys())
