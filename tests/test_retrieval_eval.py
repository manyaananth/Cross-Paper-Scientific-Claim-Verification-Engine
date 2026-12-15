"""Unit tests for retrieval metric computations in src/bench/retrieval_eval.py."""

from __future__ import annotations

import pytest

from src.bench.retrieval_eval import compute_retrieval_metrics


def test_compute_retrieval_metrics_hand_made() -> None:
    # 4 claims:
    # - Claim 0: gold {10}, rank 1 -> hit@1/3/5/10, RR = 1.0
    # - Claim 1: gold {20}, rank 3 -> hit@3/5/10, RR = 1/3
    # - Claim 2: gold {30, 31}, rank 5 -> hit@5/10, RR = 1/5
    # - Claim 3: gold {40}, miss in top 10 -> 0 hit, RR = 0.0
    retrieved = [
        [10, 11, 12, 13, 14, 15, 16, 17, 18, 19],
        [21, 22, 20, 23, 24, 25, 26, 27, 28, 29],
        [32, 33, 34, 35, 31, 36, 37, 38, 39, 100],
        [1, 2, 3, 4, 5, 6, 7, 8, 9, 41],
    ]
    gold = [{10}, {20}, {30, 31}, {40}]

    m = compute_retrieval_metrics(retrieved, gold)
    assert m["recall@1"] == pytest.approx(1 / 4)
    assert m["recall@3"] == pytest.approx(2 / 4)
    assert m["recall@5"] == pytest.approx(3 / 4)
    assert m["recall@10"] == pytest.approx(3 / 4)
    expected_mrr = (1.0 + 1.0 / 3.0 + 1.0 / 5.0 + 0.0) / 4.0
    assert m["mrr"] == pytest.approx(expected_mrr)


def test_compute_retrieval_metrics_empty_raises() -> None:
    with pytest.raises(ValueError, match="No claims"):
        compute_retrieval_metrics([], [])
