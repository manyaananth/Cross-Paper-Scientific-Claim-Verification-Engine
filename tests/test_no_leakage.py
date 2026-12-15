"""Leakage tests verifying strict separation between train and dev splits."""

from __future__ import annotations

import pytest

from src.data.guards import assert_train_only
from src.data.load_scifact import load_claims


KNOWN_UPSTREAM_TEXT_DUPLICATES = {
    "Obesity decreases life quality.",
    "There is no association between HNF4A mutations and diabetes risks.",
}


def test_dev_and_train_ids_disjoint() -> None:
    train_ids = {c["id"] for c in load_claims("train")}
    dev_ids = {c["id"] for c in load_claims("dev")}
    assert train_ids.isdisjoint(dev_ids)


def test_dev_claim_texts_not_verbatim_in_train() -> None:
    train = load_claims("train")
    dev = load_claims("dev")
    train_by_text = {c["claim"].strip(): c for c in train}
    dev_by_text = {c["claim"].strip(): c for c in dev}
    overlap = set(train_by_text) & set(dev_by_text)
    assert overlap == KNOWN_UPSTREAM_TEXT_DUPLICATES
    # Both known upstream duplicates are unlabeled NOINFO claims (no evidence leakage)
    for text in overlap:
        assert train_by_text[text]["gold"] == []
        assert dev_by_text[text]["gold"] == []


def test_assert_train_only_guard() -> None:
    train_ids = [c["id"] for c in load_claims("train")]
    dev_ids = [c["id"] for c in load_claims("dev")]

    # Train IDs must pass cleanly
    assert_train_only(train_ids)

    # Any dev ID must trigger a leakage error (Day 2 graph builder must call this)
    with pytest.raises(ValueError, match="Data leakage detected"):
        assert_train_only([train_ids[0], dev_ids[0]])
