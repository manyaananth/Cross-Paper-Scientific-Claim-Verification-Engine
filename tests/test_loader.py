"""Tests for SciFact dataset loading, schema, sizes, and label normalization."""

from __future__ import annotations

from src.data.load_scifact import load_claims, load_corpus


def test_scifact_sizes() -> None:
    corpus = load_corpus()
    train = load_claims("train")
    dev = load_claims("dev")

    assert len(corpus) == 5183
    assert len(train) == 809
    assert len(dev) == 300


def test_scifact_schema_and_non_empty() -> None:
    corpus = load_corpus()
    for doc in corpus:
        assert set(doc.keys()) == {"doc_id", "title", "text"}
        assert isinstance(doc["doc_id"], int)
        assert isinstance(doc["title"], str)
        assert isinstance(doc["text"], str)
        assert doc["text"].strip() != ""

    all_labels: set[str] = set()
    for split in ("train", "dev"):
        claims = load_claims(split)
        for claim in claims:
            assert set(claim.keys()) == {"id", "claim", "gold"}
            assert isinstance(claim["id"], int)
            assert isinstance(claim["claim"], str)
            assert claim["claim"].strip() != ""
            assert isinstance(claim["gold"], list)
            for ev in claim["gold"]:
                assert set(ev.keys()) == {"doc_id", "label"}
                assert isinstance(ev["doc_id"], int)
                all_labels.add(ev["label"])

    assert all_labels == {"SUPPORT", "REFUTE"}
