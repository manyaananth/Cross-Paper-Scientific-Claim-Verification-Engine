"""Contract and stub verification tests for S1-1."""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from src.common.config import load_config
from src.common.schemas import (
    AggregateResult,
    Candidate,
    CandidatePool,
    CitationItem,
    LABELS,
    Verdict,
)
from src.common.stubs import FakeClassifier, FakeEmbedder, FakeIndex, FakeRetriever


def test_labels_and_verdict_schemas() -> None:
    assert LABELS == ["SUPPORT", "REFUTE", "NOINFO"]

    citation = CitationItem(doc_id=101, hop_distance=1, stance="SUPPORT", stance_prob=0.88)
    agg = AggregateResult(
        prior_verdict="SUPPORTED",
        confidence_score=85,
        support_mass=0.80,
        refute_mass=0.10,
        noinfo_mass=0.10,
        citation_trail=[citation],
    )
    assert agg.prior_verdict == "SUPPORTED"

    verdict = Verdict(
        claim="Test scientific claim.",
        verdict="SUPPORTED",
        confidence_score=85,
        reasoning_summary="Primary study confirms the claim.",
        citation_trail=[citation],
        fallback=False,
        timings_ms={"embed": 1.2, "retrieve": 0.4},
    )
    assert verdict.verdict == "SUPPORTED"
    assert verdict.confidence_score == 85

    with pytest.raises(ValidationError):
        Verdict(
            claim="Bad verdict",
            verdict="INVALID_LABEL",  # type: ignore[arg-type]
            confidence_score=50,
            reasoning_summary="Invalid",
            citation_trail=[],
        )


def test_config_has_use_stubs_and_owner_sections() -> None:
    cfg = load_config(profile="laptop")
    assert cfg["use_stubs"] == {
        "embedder": True,
        "index": True,
        "retriever": True,
        "classifier": True,
        "llm": True,
    }
    for section in ("embedding", "graph", "classifier", "verdict"):
        assert section in cfg


def test_fake_embedder_and_index_contract() -> None:
    embedder = FakeEmbedder(dim=64)
    docs = ["Paper alpha.", "Paper beta.", "Paper gamma."]
    doc_emb = embedder.embed(docs, is_query=False)
    assert doc_emb.shape == (3, 64)
    assert doc_emb.dtype == np.float32
    assert np.allclose(np.linalg.norm(doc_emb, axis=1), 1.0, atol=1e-5)

    # Deterministic and distinguishes query vs document prefix
    assert np.allclose(doc_emb, embedder.embed(docs, is_query=False))
    q_emb = embedder.embed(["Paper alpha."], is_query=True)
    assert not np.allclose(q_emb[0], doc_emb[0])

    index = FakeIndex(doc_emb)
    scores, idx = index.search(doc_emb, k=10)  # k > n must not crash
    assert scores.shape == (3, 3)
    assert idx.shape == (3, 3)
    assert np.array_equal(idx[:, 0], np.arange(3))


def test_fake_retriever_contract() -> None:
    retriever = FakeRetriever()
    pool = retriever.retrieve("Vitamin D reduces fracture risk.", k1=3, cap=10)
    assert isinstance(pool, CandidatePool)
    assert len(pool.candidates) == 6
    assert [c.hop for c in pool.candidates] == [1, 1, 1, 2, 2, 2]
    assert all(isinstance(c, Candidate) for c in pool.candidates)


def test_fake_classifier_contract() -> None:
    clf = FakeClassifier()
    probs = clf.score_pairs(
        claim="Biomaterials induce osteogenesis.",
        abstracts=[
            "Controlled trials confirm and support osteogenesis induction.",
            "Results refute and fail to show any inductive effect.",
            "General methods overview of laboratory microscopy.",
        ],
        profile="laptop",
    )
    assert probs.shape == (3, len(LABELS))
    assert probs.dtype == np.float32
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)
    assert probs[0, 0] > probs[0, 1]  # SUPPORT > REFUTE
    assert probs[1, 1] > probs[1, 0]  # REFUTE > SUPPORT
    assert probs[2, 2] > probs[2, 0]  # NOINFO > SUPPORT
