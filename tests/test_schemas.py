"""Tests for Day 2 Candidate/CandidatePool Pydantic contracts and config sections."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from src.common.config import load_config
from src.common.schemas import Candidate, CandidatePool


def test_candidate_and_pool_contracts() -> None:
    c1 = Candidate(
        doc_id=123,
        title="Sample paper",
        abstract="Full abstract text.",
        hop=1,
        retrieval_score=0.91,
        path=["Q", "P123"],
        via="vector",
    )
    c2 = Candidate(
        doc_id=456,
        title="Neighbor paper",
        abstract="Neighbor abstract.",
        hop=2,
        retrieval_score=0.55,
        path=["Q", "P123", "SIMILAR_TO", "P456"],
        via="similar_to",
        related_claims=[{"claim_id": 1, "claim": "Test", "label": "SUPPORT"}],
    )
    pool = CandidatePool(claim="Example claim.", candidates=[c1, c2])
    assert pool.claim == "Example claim."
    assert len(pool.candidates) == 2
    assert pool.candidates[0].related_claims == []

    with pytest.raises(ValidationError):
        Candidate(
            doc_id=1,
            title="Bad",
            abstract="Bad",
            hop=3,
            retrieval_score=0.5,
            path=["Q"],
            via="vector",
        )


def test_day2_config_sections() -> None:
    cfg_lap = load_config(profile="laptop")
    assert cfg_lap["graph"]["k_neighbors"] == 5
    assert cfg_lap["graph"]["block_size"] == 1024
    assert cfg_lap["graph"]["tau"]["laptop"] == 0.80
    assert cfg_lap["graph"]["tau_active"] == 0.80
    assert cfg_lap["graph"]["hop2_decay"] == 0.7
    assert cfg_lap["graph"]["pool_cap"] == 10
    assert cfg_lap["graph"]["hop1_k"] == 3
    assert cfg_lap["pairs"]["val_fraction"] == 0.1
    assert cfg_lap["pairs"]["seed"] == 42
    assert cfg_lap["pairs"]["hard_neg_rank_range"] == [4, 10]
    assert cfg_lap["pairs"]["hard_neg_per_claim"] == 2

    cfg_gpu = load_config(profile="gpu")
    assert cfg_gpu["graph"]["tau"]["gpu"] == 0.80
    assert cfg_gpu["paths"]["graph"].endswith("gpu/graph.pkl")
