"""Shared data schemas and config re-export."""

from __future__ import annotations

from typing import Any, Literal, TypedDict

from pydantic import BaseModel, Field

from src.common.config import load_config

__all__ = [
    "Candidate",
    "CandidatePool",
    "ClaimLabel",
    "ClaimRecord",
    "CorpusDoc",
    "GoldEvidence",
    "load_config",
]


ClaimLabel = Literal["SUPPORT", "REFUTE", "NOINFO"]


class CorpusDoc(TypedDict):
    """Normalized SciFact corpus document."""

    doc_id: int
    title: str
    text: str


class GoldEvidence(TypedDict):
    """Gold supporting/refuting evidence entry for a claim."""

    doc_id: int
    label: ClaimLabel


class ClaimRecord(TypedDict):
    """Normalized SciFact claim record."""

    id: int
    claim: str
    gold: list[GoldEvidence]


class Candidate(BaseModel):
    """Retrieved evidence candidate from hop-1 vector search or hop-2 graph expansion."""

    doc_id: int
    title: str
    abstract: str
    hop: int = Field(..., ge=1, le=2)
    retrieval_score: float
    path: list[str]
    via: str
    related_claims: list[dict[str, Any]] = Field(default_factory=list)


class CandidatePool(BaseModel):
    """Deduplicated, capped candidate pool returned by 2-hop retrieval."""

    claim: str
    candidates: list[Candidate]
