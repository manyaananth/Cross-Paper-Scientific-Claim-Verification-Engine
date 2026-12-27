"""Shared data schemas, label ordering, and config re-export."""

from __future__ import annotations

from typing import Any, Literal, TypedDict

from pydantic import BaseModel, Field

from src.common.config import load_config

LABELS: list[str] = ["SUPPORT", "REFUTE", "NOINFO"]

__all__ = [
    "AggregateResult",
    "Candidate",
    "CandidatePool",
    "CitationItem",
    "ClaimLabel",
    "ClaimRecord",
    "CorpusDoc",
    "GoldEvidence",
    "LABELS",
    "Verdict",
    "VerdictLabel",
    "load_config",
]


ClaimLabel = Literal["SUPPORT", "REFUTE", "NOINFO"]
VerdictLabel = Literal["SUPPORTED", "REFUTED", "PARTIALLY_SUPPORTED", "NOT_ENOUGH_INFO"]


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
    candidates: list[Candidate] = Field(..., max_length=10)


class CitationItem(BaseModel):
    """Single cited paper entry inside a final claim verdict."""

    doc_id: int
    hop_distance: int = Field(..., ge=1, le=2)
    stance: str
    stance_prob: float = Field(..., ge=0.0, le=1.0)


class AggregateResult(BaseModel):
    """Deterministic weighted aggregation output handed from aggregator to LLM verdict generator."""

    prior_verdict: VerdictLabel
    confidence_score: int = Field(..., ge=0, le=100)
    support_mass: float = Field(..., ge=0.0, le=1.0)
    refute_mass: float = Field(..., ge=0.0, le=1.0)
    noinfo_mass: float = Field(..., ge=0.0, le=1.0)
    citation_trail: list[CitationItem] = Field(default_factory=list)


class Verdict(BaseModel):
    """Final structured claim verification verdict returned by pipeline.verify()."""

    claim: str
    verdict: VerdictLabel
    confidence_score: int = Field(..., ge=0, le=100)
    reasoning_summary: str
    citation_trail: list[CitationItem] = Field(default_factory=list)
    fallback: bool = False
    timings_ms: dict[str, float] = Field(default_factory=dict)
