"""Shared data schemas for corpus documents, claims, and benchmark outputs."""

from __future__ import annotations

from typing import Literal, TypedDict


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
