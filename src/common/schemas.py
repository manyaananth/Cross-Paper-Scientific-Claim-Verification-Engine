"""Shared data schemas and config re-export."""

from __future__ import annotations

from typing import Literal, TypedDict

from src.common.config import load_config

__all__ = ["ClaimLabel", "ClaimRecord", "CorpusDoc", "GoldEvidence", "load_config"]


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
