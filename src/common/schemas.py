"""Shared data schemas and YAML config loader."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, TypedDict

import yaml


def load_config(path: str | Path = "configs/default.yaml") -> dict[str, Any]:
    """Load the project YAML configuration file."""
    with Path(path).open("r", encoding="utf-8") as f:
        return dict(yaml.safe_load(f))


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
