"""Data-leakage guards ensuring dev/test claims are never used for training or graph construction."""

from __future__ import annotations

from functools import lru_cache
from typing import Iterable

from src.data.load_scifact import load_claims


@lru_cache(maxsize=1)
def _dev_claim_ids() -> frozenset[int]:
    return frozenset(c["id"] for c in load_claims("dev"))


def assert_train_only(ids: Iterable[int], dev_ids: Iterable[int] | None = None) -> None:
    """Raise ValueError if any claim ID belongs to the SciFact dev split."""
    forbidden = frozenset(dev_ids) if dev_ids is not None else _dev_claim_ids()
    overlap = sorted(set(int(cid) for cid in ids) & forbidden)
    if overlap:
        raise ValueError(
            f"Data leakage detected: dev claim IDs passed into train-only pipeline: {overlap[:10]}"
        )
