"""Deterministic lightweight stubs matching shared contracts for parallel development."""

from __future__ import annotations

import hashlib
from typing import Sequence

import numpy as np

from src.common.schemas import Candidate, CandidatePool, LABELS


class FakeEmbedder:
    """Hash-based deterministic L2-normalized embedder matching Embedder.embed()."""

    def __init__(
        self,
        model_id: str = "fake-bge-small",
        device: str = "cpu",
        dtype: str = "float32",
        max_length: int = 256,
        dim: int = 384,
        query_prefix: str = "Represent this sentence for searching relevant passages: ",
    ) -> None:
        self.model_id = model_id
        self.device = device
        self.dtype = dtype
        self.max_length = max_length
        self.dim = dim
        self.query_prefix = query_prefix

    def _vector_for_text(self, text: str) -> np.ndarray:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        seed = int.from_bytes(digest[:8], "little")
        rng = np.random.default_rng(seed)
        vec = rng.standard_normal(self.dim, dtype=np.float32)
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 0 else vec

    def embed(
        self,
        texts: Sequence[str],
        batch_size: int = 16,
        max_length: int | None = None,
        is_query: bool = False,
        show_progress: bool = False,
    ) -> np.ndarray:
        del batch_size, max_length, show_progress
        if len(texts) == 0:
            return np.zeros((0, self.dim), dtype=np.float32)
        prepared = [f"{self.query_prefix}{t}" if is_query else str(t) for t in texts]
        rows = [self._vector_for_text(t) for t in prepared]
        return np.vstack(rows).astype(np.float32, copy=False)


class FakeIndex:
    """Brute-force exact inner-product index matching VectorIndex."""

    backend_name: str = "fake"

    def __init__(self, embeddings: np.ndarray, backend: str = "fake") -> None:
        del backend
        emb = np.asarray(embeddings, dtype=np.float32)
        if emb.ndim != 2:
            raise ValueError(f"Expected 2D embeddings, got shape {emb.shape}")
        self._emb = emb
        self.ntotal = emb.shape[0]

    @classmethod
    def build(cls, embeddings: np.ndarray, backend: str = "fake") -> FakeIndex:
        return cls(embeddings=embeddings, backend=backend)

    def search(self, queries: np.ndarray, k: int = 10) -> tuple[np.ndarray, np.ndarray]:
        if k <= 0:
            raise ValueError(f"k must be positive, got {k}")
        q = np.asarray(queries, dtype=np.float32)
        squeeze_1d = q.ndim == 1
        if squeeze_1d:
            q = q[None, :]
        if q.ndim != 2:
            raise ValueError(f"Expected 1D or 2D queries, got shape {q.shape}")

        k_eff = min(k, self.ntotal)
        sims = q @ self._emb.T
        order = np.argsort(-sims, axis=1, kind="stable")[:, :k_eff]
        scores = np.take_along_axis(sims, order, axis=1).astype(np.float32, copy=False)
        indices = order.astype(np.int64, copy=False)
        if squeeze_1d:
            return scores[0], indices[0]
        return scores, indices


class FakeRetriever:
    """Deterministic stub returning a 6-paper CandidatePool (3 hop-1 + 3 hop-2)."""

    def retrieve(
        self,
        claim_text: str,
        k1: int = 3,
        cap: int = 10,
        exclude_claim_id: int | None = None,
    ) -> CandidatePool:
        del k1, exclude_claim_id
        if not str(claim_text).strip():
            raise ValueError("claim_text must not be empty.")

        candidates = [
            Candidate(
                doc_id=101,
                title="Stub Primary Evidence Study A",
                abstract=(
                    f"Experimental study investigating mechanisms relevant to: {claim_text}. "
                    "Findings demonstrate a clear positive association in controlled trials."
                ),
                hop=1,
                retrieval_score=0.91,
                path=["Q", "P101"],
                via="vector",
            ),
            Candidate(
                doc_id=102,
                title="Stub Primary Evidence Study B",
                abstract=(
                    f"Clinical cohort evaluating outcomes related to: {claim_text}. "
                    "Results report statistically significant biomarkers across patients."
                ),
                hop=1,
                retrieval_score=0.86,
                path=["Q", "P102"],
                via="vector",
            ),
            Candidate(
                doc_id=103,
                title="Stub Primary Evidence Study C",
                abstract=(
                    f"Follow-up replication assay examining: {claim_text}. "
                    "Measurements remain inconclusive across secondary endpoints."
                ),
                hop=1,
                retrieval_score=0.82,
                path=["Q", "P103"],
                via="vector",
            ),
            Candidate(
                doc_id=201,
                title="Stub Hop-2 Neighbor Study D",
                abstract=(
                    "Related molecular pathway paper linked via embedding similarity. "
                    "Supports upstream regulation observed in primary studies."
                ),
                hop=2,
                retrieval_score=0.59,
                path=["Q", "P101", "SIMILAR_TO", "P201"],
                via="similar_to",
            ),
            Candidate(
                doc_id=202,
                title="Stub Hop-2 Claim-Linked Study E",
                abstract=(
                    "Contradicting evidence paper connected through a prior training claim. "
                    "Reports no measurable difference under alternative conditions."
                ),
                hop=2,
                retrieval_score=0.54,
                path=["Q", "P102", "REFUTES", "C12", "REFUTES", "P202"],
                via="claim_refutes",
                related_claims=[
                    {
                        "claim_id": 12,
                        "claim": "Prior related scientific claim.",
                        "label": "REFUTE",
                    }
                ],
            ),
            Candidate(
                doc_id=203,
                title="Stub Hop-2 Neighbor Study F",
                abstract=(
                    "Background review paper discussing experimental methodology without "
                    "direct confirmation of the claim."
                ),
                hop=2,
                retrieval_score=0.50,
                path=["Q", "P103", "SIMILAR_TO", "P203"],
                via="similar_to",
            ),
        ]
        return CandidatePool(claim=claim_text, candidates=candidates[:cap])


class FakeClassifier:
    """Keyword-rule stub returning normalized [SUPPORT, REFUTE, NOINFO] probabilities."""

    _REFUTE_TERMS = ("refute", "contradict", "lack", "no ", "not ", "decrease", "inhibit", "fail")
    _SUPPORT_TERMS = ("support", "confirm", "increase", "induce", "show", "demonstrate", "enhance")

    def score_pairs(
        self,
        claim: str,
        abstracts: Sequence[str],
        profile: str = "laptop",
    ) -> np.ndarray:
        del profile, claim
        if len(abstracts) == 0:
            return np.zeros((0, len(LABELS)), dtype=np.float32)

        rows: list[list[float]] = []
        for abstract in abstracts:
            text = abstract.lower()
            has_refute = any(tok in text for tok in self._REFUTE_TERMS)
            has_support = any(tok in text for tok in self._SUPPORT_TERMS)

            if has_refute and not has_support:
                logits = np.array([0.15, 0.75, 0.10], dtype=np.float32)
            elif has_support and not has_refute:
                logits = np.array([0.75, 0.15, 0.10], dtype=np.float32)
            elif has_support and has_refute:
                logits = np.array([0.40, 0.45, 0.15], dtype=np.float32)
            else:
                logits = np.array([0.15, 0.15, 0.70], dtype=np.float32)

            logits = logits / logits.sum()
            rows.append(logits.tolist())

        return np.asarray(rows, dtype=np.float32)
