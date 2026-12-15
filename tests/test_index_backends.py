"""Tests verifying VectorIndex backend selection and top-k agreement."""

from __future__ import annotations

import numpy as np

from src.embed.index import TorchIndex, VectorIndex, available_backends


def _normalized_random(rng: np.random.Generator, n: int, dim: int = 768) -> np.ndarray:
    x = rng.standard_normal((n, dim), dtype=np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    return x


def _numpy_exact_top_k(emb: np.ndarray, queries: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    sims = queries @ emb.T
    idx = np.argsort(-sims, axis=1)[:, :k]
    scores = np.take_along_axis(sims, idx, axis=1)
    return scores, idx


def test_index_backends_agree_top5() -> None:
    rng = np.random.default_rng(42)
    emb = _normalized_random(rng, n=1000, dim=768)
    queries = _normalized_random(rng, n=50, dim=768)
    k = 5

    ref_scores, ref_idx = _numpy_exact_top_k(emb, queries, k=k)

    backends = available_backends()
    assert "torch" in backends

    results: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name in backends:
        index = VectorIndex.build(emb, backend=name)
        assert index.backend_name == name
        scores, idx = index.search(queries, k=k)
        assert scores.shape == (50, k)
        assert idx.shape == (50, k)
        results[name] = (scores, idx)

        # Allow tie reordering by checking score parity and set equality when no ties at boundary
        assert np.allclose(scores, ref_scores, atol=1e-4)
        for q_i in range(len(queries)):
            if ref_scores[q_i, k - 1] - (emb @ queries[q_i])[np.argsort(-(queries[q_i] @ emb.T))[k]] > 1e-5:
                assert set(idx[q_i].tolist()) == set(ref_idx[q_i].tolist())

    # Cross-check all available backends directly against each other
    if len(backends) > 1:
        base_scores, base_idx = results[backends[0]]
        for name in backends[1:]:
            other_scores, other_idx = results[name]
            assert np.allclose(base_scores, other_scores, atol=1e-4)
            for q_i in range(len(queries)):
                assert set(base_idx[q_i].tolist()) == set(other_idx[q_i].tolist())


def test_vector_index_auto_and_1d_query() -> None:
    rng = np.random.default_rng(42)
    emb = _normalized_random(rng, n=20, dim=32)
    index = VectorIndex.build(emb, backend="auto")
    assert index.backend_name == available_backends()[0]

    scores_1d, idx_1d = index.search(emb[7], k=3)
    assert scores_1d.shape == (3,)
    assert idx_1d.shape == (3,)
    assert idx_1d[0] == 7

    torch_idx = TorchIndex(emb, device="cpu")
    assert torch_idx.ntotal == 20
