"""Smoke test: embed 8 real SciFact abstracts with laptop profile, verify .meta.json + mismatch guard."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.common.config import load_config
from src.common.seed import set_seed
from src.data.load_scifact import load_corpus
from src.embed.embedder import Embedder, embed_corpus_to_disk, load_embeddings_with_meta
from src.embed.index import VectorIndex


def test_smoke_embed_and_self_retrieve_laptop(tmp_path: Path) -> None:
    cfg = load_config(profile="laptop")
    set_seed(int(cfg.get("seed", 42)))
    emb_cfg = cfg["embedding"]

    docs = load_corpus()[:8]
    embedder = Embedder(
        model_id=emb_cfg["model_id"],
        device="auto",
        dtype=emb_cfg["dtype"],
        query_prefix=emb_cfg["query_prefix"],
    )

    out_emb = tmp_path / "corpus_emb.npy"
    out_ids = tmp_path / "corpus_ids.json"
    emb, doc_ids = embed_corpus_to_disk(
        corpus=docs,
        out_path=out_emb,
        ids_path=out_ids,
        embedder=embedder,
        batch_size=4,
        max_length=int(emb_cfg["max_length"]),
        cfg=cfg,
        show_progress=False,
    )

    assert emb.shape == (8, 384)
    assert emb.dtype == np.float32
    assert len(doc_ids) == 8
    norms = np.linalg.norm(emb, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-3)

    # Sidecar metadata loads cleanly for matching model_id
    loaded_emb, meta = load_embeddings_with_meta(
        out_emb,
        expected_model_id=emb_cfg["model_id"],
        expected_dim=384,
    )
    assert meta["model_id"] == "BAAI/bge-small-en-v1.5"
    assert meta["dim"] == 384
    assert np.allclose(loaded_emb, emb)

    # Mismatch guard refuses to mix 384-dim laptop embeddings with gpu (bge-base) profile
    gpu_cfg = load_config(profile="gpu")
    with pytest.raises(ValueError, match="Embedding model mismatch"):
        load_embeddings_with_meta(
            out_emb,
            expected_model_id=gpu_cfg["embedding"]["model_id"],
        )

    index = VectorIndex.build(emb, backend=cfg["index"]["backend"])
    scores, idx = index.search(emb, k=1)
    assert idx.shape == (8, 1)
    assert np.array_equal(idx[:, 0], np.arange(8))
    assert np.allclose(scores[:, 0], 1.0, atol=1e-3)


def test_length_sorted_batching_preserves_order() -> None:
    cfg = load_config(profile="laptop")
    emb_cfg = cfg["embedding"]
    embedder = Embedder(
        model_id=emb_cfg["model_id"],
        device="auto",
        dtype=emb_cfg["dtype"],
        query_prefix=emb_cfg["query_prefix"],
    )

    texts = [
        "Short text.",
        "A somewhat longer scientific sentence discussing cellular signaling and proliferation.",
        "Medium length biomedical claim.",
        "Very long abstract passage " + "word " * 40 + "end.",
        "Tiny.",
    ]
    perm = [3, 0, 4, 1, 2]
    permuted_texts = [texts[i] for i in perm]

    emb_orig = embedder.embed(texts, batch_size=2, max_length=128, is_query=False, show_progress=False)
    emb_perm = embedder.embed(permuted_texts, batch_size=2, max_length=128, is_query=False, show_progress=False)

    assert np.allclose(emb_orig[perm], emb_perm, atol=1e-5)
