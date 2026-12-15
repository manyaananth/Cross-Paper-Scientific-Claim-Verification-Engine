"""Smoke test: embed 8 real SciFact abstracts with BGE and verify self-retrieval."""

from __future__ import annotations

import numpy as np

from src.common.schemas import load_config
from src.common.seed import set_seed
from src.data.load_scifact import load_corpus
from src.embed.embedder import Embedder
from src.embed.index import VectorIndex


def test_smoke_embed_and_self_retrieve() -> None:
    cfg = load_config()
    set_seed(int(cfg.get("seed", 42)))
    emb_cfg = cfg["embedding"]

    docs = load_corpus()[:8]
    texts = [d["text"] for d in docs]

    embedder = Embedder(
        model_id=emb_cfg["model_id"],
        device="auto",
        dtype=emb_cfg["dtype"],
        query_prefix=emb_cfg["query_prefix"],
    )
    emb = embedder.embed(
        texts,
        batch_size=4,
        max_length=int(emb_cfg["max_length"]),
        is_query=False,
        show_progress=False,
    )

    assert emb.shape == (8, 768)
    assert emb.dtype == np.float32
    norms = np.linalg.norm(emb, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-3)

    index = VectorIndex.build(emb, backend=cfg["index"]["backend"])
    scores, idx = index.search(emb, k=1)

    assert idx.shape == (8, 1)
    assert np.array_equal(idx[:, 0], np.arange(8))
    assert np.allclose(scores[:, 0], 1.0, atol=1e-3)
