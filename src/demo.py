"""CLI search demo: embed a SciFact dev claim or custom claim and display top-3 passages."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from src.common.config import load_config
from src.common.gpu_metrics import CudaTimer
from src.common.schemas import CorpusDoc
from src.common.seed import set_seed
from src.data.load_scifact import load_claims, load_corpus
from src.embed.embedder import Embedder, embed_corpus_to_disk, load_embeddings_with_meta
from src.embed.index import VectorIndex


def _extract_abstract_preview(doc: CorpusDoc, limit: int = 200) -> str:
    """Return the first `limit` characters of the abstract (excluding duplicated title prefix)."""
    title = doc["title"].strip()
    text = doc["text"].strip()
    prefix = f"{title}."
    if text.startswith(prefix):
        body = text[len(prefix) :].strip()
    else:
        body = text
    return body[:limit] + ("..." if len(body) > limit else "")


def _load_or_build_corpus_embeddings(
    corpus: list[CorpusDoc],
    cfg: dict[str, Any],
    embedder: Embedder,
    subset: int | None,
) -> tuple[np.ndarray, list[int]]:
    """Load cached profile embeddings (slicing if full exists), or compute & cache."""
    paths_cfg = cfg["paths"]
    emb_cfg = cfg["embedding"]
    full_emb_path = Path(paths_cfg["corpus_emb"])
    full_ids_path = Path(paths_cfg["corpus_ids"])

    # Prefer full cached embeddings if available and large enough for the requested subset.
    if full_emb_path.exists() and full_ids_path.exists():
        try:
            full_emb, _ = load_embeddings_with_meta(
                full_emb_path, expected_model_id=emb_cfg["model_id"]
            )
            full_ids: list[int] = json.loads(full_ids_path.read_text(encoding="utf-8"))
            if len(full_emb) >= len(corpus) and len(full_ids) >= len(corpus):
                return full_emb[: len(corpus)], [int(x) for x in full_ids[: len(corpus)]]
        except FileNotFoundError:
            pass

    if subset is not None:
        sub_emb_path = full_emb_path.with_name(f"corpus_emb_sub{subset}.npy")
        sub_ids_path = full_ids_path.with_name(f"corpus_ids_sub{subset}.json")
        if sub_emb_path.exists() and sub_ids_path.exists():
            sub_emb, _ = load_embeddings_with_meta(
                sub_emb_path, expected_model_id=emb_cfg["model_id"]
            )
            sub_ids: list[int] = json.loads(sub_ids_path.read_text(encoding="utf-8"))
            if len(sub_emb) == len(corpus) and len(sub_ids) == len(corpus):
                return sub_emb, [int(x) for x in sub_ids]

        return embed_corpus_to_disk(
            corpus=corpus,
            out_path=sub_emb_path,
            ids_path=sub_ids_path,
            embedder=embedder,
            batch_size=int(emb_cfg["batch_size"]),
            max_length=int(emb_cfg["max_length"]),
            cfg=cfg,
            show_progress=False,
        )

    return embed_corpus_to_disk(
        corpus=corpus,
        out_path=full_emb_path,
        ids_path=full_ids_path,
        embedder=embedder,
        batch_size=int(emb_cfg["batch_size"]),
        max_length=int(emb_cfg["max_length"]),
        cfg=cfg,
    )


def run_demo(
    cfg_path: str | Path = "configs/default.yaml",
    profile: str | None = None,
    subset: int | None = None,
    from_dev: int | None = None,
    claim_text: str | None = None,
    top_k: int = 3,
    device: str = "auto",
) -> dict[str, Any]:
    """Run claim search demo and print top-k retrieved abstracts with timings."""
    if (from_dev is None) == (claim_text is None):
        raise ValueError("Provide exactly one of from_dev or claim_text.")

    cfg = load_config(cfg_path, profile=profile)
    set_seed(int(cfg.get("seed", 42)))
    emb_cfg = cfg["embedding"]

    corpus = load_corpus()
    if subset is not None:
        corpus = corpus[: int(subset)]
    doc_by_id = {int(d["doc_id"]): d for d in corpus}

    gold_doc_ids: set[int] = set()
    if from_dev is not None:
        dev_claims = load_claims("dev")
        if from_dev < 0 or from_dev >= len(dev_claims):
            raise IndexError(f"--from-dev {from_dev} out of range [0, {len(dev_claims) - 1}]")
        rec = dev_claims[from_dev]
        query = rec["claim"]
        gold_doc_ids = {int(g["doc_id"]) for g in rec["gold"]}
    else:
        query = str(claim_text).strip()
        if not query:
            raise ValueError("Claim text must not be empty.")

    embedder = Embedder(
        model_id=emb_cfg["model_id"],
        device=device,
        dtype=emb_cfg["dtype"],
        query_prefix=emb_cfg["query_prefix"],
    )

    corpus_emb, corpus_ids = _load_or_build_corpus_embeddings(
        corpus=corpus,
        cfg=cfg,
        embedder=embedder,
        subset=subset,
    )

    with CudaTimer() as embed_timer:
        query_emb = embedder.embed(
            [query],
            batch_size=1,
            max_length=int(emb_cfg["max_length"]),
            is_query=True,
            show_progress=False,
        )

    index = VectorIndex.build(corpus_emb, backend=cfg["index"]["backend"])
    with CudaTimer() as search_timer:
        scores, row_idx = index.search(query_emb, k=top_k)

    results: list[dict[str, Any]] = []
    print(f"Claim: {query}")
    if gold_doc_ids:
        in_subset = sorted(d for d in gold_doc_ids if d in doc_by_id)
        print(f"Gold doc_ids: {sorted(gold_doc_ids)} (in subset: {in_subset})")

    for rank, (r_idx, score) in enumerate(zip(row_idx[0], scores[0]), start=1):
        doc_id = int(corpus_ids[int(r_idx)])
        doc = doc_by_id[doc_id]
        is_gold = doc_id in gold_doc_ids
        gold_tag = " [GOLD]" if is_gold else ""
        preview = _extract_abstract_preview(doc, limit=200)
        print(f"\nRank {rank}{gold_tag} | doc_id={doc_id} | cosine={float(score):.4f}")
        print(f"Title: {doc['title']}")
        print(f"Abstract: {preview}")
        results.append(
            {
                "rank": rank,
                "doc_id": doc_id,
                "title": doc["title"],
                "score": float(score),
                "is_gold": is_gold,
                "preview": preview,
            }
        )

    print(
        f"\nTiming: embed={embed_timer.ms:.2f} ms | search={search_timer.ms:.2f} ms | "
        f"backend={index.backend_name} | profile={cfg['profile']}"
    )

    return {
        "claim": query,
        "results": results,
        "embed_ms": embed_timer.ms,
        "search_ms": search_timer.ms,
        "backend": index.backend_name,
        "profile": cfg["profile"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="ClaimGraph-GPU Phase 1 search demo.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--profile", default=None)
    parser.add_argument("--subset", type=int, default=None)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--device", default="auto")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--from-dev", type=int, default=None)
    group.add_argument("--claim", type=str, default=None)
    args = parser.parse_args()

    run_demo(
        cfg_path=args.config,
        profile=args.profile,
        subset=args.subset,
        from_dev=args.from_dev,
        claim_text=args.claim,
        top_k=args.top_k,
        device=args.device,
    )


if __name__ == "__main__":
    main()
