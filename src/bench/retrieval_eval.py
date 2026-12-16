"""Retrieval evaluation on SciFact dev claims (Recall@1/3/5/10, MRR, and failure inspection)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from src.common.config import load_config
from src.common.gpu_metrics import save_json
from src.common.seed import set_seed
from src.data.load_scifact import load_claims, load_corpus
from src.embed.embedder import Embedder, load_embeddings_with_meta
from src.embed.index import VectorIndex


def compute_retrieval_metrics(
    retrieved_doc_ids: Sequence[Sequence[int]],
    gold_doc_ids_list: Sequence[set[int]],
    ks: tuple[int, ...] = (1, 3, 5, 10),
) -> dict[str, float]:
    """Compute Recall@k (hit if any gold doc_id is in top-k) and MRR across evaluated claims."""
    n = len(gold_doc_ids_list)
    if n == 0:
        raise ValueError("No claims with evidence to evaluate.")
    if len(retrieved_doc_ids) != n:
        raise ValueError(
            f"Length mismatch: retrieved={len(retrieved_doc_ids)} vs gold={n}"
        )

    hits = {k: 0 for k in ks}
    rr_sum = 0.0

    for preds, gold_set in zip(retrieved_doc_ids, gold_doc_ids_list):
        for k in ks:
            if any(doc_id in gold_set for doc_id in preds[:k]):
                hits[k] += 1

        rr = 0.0
        for rank, doc_id in enumerate(preds[:10], start=1):
            if doc_id in gold_set:
                rr = 1.0 / rank
                break
        rr_sum += rr

    metrics: dict[str, float] = {f"recall@{k}": hits[k] / n for k in ks}
    metrics["mrr"] = rr_sum / n
    return metrics


def evaluate_retrieval(
    cfg_path: str | Path = "configs/default.yaml",
    profile: str | None = None,
    corpus_emb_path: str | Path | None = None,
    corpus_ids_path: str | Path | None = None,
    out_path: str | Path | None = None,
    backend: str | None = None,
    device: str = "auto",
    dtype: str | None = None,
    batch_size: int | None = None,
) -> dict[str, Any]:
    """Evaluate dense retrieval on dev claims that have gold evidence and save metrics JSON."""
    cfg = load_config(cfg_path, profile=profile)
    set_seed(int(cfg.get("seed", 42)))

    emb_cfg = cfg["embedding"]
    paths_cfg = cfg["paths"]
    index_cfg = cfg["index"]

    emb_file = Path(corpus_emb_path or paths_cfg["corpus_emb"])
    ids_file = Path(corpus_ids_path or paths_cfg["corpus_ids"])
    resolved_out = Path(out_path or paths_cfg["retrieval_metrics"])

    corpus_emb, _ = load_embeddings_with_meta(
        emb_file,
        expected_model_id=emb_cfg["model_id"],
    )
    corpus_ids: list[int] = json.loads(ids_file.read_text(encoding="utf-8"))
    if len(corpus_ids) != len(corpus_emb):
        raise ValueError(
            f"Mismatch between corpus_ids ({len(corpus_ids)}) and corpus_emb ({len(corpus_emb)})."
        )

    corpus_docs = load_corpus()
    title_by_id = {int(d["doc_id"]): d["title"] for d in corpus_docs}

    dev_claims = load_claims("dev")
    eval_claims = [c for c in dev_claims if c["gold"]]
    n_excluded = len(dev_claims) - len(eval_claims)

    embedder = Embedder(
        model_id=emb_cfg["model_id"],
        device=device,
        dtype=dtype or emb_cfg["dtype"],
        query_prefix=emb_cfg["query_prefix"],
    )
    claim_texts = [c["claim"] for c in eval_claims]
    query_emb = embedder.embed(
        claim_texts,
        batch_size=batch_size or int(emb_cfg["batch_size"]),
        max_length=int(emb_cfg["max_length"]),
        is_query=True,
    )

    top_k = max(10, int(index_cfg.get("top_k", 10)))
    index = VectorIndex.build(corpus_emb, backend=backend or index_cfg["backend"])
    _, row_indices = index.search(query_emb, k=top_k)

    retrieved_doc_ids = [
        [int(corpus_ids[int(row_idx)]) for row_idx in row]
        for row in row_indices
    ]
    gold_doc_ids_list = [
        {int(g["doc_id"]) for g in c["gold"]}
        for c in eval_claims
    ]

    metrics = compute_retrieval_metrics(retrieved_doc_ids, gold_doc_ids_list)
    result = {
        **metrics,
        "profile": cfg["profile"],
        "n_claims_evaluated": len(eval_claims),
        "n_excluded_no_evidence": n_excluded,
        "backend": index.backend_name,
        "model_id": emb_cfg["model_id"],
    }

    save_json(resolved_out, result)

    print(
        f"Evaluated {len(eval_claims)} dev claims (excluded {n_excluded} with no evidence) "
        f"using backend={index.backend_name}"
    )
    print(
        f"Recall@1={metrics['recall@1']:.4f}  Recall@3={metrics['recall@3']:.4f}  "
        f"Recall@5={metrics['recall@5']:.4f}  Recall@10={metrics['recall@10']:.4f}  "
        f"MRR={metrics['mrr']:.4f}"
    )

    # Print up to 5 failure cases (where no gold document appeared in top-10)
    failures = [
        (claim, gold_ids, preds)
        for claim, gold_ids, preds in zip(eval_claims, gold_doc_ids_list, retrieved_doc_ids)
        if not any(d in gold_ids for d in preds[:10])
    ]
    print(f"\nTop-10 misses: {len(failures)} / {len(eval_claims)}. Showing up to 5 failure cases:")
    for i, (claim, gold_ids, preds) in enumerate(failures[:5], start=1):
        gold_titles = [title_by_id.get(did, str(did)) for did in sorted(gold_ids)]
        top3_titles = [title_by_id.get(did, str(did)) for did in preds[:3]]
        print(f"[{i}] Claim: {claim['claim']}")
        print(f"    Gold titles: {gold_titles}")
        print(f"    Top-3 retrieved: {top3_titles}")

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate dense retrieval on SciFact dev claims.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--profile", default=None)
    parser.add_argument("--corpus-emb", default=None)
    parser.add_argument("--corpus-ids", default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--backend", default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    args = parser.parse_args()

    evaluate_retrieval(
        cfg_path=args.config,
        profile=args.profile,
        corpus_emb_path=args.corpus_emb,
        corpus_ids_path=args.corpus_ids,
        out_path=args.out,
        backend=args.backend,
        device=args.device,
        dtype=args.dtype,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
