# ClaimGraph-GPU Shared Contracts

All teammates code against these exact types, label ordering, function signatures, and artifact paths.
Never change a shared schema or signature without a dedicated PR reviewed by S1.

## 1. Probability & Label Ordering

```python
LABELS = ["SUPPORT", "REFUTE", "NOINFO"]  # index 0=SUPPORT, 1=REFUTE, 2=NOINFO
```

Every classifier probability array (`[n, 3]`) and stub follows `LABELS` order, with rows summing to `1.0`.

## 2. Pydantic / TypedDict Models (`src/common/schemas.py`)

- `Candidate`: `{doc_id: int, title: str, abstract: str, hop: int (1|2), retrieval_score: float, path: list[str], via: str, related_claims: list[dict]}`
  - `via` values: `"vector" | "similar_to" | "claim_supports" | "claim_refutes"`
- `CandidatePool`: `{claim: str, candidates: list[Candidate]}` (max 10, hop-1 first)
- `CitationItem`: `{doc_id: int, hop_distance: int (1|2), stance: str, stance_prob: float}`
- `AggregateResult`: `{prior_verdict, confidence_score (0..100), support_mass, refute_mass, noinfo_mass, citation_trail}`
- `Verdict`: `{claim: str, verdict: "SUPPORTED" | "REFUTED" | "PARTIALLY_SUPPORTED" | "NOT_ENOUGH_INFO", confidence_score: int (0..100), reasoning_summary: str, citation_trail: list[CitationItem], fallback: bool = False, timings_ms: dict[str, float]}`

## 3. Module Interfaces

| Owner | Module / Component | Signature |
| --- | --- | --- |
| **S1** | Loader (`src/data/load_scifact.py`) | `load_corpus() -> list[dict]` (`doc_id, title, text`); `load_claims(split) -> list[dict]` (`id, claim, gold`) |
| **S1** | Pipeline (`src/pipeline.py`) | `verify(claim: str) -> Verdict` |
| **S2** | Embedder (`src/embed/embedder.py`) | `Embedder(model_id, device, dtype, ...).embed(texts, batch_size=16, max_length=256, is_query=False) -> np.ndarray` (`float32 [n, dim]`, L2-normalized) |
| **S2** | Index (`src/embed/index.py`) | `VectorIndex.build(embeddings, backend="auto").search(q, k) -> (scores, indices)` |
| **S3** | Retrieval (`src/graph/retrieve.py`) | `retrieve(claim_text, k1=3, cap=10, exclude_claim_id=None) -> CandidatePool` |
| **S4** | Classifier (`src/classify/infer.py`) | `score_pairs(claim, abstracts, profile="laptop") -> np.ndarray` (`[n, 3]` in `LABELS` order, rows sum to 1) |
| **S5** | Aggregator (`src/verdict/aggregate.py`) | `aggregate(pool, probs) -> AggregateResult` |
| **S5** | Verdict (`src/verdict/llm.py`) | `generate_verdict(pool, probs, agg, llm) -> Verdict` |

## 4. Artifact Paths

All profile-dependent artifacts live under `{profile}` (`laptop` or `gpu`) and never mix:

- Embeddings: `data/processed/{profile}/corpus_emb.npy`, `data/processed/{profile}/corpus_emb.meta.json`, `data/processed/{profile}/corpus_ids.json`
- Knowledge Graph: `data/processed/{profile}/graph.pkl`
- Classifier Pairs: `data/processed/{profile}/pairs_train.parquet`, `data/processed/{profile}/pairs_val.parquet`
- LoRA Adapter: `checkpoints/deberta_lora/`
- Benchmark & Eval JSONs: `results/{profile}/*.json`
