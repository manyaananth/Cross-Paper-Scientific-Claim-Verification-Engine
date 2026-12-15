# ClaimGraph-GPU Workspace Rules

PROJECT: ClaimGraph-GPU. Claim-centric scientific RAG on the SciFact dataset.

## HARD RULES
- Open-source models only. No OpenAI/Anthropic/other paid API calls anywhere.
- Dataset: `allenai/scifact`. Corpus 5,183 abstracts; `claims_train` 809; `claims_dev` 300.
  Never use `claims_dev` for training, graph edges, or threshold tuning. Never use the hidden test split.
- Embeddings: `BAAI/bge-base-en-v1.5`, FP16 on CUDA, CLS pooling, L2-normalized.
  Claims get the query prefix; documents do not.
- Vector index: FAISS-GPU if importable, else torch matmul + topk, behind one `VectorIndex` interface.
- Every GPU measurement uses CUDA events + `torch.cuda.synchronize()`, 1 warm-up, >=3 timed runs,
  and saves `hardware_info()` and git hash into the result JSON.
- Code must run on a CPU-only laptop for tests (no unconditional `.cuda()` calls).
- Keep all settings in `configs/default.yaml`. Seed 42 everywhere.
- Do not add features outside the current day's scope. Do not install extra frameworks.
- After each task: run the relevant tests, show the output, then commit with a clear message.
