# ClaimGraph-GPU

Cross-Paper Scientific Claim Verification Engine on SciFact (`allenai/scifact`).

## Phase 1 Results (Laptop Profile — Provisional CPU Baseline)

### What Works
- **Data & Leakage Guard**: `allenai/scifact` loader (`5,183` corpus docs, `809` train claims, `300` dev claims) with `assert_train_only()` guard and unit tests.
- **Profiled Embedding & Metadata Guard**: `Embedder` (`BAAI/bge-small-en-v1.5` 384-dim on `laptop`, `BAAI/bge-base-en-v1.5` 768-dim FP16 on `gpu`) with CLS pooling, L2 normalization, length-sorted batching, and `.meta.json` mismatch protection.
- **Vector Search & Demo**: `VectorIndex` (`faiss_gpu` -> `faiss_cpu` -> `torch` exact IP fallback) and `src.demo` top-3 claim search CLI.
- **Metrics & Benchmark Harness**: `CudaTimer`, `NvmlSampler`, `save_json()`, `retrieval_eval`, and `embed_bench` (`A1` CPU + `A2–A4` GPU, skipping cleanly with `SKIPPED: no CUDA` when CUDA is unavailable).

### Provisional Retrieval Metrics (`results/laptop/retrieval_metrics.json`)
Evaluated on all **5,183** corpus abstracts (`BAAI/bge-small-en-v1.5`, `torch` backend, **188** dev claims with gold evidence; **112** no-evidence dev claims excluded):

| Metric | Value |
| --- | --- |
| Recall@1 | **78.19%** (`0.7819`) |
| Recall@3 | **87.23%** (`0.8723`) |
| Recall@5 | **91.49%** (`0.9149`) |
| Recall@10 | **95.21%** (`0.9521`) |
| MRR | **0.8377** |

### Benchmark A: CPU vs GPU Embedding (`BAAI/bge-small-en-v1.5`, `n=200`, `max_length=256`)

| Config | Device | Dtype | Batch | Abstracts | Time (s) | Extrapolated 5,183 (s) | Throughput (abs/s) | Peak VRAM | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A1 | CPU (Laptop `AMD64`, 12 cores) | float32 | 32 | 200 (subset) | `11.16 s` | `289.26 s` (`extrapolated`) | `17.92 abs/s` | `0.0 GB` | Measured (`results/laptop/embedding_bench.json`) |
| A2 | GPU (**Kaggle T4**, CUDA 13.0) | float32 | 64 | 200 (subset) | `0.828 s` (`±0.002`) | `21.47 s` (`extrapolated`) | `241.41 abs/s` | `0.445 GB` | Measured (Kaggle T4, 3 timed runs) |
| A3 | GPU (**Kaggle T4**, CUDA 13.0) | float16 | 128 | 200 (subset) | `0.282 s` (`±0.001`) | `7.30 s` (`extrapolated`) | `709.73 abs/s` | `0.365 GB` | Measured (Kaggle T4, 3 timed runs) |

- **Speedup (CPU A1 vs Kaggle T4 FP16 A3)**: **39.6x** (`39.61x`)
- **Speedup (Kaggle T4 FP32 A2 vs FP16 A3)**: **2.94x** (`2.94x`)
- **A4 Batch Sweep (Kaggle T4 FP16, `bs=16..256`)**: Peak throughput **`733.37 abs/s`** at **`batch_size=64`** (`0.273 s`, `0.229 GB` peak VRAM). *(Final college lab `gpu` profile runs with `BAAI/bge-base-en-v1.5` on all 5,183 abstracts remain pending.)*

### How to Run (Windows PowerShell)

```powershell
.\.venv\Scripts\Activate.ps1

# 1. Run full test suite
python -m pytest -q

# 2. Embed full corpus (laptop profile, ~5 min)
python -m src.embed.embedder --profile laptop --out data/processed/laptop/corpus_emb.npy

# 3. Evaluate dev retrieval (Recall@1/3/5/10, MRR)
python -m src.bench.retrieval_eval --profile laptop

# 4. Interactive search demo
python -m src.demo --profile laptop --subset 500 --from-dev 0

# 5. CPU embedding benchmark (subset 200)
python -m src.bench.embed_bench --only cpu --subset 200 --profile laptop
```

### Next Phases
- **Phase 2**: Knowledge graph (`build_graph.py` + `tau` calibration from similarity histogram), 2-hop graph retrieval (`retrieve.py`), hop-2 uplift eval (`hop_uplift.py`), and classifier pair builder (`build_pairs.py`).
- **Phase 3**: LoRA fine-tuning on `microsoft/deberta-v3-small` with TensorBoard logging (64-pair CPU dry run on laptop, full training on GPU).
- **Phase 4**: Weighted evidence aggregator, `MockLLM` + `HFLLM` (`Qwen2.5-0.5B-Instruct` on CPU / `Qwen2.5-3B-Instruct` FP16 vs NF4 on GPU), end-to-end `pipeline.verify()`, and 5-tab Streamlit UI.
- **Phase 5**: `scripts/lab_session.sh` single-pass GPU verification, `eval_e2e.py` ablation (`V0–V3`), and `llm_quant_bench.py`.

## Repository Structure

```text
claimgraph-gpu/
├── README.md
├── requirements.txt
├── Makefile
├── configs/default.yaml
├── data/{raw,processed}/
├── src/
│   ├── common/{gpu_metrics.py, seed.py, schemas.py}
│   ├── data/load_scifact.py
│   ├── embed/{embedder.py, index.py}
│   └── bench/{embed_bench.py, retrieval_eval.py}
├── results/
├── runs/
├── logs/
└── tests/{test_no_leakage.py, test_smoke.py, test_index_backends.py}
```

## Setup

### Local Laptop (CPU-only)

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pytest -v
```

### Lab Ubuntu GPU Machine

```bash
nvidia-smi
git clone https://github.com/manyaananth/Cross-Paper-Scientific-Claim-Verification-Engine.git
cd Cross-Paper-Scientific-Claim-Verification-Engine
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
pip install -r requirements-gpu.txt

# Phase 1 GPU runs:
python -m src.embed.embedder --profile gpu --out data/processed/gpu/corpus_emb.npy
python -m src.bench.embed_bench --only gpu --profile gpu
python -m src.bench.embed_bench --only cpu --profile gpu
python -m src.bench.retrieval_eval --profile gpu
```
