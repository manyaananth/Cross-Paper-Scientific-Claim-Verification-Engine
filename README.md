# ClaimGraph-GPU

Cross-Paper Scientific Claim Verification Engine on SciFact (`allenai/scifact`).

## Day 1 Findings

*(To be updated after Benchmark A and dev retrieval evaluation on the lab GPU / Kaggle.)*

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
# Optional FAISS-GPU (fall back to torch if unavailable):
pip install faiss-gpu-cu12
```
