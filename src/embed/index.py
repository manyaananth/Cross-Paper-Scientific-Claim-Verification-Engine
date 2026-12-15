"""Exact inner-product VectorIndex with FAISS-GPU, FAISS-CPU, and PyTorch backends."""

from __future__ import annotations

import logging
from typing import Protocol

import numpy as np
import torch

logger = logging.getLogger(__name__)


def _try_import_faiss():
    try:
        import faiss  # type: ignore

        return faiss
    except ImportError:
        return None


def available_backends() -> list[str]:
    """Return index backends usable on the current machine in priority order."""
    backends: list[str] = []
    faiss = _try_import_faiss()
    if faiss is not None:
        try:
            if torch.cuda.is_available() and hasattr(faiss, "get_num_gpus") and faiss.get_num_gpus() > 0:
                backends.append("faiss_gpu")
        except Exception:
            pass
        backends.append("faiss_cpu")
    backends.append("torch")
    return backends


class _Backend(Protocol):
    backend_name: str
    ntotal: int

    def search(self, query_emb: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        ...


class FaissCpuIndex:
    """Exact inner-product search via faiss.IndexFlatIP on CPU."""

    backend_name = "faiss_cpu"

    def __init__(self, emb: np.ndarray) -> None:
        faiss = _try_import_faiss()
        if faiss is None:
            raise RuntimeError("faiss is not installed.")
        vectors = np.ascontiguousarray(emb, dtype=np.float32)
        self.ntotal, dim = vectors.shape
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(vectors)

    def search(self, query_emb: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        q = np.ascontiguousarray(query_emb, dtype=np.float32)
        scores, idx = self.index.search(q, k)
        return scores.astype(np.float32, copy=False), idx.astype(np.int64, copy=False)


class FaissGpuIndex:
    """Exact inner-product search via faiss.IndexFlatIP on GPU."""

    backend_name = "faiss_gpu"

    def __init__(self, emb: np.ndarray, device_id: int = 0) -> None:
        faiss = _try_import_faiss()
        if faiss is None:
            raise RuntimeError("faiss is not installed.")
        if not torch.cuda.is_available() or not hasattr(faiss, "get_num_gpus") or faiss.get_num_gpus() <= 0:
            raise RuntimeError("FAISS GPU is not available on this host.")
        vectors = np.ascontiguousarray(emb, dtype=np.float32)
        self.ntotal, dim = vectors.shape
        cpu_index = faiss.IndexFlatIP(dim)
        self._res = faiss.StandardGpuResources()
        self.index = faiss.index_cpu_to_gpu(self._res, device_id, cpu_index)
        self.index.add(vectors)

    def search(self, query_emb: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        q = np.ascontiguousarray(query_emb, dtype=np.float32)
        scores, idx = self.index.search(q, k)
        return scores.astype(np.float32, copy=False), idx.astype(np.int64, copy=False)


class TorchIndex:
    """Exact inner-product search via q @ E.T and torch.topk (CUDA if available, else CPU)."""

    backend_name = "torch"

    def __init__(self, emb: np.ndarray, device: str | None = None) -> None:
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        vectors = np.ascontiguousarray(emb, dtype=np.float32)
        self.ntotal = vectors.shape[0]
        self._emb_t = torch.from_numpy(vectors).to(self.device).T.contiguous()

    def search(self, query_emb: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        q_arr = np.ascontiguousarray(query_emb, dtype=np.float32)
        q_t = torch.from_numpy(q_arr).to(self.device)
        with torch.inference_mode():
            sims = q_t @ self._emb_t
            top_scores, top_idx = torch.topk(sims, k=k, dim=-1, largest=True, sorted=True)
        return (
            top_scores.cpu().numpy().astype(np.float32, copy=False),
            top_idx.cpu().numpy().astype(np.int64, copy=False),
        )


class VectorIndex:
    """Unified exact inner-product search interface across FAISS-GPU, FAISS-CPU, and PyTorch."""

    def __init__(self, impl: _Backend) -> None:
        self._impl = impl
        self.backend_name: str = impl.backend_name
        self.ntotal: int = impl.ntotal

    @classmethod
    def build(cls, emb: np.ndarray, backend: str = "auto") -> VectorIndex:
        """Build a VectorIndex using the requested backend or highest-priority available one."""
        if emb.ndim != 2:
            raise ValueError(f"Expected 2D embedding matrix, got shape {emb.shape}")

        if backend == "auto":
            chosen = available_backends()[0]
        else:
            chosen = backend

        impl: _Backend
        if chosen == "faiss_gpu":
            impl = FaissGpuIndex(emb)
        elif chosen == "faiss_cpu":
            impl = FaissCpuIndex(emb)
        elif chosen == "torch":
            impl = TorchIndex(emb)
        else:
            raise ValueError(f"Unknown index backend: {backend!r}")

        logger.info("VectorIndex initialized with backend=%s (ntotal=%d)", chosen, impl.ntotal)
        return cls(impl)

    def search(self, query_emb: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Search top-k exact inner-product neighbors, returning (scores, indices)."""
        if k <= 0:
            raise ValueError(f"k must be positive, got {k}")
        q = np.asarray(query_emb, dtype=np.float32)
        squeeze_1d = q.ndim == 1
        if squeeze_1d:
            q = q[None, :]
        if q.ndim != 2:
            raise ValueError(f"Expected 1D or 2D query_emb, got shape {q.shape}")

        k_eff = min(k, self.ntotal)
        scores, idx = self._impl.search(q, k_eff)
        if squeeze_1d:
            return scores[0], idx[0]
        return scores, idx
