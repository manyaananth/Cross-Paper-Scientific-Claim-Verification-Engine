"""Device selection helper ensuring CPU-safe execution without unconditional .cuda() calls."""

from __future__ import annotations

import torch


def get_device(prefer: str = "auto") -> torch.device:
    """Return 'cuda' when available (or requested and available), else 'cpu'."""
    if prefer == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if prefer.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested, but torch.cuda.is_available() is False.")
    return torch.device(prefer)
