"""Unit tests for src/common/gpu_metrics.py (runs cleanly on CPU-only laptops and GPU machines)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from src.common.device import get_device
from src.common.gpu_metrics import (
    CudaTimer,
    NvmlSampler,
    bench,
    hardware_info,
    peak_reserved_gb,
    peak_vram_gb,
    reset_peak,
    save_json,
)


def test_cuda_timer_matmul() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    a = torch.randn(1024, 1024, device=device)
    b = torch.randn(1024, 1024, device=device)

    with CudaTimer() as timer:
        _ = a @ b

    assert timer.ms > 0.0


def test_hardware_info_keys() -> None:
    info = hardware_info()
    expected_keys = {
        "gpu_names",
        "total_vram_gb",
        "driver_version",
        "cuda_version",
        "torch_version",
        "python_version",
        "cpu_model",
        "logical_cores",
        "ram_gb",
        "os",
    }
    assert expected_keys.issubset(info.keys())
    assert info["torch_version"] == torch.__version__
    assert info["logical_cores"] >= 1


def test_nvml_sampler_graceful() -> None:
    sampler = NvmlSampler(interval_s=0.1)
    sampler.start()
    samples = sampler.stop()
    assert isinstance(samples, list)
    reset_peak()
    assert peak_vram_gb() >= 0.0
    assert peak_reserved_gb() >= 0.0


def test_save_json_roundtrip(tmp_path: Path) -> None:
    out_file = tmp_path / "nested" / "bench.json"
    payload = {
        "scalar": np.float32(1.25),
        "array": np.array([[1.0, 2.0]], dtype=np.float32),
        "tensor": torch.tensor([3, 4], dtype=torch.int64),
    }
    save_json(out_file, payload)

    loaded = json.loads(out_file.read_text(encoding="utf-8"))
    assert "hardware" in loaded
    assert "git" in loaded
    assert "timestamp" in loaded
    assert abs(loaded["result"]["scalar"] - 1.25) < 1e-5
    assert loaded["result"]["array"] == [[1.0, 2.0]]
    assert loaded["result"]["tensor"] == [3, 4]


def test_bench_helper() -> None:
    a = torch.randn(256, 256)
    b = torch.randn(256, 256)
    res = bench(lambda: a @ b, warmup=1, runs=3)
    assert res["std_ms"] >= 0.0
    assert res["mean_ms"] > 0.0
    assert len(res["runs_ms"]) == 3
    assert res["peak_vram_gb"] >= 0.0


def test_get_device_helper() -> None:
    dev = get_device()
    assert dev.type in {"cpu", "cuda"}
    assert get_device("cpu").type == "cpu"
