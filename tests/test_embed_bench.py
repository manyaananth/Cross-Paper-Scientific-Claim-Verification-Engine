"""Unit tests for Benchmark A (CPU subset execution, JSON schema, and chart generation)."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from src.bench.embed_bench import _plot_batch_sweep_chart, run_benchmark


def test_embed_bench_cpu_subset(tmp_path: Path) -> None:
    out_json = tmp_path / "embedding_bench.json"
    charts_dir = tmp_path / "charts"

    res = run_benchmark(
        cfg_path="configs/default.yaml",
        profile="laptop",
        only="cpu",
        subset=32,
        out_path=out_json,
        charts_dir=charts_dir,
    )

    assert out_json.exists()
    assert (charts_dir / "embed_speedup.png").exists()

    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert "hardware" in payload
    assert "git" in payload
    assert "timestamp" in payload

    a1 = res["configs"]["A1"]
    assert a1["device"] == "cpu"
    assert a1["dtype"] == "float32"
    assert a1["batch_size"] == 32
    assert a1["n_abstracts"] == 32
    assert a1["mean_s"] > 0.0
    assert a1["abstracts_per_sec"] > 0.0
    assert a1["extrapolated"] is True
    assert a1["extrapolated_full_s"] > a1["mean_s"]


def test_plot_batch_sweep_chart(tmp_path: Path) -> None:
    sweep = [
        {"batch_size": 16, "abstracts_per_sec": 100.0, "peak_vram_gb": 0.4},
        {"batch_size": 32, "abstracts_per_sec": 180.0, "peak_vram_gb": 0.6},
        {"batch_size": 64, "abstracts_per_sec": 240.0, "peak_vram_gb": 0.9},
    ]
    out_png = tmp_path / "embed_batch_sweep.png"
    _plot_batch_sweep_chart(sweep, out_png)
    assert out_png.exists()
    assert out_png.stat().st_size > 0


def test_embed_bench_skips_gpu_cleanly_without_cuda(tmp_path: Path, capsys) -> None:
    if torch.cuda.is_available():
        return
    out_json = tmp_path / "gpu_skip.json"
    res = run_benchmark(
        cfg_path="configs/default.yaml",
        profile="laptop",
        only="gpu",
        subset=8,
        out_path=out_json,
        charts_dir=tmp_path,
    )
    captured = capsys.readouterr().out
    assert "SKIPPED: no CUDA" in captured
    assert res["gpu_skipped"] is True
    assert res["configs"] == {}
