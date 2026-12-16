"""Benchmark A: CPU vs GPU embedding throughput, VRAM, speedup, and batch-size sweep."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from src.common.config import load_config
from src.common.gpu_metrics import bench, save_json
from src.common.seed import set_seed
from src.data.load_scifact import load_corpus
from src.embed.embedder import Embedder

A4_BATCH_SIZES = [16, 32, 64, 128, 256]


def _run_single_config(
    name: str,
    texts: Sequence[str],
    model_id: str,
    query_prefix: str,
    max_length: int,
    device: str,
    dtype: str,
    batch_size: int,
    warmup: int,
    runs: int,
    full_corpus_size: int,
    embedder: Embedder | None = None,
) -> tuple[dict[str, Any], Embedder]:
    """Run one benchmark configuration and return metrics dict plus (reusable) Embedder."""
    if embedder is None:
        embedder = Embedder(
            model_id=model_id,
            device=device,
            dtype=dtype,
            query_prefix=query_prefix,
        )

    use_cuda = device == "cuda"
    stats = bench(
        lambda: embedder.embed(
            texts,
            batch_size=batch_size,
            max_length=max_length,
            is_query=False,
            show_progress=False,
        ),
        warmup=warmup,
        runs=runs,
        use_cuda=use_cuda,
    )

    runs_s = [ms / 1000.0 for ms in stats["runs_ms"]]
    mean_s = stats["mean_ms"] / 1000.0
    std_s = stats["std_ms"] / 1000.0
    n_docs = len(texts)
    throughput = n_docs / mean_s if mean_s > 0 else 0.0

    entry: dict[str, Any] = {
        "config": name,
        "device": device,
        "dtype": dtype,
        "batch_size": batch_size,
        "warmup": warmup,
        "runs": runs,
        "n_abstracts": n_docs,
        "mean_s": mean_s,
        "std_s": std_s,
        "runs_s": runs_s,
        "abstracts_per_sec": throughput,
        "peak_vram_gb": float(stats["peak_vram_gb"]) if use_cuda else 0.0,
        "extrapolated": n_docs < full_corpus_size,
    }
    if entry["extrapolated"] and n_docs > 0:
        entry["extrapolated_full_s"] = mean_s * (full_corpus_size / n_docs)
    return entry, embedder


def _plot_speedup_chart(configs: dict[str, dict[str, Any]], out_path: Path) -> None:
    """Plot bar chart comparing A1 (CPU FP32), A2 (GPU FP32), and A3 (GPU FP16)."""
    keys = [k for k in ("A1", "A2", "A3") if k in configs]
    if not keys:
        return

    labels = [
        f"{k}\n({configs[k]['device'].upper()} {configs[k]['dtype'].upper()}, bs={configs[k]['batch_size']})"
        for k in keys
    ]
    times_s = [
        configs[k].get("extrapolated_full_s", configs[k]["mean_s"])
        for k in keys
    ]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    colors = ["#6c757d", "#1f77b4", "#2ca02c"][: len(keys)]
    bars = ax.bar(labels, times_s, color=colors, width=0.55)
    ax.set_ylabel("Embedding Time (seconds, lower is better)")
    ax.set_title("Benchmark A: SciFact Corpus Embedding Time (CPU vs GPU)")
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    base_s = configs["A1"].get("extrapolated_full_s", configs["A1"]["mean_s"]) if "A1" in configs else None
    for bar, k, t in zip(bars, keys, times_s):
        suffix = "*" if configs[k].get("extrapolated") else ""
        speedup_txt = f"\n({base_s / t:.1f}x)" if base_s and t > 0 else ""
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height(),
            f"{t:.1f}s{suffix}{speedup_txt}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_batch_sweep_chart(sweep_entries: list[dict[str, Any]], out_path: Path) -> None:
    """Plot GPU FP16 throughput (abstracts/s) and peak VRAM vs batch size."""
    if not sweep_entries:
        return

    ordered = sorted(sweep_entries, key=lambda d: d["batch_size"])
    batches = [d["batch_size"] for d in ordered]
    throughputs = [d["abstracts_per_sec"] for d in ordered]
    vrams = [d["peak_vram_gb"] for d in ordered]

    fig, ax1 = plt.subplots(figsize=(7.5, 4.5))
    line1 = ax1.plot(batches, throughputs, marker="o", color="#1f77b4", linewidth=2, label="Throughput (abs/s)")
    ax1.set_xlabel("Batch Size")
    ax1.set_ylabel("Throughput (abstracts / sec)", color="#1f77b4")
    ax1.tick_params(axis="y", labelcolor="#1f77b4")
    ax1.set_xticks(batches)
    ax1.grid(True, linestyle="--", alpha=0.4)

    ax2 = ax1.twinx()
    line2 = ax2.plot(batches, vrams, marker="s", linestyle="--", color="#d62728", linewidth=2, label="Peak VRAM (GB)")
    ax2.set_ylabel("Peak VRAM (GB)", color="#d62728")
    ax2.tick_params(axis="y", labelcolor="#d62728")

    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc="upper left")
    ax1.set_title("Benchmark A4: GPU FP16 Throughput & Peak VRAM vs Batch Size")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_benchmark(
    cfg_path: str | Path = "configs/default.yaml",
    profile: str | None = None,
    only: str = "all",
    subset: int | None = None,
    out_path: str | Path | None = None,
    charts_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run Benchmark A configs (A1 CPU, A2-A4 GPU), save JSON, and generate PNG charts."""
    if only not in {"all", "cpu", "gpu"}:
        raise ValueError(f"--only must be 'all', 'cpu', or 'gpu', got {only!r}")

    cfg = load_config(cfg_path, profile=profile)
    set_seed(int(cfg.get("seed", 42)))
    emb_cfg = cfg["embedding"]
    paths_cfg = cfg["paths"]

    resolved_out = Path(out_path or paths_cfg["embedding_bench"])
    resolved_charts = Path(charts_dir or paths_cfg["results_dir"])

    full_corpus = load_corpus()
    full_corpus_size = len(full_corpus)
    corpus = full_corpus[:subset] if subset is not None else full_corpus
    texts = [d["text"] for d in corpus]

    out_file = resolved_out
    existing_configs: dict[str, dict[str, Any]] = {}
    existing_sweep: list[dict[str, Any]] = []
    if out_file.exists():
        try:
            prev = json.loads(out_file.read_text(encoding="utf-8")).get("result", {})
            existing_configs = dict(prev.get("configs", {}))
            existing_sweep = list(prev.get("a4_sweep", []))
        except Exception:
            pass

    configs: dict[str, dict[str, Any]] = dict(existing_configs)
    a4_sweep: list[dict[str, Any]] = list(existing_sweep)
    gpu_skipped = False

    if only in {"all", "cpu"}:
        print(f"Running A1 (CPU FP32, bs=32, n={len(texts)})...")
        a1, emb_cpu = _run_single_config(
            name="A1",
            texts=texts,
            model_id=emb_cfg["model_id"],
            query_prefix=emb_cfg["query_prefix"],
            max_length=int(emb_cfg["max_length"]),
            device="cpu",
            dtype="float32",
            batch_size=32,
            warmup=0,
            runs=1,
            full_corpus_size=full_corpus_size,
        )
        configs["A1"] = a1
        del emb_cpu
        gc.collect()

    if only in {"all", "gpu"}:
        if not torch.cuda.is_available():
            gpu_skipped = True
            print("SKIPPED: no CUDA (skipping A2, A3, A4 GPU benchmark configs)")
        else:
            print(f"Running A2 (GPU FP32, bs=64, n={len(texts)})...")
            a2, emb_gpu_fp32 = _run_single_config(
                name="A2",
                texts=texts,
                model_id=emb_cfg["model_id"],
                query_prefix=emb_cfg["query_prefix"],
                max_length=int(emb_cfg["max_length"]),
                device="cuda",
                dtype="float32",
                batch_size=64,
                warmup=1,
                runs=3,
                full_corpus_size=full_corpus_size,
            )
            configs["A2"] = a2
            del emb_gpu_fp32
            gc.collect()
            torch.cuda.empty_cache()

            print(f"Running A3 (GPU FP16, bs=128, n={len(texts)})...")
            a3, emb_gpu_fp16 = _run_single_config(
                name="A3",
                texts=texts,
                model_id=emb_cfg["model_id"],
                query_prefix=emb_cfg["query_prefix"],
                max_length=int(emb_cfg["max_length"]),
                device="cuda",
                dtype="float16",
                batch_size=128,
                warmup=1,
                runs=3,
                full_corpus_size=full_corpus_size,
            )
            configs["A3"] = a3

            a4_sweep = []
            for bs in A4_BATCH_SIZES:
                print(f"Running A4 (GPU FP16, bs={bs}, n={len(texts)})...")
                entry, emb_gpu_fp16 = _run_single_config(
                    name=f"A4_bs{bs}",
                    texts=texts,
                    model_id=emb_cfg["model_id"],
                    query_prefix=emb_cfg["query_prefix"],
                    max_length=int(emb_cfg["max_length"]),
                    device="cuda",
                    dtype="float16",
                    batch_size=bs,
                    warmup=1,
                    runs=3,
                    full_corpus_size=full_corpus_size,
                    embedder=emb_gpu_fp16,
                )
                a4_sweep.append(entry)

            del emb_gpu_fp16
            gc.collect()
            torch.cuda.empty_cache()

    derived: dict[str, Any] = {}
    if "A1" in configs and "A3" in configs and configs["A3"]["mean_s"] > 0:
        a1_s = configs["A1"].get("extrapolated_full_s", configs["A1"]["mean_s"])
        a3_s = configs["A3"].get("extrapolated_full_s", configs["A3"]["mean_s"])
        derived["speedup_a1_over_a3"] = a1_s / a3_s
    if "A2" in configs and "A3" in configs and configs["A3"]["mean_s"] > 0:
        derived["speedup_a2_over_a3"] = configs["A2"]["mean_s"] / configs["A3"]["mean_s"]

    result = {
        "profile": cfg["profile"],
        "model_id": emb_cfg["model_id"],
        "max_length": int(emb_cfg["max_length"]),
        "gpu_skipped": gpu_skipped,
        "configs": configs,
        "a4_sweep": a4_sweep,
        "derived": derived,
    }
    save_json(out_file, result)

    _plot_speedup_chart(configs, resolved_charts / "embed_speedup.png")
    _plot_batch_sweep_chart(a4_sweep, resolved_charts / "embed_batch_sweep.png")

    print(f"Saved Benchmark A JSON to {out_file}")
    if derived:
        print("Derived speedups:", derived)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark A: CPU vs GPU BGE embedding.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--profile", default=None)
    parser.add_argument("--only", choices=["all", "cpu", "gpu"], default="all")
    parser.add_argument("--subset", type=int, default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--charts-dir", default=None)
    args = parser.parse_args()

    run_benchmark(
        cfg_path=args.config,
        profile=args.profile,
        only=args.only,
        subset=args.subset,
        out_path=args.out,
        charts_dir=args.charts_dir,
    )


if __name__ == "__main__":
    main()
