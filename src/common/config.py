"""Profile-aware YAML config loader for laptop (CPU) and gpu (lab/Kaggle) execution."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_config(
    path: str | Path = "configs/default.yaml",
    profile: str | None = None,
) -> dict[str, Any]:
    """Load YAML config and resolve the active profile ('laptop' or 'gpu')."""
    with Path(path).open("r", encoding="utf-8") as f:
        cfg: dict[str, Any] = dict(yaml.safe_load(f))

    profiles = cfg.get("profiles", {})
    active_name = profile or cfg.get("profile", "laptop")
    if active_name not in profiles:
        raise ValueError(
            f"Unknown profile {active_name!r}; expected one of {sorted(profiles.keys())}."
        )

    prof = dict(profiles[active_name])
    cfg["profile"] = active_name
    cfg["active_profile"] = prof

    emb_cfg = dict(cfg.get("embedding", {}))
    emb_cfg["model_id"] = prof["embedding_model"]
    emb_cfg["dtype"] = prof["embedding_dtype"]
    emb_cfg["batch_size"] = prof["batch_size"]
    emb_cfg["max_length"] = prof["max_length"]
    cfg["embedding"] = emb_cfg

    paths_cfg = dict(cfg.get("paths", {}))
    paths_cfg.setdefault("corpus_emb", f"data/processed/{active_name}/corpus_emb.npy")
    paths_cfg.setdefault("corpus_meta", f"data/processed/{active_name}/corpus_emb.meta.json")
    paths_cfg.setdefault("corpus_ids", f"data/processed/{active_name}/corpus_ids.json")
    paths_cfg.setdefault("graph", f"data/processed/{active_name}/graph.pkl")
    paths_cfg.setdefault("pairs_train", f"data/processed/{active_name}/pairs_train.parquet")
    paths_cfg.setdefault("pairs_val", f"data/processed/{active_name}/pairs_val.parquet")
    paths_cfg.setdefault("results_dir", f"results/{active_name}")
    paths_cfg.setdefault("retrieval_metrics", f"results/{active_name}/retrieval_metrics.json")
    paths_cfg.setdefault("embedding_bench", f"results/{active_name}/embedding_bench.json")
    paths_cfg.setdefault("graph_stats", f"results/{active_name}/graph_stats.json")
    paths_cfg.setdefault("similarity_hist", f"results/{active_name}/similarity_hist.png")
    paths_cfg.setdefault("hop_uplift", f"results/{active_name}/hop_uplift.json")
    paths_cfg.setdefault("pair_stats", f"results/{active_name}/pair_stats.json")
    cfg["paths"] = paths_cfg

    graph_cfg = dict(cfg.get("graph", {}))
    tau_map = graph_cfg.get("tau", {})
    if isinstance(tau_map, dict) and active_name in tau_map:
        graph_cfg["tau_active"] = float(tau_map[active_name])
    cfg["graph"] = graph_cfg

    return cfg
