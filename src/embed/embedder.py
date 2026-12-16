"""BGE dense embedder with CLS pooling, L2 normalization, and length-sorted batching."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

from src.common.config import load_config
from src.common.device import get_device
from src.common.schemas import CorpusDoc
from src.common.seed import set_seed
from src.data.load_scifact import load_corpus

DEFAULT_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def resolve_dtype(dtype: str | torch.dtype, device: torch.device) -> torch.dtype:
    """Use FP16 on CUDA when requested; always force FP32 on CPU."""
    if device.type != "cuda":
        return torch.float32
    if isinstance(dtype, torch.dtype):
        return dtype
    mapping = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    key = str(dtype).lower()
    if key not in mapping:
        raise ValueError(f"Unsupported dtype: {dtype!r}")
    return mapping[key]


class Embedder:
    """Dense passage/query embedder for BAAI/bge-base-en-v1.5."""

    def __init__(
        self,
        model_id: str = "BAAI/bge-base-en-v1.5",
        device: str = "auto",
        dtype: str | torch.dtype = "float16",
        query_prefix: str = DEFAULT_QUERY_PREFIX,
        local_files_only: bool = False,
    ) -> None:
        self.model_id = model_id
        self.device = get_device(device)
        self.torch_dtype = resolve_dtype(dtype, self.device)
        self.query_prefix = query_prefix

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
            self.model = AutoModel.from_pretrained(
                model_id,
                torch_dtype=self.torch_dtype,
                local_files_only=True,
            )
        except Exception:
            if local_files_only:
                raise
            self.tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=False)
            self.model = AutoModel.from_pretrained(
                model_id,
                torch_dtype=self.torch_dtype,
                local_files_only=False,
            )
        self.model.to(self.device)
        self.model.eval()
        self.hidden_size: int = int(self.model.config.hidden_size)

    def embed(
        self,
        texts: Sequence[str],
        batch_size: int = 128,
        max_length: int = 512,
        is_query: bool = False,
        show_progress: bool = True,
    ) -> np.ndarray:
        """Embed texts with CLS pooling, L2 normalization, and length-sorted batching."""
        if len(texts) == 0:
            return np.zeros((0, self.hidden_size), dtype=np.float32)

        prepared = [
            f"{self.query_prefix}{t}" if is_query else str(t)
            for t in texts
        ]

        # Pre-tokenize without padding so we can sort by exact token length and minimize padding waste.
        encoded = self.tokenizer(
            prepared,
            truncation=True,
            max_length=max_length,
            padding=False,
        )
        input_ids_list = encoded["input_ids"]
        attn_mask_list = encoded["attention_mask"]

        order = sorted(range(len(prepared)), key=lambda idx: len(input_ids_list[idx]))
        out = np.empty((len(prepared), self.hidden_size), dtype=np.float32)

        batch_starts = range(0, len(order), batch_size)
        iterator = tqdm(batch_starts, desc="Embedding", disable=not show_progress)

        with torch.inference_mode():
            for start in iterator:
                batch_idx = order[start : start + batch_size]
                batch_features = [
                    {"input_ids": input_ids_list[i], "attention_mask": attn_mask_list[i]}
                    for i in batch_idx
                ]
                padded = self.tokenizer.pad(batch_features, padding=True, return_tensors="pt")
                padded = {k: v.to(self.device) for k, v in padded.items()}

                outputs = self.model(**padded)
                cls_emb = outputs.last_hidden_state[:, 0]
                norm_emb = F.normalize(cls_emb.float(), p=2, dim=-1).cpu().numpy()
                out[batch_idx] = norm_emb

        return out


def meta_path_for(emb_path: str | Path) -> Path:
    """Return the canonical .meta.json sidecar path for a corpus embedding .npy file."""
    return Path(emb_path).with_suffix(".meta.json")


def load_embeddings_with_meta(
    emb_path: str | Path,
    expected_model_id: str,
    expected_dim: int | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Load corpus embeddings and refuse if sidecar metadata differs from active model/dim."""
    emb_file = Path(emb_path)
    meta_file = meta_path_for(emb_file)
    if not meta_file.exists():
        raise FileNotFoundError(
            f"Missing embedding metadata sidecar {meta_file}. Re-run embedder to generate it."
        )

    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    actual_model = meta.get("model_id")
    if actual_model != expected_model_id:
        raise ValueError(
            f"Embedding model mismatch for {emb_file}: "
            f"expected model_id={expected_model_id!r}, found {actual_model!r}"
        )

    emb = np.load(emb_file)
    if emb.ndim != 2:
        raise ValueError(f"Expected 2D embedding matrix in {emb_file}, got shape {emb.shape}")
    if int(meta.get("dim", -1)) != emb.shape[1]:
        raise ValueError(
            f"Embedding dim mismatch for {emb_file}: "
            f"meta dim={meta.get('dim')} vs array shape {emb.shape}"
        )
    if expected_dim is not None and emb.shape[1] != expected_dim:
        raise ValueError(
            f"Expected embedding dim {expected_dim}, got {emb.shape[1]} in {emb_file}"
        )
    return emb, meta


def embed_corpus_to_disk(
    corpus: Sequence[CorpusDoc],
    out_path: str | Path = "data/processed/laptop/corpus_emb.npy",
    ids_path: str | Path | None = None,
    embedder: Embedder | None = None,
    batch_size: int = 16,
    max_length: int = 256,
    cfg: dict[str, Any] | None = None,
    show_progress: bool = True,
) -> tuple[np.ndarray, list[int]]:
    """Embed corpus documents (no prefix) and save .npy, .meta.json, and corpus_ids.json."""
    if cfg is None:
        cfg = load_config()
    if embedder is None:
        emb_cfg = cfg["embedding"]
        embedder = Embedder(
            model_id=emb_cfg["model_id"],
            device="auto",
            dtype=emb_cfg["dtype"],
            query_prefix=emb_cfg["query_prefix"],
        )

    texts = [doc["text"] for doc in corpus]
    doc_ids = [int(doc["doc_id"]) for doc in corpus]
    emb = embedder.embed(
        texts,
        batch_size=batch_size,
        max_length=max_length,
        is_query=False,
        show_progress=show_progress,
    )

    emb_file = Path(out_path)
    ids_file = Path(ids_path) if ids_path is not None else emb_file.parent / "corpus_ids.json"
    meta_file = meta_path_for(emb_file)
    emb_file.parent.mkdir(parents=True, exist_ok=True)
    ids_file.parent.mkdir(parents=True, exist_ok=True)

    np.save(emb_file, emb)
    ids_file.write_text(json.dumps(doc_ids, indent=2), encoding="utf-8")
    meta = {
        "model_id": embedder.model_id,
        "dim": int(emb.shape[1]),
        "dtype": str(emb.dtype),
        "torch_dtype": str(embedder.torch_dtype).replace("torch.", ""),
        "max_length": int(max_length),
        "n_docs": int(emb.shape[0]),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    meta_file.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    norms = np.linalg.norm(emb, axis=1) if len(emb) else np.array([0.0])
    print(
        f"Saved corpus embeddings to {emb_file} (+ {meta_file.name}): "
        f"shape={emb.shape}, dtype={emb.dtype}, min_norm={norms.min():.6f}, max_norm={norms.max():.6f}"
    )
    return emb, doc_ids


def main() -> None:
    parser = argparse.ArgumentParser(description="Embed SciFact corpus with BGE.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--profile", default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--ids", default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--max-length", type=int, default=None)
    parser.add_argument("--subset", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config, profile=args.profile)
    set_seed(int(cfg.get("seed", 42)))

    emb_cfg = cfg["embedding"]
    paths_cfg = cfg["paths"]
    subset = args.subset if args.subset is not None else cfg["active_profile"].get("corpus_subset")

    corpus = load_corpus()
    if subset is not None:
        corpus = corpus[: int(subset)]

    out_path = args.out or paths_cfg["corpus_emb"]
    ids_path = args.ids or (
        str(Path(args.out).parent / "corpus_ids.json") if args.out else paths_cfg["corpus_ids"]
    )

    embedder = Embedder(
        model_id=emb_cfg["model_id"],
        device=args.device,
        dtype=args.dtype or emb_cfg["dtype"],
        query_prefix=emb_cfg["query_prefix"],
    )
    embed_corpus_to_disk(
        corpus=corpus,
        out_path=out_path,
        ids_path=ids_path,
        embedder=embedder,
        batch_size=args.batch_size or int(emb_cfg["batch_size"]),
        max_length=args.max_length or int(emb_cfg["max_length"]),
        cfg=cfg,
    )


if __name__ == "__main__":
    main()
