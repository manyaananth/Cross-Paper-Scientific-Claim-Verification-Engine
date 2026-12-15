"""SciFact dataset loader with Hugging Face primary path, raw JSONL fallback, and local caching."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import tarfile
from typing import Any
import urllib.request

from src.common.schemas import ClaimLabel, ClaimRecord, CorpusDoc, GoldEvidence

SCIFACT_RELEASE_URL = "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz"
DEFAULT_RAW_DIR = Path("data/raw")
_LABEL_MAP: dict[str, ClaimLabel] = {
    "SUPPORT": "SUPPORT",
    "SUPPORTS": "SUPPORT",
    "CONTRADICT": "REFUTE",
    "REFUTE": "REFUTE",
    "REFUTES": "REFUTE",
}


def _map_label(raw_label: str) -> ClaimLabel:
    mapped = _LABEL_MAP.get(raw_label.upper())
    if mapped is None:
        raise ValueError(f"Unexpected SciFact label: {raw_label!r}")
    return mapped


def _ensure_release_files(raw_dir: Path) -> Path:
    """Download and extract the official SciFact release tarball if raw JSONL files are missing."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    extracted_dir = raw_dir / "data"
    needed = [
        extracted_dir / "corpus.jsonl",
        extracted_dir / "claims_train.jsonl",
        extracted_dir / "claims_dev.jsonl",
    ]
    if all(p.exists() for p in needed):
        return extracted_dir

    tgz_path = raw_dir / "data.tar.gz"
    if not tgz_path.exists():
        urllib.request.urlretrieve(SCIFACT_RELEASE_URL, tgz_path)

    with tarfile.open(tgz_path, "r:gz") as tf:
        tf.extractall(raw_dir)
    return extracted_dir


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _normalize_corpus_row(row: dict[str, Any]) -> CorpusDoc:
    title = str(row["title"]).strip()
    abstract = row.get("abstract", [])
    if isinstance(abstract, list):
        abstract_text = " ".join(str(s).strip() for s in abstract if str(s).strip())
    else:
        abstract_text = str(abstract).strip()
    text = f"{title}. {abstract_text}".strip() if abstract_text else title
    return {
        "doc_id": int(row["doc_id"]),
        "title": title,
        "text": text,
    }


def _normalize_raw_claim_row(row: dict[str, Any]) -> ClaimRecord:
    gold: list[GoldEvidence] = []
    seen: set[tuple[int, str]] = set()
    ev_dict = row.get("evidence") or {}
    for doc_id_str, entries in ev_dict.items():
        doc_id = int(doc_id_str)
        for entry in entries:
            label = _map_label(str(entry["label"]))
            key = (doc_id, label)
            if key not in seen:
                seen.add(key)
                gold.append({"doc_id": doc_id, "label": label})
    return {
        "id": int(row["id"]),
        "claim": str(row["claim"]),
        "gold": gold,
    }


def _group_hf_claim_rows(rows: Any) -> list[ClaimRecord]:
    grouped: dict[int, ClaimRecord] = {}
    seen_pairs: dict[int, set[tuple[int, str]]] = {}
    for row in rows:
        cid = int(row["id"])
        if cid not in grouped:
            grouped[cid] = {
                "id": cid,
                "claim": str(row["claim"]),
                "gold": [],
            }
            seen_pairs[cid] = set()
        ev_doc = str(row.get("evidence_doc_id") or "").strip()
        ev_label = str(row.get("evidence_label") or "").strip()
        if ev_doc and ev_label:
            doc_id = int(ev_doc)
            label = _map_label(ev_label)
            key = (doc_id, label)
            if key not in seen_pairs[cid]:
                seen_pairs[cid].add(key)
                grouped[cid]["gold"].append({"doc_id": doc_id, "label": label})
    return list(grouped.values())


def load_corpus(raw_dir: str | Path = DEFAULT_RAW_DIR) -> list[CorpusDoc]:
    """Load all 5,183 SciFact corpus abstracts, caching processed records to data/raw/corpus.jsonl."""
    raw_path = Path(raw_dir)
    cache_file = raw_path / "corpus.jsonl"
    if cache_file.exists():
        rows = _read_jsonl(cache_file)
        return [
            {"doc_id": int(r["doc_id"]), "title": str(r["title"]), "text": str(r["text"])}
            for r in rows
        ]

    corpus: list[CorpusDoc]
    try:
        from datasets import load_dataset

        ds = load_dataset("allenai/scifact", "corpus")["train"]
        corpus = [_normalize_corpus_row(row) for row in ds]
    except Exception:
        extracted = _ensure_release_files(raw_path)
        raw_rows = _read_jsonl(extracted / "corpus.jsonl")
        corpus = [_normalize_corpus_row(row) for row in raw_rows]

    _write_jsonl(cache_file, corpus)  # type: ignore[arg-type]
    return corpus


def load_claims(split: str, raw_dir: str | Path = DEFAULT_RAW_DIR) -> list[ClaimRecord]:
    """Load SciFact 'train' (809) or 'dev' (300) claims. Never exposes hidden test split."""
    if split not in {"train", "dev"}:
        raise ValueError(f"split must be 'train' or 'dev', got {split!r}")

    raw_path = Path(raw_dir)
    cache_file = raw_path / f"claims_{split}.jsonl"
    if cache_file.exists():
        rows = _read_jsonl(cache_file)
        return [
            {
                "id": int(r["id"]),
                "claim": str(r["claim"]),
                "gold": [
                    {"doc_id": int(g["doc_id"]), "label": _map_label(str(g["label"]))}
                    for g in r["gold"]
                ],
            }
            for r in rows
        ]

    claims: list[ClaimRecord]
    hf_split = "validation" if split == "dev" else "train"
    try:
        from datasets import load_dataset

        ds = load_dataset("allenai/scifact", "claims")[hf_split]
        claims = _group_hf_claim_rows(ds)
    except Exception:
        extracted = _ensure_release_files(raw_path)
        filename = "claims_train.jsonl" if split == "train" else "claims_dev.jsonl"
        raw_rows = _read_jsonl(extracted / filename)
        claims = [_normalize_raw_claim_row(row) for row in raw_rows]

    _write_jsonl(cache_file, claims)  # type: ignore[arg-type]
    return claims


def _claim_stats(claims: list[ClaimRecord]) -> dict[str, Any]:
    label_counts: Counter[str] = Counter()
    no_evidence = 0
    for c in claims:
        if not c["gold"]:
            no_evidence += 1
        else:
            for g in c["gold"]:
                label_counts[g["label"]] += 1
    return {
        "total": len(claims),
        "with_evidence": len(claims) - no_evidence,
        "no_evidence": no_evidence,
        "gold_label_counts": dict(label_counts),
    }


def main() -> None:
    corpus = load_corpus()
    train_claims = load_claims("train")
    dev_claims = load_claims("dev")

    print("Sample corpus doc:", corpus[0])
    print("Sample train claim:", train_claims[0])
    print("Sample dev claim:", dev_claims[0])

    assert len(corpus) == 5183, f"Expected 5183 corpus docs, got {len(corpus)}"
    assert len(train_claims) == 809, f"Expected 809 train claims, got {len(train_claims)}"
    assert len(dev_claims) == 300, f"Expected 300 dev claims, got {len(dev_claims)}"

    avg_words = sum(len(doc["text"].split()) for doc in corpus) / len(corpus)
    print(f"Corpus docs: {len(corpus)} (avg words/abstract: {avg_words:.1f})")
    print("Train stats:", _claim_stats(train_claims))
    print("Dev stats:", _claim_stats(dev_claims))


if __name__ == "__main__":
    main()
