"""Smoke tests for Phase 1 CLI search demo (src/demo.py)."""

from __future__ import annotations

import subprocess
import sys

from src.demo import run_demo


def test_demo_cli_subset_500_from_dev_0() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.demo",
            "--profile",
            "laptop",
            "--subset",
            "500",
            "--from-dev",
            "0",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}"
    assert "Claim:" in proc.stdout
    assert "Rank 1" in proc.stdout
    assert "Rank 2" in proc.stdout
    assert "Rank 3" in proc.stdout
    assert "backend=" in proc.stdout


def test_demo_custom_claim_direct() -> None:
    out = run_demo(
        profile="laptop",
        subset=32,
        claim_text="Biomaterials induce osteogenesis in bone tissue engineering.",
        top_k=3,
    )
    assert len(out["results"]) == 3
    assert out["embed_ms"] > 0.0
    assert out["search_ms"] >= 0.0
    assert out["profile"] == "laptop"
