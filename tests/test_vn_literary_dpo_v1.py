"""Tests for Antigravity VN Literary & Understated Wit DPO v1 dataset."""

from __future__ import annotations

import json
from pathlib import Path

from meiiie.build_vn_literary_dpo_v1 import (
    CURATED_LITERARY_DPO_PAIRS,
    build_literary_dpo_dataset,
)
from meiiie.eval_vn import vietnamese_ai_slop_hits
from meiiie.literary_transcreation import audit_vietnamese_literary_purity


def test_build_literary_dpo_v1_passes_all_purity_and_curriculum_gates(tmp_path: Path) -> None:
    manifest = build_literary_dpo_dataset(tmp_path)
    assert manifest["total_pairs"] == len(CURATED_LITERARY_DPO_PAIRS) >= 34
    assert manifest["chosen_ai_slop_hits"] == 0
    assert manifest["chosen_purity_failures"] == 0
    assert manifest["frozen_benchmark_overlaps"] == 0
    assert manifest["tier_counts"] == {1: 8, 2: 8, 3: 8, 4: 10}

    rows = [
        json.loads(line)
        for line in (tmp_path / "train_dpo_literary_v1.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    # Verify strict developmental curriculum ordering (Tier 1 -> Tier 2 -> Tier 3 -> Tier 4)
    tiers = [r["tier"] for r in rows]
    assert tiers == sorted(tiers)
    for r in rows:
        assert r["messages"][0]["role"] == "user"
        assert audit_vietnamese_literary_purity(r["chosen"]).passed
        assert not vietnamese_ai_slop_hits(r["chosen"])
        assert r["chosen"] != r["rejected"]
