import json
import pathlib

from meiiie.build_sft_v10 import OUT_DIR, build_sft_v10
from meiiie.build_sft_v9 import build_leak_guards, is_leaked
from meiiie.vn_naturalness_gate import vietnamese_ai_slop_hits


def test_build_sft_v10_clean_zero_leak_and_zero_slop() -> None:
    manifest = build_sft_v10(seed=20261206)
    assert manifest["train_eval_overlap"] == 0
    assert manifest["new_rows_ai_slop"] == 0
    assert manifest["added_train"] >= 400
    assert (OUT_DIR / "train_sft.jsonl").exists()
    assert (OUT_DIR / "eval_sft.jsonl").exists()

    train_rows = [json.loads(l) for l in (OUT_DIR / "train_sft.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    eval_rows = [json.loads(l) for l in (OUT_DIR / "eval_sft.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(train_rows) == manifest["train_rows"]
    assert len(eval_rows) == manifest["eval_rows"]

    exact_frozen, frozen_ws = build_leak_guards()
    v10_new = [r for r in train_rows + eval_rows if str(r.get("source", "")).endswith("_v10")]
    assert len(v10_new) >= 420
    for r in v10_new:
        assert not is_leaked(r["messages"], exact_frozen, frozen_ws)
        for m in r["messages"]:
            if m["role"] == "assistant":
                assert vietnamese_ai_slop_hits(m["content"]) == 0
                assert "khánh vân" not in m["content"].lower()

    # Verify key J2TEAM cure packs are genuinely represented
    sources = {r["source"] for r in v10_new}
    for req in {
        "vn_identity_anchor_v10",
        "vn_commonsense_v10",
        "vn_wit_everyday_v10",
        "vn_core_refusal_v10",
        "vn_core_math_v10",
        "vn_cross_domain_switch_v10",
    }:
        assert req in sources
