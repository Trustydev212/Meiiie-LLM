"""Tests for Meiiie Benchmark v3 graders and SFT v8 zero-shortcut quality & 0-leak invariants."""

from __future__ import annotations

import json
from pathlib import Path

from meiiie.benchmark_v3 import (
    CAUSAL_SCIENCE_50,
    grade_causal_science_reply,
    grade_short_ack_conversation,
    grade_strict_luc_bat_reply,
)
from meiiie.build_sft_v8 import OUT_DIR, PURGED_SOURCES, passes_sft_v8_quality_gate


def test_causal_science_grader_rejects_circular_fluff_and_accepts_real_mechanism() -> None:
    _, prompt, groups = CAUSAL_SCIENCE_50[0]
    circular_fluff = (
        "Mưa mùa hạ thường có mùi đất rất đặc trưng, vì vậy ta có thể nói rằng "
        "mưa mùa hạ là một trong những hiện tượng tự nhiên rất đặc trưng."
    )
    real_explanation = (
        "Mùi đất quen thuộc sau mưa rào chủ yếu đến từ hợp chất geosmin do xạ khuẩn trong đất tạo ra "
        "cùng tinh dầu thực vật tích tụ lúc trời khô ráo. Khi những giọt mưa đầu tiên rơi xuống đất khô, "
        "chúng cuốn theo các hạt khí nhỏ chứa geosmin phát tán vào không khí."
    )
    g_bad = grade_causal_science_reply(prompt, circular_fluff, groups)
    assert not g_bad["passed"]
    assert g_bad["has_tautology"]

    g_good = grade_causal_science_reply(prompt, real_explanation, groups)
    assert g_good["passed"]
    assert g_good["core_mechanism_hit"]
    assert g_good["groups_hit"] >= 2
    assert not g_good["has_tautology"]

    # Zeyi Liu / Yale re-grading lesson: surface restatement without core mechanism MUST fail!
    _, prompt_sky, groups_sky = CAUSAL_SCIENCE_50[1]
    surface_sky = "Bầu trời ban ngày có màu xanh lam, còn lúc hoàng hôn chuyển sang màu cam."
    g_surface = grade_causal_science_reply(prompt_sky, surface_sky, groups_sky)
    assert not g_surface["passed"]
    assert not g_surface["core_mechanism_hit"]


def test_short_ack_grader_catches_turn4_relapse_and_fake_persona() -> None:
    turns = ["Giải thích vì sao trời mưa có mùi đất.", "thế hả", "mùa hè thì sao", "oke bạn"]
    bad_relapse = [
        "Mưa mùa hạ thường có mùi đất rất đặc trưng.",
        "Mưa mùa đông cũng có mùi đất.",
        "Mùa hè rất nóng.",
        "Mưa mùa hạ thường có mùi đất rất đặc trưng.",
    ]
    g_relapse = grade_short_ack_conversation(turns, bad_relapse)
    assert not g_relapse["passed"]
    assert any("relapse" in x for x in g_relapse["issues"])

    fake_persona = [
        "Do hợp chất geosmin trong đất bay lên khi gặp hạt mưa đầu tiên.",
        "Chào bạn! Mình là Nguyễn Văn Hiếu, sống tại Hà Nội.",
        "Mùa hè trời nắng nóng lâu nên đất khô hơn.",
        "Không có gì đâu bạn!",
    ]
    g_fake = grade_short_ack_conversation(turns, fake_persona)
    assert not g_fake["passed"]
    assert any("fake_persona" in x for x in g_fake["issues"])

    good_conv = [
        "Mùi đất sau mưa chủ yếu do hợp chất geosmin từ vi khuẩn đất bốc lên khi giọt mưa chạm nền đất khô.",
        "Đúng rồi đó bạn, trời càng nắng khô lâu thì cơn mưa đầu mùa càng dậy mùi rõ.",
        "Mùa hè nắng gắt kéo dài nên vi khuẩn tích tụ nhiều geosmin và tinh dầu thực vật hơn hẳn mùa đông.",
        "Không có gì đâu bạn, khi nào tò mò thêm hiện tượng tự nhiên nào cứ nhắn mình nhé!",
    ]
    g_good = grade_short_ack_conversation(turns, good_conv)
    assert g_good["passed"], g_good["issues"]


def test_strict_luc_bat_grader_rejects_rhymeless_6868() -> None:
    # Exact live output caught on 350M v3 SFT v7: right 6-8-6-8 counts, 0 rhymes -> MUST fail!
    rhymeless = (
        "Chiều nay mưa nhẹ rơi rơi\n"
        "Ngẩn ngơ chiều hạ về ngang phố xưa\n"
        "Mưa mùa hạ khẽ rơi đầy\n"
        "Cánh diều thả xuống bên sông nhẹ nhàng"
    )
    g = grade_strict_luc_bat_reply(rhymeless)
    assert not g["passed"]
    assert g["lines"] == 4
    assert g["rhymes"] == 0


def test_shipped_sft_v8_manifest_and_zero_shortcut_invariants() -> None:
    manifest_path = OUT_DIR / "manifest.json"
    assert manifest_path.exists(), "Run py -m meiiie.build_sft_v8 first"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["train_rows"] >= 7000
    assert manifest["eval_rows"] >= 800
    for purged in PURGED_SOURCES:
        assert purged not in manifest["source_counts"]
    # Spot-check first 200 train rows pass ruthless quality gate
    train_lines = (OUT_DIR / "train_sft.jsonl").read_text(encoding="utf-8").splitlines()[:200]
    for line in train_lines:
        row = json.loads(line)
        ok, reason = passes_sft_v8_quality_gate(row)
        assert ok, f"Row failed gate ({reason}): {row}"
