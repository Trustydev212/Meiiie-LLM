"""Tests for studio-level consistency: assets registry, eval prompt suite, lab_sim, and Vietnamese style checks."""

from meiiie.eval_vn import sentence_length_stats, vietnamese_ai_slop_hits
from meiiie.lab_sim import check_assets, simulate_run


def test_assets_registry_and_eval_suite_are_consistent() -> None:
    report = check_assets()
    assert report["ok"], f"Asset registry check failed: {report['errors']}"
    assert report["eval_items"] == 24
    assert set(report["eval_lanes"]) == {
        "prose_literary",
        "luc_bat_poetry",
        "natural_dialogue",
        "logic_constraint",
    }
    assert all(count == 6 for count in report["eval_lanes"].values())


def test_lab_sim_enforces_scaling_and_vram_physics() -> None:
    sim_60m = simulate_run("meiiie-60m", target_tokens_b=6.0, hardware="kaggle_2xt4", micro_batch=4)
    assert sim_60m.overtraining_zone == "SWEET_SPOT_SMALL_LLM"
    assert sim_60m.fits_vram
    assert sim_60m.knowledge_capacity_mb > 14.0

    # Undertrained regime like old v1 (5 tok/param) must trigger a warning
    sim_under = simulate_run("meiiie-60m", target_tokens_b=0.3, hardware="kaggle_2xt4", micro_batch=4)
    assert sim_under.overtraining_zone == "UNDERTRAINED_BELOW_CHINCHILLA"
    assert any("Undertrained" in w for w in sim_under.warnings)


def test_vietnamese_ai_slop_and_rhythm_detectors() -> None:
    slop_text = (
        "Tác phẩm này không chỉ là một câu chuyện buồn mà còn đóng vai trò quan trọng trong việc "
        "vẽ nên một bức tranh toàn cảnh một cách sâu sắc trong bối cảnh hiện đại ngày nay."
    )
    natural_text = (
        "Mưa ngớt hẳn. Dọc con ngõ lát gạch nghiêng, mùi đất ẩm bốc lên nồng nồng sau cơn giông cuối chiều. "
        "Bà cụ ngồi nép bên bậc thềm, tay lần gỡ mấy tờ tiền lẻ ướt sũng."
    )
    assert vietnamese_ai_slop_hits(slop_text) >= 4
    assert vietnamese_ai_slop_hits(natural_text) == 0
    _, std_nat = sentence_length_stats(natural_text)
    assert std_nat > 4.0


def test_v2_tokenizers_preserve_vietnamese_syllables_and_domain_tags() -> None:
    from pathlib import Path
    import json

    for folder, expected_vocab in [
        ("vn-bpe-16384-v2", 16384),
        ("vn-bpe-32768-v2", 32768),
    ]:
        audit_path = Path(r"D:\Meiiie\assets\tokenizers") / folder / "audit.json"
        if not audit_path.exists():
            continue
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        assert audit["actual_vocab_size"] == expected_vocab
        assert audit["roundtrip_exact"] is True
        assert audit["kieu_split_syllable_rate"] < 0.08, f"Split rate too high: {audit}"
        for tag in ("<|vanhoc|>", "<|tanvan|>", "<|tho|>", "<|hoithoai|>", "<|kienthuc|>", "<|english|>"):
            assert tag in audit["special_tokens"]
