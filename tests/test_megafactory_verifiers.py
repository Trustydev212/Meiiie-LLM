"""Unit tests for the 3-Stage Qwen4-MTP Mega-Factory verifiers (Wave-3 legality + GSM8K exact verifier)."""

from __future__ import annotations

from meiiie.build_vn_stem_and_wit_megafactory import (
    SATIRE_WAVE3_WORKS,
    parse_gsm8k_gold_number,
    verify_gsm8k_vietnamese_trace,
    verify_wave3_legal,
)


def test_satire_wave3_all_public_domain_vn() -> None:
    verify_wave3_legal()
    assert len(SATIRE_WAVE3_WORKS) >= 6
    for w in SATIRE_WAVE3_WORKS:
        assert 2026 - int(w["death_year"]) > 50


def test_gsm8k_verifier_accepts_exact_clean_vietnamese_trace() -> None:
    gold = parse_gsm8k_gold_number("Natalia sold 48/2 = 24 clips in May.\n48+24 = 72.\n#### 72")
    assert gold == "72"

    good_out = (
        "<de_bai>Lan bán được 48 chiếc kẹp tóc cho bạn bè trong tháng Tư, và sang tháng Năm cô bán được "
        "một nửa số đó. Hỏi tổng cộng cả hai tháng Lan bán được bao nhiêu chiếc kẹp tóc?</de_bai>\n"
        "<nghi>Số kẹp tóc bán trong tháng Năm là 48 / 2 = 24 chiếc. "
        "Tổng số kẹp tóc bán trong cả hai tháng là 48 + 24 = 72 chiếc.</nghi>\n"
        "<tra_loi>Tổng cộng cả hai tháng Lan bán được 72 chiếc kẹp tóc.</tra_loi>\n"
        "<dap_an>72</dap_an>"
    )
    res = verify_gsm8k_vietnamese_trace(good_out, gold)
    assert res is not None
    assert res["gold_number"] == "72"


def test_gsm8k_verifier_rejects_wrong_math_and_slop() -> None:
    wrong_math = (
        "<de_bai>Lan bán được 48 chiếc kẹp tóc trong tháng Tư và một nửa số đó trong tháng Năm. "
        "Tổng cộng cả hai tháng bán được bao nhiêu chiếc?</de_bai>\n"
        "<nghi>Tháng Năm bán được 48 / 2 = 20 chiếc, nên tổng cộng là 48 + 20 = 68 chiếc.</nghi>\n"
        "<tra_loi>Tổng cộng là 68 chiếc kẹp tóc.</tra_loi>\n"
        "<dap_an>68</dap_an>"
    )
    assert verify_gsm8k_vietnamese_trace(wrong_math, "72") is None

    slop_out = (
        "<de_bai>Lan bán được 48 chiếc kẹp tóc trong tháng Tư và một nửa số đó trong tháng Năm. "
        "Tổng cộng cả hai tháng bán được bao nhiêu chiếc?</de_bai>\n"
        "<nghi>Tháng Năm bán được 24 chiếc — điều này không chỉ cho thấy sự chăm chỉ mà còn giúp ta rút ra bài học. "
        "Tổng cộng 48 + 24 = 72 chiếc.</nghi>\n"
        "<tra_loi>Tổng cộng là 72 chiếc.</tra_loi>\n"
        "<dap_an>72</dap_an>"
    )
    assert verify_gsm8k_vietnamese_trace(slop_out, "72") is None
