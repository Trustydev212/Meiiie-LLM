"""Unit tests for the deterministic Vietnamese Satire & OpenStax STEM transcreation linter."""

from __future__ import annotations

import pytest

from meiiie.build_satire_and_stem_transcreate_v2 import (
    SATIRE_GUTENBERG_WORKS,
    audit_vietnamese_satire_and_stem,
    verify_satire_canon_legal,
)


def test_satire_canon_all_public_domain_vn() -> None:
    verify_satire_canon_legal()
    assert len(SATIRE_GUTENBERG_WORKS) >= 5
    for w in SATIRE_GUTENBERG_WORKS:
        assert 2026 - int(w["death_year"]) > 50


def test_satire_linter_passes_authentic_vietnamese_wit() -> None:
    src = (
        "Akaky Akakievich worked in a certain government department where every clerk believed "
        "his inkpot weighed more than the fate of the empire. Whenever someone bumped his elbow, "
        "he merely blinked and whispered why they bothered him so needlessly."
    )
    vi = (
        "Ông cả đời ngồi cặm cụi ở một ty bàn giấy nơi mỗi viên thư lại đều tin lọ mực của mình "
        "nặng hơn vận mệnh cả triều đình. Có ai vô tình huých khuỷu tay làm nhòe nét chữ, ông chỉ "
        "chớp mắt nhìn lên rồi khẽ hỏi sao thiên hạ cứ thích trêu người ta làm gì cho nhọc xác."
    )
    rep = audit_vietnamese_satire_and_stem(vi, source_text=src, mode="satire")
    assert rep.passed, f"Expected authentic satire prose to pass, got: {rep.all_reasons}"
    assert rep.score == 1.0
    assert rep.english_leak_count == 0


def test_satire_linter_rejects_convert_slop_and_emdash() -> None:
    bad_convert = (
        "Tại đây nhất khắc, hắn đem chiếc áo khoác cũ kỹ khoác lên vai, khóe miệng hơi nhếch lên "
        "cười lạnh một tiếng khiến cả phòng cư nhiên im bặt. Một màn này khiến ai nấy không khỏi thầm nghĩ "
        "về số phận hẩm hiu của viên thư lại nghèo túng nơi chốn quan trường."
    )
    rep1 = audit_vietnamese_satire_and_stem(bad_convert, mode="satire")
    assert not rep1.passed
    assert "chinese_convert_slang" in rep1.all_reasons

    bad_slop = (
        "Dưới đây là bản dịch:\n"
        "Câu chuyện này không chỉ phản ánh thói quan liêu mà còn mang đến những giá trị nhân văn sâu sắc — "
        "từ đó ta rút ra bài học quý giá cho cuộc sống hôm nay. Tóm lại, câu chuyện thật đáng suy ngẫm "
        "trong thế giới hiện đại ngày nay."
    )
    rep2 = audit_vietnamese_satire_and_stem(bad_slop, mode="satire")
    assert not rep2.passed
    assert any("slop_emdash" in r for r in rep2.all_reasons)
    assert any("meta_here_is" in r for r in rep2.all_reasons)


def test_satire_linter_rejects_english_leak_and_bullet_slop() -> None:
    bad_en = (
        "Ông chủ tiệm đứng trước cửa and looked at the crowd because however they would never buy anything "
        "from his shop without asking for a discount before leaving through the narrow alley."
    )
    rep = audit_vietnamese_satire_and_stem(bad_en, mode="satire")
    assert not rep.passed
    assert any(r.startswith("english_leak:") for r in rep.all_reasons)

    bad_bullets = (
        "Các đặc điểm chính của nhân vật trào phúng trong đoạn văn:\n"
        "- **Tính cách:** Sợ hãi và nhẫn nhục trước cấp trên suốt nhiều năm làm việc tại công sở.\n"
        "- **Hoàn cảnh:** Nghèo túng đến mức không đủ tiền may nổi một chiếc áo khoác mới cho mùa đông."
    )
    rep_b = audit_vietnamese_satire_and_stem(bad_bullets, mode="satire")
    assert not rep_b.passed
    assert "slop_bullet_list" in rep_b.all_reasons


def test_stem_linter_passes_openstax_with_latex_and_numbers() -> None:
    src = (
        "According to Newton's second law, the net force equals mass times acceleration: $F = ma$. "
        "Near Earth's surface, gravity accelerates a $2.5\\text{ kg}$ object at $g = 9.8\\text{ m/s}^2$, "
        "producing a downward weight of $24.5\\text{ N}$ because air resistance is negligible at low speed."
    )
    vi = (
        "Theo định luật II Newton, hợp lực tác dụng lên vật bằng tích khối lượng và gia tốc: $F = ma$. "
        "Gần bề mặt Trái Đất, trọng trường làm vật có khối lượng $2.5\\text{ kg}$ rơi với gia tốc $g = 9.8\\text{ m/s}^2$, "
        "tạo ra trọng lượng hướng xuống bằng $24.5\\text{ N}$ vì lực cản không khí không đáng kể ở vận tốc thấp."
    )
    rep = audit_vietnamese_satire_and_stem(vi, source_text=src, mode="stem")
    assert rep.passed, f"Expected clean OpenStax STEM translation to pass, got: {rep.all_reasons}"
    assert rep.numeric_preservation >= 0.99


def test_stem_linter_rejects_dropped_numbers_and_latex() -> None:
    src = (
        "A gas expands from $V_1 = 2.0\\text{ L}$ to $V_2 = 6.5\\text{ L}$ at constant pressure $P = 101.3\\text{ kPa}$, "
        "performing work $W = P\\Delta V = 455.85\\text{ J}$."
    )
    bad_vi = (
        "Một khối khí giãn nở từ thể tích nhỏ sang thể tích lớn ở áp suất không đổi và thực hiện một công cơ học "
        "đáng kể lên môi trường xung quanh trong quá trình đẳng áp kinh điển của nhiệt động lực học."
    )
    rep = audit_vietnamese_satire_and_stem(bad_vi, source_text=src, mode="stem")
    assert not rep.passed
    assert any(r.startswith("dropped_numbers:") for r in rep.all_reasons)
    assert any(r.startswith("dropped_latex_equations:") for r in rep.all_reasons)
