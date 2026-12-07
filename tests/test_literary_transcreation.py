"""Tests for Public-Domain Literary Canon & Vietnamese Anti-Translationese Gate."""

from __future__ import annotations

from meiiie.literary_transcreation import (
    CURRENT_LEGAL_YEAR,
    WORLD_LITERARY_CANON,
    audit_vietnamese_literary_purity,
    build_transcreation_system_prompt,
)


def test_every_canon_author_is_legally_public_domain_in_vietnam() -> None:
    """Vietnam IP Law Art. 27 & 43: > 50 full calendar years after author's death."""
    assert len(WORLD_LITERARY_CANON) >= 16
    countries = {a.country for a in WORLD_LITERARY_CANON}
    assert {"VN", "CN", "JP", "RU", "FR", "US"}.issubset(countries)
    for author in WORLD_LITERARY_CANON:
        assert author.is_public_domain_vn(CURRENT_LEGAL_YEAR), (
            f"{author.name} (d. {author.death_year}) is NOT yet public domain in VN!"
        )
        assert len(author.signature_works) >= 1


def test_authentic_vietnamese_classics_pass_purity_gate() -> None:
    nam_cao = (
        "Hắn vừa đi vừa chửi. Bao giờ cũng thế, cứ rượu xong là hắn chửi. "
        "Bắt đầu hắn chửi trời. Có hề gì? Trời có của riêng nhà nào? "
        "Rồi hắn chửi đời. Thế cũng chẳng sao: đời là tất cả nhưng chẳng là ai."
    )
    thach_lam = (
        "Nhưng mọi người biết bác Lê quí con lắm. Tuy bác hết sức công bằng, "
        "người ta cũng thấy bác yêu thằng Hy hơn cả. Nó là con thứ chín, ốm yếu, "
        "xanh xao nhất trong nhà. Rồi bác lại ôm con ngồi lặng yên một lát, "
        "như để nhớ lại chuyện gì đã lâu lắm."
    )
    for sample in (nam_cao, thach_lam):
        rep = audit_vietnamese_literary_purity(sample)
        assert rep.passed, f"False positive on authentic VN classic: {rep}"
        assert rep.score == 1.0


def test_rejects_chinese_convert_slang() -> None:
    convert_trash = (
        "Tại đây nhất khắc, hắn đem thanh kiếm giơ lên, khóe miệng hơi nhếch lên, "
        "cười lạnh một tiếng. Một màn này khiến mọi người cư nhiên ngẩn ngơ, "
        "không khỏi thầm nghĩ người này quả thật đáng sợ."
    )
    rep = audit_vietnamese_literary_purity(convert_trash)
    assert not rep.passed
    assert "chinese_convert_slang" in rep.reasons
    assert len(rep.cn_convert_hits) >= 4


def test_rejects_english_calque_and_ai_slop() -> None:
    ai_slop = (
        "Anh ta đã đưa ra một quyết định một cách chậm rãi và bước đi một cách lặng lẽ. "
        "Câu chuyện này không chỉ là nỗi buồn của một con người mà còn là bài ca hy vọng, "
        "như một minh chứng cho những giá trị nhân văn sâu sắc. Điều này cho thấy từ đó ta rút ra bài học quý giá."
    )
    rep = audit_vietnamese_literary_purity(ai_slop)
    assert not rep.passed
    assert "english_translationese" in rep.reasons
    assert "ai_slop_flattening" in rep.reasons


def test_transcreation_prompt_specifies_soul_and_bans() -> None:
    prompt = build_transcreation_system_prompt("Tiếng Nhật", "Natsume Sōseki")
    assert "Natsume Sōseki" in prompt
    assert "Nam Cao" in prompt
    assert "convert" in prompt.lower()


def test_compact_fast_grade_parser_for_qwen4_3x_speedup() -> None:
    from meiiie.build_literary_gold_and_transcreate_g4 import parse_compact_grade

    assert parse_compact_grade("4 5 4") == {"edu": 4, "voice": 5, "score": 4, "cat": "fast"}
    assert parse_compact_grade("0 0 0\n") == {"edu": 0, "voice": 0, "score": 0, "cat": "fast"}
    assert parse_compact_grade("5") == {"edu": 5, "voice": 5, "score": 5, "cat": "fast"}
    assert parse_compact_grade('{"edu": 3, "voice": 4, "score": 4, "cat": "literary"}')["score"] == 4
    assert parse_compact_grade("không hợp lệ") is None


def test_rejects_qwen_cjk_leak_and_gutenberg_underscore_markup() -> None:
    leaked = (
        "Người ta bảo trên phố biển vừa xuất hiện một bà quý phái dắt小狗 con, "
        "đội chiếc mũ _béret_ cũ đi ngang qua quảng trường mỗi buổi chiều."
    )
    rep = audit_vietnamese_literary_purity(leaked)
    assert not rep.passed
    assert "foreign_script_leak" in rep.reasons
    assert "gutenberg_underscore_markup" in rep.reasons
