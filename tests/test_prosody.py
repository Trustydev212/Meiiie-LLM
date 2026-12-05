"""Unit tests for the deterministic Vietnamese luc bat prosody verifier."""

from meiiie.prosody import check_luc_bat


def test_truyen_kieu_passes_luc_bat() -> None:
    poem = (
        "Trăm năm trong cõi người ta,\n"
        "Chữ tài chữ mệnh khéo là ghét nhau.\n"
        "Trải qua một cuộc bể dâu,\n"
        "Những điều trông thấy mà đau đớn lòng.\n"
    )
    verdict = check_luc_bat(poem)
    assert verdict.compliant, f"Expected Truyện Kiều to pass: {verdict}"


def test_broken_syllable_count_and_rhyme_fail() -> None:
    bad = (
        "Trăm năm trong cõi người ta hôm nay,\n"
        "Chữ tài chữ mệnh khéo là ghét nhau.\n"
    )
    verdict = check_luc_bat(bad)
    assert not verdict.compliant
