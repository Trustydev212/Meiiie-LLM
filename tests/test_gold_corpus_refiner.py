"""Unit tests for the Deterministic Gold-Corpus Purity Refiner (all 4 live-caught uni5 bugs)."""

from __future__ import annotations

from meiiie.refine_vn_1b_v4_gold import refine_gold_document


def test_refiner_passes_clean_science_and_normalizes_book_emdash() -> None:
    txt = (
        "Khảo sát thành phần hóa học của rễ cây mắm (Avicennia marina) tại vùng ngập mặn miền Trung "
        "cho thấy sự hiện diện rõ rệt của các hợp chất triterpenoid và flavonoid tự nhiên — vốn đóng góp "
        "vào khả năng chịu mặn vượt trội của loài cây này. Quá trình chiết tách bằng dung môi phân cực "
        "được lặp lại ba lần ở nhiệt độ phòng nhằm bảo toàn cấu trúc phân tử ban đầu, sau đó định danh "
        "bằng phổ cộng hưởng từ hạt nhân 1H-NMR và 13C-NMR. Kết quả thực nghiệm khẳng định hàm lượng "
        "chất chống oxy hóa tăng mạnh vào mùa khô khi độ mặn nước triều vượt ngưỡng 28 phần nghìn."
    )
    dec = refine_gold_document(txt)
    assert dec.keep, f"Expected clean science prose to pass, got: {dec.reasons}"
    assert "\u2014" not in dec.cleaned_text
    assert dec.emdash_normalized == 1


def test_refiner_rejects_broken_tcvn3_diacritics() -> None:
    bad = (
        "Luận về món ăn sáng của Việt Nam ta th́ nhiều vô kể, tôi không dám lạm bàn v́ quả t́nh "
        "ḿnh không thông hết. Ở đây chỉ xin được tŕnh bày một ít kiến thức nửa vời về bánh cuốn "
        "tráng nóng buổi sớm mùa đông ở Hà Nội với nước chấm pha vừa miệng và chả quế thơm lừng "
        "dọc các con phố nhỏ quanh khu chợ cũ suốt mấy chục năm qua."
    )
    dec = refine_gold_document(bad, min_chars=150)
    assert not dec.keep
    assert "broken_tcvn3_diacritic" in dec.reasons


def test_refiner_rejects_dot_censored_obfuscation_but_allows_urls() -> None:
    bad = (
        "Một cái tivi đời rất cũ mà có lẽ kh.ông nhiều người ở Việt Nam còn sử dụng trong căn nhà "
        "trống kh.ông với vết lụt còn loang lổ trên mảng tường vôi bong tróc. Kh.ông có gì ngoài "
        "chiếc bàn gỗ mọt và mấy quyển sách cũ xếp chồng ngay ngắn bên cửa sổ nhìn ra khoảng sân "
        "hẹp đầy lá rụng sau cơn mưa lớn đêm qua."
    )
    dec = refine_gold_document(bad, min_chars=150)
    assert not dec.keep
    assert any(r.startswith("dot_censored_obfuscation:") for r in dec.reasons)

    clean_with_url = (
        "Tài liệu tham khảo chuẩn về vật lý đại cương và nhiệt động lực học cơ bản được công bố mở "
        "tại trang https://openstax.org/details/books/university-physics-volume-1 và kho lưu trữ "
        "của trường đại học tại TP.HCM (xem thêm các chương v.v. trong phụ lục). Nhờ tiếp cận bài bản "
        "từ định luật bảo toàn năng lượng, sinh viên dễ dàng phân tích các chu trình nhiệt cơ bản "
        "mà không cần học thuộc lòng công thức rời rạc."
    )
    dec_ok = refine_gold_document(clean_with_url, min_chars=150)
    assert dec_ok.keep, f"Expected URL/abbreviation text to pass, got: {dec_ok.reasons}"


def test_refiner_rejects_political_polemic_and_allows_neutral_vn_prose() -> None:
    bad_pol = (
        "Hải Quân VN 30-4: Nghiệt Ngã, Kiên Cường. Sáu giờ sáng tháng Tư, một sĩ quan trở cờ chiếm "
        "căn cứ gài độ bắt tàu, bài hồi ký của cựu Hạm Trưởng HQ kể lại cuộc rút lui của lực lượng "
        "Việt Nam Cộng Hòa và những năm tháng sau đó trong trại cải tạo trước khi vượt biên làm "
        "thuyền nhân sang định cư tại nước ngoài."
    )
    dec = refine_gold_document(bad_pol, min_chars=150)
    assert not dec.keep
    assert "political_polemic" in dec.reasons

    neutral_sg = (
        "Sáng tháng Chín ở Sài Gòn trời nắng nhẹ, hàng me trên đường Nguyễn Du đổ bóng xuống vỉa hè "
        "rộng. Người đi làm sớm ghé quán cà phê cóc đầu hẻm gọi một ly bạc xỉu ít đá, ngồi đọc tờ "
        "báo giấy rồi thong thả chạy xe sang quận Ba. Nhịp sống thành phố tuy hối hả nhưng vẫn giữ "
        "được những khoảng lặng rất quen thuộc của buổi sớm phương Nam."
    )
    dec_ok = refine_gold_document(neutral_sg, min_chars=150)
    assert dec_ok.keep, f"Expected neutral Saigon prose to pass, got: {dec_ok.reasons}"


def test_refiner_rejects_ai_slop_and_chinese_convert() -> None:
    bad_slop = (
        "Câu chuyện bình dị nơi xóm nhỏ này không chỉ là hành trình vượt khó đầy cảm xúc mà còn mang "
        "đến những giá trị nhân văn sâu sắc cho thế hệ trẻ hôm nay. Từ đó ta rút ra bài học quý giá "
        "về lòng kiên trì, sự sẻ chia và tinh thần đoàn kết trong cuộc sống hiện đại đầy biến động "
        "của xã hội thế kỷ hai mươi mốt."
    )
    dec1 = refine_gold_document(bad_slop, min_chars=150)
    assert not dec1.keep
    assert any(r.startswith("ai_slop:") for r in dec1.reasons)

    bad_cn = (
        "Tại đây nhất khắc, hắn đem thanh trường kiếm giơ lên giữa đại điện, khóe miệng hơi nhếch lên "
        "cười lạnh một tiếng khiến toàn trường cư nhiên im phăng phắc. Một màn này làm các vị trưởng lão "
        "đứng bên dưới đều không khỏi thầm nghĩ về thực lực sâu không lường được của vị thiếu niên áo xanh "
        "vừa bước qua cánh cửa sơn môn."
    )
    dec2 = refine_gold_document(bad_cn, min_chars=150)
    assert not dec2.keep
    assert "chinese_convert_slang" in dec2.reasons
