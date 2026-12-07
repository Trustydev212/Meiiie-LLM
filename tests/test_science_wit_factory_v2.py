"""Unit tests for Qwen4-MTP Science MC (`<nghi>`) and Satire Active-Reading Q&A verifiers."""

from __future__ import annotations

from meiiie.build_qwen4_science_wit_factory_v2 import (
    verify_satire_qa,
    verify_vietnamese_science_mc,
)


def test_science_mc_verifier_accepts_exact_clean_vietnamese() -> None:
    good = (
        "<de_bai>Khi ánh sáng Mặt Trời đi qua lớp khí quyển dày lúc hoàng hôn, hiện tượng nào khiến bầu trời "
        "có sắc đỏ cam?\nA. Phản xạ toàn phần\nB. Tán xạ Rayleigh\nC. Giao thoa sóng\nD. Khúc xạ kép</de_bai>\n"
        "<nghi>Ánh sáng bước sóng ngắn (xanh lam, tím) bị phân tử khí quyển tán xạ mạnh hơn nhiều theo định luật "
        "Rayleigh (tỉ lệ nghịch với $\\lambda^4$). Khi Mặt Trời xuống thấp, tia sáng đi quãng đường dài hơn nên "
        "tia xanh bị tán xạ hết trước khi tới mắt, còn lại tia bước sóng dài là cam và đỏ.</nghi>\n"
        "<tra_loi>Đáp án đúng là B (Tán xạ Rayleigh).</tra_loi>\n"
        "<dap_an>B</dap_an>"
    )
    res = verify_vietnamese_science_mc(good, "B")
    assert res is not None
    assert res["gold_letter"] == "B"
    assert verify_vietnamese_science_mc(good, "A") is None


def test_satire_qa_verifier_accepts_dry_wit_and_rejects_slop() -> None:
    good = (
        "<hoi>Vì sao câu nói của Tiến sĩ Pangloss rằng mũi sinh ra để đỡ kính mắt lại buồn cười mà thấm?</hoi>\n"
        "<dap>Vì Voltaire không cần chửi thẳng thói ngụy biện, ông chỉ đảo ngược nguyên nhân với kết quả bằng giọng "
        "nghiêm trang tỉnh queo. Cái duyên mỉa mai nằm ở chỗ nghe qua tưởng có lý, nghĩ kỹ một giây mới bật cười "
        "vì thói quen cố ép mọi tai ương trên đời vào một kịch bản tốt đẹp có sẵn.</dap>"
    )
    res = verify_satire_qa(good)
    assert res is not None

    slop = (
        "<hoi>Ý nghĩa của đoạn văn là gì?</hoi>\n"
        "<dap>Đoạn văn này không chỉ thể hiện tài năng châm biếm mà còn mang đến những giá trị nhân văn sâu sắc — "
        "từ đó ta rút ra bài học quý giá cho cuộc sống hôm nay về tinh thần lạc quan trong xã hội hiện đại.</dap>"
    )
    assert verify_satire_qa(slop) is None
