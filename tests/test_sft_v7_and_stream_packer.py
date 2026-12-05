"""Tests for SFT v7 per-turn masking, dual Math oracle, anti-echo engine guard, and Stage 6 streaming packer."""

from __future__ import annotations

import json
from pathlib import Path

from tokenizers import Tokenizer

from meiiie.chat_format import encode_multiturn_sft
from meiiie.eval_suite_v2 import DEFAULT_TOKENIZER
from meiiie.stream_pack_vn_corpus import is_high_quality_vietnamese, pack_streaming_corpus
from meiiie.verifiers_vn import verify_math_numeric, verify_math_value_only


def test_encode_multiturn_sft_masks_unsupervised_bad_turns() -> None:
    tok = Tokenizer.from_file(str(DEFAULT_TOKENIZER))
    msgs = [
        {"role": "user", "content": "Vì sao trời mưa có mùi đất?"},
        {"role": "assistant", "content": "Trời mưa có mùi đất.", "supervise": False},
        {"role": "user", "content": "xin chào"},
        {"role": "assistant", "content": "Chào bạn! Mình là Meiiie.", "supervise": True},
    ]
    res = encode_multiturn_sft(tok, msgs, max_len=256)
    assert res is not None
    ids, mask = res
    # Decode ONLY supervised target tokens: must contain recovery turn and NOT the masked echo!
    sup_ids = [ids[i + 1] for i, m in enumerate(mask) if m == 1]
    sup_text = tok.decode(sup_ids)
    assert "Chào bạn" in sup_text and "Meiiie" in sup_text
    assert "mùi đất" not in sup_text


def test_dual_math_oracle_separates_value_from_strict_format() -> None:
    prompt = "Chiếc cặp giá 340 nghìn đồng giảm 50%. Được bớt bao nhiêu tiền?"
    ref = "Tiền được giảm là 170 nghìn đồng."
    fam = "math_logic_vn_v1/phan_tram/discount/cap"
    natural_correct = "Số tiền giảm là 170 nghìn đồng."
    wrong_val = "Số tiền giảm là 340 nghìn đồng."

    # Strict contract rejects non-template prefix, value-only oracle accepts exact numeric answer
    assert not verify_math_numeric(prompt, natural_correct, ref, fam)
    assert verify_math_value_only(prompt, natural_correct, ref, fam)
    assert verify_math_value_only(prompt, "Giảm 170.000 đồng.", ref, fam)
    assert not verify_math_value_only(prompt, wrong_val, ref, fam)


def test_streaming_vn_packer_quality_dedup_and_zero_leak(tmp_path: Path) -> None:
    good_vn_1 = (
        "Mùa thu Hà Nội luôn để lại dấu ấn sâu đậm trong lòng người đi xa bởi mùi hoa sữa dịu nhẹ, "
        "cơn gió heo may đầu mùa và sắc lá vàng rơi chậm trên những con phố cổ yên bình. "
        "Sáng sớm, mặt hồ Hoàn Kiếm phủ một lớp sương mỏng, người dân thong thả dạo bước tập thể dục "
        "bên hàng liễu rủ, còn các quán phở gia truyền bắt đầu tỏa hương nước dùng ngọt thanh. "
        "Chính nhịp sống chậm rãi mà tinh tế ấy đã trở thành nguồn cảm hứng cho biết bao áng văn thơ "
        "của nhiều thế hệ nhà văn Việt Nam suốt hàng trăm năm qua."
    )
    good_vn_2 = (
        "Nền nông nghiệp đồng bằng sông Cửu Long phát triển mạnh nhờ hệ thống kênh rạch chằng chịt "
        "và lượng phù sa dồi dào bồi đắp hằng năm từ dòng sông Mê Kông. Người nông dân nơi đây không chỉ "
        "trồng lúa năng suất cao mà còn phát triển nhiều vườn cây ăn trái đặc sản như sầu riêng, chôm chôm, "
        "măng cụt và bưởi da xanh. Những năm gần đây, việc ứng dụng kỹ thuật tưới tiết kiệm và giống chịu mặn "
        "đã giúp nhiều hợp tác xã thích ứng hiệu quả hơn với biến đổi khí hậu và nâng cao thu nhập bền vững."
    )
    english_spam = "This is purely English text with zero Vietnamese diacritics and should be rejected immediately. " * 8
    short_doc = "Quá ngắn."

    ok_g, _ = is_high_quality_vietnamese(good_vn_1)
    assert ok_g
    ok_e, reason_e = is_high_quality_vietnamese(english_spam)
    assert not ok_e and reason_e == "low_vn_diacritics"
    ok_s, reason_s = is_high_quality_vietnamese(short_doc)
    assert not ok_s and reason_s == "too_short"

    # Inject a real frozen benchmark prompt to verify 0-leak quarantine!
    frozen_doc = (
        "Mai mình dọn trọ. Còn một thùng rỗng, mấy cái bát và hai cái khăn tắm. Xếp sao cho bát đỡ vỡ? "
        + good_vn_1
    )

    fake_streams = {
        "fineweb2": iter([
            (good_vn_1, "<|kienthuc|>"),
            (good_vn_1, "<|kienthuc|>"),  # exact duplicate -> must dedup!
            (english_spam, "<|kienthuc|>"),
            (frozen_doc, "<|kienthuc|>"),  # frozen benchmark leak -> must block!
            (good_vn_2, "<|kienthuc|>"),
        ]),
    }
    manifest = pack_streaming_corpus(
        output_dir=tmp_path,
        target_tokens=5000,
        shard_tokens=10000,
        sources_spec="fineweb2:1.0",
        source_streams=fake_streams,
    )
    assert manifest["train_eval_overlap"] == 0
    assert manifest["frozen_leak_blocked"] == 1
    assert manifest["rejects"].get("low_vn_diacritics", 0) == 1
    assert manifest["train_docs"] + manifest["eval_docs"] == 2
    assert (tmp_path / "stage6_corpus_manifest.json").exists()
    assert (tmp_path / "sample_audit_kept_rejected.jsonl").exists()


def test_ruthless_vn_cleaner_blocks_spam_ocr_and_seo() -> None:
    gambling = (
        "Đăng ký ngay nhà cái uy tín hàng đầu châu Á với hàng trăm trò chơi tài xỉu, "
        "cá cược thể thao, nổ hũ và bắn cá đổi thưởng cực kỳ hấp dẫn mỗi ngày cho người chơi mới. "
    ) * 4
    ecom = (
        "Sản phẩm chính hãng chất lượng cao, thêm vào giỏ hàng ngay hôm nay để nhận giá khuyến mãi. "
        "Vui lòng đặt hàng ngay hoặc liên hệ hotline để được miễn phí vận chuyển toàn quốc. "
    ) * 4
    seo_repeat = ("Cách trồng rau sạch tại nhà đơn giản hiệu quả nhất hiện nay cho gia đình Việt. ") * 10
    numeric_dump = (
        "Báo cáo bảng số liệu thống kê giá sản phẩm thị trường Việt Nam trong năm nay "
        "123456 789012 345678 901234 567890 112233 445566 778899 "
    ) * 8

    assert is_high_quality_vietnamese(gambling) == (False, "hard_spam_gambling_adult")
    assert is_high_quality_vietnamese(ecom) == (False, "ecommerce_boilerplate")
    assert is_high_quality_vietnamese(seo_repeat) == (False, "seo_5gram_repeat")
    assert is_high_quality_vietnamese(numeric_dump) == (False, "numeric_table_dump")
