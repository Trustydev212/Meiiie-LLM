"""Unit tests for Phase 7 Vietnamese Logic & Anti-Slop Dialogue Factory verifiers."""

from meiiie.build_qwen4_vietnamese_soul_logic_factory_v5 import (
    has_hard_ai_slop,
    verify_vietnamese_dialogue_pair,
    verify_vietnamese_mcq_logic,
)


def test_verify_vietnamese_mcq_logic_accepts_clean_complete_mcq() -> None:
    raw = (
        "<de_bai>\nKhi trời nắng gắt, bề mặt nào dưới đây hấp thụ nhiệt nhanh nhất?\n"
        "A. Mặt nhựa đường màu đen\nB. Mặt tuyết trắng\nC. Tấm gương sáng\nD. Mái tôn sơn trắng\n</de_bai>\n"
        "<nghi>\nVật có màu tối hấp thụ bức xạ mặt trời mạnh hơn nhiều so với bề mặt sáng hoặc phản chiếu. "
        "Các phương án B, C, D đều phản xạ phần lớn ánh sáng, còn nhựa đường màu đen hấp thụ nhiệt mạnh nhất.\n</nghi>\n"
        "<tra_loi>\nĐáp án đúng là A. Mặt nhựa đường màu đen hấp thụ bức xạ nhiệt mạnh nhất.\n</tra_loi>"
    )
    out = verify_vietnamese_mcq_logic(raw, "A", num_choices=4)
    assert out is not None
    assert out["answer_letter"] == "A"
    assert "<nghi>" in out["text"]


def test_verify_vietnamese_mcq_logic_rejects_missing_options_wrong_letter_or_emdash() -> None:
    # Missing option D
    bad_opts = (
        "<de_bai>Câu hỏi thử nghiệm dài hơn hai mươi lăm ký tự.\nA. Một\nB. Hai\nC. Ba</de_bai>"
        "<nghi>Suy luận dài hơn bốn mươi ký tự để kiểm tra bước lọc phương án.</nghi>"
        "<tra_loi>Đáp án đúng là A. Hợp lý.</tra_loi>"
    )
    assert verify_vietnamese_mcq_logic(bad_opts, "A", num_choices=4) is None

    # Wrong answer letter
    wrong_ans = (
        "<de_bai>Câu hỏi thử nghiệm dài hơn hai mươi lăm ký tự.\nA. Một\nB. Hai\nC. Ba\nD. Bốn</de_bai>"
        "<nghi>Suy luận dài hơn bốn mươi ký tự để kiểm tra bước khớp đáp án.</nghi>"
        "<tra_loi>Đáp án đúng là B. Hợp lý.</tra_loi>"
    )
    assert verify_vietnamese_mcq_logic(wrong_ans, "A", num_choices=4) is None

    # Em-dash banned
    assert has_hard_ai_slop("Câu này có dấu gạch ngang dài — không được phép.")
    assert has_hard_ai_slop("Chắc chắn rồi! Đây là một câu hỏi rất hay.")


def test_verify_vietnamese_dialogue_pair_blocks_slop_and_accepts_natural_vn() -> None:
    slop = "<hoi>Hôm nay trời mưa buồn quá bạn ạ.</hoi><dap>Chắc chắn rồi! Đây là một câu hỏi rất hay. Tóm lại, mưa mang lại cảm xúc sâu lắng.</dap>"
    assert verify_vietnamese_dialogue_pair(slop) is None

    clean = (
        "<hoi>Hôm nay đi làm về gặp mưa tầm tã, người ướt nhẹp mà mệt quá.</hoi>"
        "<dap>Thay ngay đồ khô rồi làm một cốc nước gừng ấm cho đỡ cảm đã. Mưa chiều tan tầm ở mình đúng là hay thử lòng người, "
        "nhưng về được tới nhà yên ổn là coi như xong phần nặng nhất của ngày hôm nay rồi.</dap>"
    )
    res = verify_vietnamese_dialogue_pair(clean)
    assert res is not None
    assert "Người dùng:" in res["text"]


def test_phase7_source_uses_correct_zst_and_drive_signatures() -> None:
    import pathlib

    src = pathlib.Path("meiiie/build_qwen4_vietnamese_soul_logic_factory_v5.py").read_text(encoding="utf-8")
    assert "_write_zst_jsonl(rows, out_path)" in src
    assert "_write_zst_jsonl(out_path, rows)" not in src
    assert "rclone_bin, args.rclone_conf, compress=False)" in src

