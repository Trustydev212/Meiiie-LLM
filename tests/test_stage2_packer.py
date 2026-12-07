"""Unit tests for the Stage 2 Chinchilla Diamond Corpus Packer."""

from __future__ import annotations

from meiiie.pack_meiiie_1b_v4_stage2_corpus import (
    format_direct_chat_document,
    format_nghi_dialogue_document,
)


def test_format_direct_chat_document_handles_messages_and_qa() -> None:
    msg_row = {
        "messages": [
            {"role": "user", "content": "Hôm nay trời mưa buồn quá, nói gì cho đỡ chán đi."},
            {"role": "assistant", "content": "Pha ấm trà nóng, nghe tiếng mưa gõ mái tôn cũng là một thú vui."},
        ]
    }
    fmt = format_direct_chat_document(msg_row)
    assert fmt.startswith("<|hoithoai|><|user|>")
    assert "<nghi>" not in fmt
    assert "<|assistant|>Pha ấm trà nóng" in fmt

    qa_row = {
        "question_vi": "Vì sao người hay nói 'tôi nói thẳng đừng giận' lại khó nghe góp ý?",
        "answer_vi": "Vì chữ 'đừng giận' là tấm khiên họ dựng trước khi ném dao.",
    }
    fmt2 = format_direct_chat_document(qa_row)
    assert "<|hoithoai|><|user|>" in fmt2
    assert "<nghi>" not in fmt2

    bad_em = {"question_vi": "A", "answer_vi": "B — có gạch ngang dài"}
    assert format_direct_chat_document(bad_em) == ""


def test_format_nghi_dialogue_document() -> None:
    row = {
        "question_vi": "Tính 2 + 2.",
        "nghi_vi": "Cộng hai số nguyên dương: 2 + 2 = 4.",
        "answer_vi": "Kết quả là 4.",
    }
    out = format_nghi_dialogue_document(row)
    assert "<|hoithoai|><|user|>Tính 2 + 2.<|end|><|assistant|><nghi>" in out
    assert "</nghi>\nKết quả là 4.<|end|>" in out
