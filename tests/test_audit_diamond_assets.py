"""Unit tests for the Deterministic Diamond-Asset Purity Scrubber."""

from __future__ import annotations

import json
import pathlib

from meiiie.audit_diamond_assets_v1 import (
    audit_mcq_science_row,
    audit_openstax_row,
    audit_python_code_row,
    scrub_file,
)


def test_mcq_science_auditor_rejects_missing_options() -> None:
    good = {
        "question_vi": "Khí nào làm đục nước vôi trong?\n\nA. O2\nB. CO2\nC. N2\nD. H2",
        "nghi_vi": "Phân tích từng phương án: CO2 phản ứng với Ca(OH)2 tạo kết tủa trắng CaCO3.",
        "answer_vi": "Đáp án đúng là B (CO2).",
        "gold_letter": "B",
    }
    assert audit_mcq_science_row(good) == (True, "ok")

    missing_opts = {
        "question_vi": "Câu hỏi nào mô tả tốt nhất hai hệ cơ quan phối hợp duy trì cân bằng nội môi?",
        "nghi_vi": "Phương án A là sinh sản. Phương án B là thần kinh và nội tiết phối hợp.",
        "answer_vi": "Đáp án B.",
        "gold_letter": "B",
    }
    ok, reason = audit_mcq_science_row(missing_opts)
    assert ok is False
    assert reason == "missing_mcq_options_in_question"


def test_openstax_auditor_catches_stripped_mathml_holes() -> None:
    good = {
        "text": (
            "Theo định luật II Newton, gia tốc của một vật tỉ lệ thuận với hợp lực tác dụng lên nó "
            "và tỉ lệ nghịch với khối lượng: $F = ma$. Khi lực không đổi, vật chuyển động thẳng biến đổi đều."
        )
    }
    assert audit_openstax_row(good) == (True, "ok")

    hole = {
        "text": (
            "Quy tắc thương cho logarit phát biểu rằng logarit của một thương bằng hiệu các logarit. "
            "Cho bất kỳ số thực nào và các số thực dương và ta sẽ chứng minh. Đặt và Trong dạng lũy thừa, "
            "các phương trình này là và Từ đó suy ra."
        )
    }
    ok, reason = audit_openstax_row(hole)
    assert ok is False
    assert reason == "stripped_mathml_equation_hole"


def test_python_code_auditor_checks_ast() -> None:
    good = {
        "question_vi": "Viết hàm tính giai thừa của một số nguyên không âm n bằng vòng lặp.",
        "nghi_vi": "Ta khởi tạo kết quả bằng 1 rồi nhân dồn từ 2 đến n với độ phức tạp O(n).",
        "answer_vi": "```python\ndef fact(n):\n    res = 1\n    for i in range(2, n + 1):\n        res *= i\n    return res\n```",
    }
    assert audit_python_code_row(good) == (True, "ok")

    bad = {**good, "answer_vi": "```python\ndef fact(n)\n    return n\n```"}
    ok, reason = audit_python_code_row(bad)
    assert ok is False
    assert reason == "python_syntax_error"


def test_scrub_file_roundtrip(tmp_path: pathlib.Path) -> None:
    in_p = tmp_path / "in.jsonl"
    out_p = tmp_path / "out.jsonl"
    rows = [
        {
            "question_vi": "Chất nào là axit?\nA. HCl\nB. NaOH",
            "nghi_vi": "HCl là axit mạnh phân ly hoàn toàn thành H+ và Cl- trong nước.",
            "answer_vi": "Đáp án A.",
            "gold_letter": "A",
        },
        {
            "question_vi": "Chất nào là axit mạnh nhất trong danh sách dưới đây?",
            "nghi_vi": "Phương án A là HCl nên chọn A rất rõ ràng trong bài toán hóa học.",
            "answer_vi": "Đáp án A.",
            "gold_letter": "A",
        },
    ]
    in_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    rep = scrub_file(in_p, out_p, "mcq_science")
    assert rep["total"] == 2
    assert rep["kept"] == 1
    assert rep["drop_reasons"] == {"missing_mcq_options_in_question": 1}
