"""Unit tests for Phase 3 Qwen4-MTP Factory verifiers (MetaMath numeric + Python AST syntax + anti-slop)."""

from __future__ import annotations

from meiiie.build_qwen4_math_code_logic_factory_v3 import (
    VN_CULTURAL_IRONY_SEEDS,
    extract_metamath_numeric_gold,
    verify_vietnamese_code_solution,
)


def test_metamath_numeric_extractor() -> None:
    assert extract_metamath_numeric_gold("So x = 14.\nThe answer is: 14") == "14"
    assert extract_metamath_numeric_gold("Thus total = 1,250.\n#### 1,250") == "1250"
    assert extract_metamath_numeric_gold("The answer is: \\frac{1}{2}") is None
    assert len(VN_CULTURAL_IRONY_SEEDS) >= 30


def test_python_code_ast_verifier_accepts_clean_and_rejects_broken_or_slop() -> None:
    good = (
        "<de_bai>Viết hàm Python kiểm tra xem một số nguyên dương có phải là số nguyên tố hay không.</de_bai>\n"
        "<nghi>Số nguyên nhỏ hơn 2 không phải số nguyên tố. Ta chỉ cần duyệt các ước lẻ từ 3 đến căn bậc hai "
        "của n để đạt độ phức tạp O(sqrt(n)), tránh kiểm tra thừa.</nghi>\n"
        "<tra_loi>Dưới đây là cài đặt ngắn gọn đạt O(sqrt(n)):\n"
        "```python\n"
        "def la_so_nguyen_to(n: int) -> bool:\n"
        "    if n < 2:\n"
        "        return False\n"
        "    if n % 2 == 0:\n"
        "        return n == 2\n"
        "    i = 3\n"
        "    while i * i <= n:\n"
        "        if n % i == 0:\n"
        "            return False\n"
        "        i += 2\n"
        "    return True\n"
        "```\n"
        "</tra_loi>"
    )
    res = verify_vietnamese_code_solution(good)
    assert res is not None
    assert "def la_so_nguyen_to" in res["code_python"]

    broken_syntax = good.replace("def la_so_nguyen_to(n: int) -> bool:", "def la_so_nguyen_to(n: int -> bool")
    assert verify_vietnamese_code_solution(broken_syntax) is None

    slop_code = good.replace("tránh kiểm tra thừa.", "điều này không chỉ tối ưu mà còn mang đến những giá trị nhân văn sâu sắc.")
    assert verify_vietnamese_code_solution(slop_code) is None
