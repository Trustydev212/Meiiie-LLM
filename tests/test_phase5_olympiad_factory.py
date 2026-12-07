"""Unit tests for Phase 5 Olympiad Math + FineMath-4+ + CodeFeedback verifiers."""

from __future__ import annotations

from meiiie.build_qwen4_olympiad_math_finemath_code_v4 import (
    extract_numinamath_numeric_boxed,
    verify_finemath_vietnamese_textbook,
)


def test_extract_numinamath_numeric_boxed() -> None:
    assert extract_numinamath_numeric_boxed("Therefore the answer is \\boxed{42}.") == "42"
    assert extract_numinamath_numeric_boxed("Step 1 \\boxed{3}, final \\boxed{-12.5}") == "-12.5"
    assert extract_numinamath_numeric_boxed("Final \\boxed{1,250}") == "1250"
    assert extract_numinamath_numeric_boxed("Symbolic \\boxed{\\frac{1}{2}}") is None
    assert extract_numinamath_numeric_boxed("No boxed answer") is None


def test_verify_finemath_vietnamese_textbook() -> None:
    src = (
        "To solve the quadratic equation $x^2 - 5x + 6 = 0$, we factor the left-hand side into "
        "$(x - 2)(x - 3) = 0$. Setting each factor equal to zero gives the two roots $x = 2$ and $x = 3$."
    )
    good_vi = (
        "Để giải phương trình bậc hai $x^2 - 5x + 6 = 0$, ta phân tích vế trái thành nhân tử: "
        "$(x - 2)(x - 3) = 0$. Khi cho từng thừa số bằng 0, ta thu được hai nghiệm phân biệt của "
        "phương trình là $x = 2$ và $x = 3$. Phương pháp phân tích đa thức này giúp kiểm tra nhanh "
        "tổng và tích hai nghiệm theo định lý Viète mà không cần tính biệt thức Delta."
    )
    res = verify_finemath_vietnamese_textbook(good_vi, src)
    assert res is not None
    assert res["lint_score"] == 1.0

    bad_em = good_vi + " — một kết quả thú vị."
    assert verify_finemath_vietnamese_textbook(bad_em, src) is None

    bad_hole = (
        "Để giải phương trình bậc hai, ta phân tích thành nhân tử. Đặt và Trong dạng tích, "
        "các phương trình này là và Từ đó suy ra nghiệm của bài toán đại số lớp chín một cách dễ dàng."
    )
    assert verify_finemath_vietnamese_textbook(bad_hole, src) is None
