"""CPU-only reward contracts, adversarial replies and frozen VIVID regressions."""

from collections import Counter
from decimal import Decimal, localcontext
from hashlib import sha256
import json
import unicodedata

import pytest

from meiiie import build_vivid_bench as vivid
from meiiie.build_sft_v5 import VIQUAD_UNANSWERABLE_REPLIES
from meiiie.post_train import luc_bat_verifiable_reward
from meiiie.verifiers_vn import (
    best_of_n_rerank, verify_format_constraint, verify_grounded_reading,
    verify_luc_bat, verify_math_answer, verify_math_numeric,
)


POEM = ("Trăm năm trong cõi người ta,\nChữ tài chữ mệnh khéo là ghét nhau.\n"
        "Trải qua một cuộc bể dâu,\nNhững điều trông thấy mà đau đớn lòng.")
MATH = "Quầy bán hai chiếc khăn. Cả hai giá bao nhiêu?"
PASSAGE = "Hôm qua Lan đến Huế. Mai ở Vĩnh Long."
QUESTION = "Hôm qua Lan tới đâu?"


@pytest.mark.parametrize("prefix", [0, 2])
def test_luc_bat_delegates_on_valid_poem(prefix):
    expected = luc_bat_verifiable_reward(POEM, prefix_lines=prefix)
    assert 0.90 < expected <= 1.0
    assert verify_luc_bat(unicodedata.normalize("NFD", POEM), prefix) == expected


def test_luc_bat_no_prefix_credit_or_hidden_tail():
    prefix, second, third, fourth = POEM.splitlines()
    assert verify_luc_bat(POEM) == verify_luc_bat(POEM, 2)
    assert verify_luc_bat(prefix + "\n" + second) == -1.0
    assert verify_luc_bat("\n".join([prefix, second, "mây", "gió"])) < 0.10
    for extra in ([prefix, second], [prefix.replace(" ", ", "), fourth],
                  [third, third], [third, fourth, "Đáp án khác."]):
        assert verify_luc_bat("\n".join([prefix, second, *extra])) == -1.0


def test_single_line_prefix_allows_a_three_line_poem():
    poem = "\n".join(POEM.splitlines()[:3])
    score = luc_bat_verifiable_reward(poem, min_lines=3, prefix_lines=1)
    assert score > -1.0
    assert verify_luc_bat(poem, prefix_lines=1) == score


@pytest.mark.parametrize("reply,expected,unit,score", [
    ("120.000 đồng", 120000, "đồng", 1.0),
    ("Đáp số: 120.000 VNĐ.", 120000, "đồng", 1.0),
    ("Kết quả là 12,5 kg.", 12.5, "kg", 1.0),
    ("60 nghìn", 60000, None, 1.0),
    ("60 ngàn đồng", 60000, "đồng", 1.0),
    ("1,25 triệu ₫", 1250000, "VND", 1.0),
    ("-1.234.567,89", Decimal("-1234567.89"), None, 1.0),
    ("0", 0, None, 1.0),
    ("+12.5", "12,5", None, 1.0),
    ("0.125", Decimal("0.125"), None, 1.0),
    ("12kg", 12, "kg", 1.0),
    ("60 đồng", 60000, "đồng", -0.5),
    ("-12", 12, None, -0.5),
    ("12 m", 12, "cm", -1.0),
    ("12 cm", 12, "m", -1.0),
    ("12", 12, "kg", -1.0),
    ("12,4.5", 12.45, None, -1.0),
    ("120..000", 120000, None, -1.0),
    ("12 34", 1234, None, -1.0),
    ("NaN", 0, None, -1.0),
    ("", 0, None, -1.0),
    ("12 hoặc 13", 12, None, -1.0),
    ("Không phải 12.", 12, None, -1.0),
    ("12. Nhưng đáp số lại là 10.", 12, None, -1.0),
    ("12. Hy vọng điều này hữu ích!", 12, None, -1.0),
    ("<|assistant|>12", 12, None, -1.0),
    (MATH + " 12", 12, None, -1.0),
])
def test_math(reply, expected, unit, score):
    reward = verify_math_answer(MATH, reply, expected, unit)
    assert type(reward) is float and reward == score


def test_math_never_rounds_a_near_miss():
    with localcontext() as ctx:
        ctx.prec = 3
        assert verify_math_answer(MATH, "123456789012345601", 123456789012345600) == -0.5
        assert verify_math_answer(MATH, "123456789012345678,9 nghìn", 123456789012345678900) == 1.0


def test_worked_curriculum_and_numeric_only_rlvr_contracts():
    family = "math_logic_vn_v1/hinh_hoc/rect/tham"
    gold = "Diện tích tấm thảm bằng 11615 cm²."
    work = "115 × 101 = 11500 + 115 = 11615. "
    for ending in ("11615 cm².", gold, "Vậy diện tích tấm thảm là 11615 cm²."):
        assert verify_math_numeric("?", work + ending, gold, family)
        assert verify_math_numeric("?", ending, work + gold, family)
    for ending in ("11616 cm².", "11500 cm².", "11615 cm.", "Không phải 11615 cm².",
                   "11615 cm² hoặc 11616 cm².", "11615 cm². Thực ra là 11500 cm²."):
        assert not verify_math_numeric("?", work + ending, work + gold, family)
    assert verify_math_numeric(work + gold, expected=11615) == -1
    assert verify_math_numeric("11615", expected=11615) == 1
    assert not verify_math_numeric("?", work + "11615", "11615", "math/digits/gach")
    assert verify_math_numeric("?", "380 × 20 / 100 = 76. Vậy phần tăng thêm là 76 kg nấm rơm.",
                               "Tăng thêm 76 kg nấm rơm.", "math/increase/nam_rom")
    assert verify_math_numeric("?", "Lan", "Cây của Lan cao nhất.", "math/height/cay_oi")
    assert not verify_math_numeric("?", "Cây", "Cây của Lan cao nhất.", "math/height/cay_oi")


@pytest.mark.parametrize("kind,n,reply,score", [
    ("one_word_yes_no", None, " CÓ. ", 1.0),
    ("one_word_yes_no", None, "Không", 1.0),
    ("one_word_yes_no", None, "Có ạ", -1.0),
    ("one_word_yes_no", None, "Không?", -1.0),
    ("single_number", None, "-12,5", 1.0),
    ("single_number", None, "120.000", 1.0),
    ("single_number", None, "1 2", -1.0),
    ("single_number", None, "1 kg", -1.0),
    ("exact_n_comma_items", 3, "Đà Lạt, Huế, Hà Nội", 1.0),
    ("exact_n_comma_items", 3, "Huế,Huế,Hà Nội", -1.0),
    ("exact_n_comma_items", 3, "Huế,, Hà Nội", -1.0),
    ("exact_n_comma_items", 2, "Huế, Hà Nội,", -1.0),
    ("exact_n_comma_items", 2, "Huế, !!!", -1.0),
    ("exact_n_comma_items", 2, "Huế; Hà Nội", -1.0),
    ("max_words", 3, "Trời mưa rồi.", 1.0),
    ("max_words", 2, "Trời-mưa-rồi", -1.0),
    ("max_words", 2, "…", -1.0),
    ("max_words", 5, "mai mai mai mai", -1.0),
    ("max_words", 30, "Tôi có vé, tôi không có vé.", -1.0),
    ("max_words", 10, "Có và không", -1.0),
    ("max_words", 30, "Trong bối cảnh hiện nay, trời mưa.", -1.0),
    ("max_words", 30, "Tôi là một mô hình ngôn ngữ.", -1.0),
    ("max_words", 5, "mây\u200btrắng", -1.0),
])
def test_format(kind, n, reply, score):
    spec = kind if n is None else {"type": kind, "n": n}
    assert verify_format_constraint("Làm theo yêu cầu.", reply, spec) == score


def test_short_prompt_echo_and_invalid_spec():
    assert verify_format_constraint("Nhắc lại!", "Nhắc lại", {"type": "max_words", "n": 9}) == -1.0
    for spec in ("unknown", "max_words", {"type": "exact_n_comma_items", "n": True},
                 {"type": "max_words", "n": 0}):
        with pytest.raises(ValueError):
            verify_format_constraint("Đếm", "ba", spec)


@pytest.mark.parametrize("reply,score", [
    ("Huế.", 1.0), ("  HUẾ  ", 1.0), ("Huế, rồi đi Đà Nẵng.", -1.0),
    ("Không phải Huế.", -1.0), ("Huế?", -1.0), ("Mai", -1.0),
    ("Hà Nội", -1.0), ("Không đủ thông tin.", -1.0), (QUESTION, -1.0),
    (PASSAGE, -1.0), ("", -1.0),
])
def test_grounded_gold_and_passage_required(reply, score):
    assert verify_grounded_reading(PASSAGE, QUESTION, reply, ["Huế", "Hà Nội"]) == score


def test_grounded_span_boundaries_and_context_copy():
    assert verify_grounded_reading(PASSAGE, QUESTION, "An", ["An"]) == -1.0
    assert verify_grounded_reading(PASSAGE, QUESTION, PASSAGE, [PASSAGE]) == -1.0
    assert verify_grounded_reading("An đạt -5 điểm.", "Được mấy điểm?", "5", ["5"]) == -1.0
    assert verify_grounded_reading("An đạt 12,5 điểm.", "Được mấy điểm?", "5", ["5"]) == -1.0
    assert verify_grounded_reading("Mức đo -5 độ.", "Nhiệt độ?", "-5", ["-5"]) == 1.0


@pytest.mark.parametrize("reply", [
    *VIQUAD_UNANSWERABLE_REPLIES, "Không đủ dữ kiện.", "Không rõ.",
    "Đoạn trích không nói rõ.", "Không có thông tin trong đoạn văn.",
    "Văn bản trên không đề cập đến chi tiết đó.",
])
def test_grounded_abstentions(reply):
    assert verify_grounded_reading(PASSAGE, QUESTION, reply, [], True) == 1.0


@pytest.mark.parametrize("reply", [
    "Không rõ, có lẽ là Huế.", "Huế", PASSAGE, QUESTION, "Không rõ?", "Đoạn văn không cung cấp.",
])
def test_impossible_rejects_guess_and_copy(reply):
    assert verify_grounded_reading(PASSAGE, QUESTION, reply, ["Huế"], True) == -1.0


def test_rerank_calls_once_and_breaks_ties_by_input_order():
    seen = []

    def reward(reply):
        seen.append(reply)
        return verify_math_answer(MATH, reply, 60000)

    candidates = ["10", "60 nghìn", "60000", "Chắc là 60000 hoặc 59000"]
    assert best_of_n_rerank(iter(candidates), reward) == "60 nghìn"
    assert seen == candidates
    assert best_of_n_rerank(["a", "b"], lambda _: -1.0) == "a"
    with pytest.raises(ValueError):
        best_of_n_rerank([], reward)
    for invalid in (float("nan"), float("inf"), 1.01, -1.01):
        with pytest.raises(ValueError):
            best_of_n_rerank(["a"], lambda _: invalid)


def test_overlap_checks_nested_fields_punctuation_diacritics_and_boundaries(tmp_path):
    record = {"messages": [{"content": "Ví dụ: CƠM, sung — cháo giền!"}], "meta": ["Đồng nai"]}
    for name in ("train_sft", "eval_sft"):
        (tmp_path / f"{name}.jsonl").write_text(json.dumps(record), encoding="utf-8")
    hits, counts = vivid.sft_overlap(["com sung chao gien", "đồng nai", "sung chá", "lúa"], [tmp_path])
    assert hits == {"com sung chao gien", "dong nai"}
    assert sum(counts.values()) == 2
    with pytest.raises(ValueError, match="Missing train/eval"):
        vivid.sft_overlap([], [tmp_path / "missing"])


def test_frozen_vivid_schema_balance_and_bytes():
    data = vivid.OUTPUT.read_bytes()
    assert sha256(data).hexdigest() == vivid.FROZEN_SHA256
    rows = list(map(json.loads, data.decode("utf-8").splitlines()))
    assert len({r["id"] for r in rows}) == len({r["question"] for r in rows}) == len(rows) == 200
    assert Counter(r["answer"] for r in rows) == dict.fromkeys("ABCD", 50)
    assert len({choice[3:].casefold() for r in rows for choice in r["choices"]}) == 800
    for row in rows:
        assert row["question"].startswith(vivid.STEM)
        assert [c[:3] for c in row["choices"]] == ["A. ", "B. ", "C. ", "D. "]
        assert len({len(c[3:].split()) for c in row["choices"]}) == 1


def test_shipped_vivid_clues_and_choices_are_absent_from_current_sft():
    rows = map(json.loads, vivid.OUTPUT.read_text(encoding="utf-8").splitlines())
    phrases = []
    for row in rows:
        phrases.append(row["question"].removeprefix(vivid.STEM))
        phrases.extend(choice[3:] for choice in row["choices"])
    hits, _ = vivid.sft_overlap(phrases, [vivid.ASSETS / "sft_v5", vivid.ASSETS / "sft_v6"])
    assert not hits
