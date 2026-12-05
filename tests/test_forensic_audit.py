from collections import Counter

import pytest

from meiiie import forensic_audit as audit


def test_pmi_uses_joint_suffix_log_probabilities_and_distinct_denominators():
    common = audit.choice_scores(-4.0, -3.0, 2, 9)
    rare = audit.choice_scores(-7.0, -12.0, 4, 13)
    assert common == dict(raw=-4.0, token=-2.0, byte=-4/9, pmi=-1.0)
    assert common["raw"] > rare["raw"] and rare["pmi"] == 5 > common["pmi"]
    assert audit.choice_scores(-7, -7, 4, 13)["pmi"] == 0
    with pytest.raises(ValueError):
        audit.choice_scores(-2, float("nan"), 1, 4)


def test_neutral_prompt_rescores_identical_tokens_including_leading_space(monkeypatch):
    from types import SimpleNamespace
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(audit.DEFAULT_TOKENIZER))
    calls = []

    def suffixes(model, items, pad, context, device):
        calls.append(items)
        return [-float(i+1) for i in range(len(items))]

    monkeypatch.setattr(audit, "_batched_suffix_logp", suffixes)
    row = dict(question="Nghĩa gì?", choices=["A. Lá", "B. Ba lá"], answer="B", id="x")
    rows = [row, dict(row, id="y", question="Chọn từ.", answer="A")]
    report = audit.diagnostic(SimpleNamespace(cfg=SimpleNamespace(max_seq_len=128)), tok, rows, True)
    conditional, neutral = calls
    assert neutral == [(tok.encode("Câu hỏi: \nĐáp án:").ids, tok.encode(s).ids) for s in (" Lá", " Ba lá")]
    assert conditional[2:] == [(tok.encode("Câu hỏi: Chọn từ.\nĐáp án:").ids, ids) for _, ids in neutral]
    assert [c["pmi"] for c in report["rows"][1]["choices"]] == [-2, -2]
    assert report["rows"][0]["choices"][0]["bytes"] == len(" Lá".encode())
    assert report["rows"][1]["pred"]["pmi"] == 0


def test_subject_groups_use_question_counts():
    rows = [dict(id=rid, pred=dict(byte=0), gold=gold)
            for rid, gold in [("01-1", 0), ("01-2", 0), ("02-1", 1), ("34-1", 1), ("40-1", 0)]]
    assert audit.aggregate(rows)["01"] == [2, 2]
    assert audit.aggregate(rows, audit.subject_group) == {
        "STEM": [2, 3], "Literature, history, geography, civics": [0, 1], "Law, economics and other": [1, 1]}
    board = audit.leaderboard(audit.aggregate(rows))
    assert [r["id"] for r in board] == ["01", "40", "02", "34"]
    assert board[0]["subject"] == "Elementary mathematics"


def test_length_bias_is_within_question_and_ties_are_explicit():
    rows = [dict(pred=dict(byte=0, pmi=1), gold=1, choices=[dict(bytes=x, tokens=1), dict(bytes=y, tokens=1)])
            for x, y in [(10, 2), (100, 92), (5, 5)]]
    s = audit.summarize(rows)
    assert s["byte"]["length_pick_r"] == pytest.approx((2/3)**0.5)
    assert s["pmi"]["length_pick_r"] == pytest.approx(-s["byte"]["length_pick_r"])
    assert (s["byte"]["longer"], s["byte"]["equal"], s["byte"]["shorter"]) == (2, 1, 0)
    assert s["byte"]["token_pick_r"] is None and s["byte"]["random_wrong_expected_longer"] == 2
    assert s["pmi"]["fixed"] == s["pmi"]["correct"] == 3


@pytest.mark.parametrize("rid,cat,prompt,reply,raw,strict,label", [
    ("mt-syn-2", "vn_syntax", "Ai giữ sách?", "Hùng mượn sách của Lan.", True, False, "role swap or unresolved role"),
    ("mt-syn-2", "vn_syntax", "Ai giữ sách?", "Lan.", True, True, None),
    ("ho-fact-1", "fact_unseen", "Ai viết Làng?", "Mình là Meiiie.", False, False, "identity hijack"),
    ("ho-fact-2", "fact_unseen", "Ai là nhân vật chính?", "Chị Dậu. Sách được viết vào năm 1948.",
     True, True, "factual hallucination"),
    ("ho-math-4", "constraint_math", "Cá có sống dưới nước không?", "Cá có sống dưới nước không?",
     False, False, "format violation"),
])
def test_classification_preserves_raw_result(rid, cat, prompt, reply, raw, strict, label):
    result = audit.classify(dict(id=rid, cat=cat, prompt=prompt, generation=reply, passed=raw))
    assert result["strict"] == strict and result["passed"] == raw
    assert result["generation"] == reply
    if label:
        assert label in result["labels"]
    else:
        assert result["labels"] == []


def test_blind_slice_replays_each_models_own_history(monkeypatch):
    calls = []

    def greedy(model, tok, history, device, budget):
        calls.append(history.copy())
        return f"reply-{len(calls)}", 2, True

    monkeypatch.setattr(audit, "greedy_reply", greedy)
    snapshot = audit.blind_snapshot(None, None, {})
    rows = snapshot["results"]
    assert sorted(Counter(r["cat"] for r in rows).values()) == [4]*5
    assert len({r["id"] for r in rows}) == 20
    for i, history in enumerate(calls):
        if len(history) > 1:
            assert history[-2] == dict(role="assistant", content=f"reply-{i}")
    assert {r["id"] for r in rows} == {f"ab1-{i+j:03}" for i in (0, 25, 50, 75) for j in range(1, 6)}
