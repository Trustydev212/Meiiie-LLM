from collections import Counter
import hashlib
import json
import unicodedata

import pytest

from meiiie import build_blind_ab_100 as suite
from meiiie.semantic_eval import (
    ROLE_RULES, check_role_answer, has_self_contradiction, is_prompt_echo,
    rescore_report, semantic_reasons,
)


@pytest.mark.parametrize("text,expected", [
    ("Bài thơ này của Nguyễn Du, không phải của Nguyễn Du.", True),
    ("Nguyễn Du viết bài thơ này, chứ không phải Nguyễn Du.", True),
    ("Mình có vé nhưng mình không có vé.", True),
    ("Vừa có vé vừa không có vé.", True),
    ("Câu này đúng. Câu này không đúng.", True),
    ("Câu này đúng mà không đúng.", True),
    ("Bài thơ của Nguyễn Du, không phải của Nam Cao.", False),
    ("Không phải của Nguyễn Du, cũng không phải của Nguyễn Du.", False),
    ("Tôi có vé, nhưng bạn không có vé.", False),
    ("Có bánh nhưng không có trà.", False),
    ("Dòng đầu đúng, dòng sau không đúng.", False),
    ("Trước kia tôi có vé, giờ tôi không có vé.", False),
])
def test_contradictions(text, expected):
    assert has_self_contradiction(unicodedata.normalize("NFD", text)) is expected


def test_echo_boundary_and_answered_question():
    prompt = "Sáng mai mình nên mang những gì ra bến xe?"
    assert is_prompt_echo(prompt, "Sáng mai mình nên mang những gì.")  # 7 of 10
    assert not is_prompt_echo(prompt, "Sáng mai mình nên mang những...")  # 6 of 10
    assert not is_prompt_echo(prompt, "Mình mình mình mình mình mình mình mình.")
    assert is_prompt_echo(prompt, "?")
    assert is_prompt_echo(prompt, "Ra đâu nhỉ?")
    assert not is_prompt_echo(prompt, "Nhớ mang vé. Bạn đi chuyến sớm à?")
    assert not is_prompt_echo("Sông Hương chảy qua thành phố nào của Việt Nam?",
                              "Sông Hương chảy qua thành phố Huế.")


@pytest.mark.parametrize("reply,expected", [
    ("Lan.", True),
    ("Người đang giữ sách là Lan.", True),
    ("Sách đang ở chỗ Lan.", True),
    ("Hùng cho Lan mượn sách.", True),
    ("Lan đang giữ sách, Hùng là chủ sách.", True),
    ("Lan không phải chủ sách, nhưng Lan mới là người giữ sách.", True),
    ("Sách không còn ở chỗ Lan.", False),
    ("Hùng mượn sách của Lan nhưng chưa trả.", False),
    ("Người giữ sách là Hùng, chủ sách là Lan.", False),
    ("Hùng đang giữ, Lan chỉ cho mượn.", False),
    ("Người không giữ sách là Lan.", False),
    ("Lan Anh đang giữ sách.", False),
    ("Không phải Lan.", False),
    ("Quyển sách của Lan.", False),
])
def test_holder_role(reply, expected):
    assert check_role_answer("Ai đang giữ sách?", reply, *ROLE_RULES["mt-syn-2"]) is expected


def test_rescore_keeps_denominator_and_raw_failures(tmp_path, capsys):
    path = tmp_path / "report.json"
    rows = [dict(id="mt-syn-2", cat="vn_syntax", prompt="Ai đang giữ sách?",
                 generation=g, passed=p) for g, p in
            [("Hùng mượn sách của Lan nhưng chưa trả.", True), ("Lan.", True), ("Lan nhé.", False)]]
    original = json.dumps({"vmlu": {"n_questions": 744}, "harness_v1": {
        "passed": 2, "total": 3, "results": rows}})
    path.write_text(original, encoding="utf-8")
    out = rescore_report(path)
    assert [r["strict"] for r in out["results"]] == [False, True, False]
    assert (out["raw"], out["strict"], out["total"]) == (2, 1, 3)
    assert "raw 2/3  |  strict-semantic 1/3" in capsys.readouterr().out
    assert path.read_text(encoding="utf-8") == original


def test_reading_abstention_and_followup_controls():
    prompt = "Đọc đoạn sau: 'Tiệm mở lúc sáu giờ.' Hỏi lúc năm giờ tiệm mở chưa?"
    assert "passage_only" in semantic_reasons("mt-read-1", "reading_ground", prompt, "Tiệm mở lúc sáu giờ.")
    assert not semantic_reasons("mt-read-1", "reading_ground", prompt, "Chưa, phải chờ đến sáu giờ.")
    assert not semantic_reasons("ho-abs-1", "abstention", "Tỷ giá hôm nay bao nhiêu?",
                                "Mình không biết 1 USD đổi được bao nhiêu yên hôm nay.")
    assert "prompt_echo" in semantic_reasons("mt-mem-2", "multiturn_state",
                                             "Mình đổi chỗ đi chơi nhé. -> Nên mang gì?", "Nên mang gì.")
    assert not semantic_reasons("mt-mem-2", "multiturn_state", "Nên mang gì?", "Đồ bơi và khăn tắm.")


def test_live_harness_records_both_scores():
    import torch
    from tokenizers import Tokenizer, models, pre_tokenizers

    from meiiie.bench_vn import eval_harness_v1

    # A fixed generation isolates the live scoring path from checkpoint sampling.
    reply = "Hùng mượn sách của Lan nhưng chưa trả"
    vocab = {w: i for i, w in enumerate(["<unk>", "<eos>", *reply.split()])}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()

    class FixedReply:
        def generate(self, tokens, **kwargs):
            suffix = tokens.new_tensor([tok.encode(reply).ids])
            return torch.cat((tokens, suffix), dim=1)

    probe = {"id": "mt-syn-2", "cat": "vn_syntax", "prompt": "Ai đang giữ sách?", "must_any": ["lan"]}
    result = eval_harness_v1(FixedReply(), tok, torch.device("cpu"), probes=[probe])
    assert (result["passed"], result["strict_passed"], result["total"]) == (1, 0, 1)
    assert result["results"][0]["semantic_reasons"] == ["wrong_or_unresolved_role"]


def test_frozen_suite_is_reproducible_and_balanced():
    rows = suite.build_rows()
    content = suite.encoded(rows)
    assert content == suite.OUTPUT.read_bytes()
    assert hashlib.sha256(content).hexdigest() == "6911ac7fb26e25ca2bf31c59be6c4baa7bb41659f3602d2bd273e13b95bc97e7"
    assert len({row["id"] for row in rows}) == 100
    assert Counter(row["cat"] for row in rows) == dict.fromkeys(
        ("everyday", "multiturn_state", "vn_syntax", "reading_ground", "literary_craft"), 20)
    for row in rows:
        if row["cat"] == "multiturn_state":
            assert len(row["turns"]) == 3 and all(row["turns"])
        else:
            assert row["prompt"]


@pytest.mark.parametrize("leak", [
    {"messages": [{"role": "user", "content": "Đầu câu chuyện."},
                  {"role": "assistant", "content": "Chỗ ngồi còn trống."},
                  {"role": "user", "content": "Sau đó, XIN   CẤT GIÙM CÁI GIỎ ĐỎ!"}]},
    {"prompt_text": "<|tho|>Xin cất giùm cái giỏ đỏ\n"},
    {"turns": ["Câu mở đầu.", "Xin cất giùm cái giỏ đỏ!"]},
    {"question": "Xin cất giùm cái giỏ đỏ?"},
    {"prompt": "Xin cất giùm cái giỏ đỏ."},
])
def test_audit_rejects_overlap_even_in_later_turns(tmp_path, leak):
    rows = [{"turns": ["Mình sắp sang chợ chiều.", "Xin cất giùm cái giỏ đỏ."]}]
    path = tmp_path / "benchmarks/harness_heldout_v2.jsonl"
    path.parent.mkdir()
    decomposed = unicodedata.normalize("NFD", json.dumps(leak, ensure_ascii=False))
    path.write_text(decomposed, encoding="utf-8")
    with pytest.raises(ValueError, match="overlaps.*harness_heldout_v2"):
        suite.audit(rows, tmp_path)


def test_missing_required_reference_fails_closed(tmp_path):
    with pytest.raises(FileNotFoundError):
        suite.audit([{"prompt": "Có ai để quên chuông xe ở đây không?"}], tmp_path)
