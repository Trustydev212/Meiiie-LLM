from collections import Counter
from copy import deepcopy
from hashlib import sha256

import pytest
from tokenizers import Tokenizer

from meiiie import build_vn_natural_dialogue as gd
from meiiie.build_sft_data import IDENTITY_EVAL_PROMPTS
from meiiie.build_sft_v6 import FROZEN


@pytest.mark.parametrize("bad", [
    "Câu chuyện mở ra một bức tranh toàn cảnh.",
    "Tôi là một người mẫu ngôn ngữ.", "Là một mô hình ngôn ngữ...",
    "Là một AI, tôi xin phép từ chối.", "Tôi là trí tuệ nhân tạo.",
    "CHẮC CHẮN RỒI!", "Hy vọng điều này giúp ích.",
    "Gửi [Tên người nhận],", "Bạn hãy tìm từ có vần với mũ.",
    "Đây là bài đảo chữ.", "anagram", "palindrome",
    "Mai mình sẽ send the invoice nhé.", "Gọi mình sau, my man.",
])
def test_rejects_bad_messages(bad):
    with pytest.raises(ValueError):
        gd.check_text(bad)


def test_clean_vietnamese_ascii_sequences():
    gd.check_text("Hai anh em mang hoa ra.")
    gd.check_text("Mai em mua rau nhé.")


def test_rebuild_and_published_distribution(tmp_path):
    manifest = gd.build(tmp_path)
    for name in [*manifest["sha256"], f"manifest_{gd.SOURCE}.json"]:
        payload = (tmp_path / name).read_bytes()
        assert payload == (gd.OUT / name).read_bytes()
        if name in manifest["sha256"]:
            assert sha256(payload).hexdigest() == manifest["sha256"][name]

    train = gd.read_rows(tmp_path / f"{gd.SOURCE}.jsonl")
    evaluation = gd.read_rows(tmp_path / f"eval_{gd.SOURCE}.jsonl")
    assert 600 <= len(train) <= 800 and len(evaluation) == 60
    assert sum(len(r["messages"]) >= 4 for r in train) / len(train) >= .4
    assert {r["family_id"] for r in train}.isdisjoint(r["family_id"] for r in evaluation)
    for rows, n in [(train, 120), (evaluation, 12)]:
        assert Counter(r["pillar"] for r in rows) == dict.fromkeys(gd.PILLARS.values(), n)
    assert manifest["verified_human_rows"] == 0


def test_real_frozen_and_legacy_indexes():
    hits, sizes = gd.frozen_index()
    assert len(sizes) == 7
    assert "IDENTITY_EVAL_PROMPTS" in hits(IDENTITY_EVAL_PROMPTS[0])
    for path in FROZEN:
        row = gd.read_rows(gd.ASSETS / path)[0]
        prompt = row["turns"][-1] if "turns" in row else row.get("prompt") or row["question"]
        assert path.split("/")[-1] in hits(prompt)
    legacy, counts = gd.legacy_index()
    for file in counts:
        row = gd.read_rows(gd.ASSETS / f"sft_v5/{file}.jsonl")[0]
        content = row["messages"][-1]["content"] if "messages" in row else row.get("prompt") or row["reference"]
        assert gd.norm(content) in legacy


def test_rejects_overlap_in_followup_and_overlong_training_target():
    tok = Tokenizer.from_file(str(gd.TOKENIZER))
    sample = next(r for rs in gd.load_cases().values() for r in rs if len(r["messages"]) == 4)
    last = sample["messages"][-1]["content"]
    with pytest.raises(ValueError, match="duplicate message"):
        gd.audit([sample], tok, lambda _: (), {gd.norm(last)}, set())
    with pytest.raises(ValueError, match="frozen overlap"):
        gd.audit([sample], tok, lambda t: ("probe",) if t == last else (), set(), set())
    overlong = deepcopy(sample)
    overlong["messages"][-1]["content"] = "Mưa về. " * 800 + "Mưa về."
    with pytest.raises(ValueError, match="packing dropped"):
        gd.audit([overlong], tok, lambda _: (), set(), set())
