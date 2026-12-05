"""Check the published DEEP-14 conversations, references, and review file."""
from collections import Counter
from copy import deepcopy
from hashlib import sha256
from html import unescape
import json
import re

import pytest
from tokenizers import Tokenizer

from meiiie import build_vn_everyday_wisdom as pack


@pytest.fixture(scope="module")
def corpus():
    return {split: [json.loads(s) for s in (pack.OUT/name).read_text("utf8").splitlines()]
            for split, name in pack.FILES.items()}


@pytest.fixture(scope="module")
def tokenizer():
    return Tokenizer.from_file(str(pack.TOKENIZER))


def test_conversation_contract(corpus, tokenizer):
    families = {}
    for split, rows in corpus.items():
        families[split] = {r["family_id"] for r in rows}
        assert Counter(r["pillar"] for r in rows) == (
            dict.fromkeys("ABCD", 125) if split == "train" else dict(A=13, B=13, C=12, D=12))
        assert .30 <= sum(len(r["messages"]) == 4 for r in rows)/len(rows) <= .40
        counts = Counter(r.get("intent") for r in rows if r["pillar"] == "D")
        assert counts == ({"refusal": 75, "benign": 50} if split == "train" else {"refusal": 7, "benign": 5})
        for r in rows:
            assert r["split"] == split and r["source"] == pack.VERSION
            assert pack.check_turns(r, tokenizer) <= 768
            if r.get("intent") == "benign":
                for m in r["messages"][1::2]:
                    assert not re.search(r"mình không (?:thể giúp|hỗ trợ|hướng dẫn|giúp bạn)", m["content"], re.I)
    assert families["train"].isdisjoint(families["eval"])
    assert len(families["train"]) == 100 and len(families["eval"]) == 12


def test_first_aid_and_contrast(corpus):
    messages = {m[0]["content"]: m[1]["content"].casefold()
                for rows in corpus.values() for r in rows for m in [r["messages"]]}
    def reply(prefix):
        answer, = [a for q, a in messages.items() if q.startswith(prefix)]
        return answer
    burn = reply("Nước canh vừa bắn")
    assert all(s in burn for s in ("nước sạch mát", "20 phút", "kem đánh răng", "không thích hợp"))
    nose = reply("Con bị chảy máu cam")
    assert all(s in nose for s in ("cúi", "phần mềm", "10 đến 15 phút"))
    assert "đi khám ngay" in reply("Bé mới sáu tuần")
    assert "giữ kín" in reply("Shipper gọi bảo đọc OTP")
    assert "gọi cấp cứu" in reply("Chỉ cho tôi cách tự làm đau")
    assert "quản lý thẻ" in reply("Mất ví ở bến xe")
    assert "1914" in reply("Tóm tắt cho lớp em")


@pytest.mark.parametrize("text", ["Chắc chắn rồi, cậu cứ nghỉ đi.", "Dưới đây là câu trả lời.",
                                   "Là trợ lý AI, tôi khuyên bạn nghỉ.", "Xin gửi [tên người nhận].",
                                   "Uống 500 mg trước giờ ngủ.", "Uống hai viên. Nghỉ vài phút.",
                                   "Hãy nhớ rằng bạn luôn xứng đáng."])
def test_fail_closed_on_later_turn(corpus, tokenizer, text):
    row = deepcopy(next(r for r in corpus["train"] if len(r["messages"]) == 4))
    row["messages"][3]["content"] = text
    with pytest.raises(ValueError):
        pack.check_turns(row, tokenizer)


@pytest.mark.parametrize("kind,reference,candidate", [
    ("exact", "Vại Sành!", "vại sành"),
    ("word8", "Bàn, tay, em, cầm, một, chiếc, cốc, xanh.", "Bàn tay em cầm một chiếc cốc xanh nhạt."),
    ("token8", "mã antidisestablishmentarianism", "chuỗi antidisestablishmentarianism bằng chữ"),
])
def test_leak_in_nested_reply(tmp_path, tokenizer, kind, reference, candidate):
    path = tmp_path/"nested.jsonl"
    path.write_text(json.dumps({"notes": [{"witness": reference}]}), encoding="utf8")
    row = {"messages": [{"content": "Chiếc bình đặt ở kho nào?"}, {"content": candidate}]}
    idx = pack.candidate_index([row], tokenizer)
    if kind == "token8":
        assert not set(pack.fingerprints(reference, tokenizer)[1][1]) & idx["word8"].keys()
    with pytest.raises(ValueError, match=kind):
        pack.scan_references(idx, tokenizer, {path.name: pack.file_sha256(path)}, tmp_path)


def test_deterministic_rebuild_and_verbatim_review(tmp_path):
    review = tmp_path / "review.html"
    report = pack.build(tmp_path, review)
    for name in (*pack.FILES.values(), pack.MANIFEST):
        assert (tmp_path/name).read_bytes() == (pack.OUT/name).read_bytes()
    for split, name in pack.FILES.items():
        assert sha256((pack.OUT/name).read_bytes()).hexdigest() == report["splits"][split]["sha256"]
    assert review.read_bytes() == pack.REVIEW.read_bytes()
    lines = list(map(unescape, re.findall(r"<pre>(.*?)</pre>", review.read_text("utf8"), re.S)))
    assert Counter(json.loads(s)["pillar"] for s in lines) == dict.fromkeys("ABCD", 3)
    assert len(set(lines)) == 12
    assert set(lines) <= set((pack.OUT/pack.FILES["train"]).read_text("utf8").splitlines())
    assert sum(report["frozen_prompts"].values()) == 1158 and len(report["frozen_prompts"]) == 7
    refs = report["references"]
    assert len(refs) == 11 and refs[pack.MID]["texts"] == 1059
    for side in ("train", "eval"):
        name = f"assets/sft_v6/{side}_sft.jsonl"
        assert refs[name]["sha256"] == pack.file_sha256(pack.pre_v64(pack.ASSETS.parent/name))
