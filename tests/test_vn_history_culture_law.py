"""Exercise the published DEEP-11 files and the leakage detector with positive controls."""
from collections import Counter
from hashlib import sha256
import json

import numpy as np
import pytest
from tokenizers import Tokenizer

from meiiie import build_vn_history_culture_law as pack


def shipped(split):
    return [json.loads(s) for s in (pack.OUT/pack.FILES[split]).read_text("utf8").splitlines()]


def test_published_split_and_followups():
    families = {}
    for split, quotas in (("train", (125, 125, 125, 125)), ("eval", (13, 13, 12, 12))):
        rows = shipped(split)
        assert Counter(r["pillar"] for r in rows) == dict(zip("ABCD", quotas))
        families[split] = {r["family_id"] for r in rows}
        for p in "ABCD":
            group = [r for r in rows if r["pillar"] == p]
            assert 0.28 <= sum(len(r["messages"]) == 4 for r in group)/len(group) <= 0.42
        for r in rows:
            assert r["split"] == split and r["source_keys"]
            assert [m["role"] for m in r["messages"]] in (
                ["user", "assistant"], ["user", "assistant", "user", "assistant"])
    assert families["eval"].isdisjoint(families["train"])
    assert len(families["eval"]) == 8


def test_historical_roles_and_dates_in_actual_answers():
    replies = {r["messages"][0]["content"]: " ".join(m["content"] for m in r["messages"][1::2])
               for r in shipped("train")}
    anchors = {
        "Tên Đại La và Thăng Long": ("1010", "Lý Thái Tổ", "từ Hoa Lư đến Đại La", "Thăng Long"),
        "Ba lần chống Mông Nguyên": ("1258", "1285", "1287", "1288"),
        "Ba tấm thẻ ghi 938": ("Nam Hán", "Tống", "Nguyên"),
        "Em ghi Ngô Quyền thắng quân Nguyên": ("Ngô Quyền", "938", "1288", "Lê Hoàn", "Tống"),
        "Thống nhất đất nước năm 1975": ("1975", "1976"),
        "Nguyễn Ánh có phải tên trước": ("Nguyễn Huệ lấy niên hiệu Quang Trung",
                                        "Nguyễn Ánh lên ngôi lấy niên hiệu Gia Long"),
        "Em tưởng Văn Miếu và Quốc Tử Giám": ("thờ", "dạy học"),
        "Nghe nói quyền lực nhà nước thống nhất": ("phân công", "phối hợp", "kiểm soát"),
    }
    for start, terms in anchors.items():
        [answer] = [a for q, a in replies.items() if q.startswith(start)]
        assert all(term.casefold() in answer.casefold() for term in terms)


@pytest.mark.parametrize(("kind", "expected"), (
    ("short_choice", "exact"), ("normalized_choice", "word8"),
    ("last_reply", "token8"), ("raw_binary", "token8"), ("joined", "word8")))
def test_detects_leaks_outside_first_question(tmp_path, monkeypatch, kind, expected):
    tok = Tokenizer.from_file(str(pack.TOKENIZER))
    short = "mộc bản"
    phrase = "Lớp giấy mỏng ôm lấy những đường cong rất nhỏ."
    rare = "lacvancohoathuykhochamnet"
    question = "Em đang xem tờ tranh nào?"
    last = {"short_choice": short, "normalized_choice": phrase,
            "last_reply": rare, "raw_binary": rare, "joined": "giấy mỏng ôm lấy vân gỗ."}[kind]
    turns = [question, "Bà giữ một tờ tranh.", "Nhìn những lớp", last]
    path = tmp_path / "probe.jsonl"
    if kind == "raw_binary":
        path = tmp_path / "probe.bin"
        ids = tok.encode(rare, add_special_tokens=False).ids
        assert len(ids) >= 8
        np.asarray([*ids, tok.token_to_id("<eos>")], dtype="<u2").tofile(path)
        monkeypatch.setattr(pack, "MIDTRAIN", path)
    else:
        field = {"short_choice": "B. " + short, "normalized_choice": phrase.upper(),
                 "last_reply": rare + " rồi về.", "joined": "nhìn những lớp giấy mỏng ôm lấy vân gỗ"}
        path.write_text(json.dumps({"choices": ["một", field[kind]]}), encoding="utf8")
    monkeypatch.setattr(pack, "ASSETS", tmp_path / "assets")
    monkeypatch.setattr(pack, "PINS", {path.name: pack.file_sha256(path)})
    with pytest.raises(ValueError, match=expected):
        pack.reference_audit([{"messages": [{"content": t} for t in turns]}], tok)


def test_rebuild_all_three_files_and_actual_sampling(tmp_path):
    report = pack.build(tmp_path)
    for name in (*pack.FILES.values(), pack.MANIFEST):
        assert (tmp_path/name).read_bytes() == (pack.OUT/name).read_bytes()
    for split, name in pack.FILES.items():
        assert sha256((tmp_path/name).read_bytes()).hexdigest() == report["splits"][split]["sha256"]
        assert report["splits"][split]["max_encoded_tokens"] <= 768
    assert len(report["frozen_prompts"]) == 7 and sum(report["frozen_prompts"].values()) == 1158
    vmlu = report["references"]["assets/benchmarks/vmlu_valid.jsonl"]
    assert (vmlu["questions"], vmlu["choices"], vmlu["unlabelled_choices"]) == (744, 2949, 2949)
    assert len(report["references"]) == 22
    for version in ("vn_deep_reasoning", "vn_core_concepts", "vn_practical_writing", "vn_multiturn_grounding"):
        for prefix in ("", "eval_"):
            assert report["references"][f"assets/astra_curriculum/{prefix}{version}_v1.jsonl"]["records"]
    path = tmp_path/pack.FILES["train"]
    printed = list(pack.samples(path, seed=16011))
    assert Counter(json.loads(line)["pillar"] for line in printed) == dict.fromkeys("ABCD", 3)
    assert set(printed) <= set(path.read_text("utf8").splitlines())
