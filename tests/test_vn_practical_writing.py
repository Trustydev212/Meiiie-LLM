"""Read the delivered conversations and exercise their failure modes on CPU."""
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
import re

import pytest
from tokenizers import Tokenizer

from meiiie import build_vn_practical_writing as writing


@pytest.fixture(scope="module")
def corpus():
    return {s: [json.loads(line) for line in (writing.OUT / name).read_text("utf8").splitlines()]
            for s, name in writing.FILES.items()}


@pytest.fixture(scope="module")
def contracts():
    return writing.materialize()[1]


def test_shipped_rows_and_split(corpus, contracts):
    seen_families, seen_prompts, passages = set(), set(), set()
    tokenizer = Tokenizer.from_file(str(writing.TOKENIZER))
    for split, rows in corpus.items():
        target = 150 if split == "train" else 15
        assert Counter(r["pillar"] for r in rows) == dict.fromkeys("ABCD", target)
        families = {r["family_id"] for r in rows}
        assert seen_families.isdisjoint(families)
        seen_families.update(families)
        counts = Counter()
        for row in rows:
            assert row["split"] == split
            writing.verify_row(row, contracts)
            ms = row["messages"]
            prompt = ms[0]["content"]
            assert prompt not in seen_prompts
            seen_prompts.add(prompt)
            encoded = writing.encode_multiturn_sft(tokenizer, ms, max_len=8192)
            assert encoded is not None and len(encoded[0]) <= 768
            assert encoded == writing.encode_multiturn_sft(tokenizer, ms, max_len=768)
            if row["pillar"] == "A":
                source = prompt.split("\n\n")[1]
                assert source not in passages
                passages.add(source)
                reply = ms[1]["content"]
                excerpts = [s[2:] for s in reply.splitlines()] if reply.startswith("- ") else writing.sentences(reply)
                counts[len(excerpts)] += 1
                assert 4 <= len(writing.sentences(source)) <= 7
                assert all(s in source for s in excerpts)
        assert counts == {n: target//3 for n in (1, 2, 3)}
        assert sum(len(r["messages"]) == 4 for r in rows) == (45 if split == "train" else 4)
    assert len(passages) == 165 and len(seen_families) == 55


@pytest.mark.parametrize("pillar,fault", [
    ("A", "entity"), ("A", "number"), ("A", "negation"), ("A", "extra_sentence"),
    ("B", "later_turn"), ("B", "lost_fact"), ("C", "lost_anchor"), ("C", "new_number"),
    ("C", "missing_subject"), ("D", "misnumber"), ("D", "fifth_step"),
    ("D", "long_item"), ("D", "forbidden"), ("D", "duplicate_step"),
    ("D", "placeholder"), ("C", "canned"),
])
def test_reject_altered_turn(corpus, contracts, pillar, fault):
    options = [r for r in corpus["train"] if r["pillar"] == pillar]
    if pillar == "B":
        options = [r for r in options if len(r["messages"]) == 4]
    if pillar == "D":
        options = [r for r in options if r["messages"][1]["content"].startswith("1. ")]
    if fault == "missing_subject":
        options = [r for r in options if r["messages"][1]["content"].startswith("Tiêu đề: ")]
    row = deepcopy(options[0])
    prompt, reply = row["messages"][:2]
    a = reply["content"]
    if fault == "later_turn":
        row["messages"][3]["content"] = a
    elif fault == "lost_anchor":
        anchor = contracts[prompt["content"]][0]
        reply["content"] = re.sub(re.escape(anchor), "vật ấy", a, flags=re.I)
    elif fault == "forbidden":
        term = writing.PLAN.fullmatch(prompt["content"])[4]
        reply["content"] = a.replace("1. ", "1. " + term.capitalize() + " ", 1)
    elif fault == "duplicate_step":
        first, second, *rest = a.splitlines()
        reply["content"] = "\n".join([first, "2. " + first[3:], *rest])
    else:
        reply["content"] = {
            "entity": a.replace(".", " ở Đà Lạt.", 1), "number": a.replace(".", " lúc 23 giờ.", 1),
            "negation": "Không " + a, "extra_sentence": a + " Sổ còn đây.",
            "lost_fact": "Việc ấy đã xong.", "new_number": a + " Gặp lúc 21 giờ.",
            "missing_subject": a.split("\n\n", 1)[-1], "misnumber": a.replace("2. ", "5. "),
            "fifth_step": a + "\n5. Cất sổ.", "long_item": a.replace("1. ", "1. " + "ghi " * 20),
            "placeholder": a + " [Tên]", "canned": "Chắc chắn rồi. " + a,
        }[fault]
    with pytest.raises(ValueError):
        writing.verify_row(row, contracts)


@pytest.mark.parametrize("kind,ref,candidate", [
    ("exact", "Giỏ chàm", "Giỏ chàm"),
    ("words", "xưởng nhỏ vừa nhận thêm vài tấm vải", "XƯỞNG, NHỎ, VỪA, NHẬN, THÊM, VÀI, TẤM, VẢI, mới"),
    ("tokens", "ký hiệu antidisestablishmentarianism", "mã khác antidisestablishmentarianism vừa ghi"),
])
def test_reference_audit_catches_all_match_types(tmp_path, monkeypatch, kind, ref, candidate):
    tok = Tokenizer.from_file(str(writing.TOKENIZER))
    if kind == "tokens":
        assert not (set(writing.grams(writing.words(ref))) & set(writing.grams(writing.words(candidate))))
        assert set(writing.grams(tok.encode(ref).ids)) & set(writing.grams(tok.encode(candidate).ids))
    path = tmp_path / "fixture.jsonl"
    path.write_text(json.dumps({"nested": [{"reply": ref}]}, ensure_ascii=False), encoding="utf8")
    monkeypatch.setattr(writing, "ASSETS", tmp_path / "assets")
    monkeypatch.setattr(writing, "REFERENCES", {path.name: writing.file_sha256(path)})
    row = writing.make_row("fixture", "C", "train", ["Soạn tin.", candidate])
    with pytest.raises(ValueError, match=kind + ":"):
        writing.reference_audit([row], tok)


def test_rebuild_and_sample_shipped_files(tmp_path):
    report = writing.build(tmp_path)
    for name in (*writing.FILES.values(), writing.MANIFEST):
        assert (tmp_path/name).read_bytes() == (writing.OUT/name).read_bytes()
    for split, name in writing.FILES.items():
        assert sha256((tmp_path/name).read_bytes()).hexdigest() == report["splits"][split]["sha256"]
    assert report["checks"]["verified_rows"] == 660
    assert sum(report["frozen_prompt_counts"].values()) == 1158
    assert len(report["frozen_prompt_counts"]) == 7
    refs = report["reference_files"]
    assert set(writing.REFERENCES) <= refs.keys()
    mid = refs["runs/midtrain_pilot_v1/midtrain_eval.bin"]
    assert mid["texts"] == 1059 and mid["token_windows"] == 2008542
    assert all(r["word_windows"] > 0 and r["token_windows"] > 0 for r in refs.values())
    train = tmp_path / writing.FILES["train"]
    printed = list(writing.samples(train, seed=16007))
    assert set(printed) <= set(train.read_text("utf8").splitlines())
    assert Counter(json.loads(line)["pillar"] for line in printed) == dict.fromkeys("ABCD", 3)
