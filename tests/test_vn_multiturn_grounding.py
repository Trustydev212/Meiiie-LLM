"""Read shipped dialogues, invert their evidence, and rebuild against the real pinned corpora."""
from collections import Counter, defaultdict
from copy import deepcopy
from hashlib import sha256
import json
import re

import pytest
from tokenizers import Tokenizer

from meiiie import build_vn_multiturn_grounding as pack


def shipped(split):
    return [json.loads(s) for s in (pack.OUT / pack.FILES[split]).read_text("utf8").splitlines()]


def test_published_distribution_and_contrast_pairs():
    catalog = pack.scenes()
    allocation = pack.family_splits(catalog)
    for split in ("train", "eval"):
        batch = shipped(split)
        assert Counter(r["pillar"] for r in batch) == pack.QUOTAS[split]
        families = defaultdict(list)
        for r in batch:
            f = r["family_id"]
            assert allocation[f] == r["split"] == split
            families[f].append(r)
            pack.replay(r, catalog[f])
            count = len(r["messages"])
            assert count in {"A": (4, 6), "B": (6,), "C": (4,), "D": (4, 6)}[r["pillar"]]
        c = Counter(r["task"] for r in batch if r["pillar"] == "C")
        assert abs(c["recall"] - c["abstain"]) <= 1
        for f, rows in families.items():
            if catalog[f].pillar != "C":
                continue
            # Same request and initial answer, with only a sentence of evidence added.
            pairs = 0
            for missing in (r["messages"] for r in rows if r["task"] == "abstain"):
                for known in (r["messages"] for r in rows if r["task"] == "recall"):
                    a, b = missing[0]["content"], known[0]["content"]
                    end = a.index(".") + 1
                    if b.startswith(a[:end]) and b.endswith(a[end:]) and len(b) > len(a):
                        assert missing[1:3] == known[1:3]
                        assert missing[-1] != known[-1]
                        pairs += 1
                        break
            assert pairs >= len(rows)//2


# Read the roles from Vietnamese verbs and surface order, independently of the renderer.
# Each cue follows the FIRST name when it denotes the source. Digits index source
# (0) and counterparty (1), in the order each reply must mention them.
ROLE_KEYS = {
    "khuon_banh": (" đem ", "0 1 0"), "ban_giao": (" giao ", "0 1"),
    "giu_ho": (" có ", "0 1 0"), "nhan_ho": (" đặt", "0 1"),
    "trao_giai": (" thay mặt ", "1 0"), "tien_thua": (" đưa ", "01 10"),
    "no_hang": (" cho ", "0 10"), "gui_tien": (" chuyển trước ", "1 0"),
    "cat_nep": (" cắt cho ", "0 1"), "tra_ho": (" ứng hộ ", "0 10"),
    "do_xe": (" đèo ", "0 1"), "nau_rieng": (" nấu riêng ", "0 1"),
    "sua_khoa": (" mang ", "1 0"), "doc_loi": (" viết ", "1 0"),
    "chi_nghe": (" đang dạy ", "01 1"), "xuong_dua": (" chèo xuồng ", "1 0"),
}


def test_roles_and_amounts_from_printed_vietnamese():
    names = re.compile("|".join(map(re.escape, pack.NAMES)))
    checked = set()
    for row in shipped("train") + shipped("eval"):
        if row["pillar"] != "A":
            continue
        kind = row["family_id"].split("/")[-1]
        checked.add(kind)
        ms = row["messages"]
        prompt = ms[0]["content"]
        actors = list(names.finditer(prompt))
        assert len(actors) == 2
        cue, order = ROLE_KEYS[kind]
        people = [a[0] for a in actors]
        if not prompt[actors[0].end():].startswith(cue):
            people.reverse()
        replies = [m["content"] for m in ms[1::2]]
        assert [names.findall(s) for s in replies] == [[people[int(i)] for i in turn] for turn in order.split()]
        user_numbers = [int(n) for m in ms[::2] for n in re.findall(r"\d+", m["content"])]
        if user_numbers:
            a, b = user_numbers
            expected = a+b if kind == "gui_tien" else a-b
            assert re.findall(r"\d+", replies[-1]) == [str(expected)]
    assert checked == ROLE_KEYS.keys()


def test_reject_changed_evidence_and_hallucinated_answers():
    batch = shipped("train") + shipped("eval")
    catalog = pack.scenes()
    for row in batch:
        bad = deepcopy(row)
        bad["messages"][-1]["content"] += " Hẹn hôm 19."
        with pytest.raises(ValueError):
            pack.replay(bad, catalog[row["family_id"]])
    for kind in ("khuon_banh", "nem_chen", "danh_ba", "dung_moc"):
        row = deepcopy(next(r for r in batch if r["family_id"].endswith("/"+kind)))
        ms = row["messages"]
        if kind == "khuon_banh":
            names = [s for s in pack.NAMES if s in ms[0]["content"]]
            a, b = names
            ms[0]["content"] = ms[0]["content"].replace(a, "#").replace(b, a).replace("#", b)
        elif kind == "nem_chen":
            ms[-1]["content"] = ms[1]["content"]
        elif kind == "danh_ba":
            ms[-1]["content"] = "Hai số cuối là 99."
        else:
            ms[-1]["content"] = ms[-1]["content"].replace(" / ", ", ")
        with pytest.raises(ValueError):
            pack.replay(row, catalog[row["family_id"]])


@pytest.mark.parametrize("mode", ["word", "token", "binary"])
def test_finds_overlap_in_followup_against_choice_or_binary(tmp_path, monkeypatch, mode):
    tok = Tokenizer.from_file(str(pack.TOKENIZER))
    phrase = "Chiếc thuyền giấy mắc vào dải bèo tím."
    # One long word supplies BPE windows without supplying a single word 8-gram.
    if mode != "word":
        phrase = "mocxuongkhoavangchiecbongden"
        assert len(tok.encode(phrase).ids) >= 8
    ref = tmp_path / ("packed.bin" if mode == "binary" else "toy.jsonl")
    if mode == "binary":
        import numpy as np
        np.array([*tok.encode(phrase).ids, tok.token_to_id("<eos>")], dtype="<u2").tofile(ref)
        monkeypatch.setattr(pack, "MIDTRAIN", ref)
    else:
        text = phrase.upper() if mode == "word" else phrase
        ref.write_text(json.dumps({"choices": ["Mẫu thử: " + text]}), encoding="utf8")
    monkeypatch.setattr(pack, "ROOT", tmp_path)
    monkeypatch.setattr(pack, "ASSETS", tmp_path/"assets")
    monkeypatch.setattr(pack, "PINNED_REFERENCES", {ref.name: pack.file_sha256(ref)})
    monkeypatch.setattr(pack, "DEEP_PINS", {})
    row = {"messages": [{"content": "Chuyện gì vậy?"}, {"content": phrase + " Rồi sao?"}]}
    with pytest.raises(ValueError, match="word" if mode == "word" else "token"):
        pack.reference_audit([row], tok)


def test_rebuild_and_sample_published_bytes(tmp_path):
    report = pack.build(tmp_path)
    for name in (*pack.FILES.values(), pack.MANIFEST):
        assert (tmp_path/name).read_bytes() == (pack.OUT/name).read_bytes()
    assert sum(report["frozen_prompt_counts"].values()) == 1158
    assert len(report["references"]) == 16
    for name, pin in {**pack.PINNED_REFERENCES, **pack.DEEP_PINS}.items():
        ref = report["references"][name]
        assert ref["sha256"] == pin and ref["token_windows"] > 0 and ref["word_windows"] > 0
    for split, name in pack.FILES.items():
        assert sha256((tmp_path/name).read_bytes()).hexdigest() == report["splits"][split]["sha256"]
        assert report["splits"][split]["max_encoded_tokens"] <= 768
    printed = list(pack.samples(tmp_path/pack.FILES["train"], seed=16008))
    assert Counter(json.loads(s)["pillar"] for s in printed) == dict.fromkeys("ABCD", 3)
    assert set(printed) <= set((pack.OUT/pack.FILES["train"]).read_text("utf8").splitlines())

