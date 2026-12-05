"""Check released bytes and exercise DEEP-10 rejection paths on CPU."""
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json

import pytest
from tokenizers import Tokenizer

from meiiie import build_vn_literary_craft_v2 as craft
from meiiie.dedup_audit import grams, words
from meiiie.prosody import check_luc_bat


@pytest.fixture(scope="module")
def corpus():
    return {s: [json.loads(l) for l in (craft.OUT / name).read_text("utf8").splitlines()]
            for s, name in craft.FILES.items()}


@pytest.fixture(scope="module")
def tok():
    return Tokenizer.from_file(str(craft.TOKENIZER))


def test_released_conversations(corpus, tok):
    families = set()
    vivid = craft.vivid_trigrams()
    for split, batch in corpus.items():
        assert Counter(r["pillar"] for r in batch) == craft.TARGET[split]
        these = {r["family_id"] for r in batch}
        assert families.isdisjoint(these)
        families.update(these)
        poem_lengths = Counter()
        for row in batch:
            assert row["split"] == split
            ms = row["messages"]
            assert [m["role"] for m in ms] == ["user", "assistant"] * (len(ms) // 2)
            assert len(ms) == 2 or (row["pillar"] == "B" and len(ms) == 4)
            craft.verify(row, tok, vivid)
            if row["pillar"] == "A":
                report = check_luc_bat(ms[1]["content"])
                assert report.ok and report.score == 1.0
                assert report.rhymes_chinh == report.lines - 1
                assert report.rhymes_missing == report.rhymes_thong == 0
                poem_lengths[report.lines] += 1
        assert poem_lengths == ({2: 120, 4: 30} if split == "train" else {2: 12, 4: 3})
        assert sum(len(r["messages"]) == 4 for r in batch) == (50 if split == "train" else 5)


def test_train_eval_share_no_text_windows(corpus, tok):
    for encode in (words, lambda s: tok.encode(s, add_special_tokens=False).ids):
        train, held = [{g for row in batch for m in row["messages"]
                        for g in grams(encode(m["content"]))} for batch in corpus.values()]
        assert train.isdisjoint(held)


@pytest.mark.parametrize("pillar,turn,text", [
    ("A", 1, "Trăng lên sáng cả bờ ao\nChân ai bước nhẹ đi vào ngõ quen\nTrăng lên sáng cả bờ ao"),
    ("A", 1, "Thuyền con vừa ghé bờ sông\nChiều nay cá quẫy thành vòng sóng xanh"),
    ("B", 3, "Chắc chắn rồi, em sẽ đi."),
    ("C", 1, "Sách ấy in năm 1825."),
    ("D", 1, "Gió nổi. Lá rơi."),
    ("D", 1, "Chiếc ghế [tên ghế] ở hiên. Trời lạnh. Tôi ngồi xuống."),
    ("C", 1, "đàn cò " * 850),
])
def test_reject_damage(corpus, tok, pillar, turn, text):
    row = deepcopy(next(r for r in corpus["train"]
                        if r["pillar"] == pillar and len(r["messages"]) > turn))
    row["messages"][turn]["content"] = text
    if text.startswith("Thuyền con"):
        report = check_luc_bat(text)
        assert report.compliant and report.rhymes_thong == 1
    with pytest.raises(ValueError):
        craft.verify(row, tok, craft.vivid_trigrams())


def test_vivid_first_last_questions_and_choices(corpus, tok):
    suite = [json.loads(l) for l in craft.VIVID.read_text("utf8").splitlines()]
    excluded = craft.vivid_trigrams()
    row = deepcopy(next(r for r in corpus["train"] if len(r["messages"]) == 4))
    for ref in suite:
        for field in [ref["question"], *(c.partition(". ")[2] for c in ref["choices"])]:
            assert set(craft.trigrams(field)) <= excluded
    for ref in (suite[0], suite[-1]):
        for field in (ref["question"], ref["choices"][-1]):
            row["messages"][3]["content"] = " ".join(list(craft.trigrams(field))[-1])
            with pytest.raises(ValueError, match="VIVID"):
                craft.verify(row, tok, excluded)


def test_rebuild_bytes_and_coverage(tmp_path):
    result = craft.build(tmp_path)
    for name in (*craft.FILES.values(), craft.MANIFEST):
        assert (tmp_path / name).read_bytes() == (craft.OUT / name).read_bytes()
    for split, name in craft.FILES.items():
        assert sha256((tmp_path / name).read_bytes()).hexdigest() == result["splits"][split]["sha256"]
    assert result["checks"]["verified_rows"] == 550
    assert sum(result["frozen_prompt_counts"].values()) == 1158
    assert len(result["frozen_prompt_counts"]) == 7
    assert craft.REFERENCES.keys() <= result["reference_files"].keys()
    packed = result["reference_files"]["runs/midtrain_pilot_v1/midtrain_eval.bin"]
    assert packed["texts"] == 1059 and packed["token_windows"] == 2008542
    lines = list(craft.samples(craft.OUT / craft.FILES["train"], seed=16010))
    assert Counter(json.loads(l)["pillar"] for l in lines) == dict.fromkeys("ABCD", 3)
    assert set(lines) <= set((craft.OUT / craft.FILES["train"]).read_text("utf8").splitlines())
