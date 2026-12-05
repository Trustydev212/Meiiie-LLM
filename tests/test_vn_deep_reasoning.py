"""Exercise shipped bytes, the independent prompt re-solver and the normal CPU build."""
from collections import Counter, defaultdict
from copy import deepcopy
from hashlib import sha256
from itertools import permutations
import json
import re

import pytest

from meiiie.build_vn_deep_reasoning import FILES, HEADWORDS, MANIFEST, OUT, build, samples
from meiiie.deep_reasoning_check import check_math


def shipped(split):
    return [json.loads(line) for line in (OUT / FILES[split]).read_text("utf8").splitlines()]


def test_resolve_all_220_shipped_problems():
    # check_math parses the question and arithmetic as printed. It imports no
    # scenes, authored parameters, answer keys, or functions from the builder.
    rows = [r for split in FILES for r in shipped(split) if r["pillar"] == "A"]
    assert len(rows) == 220
    kinds = Counter(r["task"] for r in rows)
    assert kinds["jobs"] == 24 and kinds["seats"] == 20
    for r in rows:
        check_math(r)
        # Units are part of the contract, even for integer-valued percentages.
        if "unit" in r:
            bad = deepcopy(r)
            bad["messages"][1]["content"] = re.sub(r"= (\d+)([^=]*)$", lambda m: f"= {int(m[1])+1}{m[2]}", bad["messages"][1]["content"])
            with pytest.raises(ValueError):
                check_math(bad)


def test_reject_false_working_even_when_final_quantity_stays_correct():
    r = next(r for r in shipped("train") if r["task"] == "round")
    reply = r["messages"][1]
    reply["content"] = re.sub(r"= (\d+)", lambda m: "= " + str(int(m[1])+1), reply["content"], count=1)
    with pytest.raises(ValueError):
        check_math(r)


def test_reject_altered_question_and_ambiguous_grid():
    r = next(r for r in shipped("train") if r["task"] == "meet")
    r["messages"][0]["content"] = re.sub(r"\d+", "999", r["messages"][0]["content"], count=1)
    with pytest.raises(ValueError):
        check_math(r)
    r = next(r for r in shipped("train") if r["task"] == "jobs")
    q = r["messages"][0]
    clues = re.findall(r"\b\w+ không [^.]+\.", q["content"])
    assert len(clues) == 3
    q["content"] = q["content"].replace(clues[0], clues[1])
    with pytest.raises(ValueError):
        check_math(r)


def test_composition_and_evidence_pairs():
    families = {}
    conversations = {}
    lex = set()
    for split, target in (("train", 200), ("eval", 20)):
        rows = shipped(split)
        assert Counter(r["pillar"] for r in rows) == dict.fromkeys("ABCD", target)
        families[split] = {r["family_id"] for r in rows}
        conversations[split] = {tuple(m["content"] for m in r["messages"]) for r in rows}
        assert len(conversations[split]) == len(rows)
        assert all(r["split"] == split for r in rows)
        assert sum(r["pillar"] == "B" and len(r["messages"]) == 4 for r in rows) == target//2
        notes = defaultdict(list)
        for r in rows:
            if r["pillar"] == "C":
                p1, p2, q = r["messages"][0]["content"].split("\n\n")
                notes[r["family_id"]].append((p1, p2, q, r["task"], r["messages"][1]["content"]))
            if r["task"] == "lex":
                key = r["family_id"].split("/")[-1]
                assert r["dictionary_headwords"] == HEADWORDS[key]
                lex.add(key)
        for cases in notes.values():
            missing, = [c for c in cases if c[3] == "missing_link"]
            siblings = [c for c in cases if c[3] == "synthesis"]
            assert len(siblings) == 3 and len({c[4] for c in cases}) == 4
            full, = [c for c in siblings if c[0] == missing[0] and c[2] == missing[2]]
            assert full[1] != missing[1]
            assert any(a[1] == b[1] and a[0] != b[0] for a,b in permutations(siblings, 2))
    assert families["train"].isdisjoint(families["eval"])
    assert conversations["train"].isdisjoint(conversations["eval"])
    assert len(lex) == 17


def test_rebuild_all_three_files_byte_for_byte(tmp_path):
    audit = build(tmp_path)
    for name in [*FILES.values(), MANIFEST]:
        assert (tmp_path/name).read_bytes() == (OUT/name).read_bytes(), name
    assert sum(audit["frozen_prompt_counts"].values()) == 1158
    mid = audit["reference_files"]["runs/midtrain_pilot_v1/midtrain_eval.bin"]
    assert mid["text_fields_or_docs"] == 1059 and mid["token_windows"] == 2008542
    assert audit["checks"]["math_rows_resolved_from_prompt"] == 220
    for split, name in FILES.items():
        assert sha256((OUT/name).read_bytes()).hexdigest() == audit["splits"][split]["sha256"]
    original = set((OUT/FILES["train"]).read_text("utf8").splitlines())
    printed = list(samples(OUT/FILES["train"]))
    assert set(printed) <= original
    assert Counter(json.loads(line)["pillar"] for line in printed) == dict.fromkeys("ABCD", 3)

