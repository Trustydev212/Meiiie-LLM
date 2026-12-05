"""Acceptance checks on the published JSONL, including malformed answer controls."""
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
import os
import subprocess
import sys

import pytest

from meiiie import build_vn_multiturn_constraints as corpus
from meiiie.verifiers_vn import verify_format_constraints


def shipped(split):
    prefix = "eval_" if split == "eval" else ""
    return corpus.read_rows(corpus.OUT / f"{prefix}{corpus.SOURCE}.jsonl")


def test_clean_rebuild_matches_shipped_bytes(tmp_path):
    # Start a fresh interpreter, including its independent hash randomization.
    code = ("from pathlib import Path; import sys; "
            "from meiiie.build_vn_multiturn_constraints import build; build(Path(sys.argv[1]))")
    subprocess.run([sys.executable, "-c", code, str(tmp_path)], cwd=corpus.ASSETS.parent,
                   check=True, env={**os.environ, "PYTHONHASHSEED": "73"})
    manifest_name = f"manifest_{corpus.SOURCE}.json"
    manifest = json.loads((tmp_path / manifest_name).read_bytes())
    assert set(manifest["frozen_prompt_counts"].values()) == {8, 17, 24, 25, 140, 200, 744}
    for name in [*manifest["sha256"], manifest_name]:
        payload = (tmp_path / name).read_bytes()
        assert payload == (corpus.OUT / name).read_bytes()
        if name != manifest_name:
            assert sha256(payload).hexdigest() == manifest["sha256"][name]


def test_distribution_isolation_and_coverage():
    families, transcripts = [], set()
    expected = {"train": [300, 200, 250, 150], "eval": [30, 20, 20, 10]}
    for split in expected:
        batch = shipped(split)
        assert Counter(r["family_id"][0] for r in batch) == dict(zip("ABCD", expected[split]))
        families.append({r["family_id"] for r in batch})
        scenarios = Counter(r["family_id"] for r in batch)
        assert max(scenarios.values()) == 15
        for r in batch:
            key = corpus.conversation(r)
            assert key not in transcripts
            transcripts.add(key)
        roles = [r for r in batch if r["family_id"].startswith("B/")]
        assert {len(r["verification"]["actors"]) for r in roles} == {2, 3}
        assert {len(r["messages"]) for r in roles} == {4, 6}
        formats = [r for r in batch if r["family_id"].startswith("C/")]
        keys = set()
        for r in formats:
            specs = r["verification"]["format_specs"]
            assert len(specs) == len(r["messages"]) // 2
            for prompt, answer, spec in zip(r["messages"][::2], r["messages"][1::2], specs):
                keys.update(spec)
                assert verify_format_constraints(answer["content"], spec, prompt=prompt["content"]) == 1
        assert keys == {"exact_bullets", "exact_sentences", "min_words", "max_words",
                        "required_keywords", "forbidden_words"}
        assert any(len(r["messages"]) == 4 for r in formats)
    assert families[0].isdisjoint(families[1])


def test_reject_stale_value_and_role_reversal():
    rows = shipped("train")
    a = deepcopy(next(r for r in rows if r["family_id"].startswith("A/") and r["verification"]["ask_both"]))
    ref = a["verification"]
    a["messages"][-1]["content"] = ref["replaced"] + ", " + ref["kept"] + "."
    with pytest.raises(ValueError, match="state update"):
        corpus.verify_content(a)
    a["messages"][-1]["content"] = ref["latest"] + "."
    with pytest.raises(ValueError, match="state update"):
        corpus.verify_content(a)
    b = deepcopy(next(r for r in rows if r["family_id"].startswith("B/")))
    b["messages"][-1]["content"] = b["verification"]["bindings"][0] + "."
    with pytest.raises(ValueError, match="role"):
        corpus.verify_content(b)


@pytest.mark.parametrize("starts,wrong", [("1. ", "3. "), ("Chỗ: ", "Buổi: "), ("- ", "* ")])
def test_reject_layout_corruption_even_when_generic_verifier_passes(starts, wrong):
    r = next(r for r in shipped("eval") if r["family_id"].startswith("C/") and
             r["messages"][-1]["content"].startswith(starts))
    final = r["messages"][-1]
    final["content"] = final["content"].replace(starts, wrong, 1)
    assert verify_format_constraints(final["content"], r["verification"]["format_specs"][-1]) == 1
    with pytest.raises(ValueError, match="line order"):
        corpus.verify_content(r)


def test_carryover_rejects_extra_sentence():
    r = next(r for r in shipped("train") if r["family_id"].startswith("C/") and
             len(r["messages"]) == 4 and "exact_sentences" in r["verification"]["format_specs"][0])
    r["messages"][-1]["content"] += " Nhé."
    with pytest.raises(ValueError, match="format"):
        corpus.verify_content(r)


def test_all_frozen_suites_are_live():
    hit, counts = corpus.frozen_index()
    assert "IDENTITY_EVAL_PROMPTS" in hit(corpus.IDENTITY_EVAL_PROMPTS[-1])
    for name in counts.keys() - {"IDENTITY_EVAL_PROMPTS"}:
        path = ("eval_prompts/" if name == "vn_eval_v1.jsonl" else "benchmarks/") + name
        records = corpus.read_rows(corpus.ASSETS / path)
        for record in (records[0], records[-1]):
            prompts = record.get("turns") or [record.get("question") or record["prompt"]]
            for prompt in prompts:
                assert name in hit("  " + prompt.swapcase() + "  ")
    vivid = corpus.read_rows(corpus.ASSETS / "benchmarks/vivid_idioms_eval_v1.jsonl")
    assert "vivid_idioms_eval_v1.jsonl" in hit(vivid[-1]["choices"][0][3:])

