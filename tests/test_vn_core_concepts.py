"""Exercise the files the SFT loader will actually receive, including every answer."""
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import unicodedata

import numpy as np
import pytest
from tokenizers import Tokenizer

from meiiie import build_vn_core_concepts_v1 as pack
from meiiie.chat_format import encode_multiturn_sft
from meiiie.core_concept_checks import check_row, NUMBER
from meiiie.eval_vn import vietnamese_ai_slop_hits


@pytest.fixture(scope="module")
def splits():
    return {s: pack.read_rows(pack.OUT/name) for s,name in pack.FILES.items()}


def test_published_census_and_family_isolation(splits):
    sizes = {"math":180, "chem":160, "bio":150, "econ":160, "computer":150}
    families, turns = {}, {}
    for split,rows in splits.items():
        assert Counter(r["domain"] for r in rows) == {k:v if split=="train" else v//10 for k,v in sizes.items()}
        assert sum(len(r["messages"])==4 for r in rows)*100 == len(rows)*35
        families[split] = {r["family_id"] for r in rows}
        turns[split] = {m["content"].casefold() for r in rows for m in r["messages"]}
        assert all(r["source"]==pack.VERSION and r["split"]==split and
                   r["family_id"].startswith(f"{pack.VERSION}/{r['domain']}/") for r in rows)
    assert families["train"].isdisjoint(families["eval"])
    assert turns["train"].isdisjoint(turns["eval"])
    assert len(families["eval"]) == 10


def test_all_conversations_survive_real_encoder(splits):
    tok = Tokenizer.from_file(str(pack.TOKENIZER))
    for rows in splits.values():
        for row in rows:
            ms = row["messages"]
            assert [m["role"] for m in ms] == ["user","assistant"]*(len(ms)//2)
            assert len(ms) in (2,4)
            for m in ms:
                t = m["content"]
                assert unicodedata.is_normalized("NFC",t) and t and t.strip()==t
                assert not vietnamese_ai_slop_hits(t) and not pack.JUNK.search(t) and not pack.CANNED.match(t)
                if m["role"] == "assistant":
                    assert 2 <= len(re.split(r"(?<=[.!?])\s+",t)) <= 5
            full = encode_multiturn_sft(tok,ms,max_len=8192,domain_tag=row["domain_tag"])
            assert full and len(full[0])<=768
            assert full == encode_multiturn_sft(tok,ms,max_len=768,require_complete_end=True,domain_tag=row["domain_tag"])
            assert full[0][-1]==tok.token_to_id("<eos>") and full[1][-1]==1


def test_recompute_every_published_calculation(splits):
    checked = Counter()
    for rows in splits.values():
        for row in rows:
            checks = check_row(row)
            checked.update(checks)
            if row["lesson"]!="dialogue":
                assert checks, row["family_id"]
            if row["lesson"] in {"dna","rna","anticodon","hex","dialogue","conditional"}:
                continue
            # Prove that each displayed digit field matters, including partial results.
            for index,msg in enumerate(row["messages"]):
                if msg["role"] != "assistant":
                    continue
                for field in NUMBER.finditer(msg["content"]):
                    damaged = deepcopy(row)
                    t = msg["content"]
                    damaged["messages"][index]["content"] = t[:field.start()]+"987654321"+t[field.end():]
                    with pytest.raises(ValueError):
                        check_row(damaged)
    assert {"numeric_reply","truth_table","atom_balance","base_conversion","base_pairing"} <= checked.keys()


@pytest.mark.parametrize("lesson", ["hex","dna","rna","anticodon","conditional","water","ph_value","ratio","two_genotypes"])
def test_rejects_wrong_science(splits,lesson):
    r = deepcopy(next(r for r in splits["train"] if r["lesson"]==lesson))
    a = r["messages"][1]
    if lesson == "hex":
        a["content"] = re.sub(r"hex là [A-F0-9]+", "hex là FFFF",a["content"])
    elif lesson in ("dna","rna","anticodon"):
        a["content"] = re.sub(r"′-[ATUGX]+-", "′-XXXGXATUTA-",a["content"])
    elif lesson == "conditional":
        a["content"] = a["content"].replace("nhưng lại không","và cũng")
    elif lesson == "water":
        r["messages"][0]["content"] = r["messages"][0]["content"].replace("O₂ →", "O₃ →")
    else:
        a["content"] = NUMBER.sub("999",a["content"],count=1)
    with pytest.raises(ValueError):
        check_row(r)


def test_reference_coverage_and_rebuild_in_fresh_process(tmp_path):
    p = pack.OUT/pack.AUDIT
    audit = json.loads(p.read_bytes())
    ref = audit["references"]
    expected = {"vmlu_valid.jsonl":744, "vivid_idioms_eval_v1.jsonl":200, "harness_heldout_v2.jsonl":25,
                "multiturn_eval_v1.jsonl":10, "vn_eval_v1.jsonl":24, "blind_ab_100_v1.jsonl":100,
                "IDENTITY_EVAL_PROMPTS":8, "train_sft.jsonl":12739, "eval_sft.jsonl":1014, "eval_identity.jsonl":8}
    assert {Path(k).name:v["records"] for k,v in ref.items() if "records" in v} == expected
    assert ref["assets/benchmarks/vmlu_valid.jsonl"]["choices"]==2949  # 717 four-choice and 27 three-choice records
    assert ref["assets/benchmarks/vivid_idioms_eval_v1.jsonl"]["choices"]==800
    assert all(v["word8_windows"]>0 and v["token8_windows"]>0 for v in ref.values())
    assert all(ref[k]["sha256"]==pack.PINNED_REFERENCES[k] for k in ref)
    assert set(audit["gates"].values())=={0}
    subprocess.run([sys.executable,"-c",
                    "from meiiie.build_vn_core_concepts_v1 import build; from pathlib import Path; "
                    "import sys; build(Path(sys.argv[1]))",str(tmp_path)], cwd=pack.ASSETS.parent,
                   env={**os.environ,"PYTHONHASHSEED":"742","CUDA_VISIBLE_DEVICES":""},check=True)
    for name in (*pack.FILES.values(), pack.AUDIT):
        assert (tmp_path/name).read_bytes() == (pack.OUT/name).read_bytes()


def test_scanner_catches_an_invented_choice_and_packed_document(tmp_path,monkeypatch):
    # Artificial test controls only. No examples or phrases are taken from a frozen suite.
    tok = Tokenizer.from_file(str(pack.TOKENIZER))
    assets = tmp_path/"assets"
    choice = "Giỏ len ngồi đếm lá tím trên hiên quán vắng."
    binary = "Bưu tá gấp ngôi sao vàng từ tấm giấy kẻ ngang."
    files = {"benchmarks/toy.jsonl":{"question":"Bản giả lập?", "choices":["A. "+choice]},
             "sft_v5/eval_identity.jsonl":{"prompt":"Mẫu nhận diện tự đặt."},
             "sft_v6/train_sft.jsonl":{"messages":[{"content":"Lời thoại train giả."}]},
             "sft_v6/eval_sft.jsonl":{"messages":[{"content":"Lời thoại eval giả."}]}}
    pinned = {}
    for name,row in files.items():
        path = assets/name
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes((json.dumps(row,ensure_ascii=False)+"\n").encode())
        pinned["assets/"+name] = pack.file_sha256(path)
    identity = ["Lời thử nhận diện."]
    pinned["IDENTITY_EVAL_PROMPTS"] = sha256(json.dumps(identity,ensure_ascii=False).encode()).hexdigest()
    path = tmp_path/"toy.bin"
    ids = tok.encode(binary,add_special_tokens=False).ids
    np.array([*ids,3],dtype="<u2").tofile(path)
    pinned[path.name] = pack.file_sha256(path)
    for attr,value in dict(ASSETS=assets,FROZEN={"benchmarks/toy.jsonl":1}, MIDTRAIN=path,
                           PINNED_REFERENCES=pinned,IDENTITY_EVAL_PROMPTS=identity).items():
        monkeypatch.setattr(pack,attr,value)
    for text,source in ((choice.upper(),"toy.jsonl"),("Trong truyện, "+binary,"toy.bin"),
                        (identity[0],"IDENTITY_EVAL_PROMPTS")):
        rows = [{"lesson":"control","messages":[{"role":"user","content":text}]}]
        with pytest.raises(ValueError,match=re.escape(source)):
            pack.reference_scan(rows,tok)

