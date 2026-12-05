"""Replay the actual conversation text independently of the authoring templates."""
from collections import Counter
from contextlib import closing, redirect_stdout
from hashlib import sha256
from html import unescape
from io import StringIO
import json
import re
import sqlite3

import formulas
import numpy as np
import pytest
from tokenizers import Tokenizer

from meiiie import build_vn_code_tools_v1 as pack
from meiiie.chat_format import encode_multiturn_sft
from meiiie.eval_vn import vietnamese_ai_slop_hits


def records(split):
    return list(map(json.loads, (pack.OUT / pack.FILES[split]).read_text("utf8").splitlines()))


def lessons(pillar):
    for split in ("train","eval"):
        for row in records(split):
            if row["pillar"] == pillar:
                yield [m["content"] for m in row["messages"]]


def test_run_every_print_and_repair():
    tested = 0
    for turns in lessons("A"):
        tested += 1
        for question, answer in zip(turns[::2], turns[1::2]):
            snippets = re.findall(r"```python\n(.*?)\n```",question+"\n"+answer,re.S)
            claims = re.findall(r"(?:[Ii]n ra|Đoạn cũ in|Sau khi sửa, máy in) `([^`]+)`",answer)
            assert len(snippets) == len(claims)
            if question == turns[0]:
                assert snippets
            for code, expected in zip(snippets,claims):
                assert 3 <= len(code.splitlines()) <= 6
                with redirect_stdout(StringIO()) as printed:
                    exec(code,{"__builtins__":dict(print=print,list=list,range=range,len=len,
                                                    sorted=sorted,set=set,enumerate=enumerate,zip=zip)})
                assert printed.getvalue() == expected+"\n"
    assert tested == 138


def test_run_every_sql_query_against_visible_tables():
    tested = 0
    for turns in lessons("B"):
        tested += 1
        with closing(sqlite3.connect(":memory:")) as db:
            tables, = re.findall(r"```text\n(.*?)\n```",turns[0],re.S)
            for section in tables.split("\n\n"):
                name, head, *lines = section.splitlines()
                cols = head.split(" | ")
                values = [line.split(" | ") for line in lines]
                # Declare affinities from the fixture, independently of the builder's untyped tables.
                spec = ", ".join(c + (" INTEGER" if column[0].isdigit() else " TEXT")
                                 for c,column in zip(cols,zip(*values)))
                db.execute(f"CREATE TABLE {name} ({spec})")
                db.executemany(f"INSERT INTO {name} VALUES ({','.join('?' for _ in cols)})",values)
            for answer in turns[1::2]:
                query, expected = re.findall(r"```(?:sql|text)\n(.*?)\n```",answer,re.S)
                output = [" | ".join("NULL" if x is None else str(x) for x in row)
                          for row in db.execute(query)]
                assert output == expected.splitlines()
    assert tested == 138


def test_recalculate_every_formula_and_copy():
    tested = 0
    for turns in lessons("C"):
        tested += 1
        cells = {k: int(v) if v.isdigit() else v
                 for k,v in re.findall(r"(?:^| \| )([A-Z]\d+)=([^|\n]+?)(?= \||\n|$)",turns[0],re.M)}
        expressions = []
        for answer in turns[1::2]:
            expression, claim = re.search(r"`(=[^`]+)` cho kết quả \*\*([\d.]+)\*\*",answer).groups()
            expressions.append(expression)
            fn = formulas.Parser().ast(expression)[1].compile()
            args = []
            for ref in fn.inputs:
                left, right = (ref+":"+ref).split(":")[:2]
                data = [[cells[f"{chr(c)}{r}"] for c in range(ord(left[0]),ord(right[0])+1)]
                        for r in range(int(left[1:]),int(right[1:])+1)]
                args.append(np.array(data,dtype=object))
            assert float(np.asarray(fn(*args)).item()) == float(claim)
        if len(turns) == 4 and "kéo" in turns[2].lower():
            def down(match):
                col, lock, n = match.groups()
                return col+lock+str(int(n)+(not lock))
            assert expressions[1] == re.sub(r"(\$?[A-Z])(\$?)(\d+)",down,expressions[0])
    assert tested == 137


def test_composition_and_encoding():
    tok = Tokenizer.from_file(str(pack.TOKENIZER))
    families = {}
    fixtures = {}
    prompts = set()
    for split, counts in [("train",[125]*4),("eval",[13,13,12,12])]:
        rows = records(split)
        fixtures[split] = {r["messages"][0]["content"].split("```text\n")[1].split("\n\n")[0].split("\n```")[0]
                           for r in rows if r["pillar"]=="B"}
        assert Counter(r["pillar"] for r in rows) == dict(zip("ABCD",counts))
        assert sum(len(r["messages"])==4 for r in rows) == (175 if split=="train" else 18)
        families[split] = {r["family_id"] for r in rows}
        for r in rows:
            ms = r["messages"]
            assert r["split"]==split
            assert [m["role"] for m in ms] == ["user","assistant"]*(len(ms)//2)
            assert ms[0]["content"] not in prompts
            prompts.add(ms[0]["content"])
            for m in ms:
                assert not vietnamese_ai_slop_hits(m["content"])
                assert not pack.CANNED.match(m["content"])
                assert not pack.JUNK.search(m["content"])
            ids, _ = encode_multiturn_sft(tok,ms,domain_tag=r["domain_tag"],max_len=768)
            assert len(ids)<=768 and ids[-1]==tok.token_to_id("<eos>")
    assert families["train"].isdisjoint(families["eval"])
    assert fixtures["train"].isdisjoint(fixtures["eval"])


@pytest.mark.parametrize("pillar",["A","B","C"])
def test_replay_rejects_wrong_answer(pillar):
    row = next(r for r in records("train") if r["pillar"]==pillar)
    msg = row["messages"][1]
    if pillar=="A":
        msg["content"] = re.sub(r"((?:In ra|Đoạn cũ in) `)",r"\g<1>99999",msg["content"])
    elif pillar=="B":
        msg["content"] = msg["content"].replace("```text\n","```text\n99999\n")
    else:
        msg["content"] = re.sub(r"\*\*[\d.]+\*\*","**99999**",msg["content"])
    with pytest.raises(ValueError):
        pack.replay(row)


def test_rebuild_exact_bytes_and_review(tmp_path):
    html = tmp_path / "sample.html"
    manifest = pack.build(tmp_path,html)
    for name in (*pack.FILES.values(),pack.MANIFEST):
        raw = (tmp_path/name).read_bytes()
        assert raw == (pack.OUT/name).read_bytes()
        if name in manifest["sha256"]:
            assert sha256(raw).hexdigest() == manifest["sha256"][name]
    assert html.read_bytes()==pack.REVIEW.read_bytes()
    review_lines = [unescape(s) for s in re.findall("<pre>(.*?)</pre>",html.read_text("utf8"),re.S)]
    assert len(review_lines)==len(set(review_lines))==12
    assert Counter(json.loads(s)["pillar"] for s in review_lines)==dict.fromkeys("ABCD",3)
    assert set(review_lines)<=set((pack.OUT/pack.FILES["train"]).read_text("utf8").splitlines())
    refs = manifest["references"]
    assert len(manifest["frozen_prompt_counts"])==7 and sum(manifest["frozen_prompt_counts"].values())==1158
    vmlu = refs["assets/benchmarks/vmlu_valid.jsonl"]
    assert (vmlu["prompts"],vmlu["choices"])==(744,2949)
    assert refs["runs/midtrain_pilot_v1/midtrain_eval.bin"]["token_windows"]==2008542
    for name,expected in pack.SFT.items():
        assert refs["assets/"+name]["sha256"] == sha256(pack.pre_v64(pack.ASSETS/name).read_bytes()).hexdigest() == expected
    assert not any(manifest["gates"].values())

