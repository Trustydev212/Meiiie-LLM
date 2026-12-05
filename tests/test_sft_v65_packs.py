"""Check the shipped conversations, including a second solution from the user's words."""
from collections import Counter
from datetime import date, timedelta
from fractions import Fraction
import json
import operator
import re

import pytest

from meiiie import build_vn_creative_craft_v3 as craft
from meiiie import build_vn_step_math_v2 as math
from meiiie import sft_v65_audit as audit
from meiiie.chat_format import encode_multiturn_sft
from meiiie.eval_vn import vietnamese_ai_slop_hits
from meiiie.prosody import check_luc_bat
from meiiie.verifiers_vn import verify_math_numeric
from meiiie.vn_naturalness_gate import logic_flags


def rows(pack, split):
    path = audit.OUT / (("eval_" if split == "eval" else "") + pack.NAME + ".jsonl")
    return list(map(json.loads, path.read_bytes().splitlines()))


@pytest.fixture(scope="module", autouse=True)
def release_reference_index():
    yield
    audit.references.cache_clear()


@pytest.mark.parametrize("pack", [math, craft])
def test_standalone_rebuild_matches_all_shipped_bytes(pack, tmp_path):
    report = pack.build(tmp_path)
    names = [pack.NAME+".jsonl", "eval_"+pack.NAME+".jsonl", pack.NAME+".manifest.json"]
    for name in names:
        assert (tmp_path/name).read_bytes() == (audit.OUT/name).read_bytes()
    assert set(report["hits"].values()) == {0}
    assert len(report["references"]["IDENTITY_EVAL_PROMPTS"]["sha256"]) == 64
    for path in audit.reference_paths():
        info = report["references"][path.relative_to(audit.ASSETS).as_posix()]
        assert info["rows"] > 0 and info["sha256"] == audit.file_sha256(path)


def test_pack_counts_turns_and_normal_training_encoder():
    tok = audit.tokenizer()
    for pack in (math, craft):
        for split in ("train", "eval"):
            batch = rows(pack, split)
            if pack is math:
                target = dict.fromkeys(math.SCENES, 150 if split == "train" else 15)
            else:
                target = dict(zip(("advice", "scene", "dialogue", "poem"),
                                  (180,140,140,140) if split == "train" else (18,14,14,14)))
            assert Counter(r["pillar"] for r in batch) == target
            for r in batch:
                msgs = r["messages"]
                n = 2 if r["pillar"] == "followup" else 1
                assert r["split"] == split and r["source"] == pack.NAME
                assert [m["role"] for m in msgs] == ["user", "assistant"] * n
                tag = "<|hoithoai|>" if pack is math else craft.TAGS[r["pillar"]]
                assert r["domain_tag"] == tag
                encoded = encode_multiturn_sft(tok, msgs, domain_tag=tag, max_len=768)
                assert encoded is not None and len(encoded[0]) < 768
                for q, a in zip(msgs[::2], msgs[1::2]):
                    assert logic_flags(a["content"], q["content"]) == ()
                    assert vietnamese_ai_slop_hits(a["content"]) == 0


def test_all_splits_cross_pack_and_frozen_isolation():
    ref, coverage = audit.references()
    for name in ("eval","train"):
        path = f"curriculum_references/pre_sft_v64/sft_v6/{name}_sft.jsonl"
        assert coverage[path]["sha256"] == {
            "eval":"cd118b468fb1d056616ec173b0f78d7fe421e43912eae5a904befc65bb62ab26",
            "train":"e544002fca4cbbd3fae3e22ae8c53f4fdd3c0a938300d93be95d6fdeca5fd26f",
        }[name]
    assert coverage["astra_curriculum/eval_math_logic_vn_v1.jsonl"]["rows"] == 120
    assert coverage["benchmarks/vivid_idioms_eval_v1.jsonl"]["rows"] == 200
    assert "runs/midtrain_pilot_v1/midtrain_eval.bin" in coverage
    batches = [rows(pack, split) for pack in (math, craft) for split in ("train", "eval")]
    for i, batch in enumerate(batches):
        audit.check_rows(batch, ref)
        isolated = audit.Index()
        for other in batches[i+1:]:
            isolated.add_rows(other)
        audit.check_rows(batch, isolated)


def test_audit_rejects_short_exact_token_word_vivid_and_family_collisions():
    idx = audit.Index()
    idx.add("Đèn.")
    assert "exact" in idx.hits("ĐÈN")
    idx.add("một hai ba bốn năm sáu bảy tám chín")
    assert "word8" in idx.hits("Hai, ba, bốn, năm, sáu, bảy, tám, chín!")
    idx.add("Lan tỉ mẩn ++ ++ ++ ++ ++ ++ ++ ++ ++ ++ ++")
    assert "token8" in idx.hits("Mới ++ ++ ++ ++ ++ ++ ++ ++ ++ ++ ++")
    idx.add("mây gom nắng chiều", vivid=True)
    assert "vivid3" in idx.hits("Có mây gom nắng quanh nhà")
    idx.families.add("shared")
    with pytest.raises(ValueError, match="shared"):
        audit.check_rows([{"family_id":"shared","messages":[]}], idx)


def quantities(s):
    return list(map(int, re.findall(r"\d+", s)))


def signature(q):
    return tuple(sorted(quantities(q)))


def test_new_math_problem_templates_and_operand_sets():
    old = [r["messages"][0]["content"] for prefix in ("","eval_")
           for r in map(json.loads, (audit.OUT/f"{prefix}math_logic_vn_v1.jsonl").read_bytes().splitlines())]
    new = [r["messages"][0]["content"] for split in ("train", "eval") for r in rows(math, split)]
    assert not ({signature(q) for q in old} & {signature(q) for q in new})
    skeleton = lambda q: re.sub(r"\d+", "#", q.casefold())
    assert not ({skeleton(q) for q in old} & {skeleton(q) for q in new})
    assert len(set(new)) == len(new)


def oracle(scene, values, previous=None):
    """Independent of template symbols and source traces. Inputs are in spoken order."""
    a, *tail = values
    if previous is not None:
        unit = {"khuon":"bánh", "long":"nan", "dong":"vòng", "binh":"lít", "kep":"chiếc"}[scene]
        return f"{previous + a if scene in ('dong','kep') else previous-a} {unit}"
    b = tail[0] if tail else None
    c = tail[1] if len(tail)>1 else None
    if scene in {"men","ve_roi","den","phu","thue","hat","tem","chieutre"}:
        part = Fraction(a*b,100)
        qty = a+part if scene in {"den","phu"} else a-part if scene in {"tem","chieutre"} else part
        unit = {"hat":"kg","tem":"con"}.get(scene,"nghìn đồng")
        return f"{qty} {unit}"
    if scene in {"in","khau","chieu","lo","uong"}:
        shift = c
        if scene == "chieu":
            shift = c * 60 + tail[2]
        elif scene in {"lo", "uong"}:
            shift = -c
        hour, minute = divmod(60*a+b+shift,60)
        return f"{hour} giờ {minute} phút"
    if scene in {"nep","bot","bac","nut","soi"}:
        if scene == "soi":
            price = Fraction(b-c,a)
        elif scene in {"bac","nut"}:
            price = c-a*b
        else:
            price = a*b+(c if scene=="nep" else -c)
        return f"{price} nghìn đồng"
    if scene in {"phao","conlan","may","quet","loc"}:
        if scene == "may":
            return f"{Fraction(b,a)} phút"
        if scene == "loc":
            return f"{a+b*c} lít"
        if scene == "conlan":
            return f"{Fraction(a,b)} mét"
        return f"{a*b+(c or 0)} mét"
    if scene == "khoanh":
        return f"{a*Fraction(b,c)} mét vuông"
    if scene == "cao":
        return f"{a*(1-Fraction(b,c))} gam"
    if scene == "day":
        return f"{a*Fraction(b,c)/tail[2]} mét"
    if scene == "gom":
        return f"{Fraction(a*c,b+c)} miếng"
    if scene == "vi":
        return f"{Fraction(a*b,b+c)} viên"
    if scene == "lich":
        return f"ngày {(date(2025,4,a)+timedelta(days=b)).day} tháng năm"
    if scene == "moc":
        return f"{a-b} tuổi"
    if scene == "sinh":
        return f"{2*a-b} tuổi"
    if scene == "phim":
        return f"{a%7} ngày"
    if scene == "bau":
        return f"{7*a-b} ngày"
    if scene == "muoi":
        return f"{7*a+b} ngày"
    if scene == "du":
        return str(a%b)
    if scene == "mocso":
        return str(a+b-1)
    if scene == "giay":
        return str(a*b)
    if scene == "kho":
        return str(a+b)
    if scene in {"quay","luot"}:
        return str(a-b)
    unit = {"khuon":"bánh","long":"nan","dong":"vòng","binh":"lít","kep":"chiếc"}[scene]
    return f"{a*b} {unit}"


EQUATION = re.compile(r"(\d+(?: [×/+−] (?:\d+|\(\d+ \+ \d+\)))+) = (\d+)")


def check_visible_math(reply):
    equations = EQUATION.findall(reply)
    assert len(equations) == reply.count("=") > 0
    operations = {"×": operator.mul, "/": operator.truediv, "+": operator.add, "−": operator.sub}
    for expr, result in equations:
        expr = re.sub(r"\((\d+) \+ (\d+)\)", lambda m:str(int(m[1])+int(m[2])), expr)
        operands = expr.split()
        value = Fraction(operands[0])
        # The printed steps have one precedence level per expression.
        for op, num in zip(operands[1::2], operands[2::2]):
            num = Fraction(num)
            value = operations[op](value, num)
        assert value == int(result), reply


def test_each_rendered_math_turn_against_independent_solution():
    count = 0
    for split in ("train", "eval"):
        for r in rows(math, split):
            previous = None
            scene = r["family_id"].split("/")[-1]
            for q, a in zip(r["messages"][::2], r["messages"][1::2]):
                prompt, answer = q["content"], a["content"]
                inputs = quantities(prompt)
                expected = oracle(scene, inputs, previous)
                if r["pillar"] == "digits":
                    assert answer.isdigit() and answer == expected
                    assert verify_math_numeric(answer, expected=int(expected)) == 1
                else:
                    check_visible_math(answer)
                    work, final = answer.rstrip(".").split(". ")
                    assert re.sub(r"^(Đáp số: |Đáp án: |Kết quả là )", "", final) == expected
                    if previous is not None:
                        assert quantities(work)[:2] == [previous, inputs[0]]
                    if scene in {"in","khau"}:
                        total_min = inputs[1] + inputs[2]
                        assert quantities(work)[-2:] == list(divmod(total_min,60))
                assert verify_math_numeric(prompt, answer, expected, r["family_id"])
                wrong = re.sub(r"\d+", lambda m:str(int(m[0])+1), expected, count=1)
                assert not verify_math_numeric(prompt, answer, wrong, r["family_id"])
                previous = quantities(expected)[0]
                count += 1
    assert count == 1485


def test_creative_forms_and_distinct_poetic_language():
    seen_lines, seen_grams, texts = set(), set(), set()
    poem_lengths = Counter()
    for split in ("train", "eval"):
        for r in rows(craft, split):
            q, a = [m["content"] for m in r["messages"]]
            assert a not in texts
            texts.add(a)
            p = r["pillar"]
            if p == "poem":
                report = check_luc_bat(a)
                assert report.compliant and report.score == 1.0
                assert report.lines in (2,4)
                poem_lengths[split,report.lines] += 1
                for line in a.splitlines():
                    key = tuple(audit.words(line))
                    assert key not in seen_lines
                    seen_lines.add(key)
                for g in audit.grams(audit.words(a),3):
                    assert g not in seen_grams
                    seen_grams.add(g)
            elif p == "dialogue":
                assert len(a.splitlines()) == 4 and all(s.startswith("– ") for s in a.splitlines())
            else:
                assert 3 <= len(re.findall(r"[.!?…]+",a)) <= (4 if p=="scene" else 5)
    assert all(poem_lengths[s,k] for s in ("train", "eval") for k in (2,4))
