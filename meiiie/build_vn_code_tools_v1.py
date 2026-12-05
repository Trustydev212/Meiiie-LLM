"""Build DEEP-15 from authored cases, replay the published lessons and scan current references."""
from collections import Counter, defaultdict
from hashlib import sha256
from html import escape
import json
from pathlib import Path
import random
import re
import sys
from tempfile import TemporaryDirectory
import unicodedata

from tokenizers import Tokenizer

from meiiie import code_tools_python as python, code_tools_sql as sql, code_tools_sheets as sheets
from meiiie.build_sft_data import IDENTITY_EVAL_PROMPTS
from meiiie.build_sft_v6 import ASSETS, FROZEN, TOKENIZER, read_rows
from meiiie.curriculum_references import pre_v64
from meiiie.build_vn_deep_reasoning import CANNED, MIDTRAIN, PINNED_REFERENCES, text_fields
from meiiie.chat_format import encode_multiturn_sft
from meiiie.dedup_audit import documents, file_sha256, grams, words
from meiiie.eval_vn import vietnamese_ai_slop_hits

VERSION = "vn_code_tools_v1"
OUT = ASSETS / "astra_curriculum"
REVIEW = ASSETS.parent / "runs" / (VERSION + "_review.html")
FILES = {"train": VERSION + ".jsonl", "eval": "eval_" + VERSION + ".jsonl"}
MANIFEST = "manifest_" + VERSION + ".json"
EVAL = dict(zip("ABCD", (13, 13, 12, 12)))
# Hold out whole mechanisms. Hash ranking among transfer topics leaves core skills in train.
TRANSFER = {"A": (("first_match", "enumerate", "reverse_prefix"), ("shared_inner", "reset_accumulator")),
            "B": (("distinct", "offset"), ("below_mean", "difference", "conditional_count")),
            "C": (("weighted", "running_total"), ("minmax", "nonadjacent")),
            "D": (("json_lines", "newline", "text_numbers"), ("git_conflict", "http_cache"))}
SFT = {"sft_v5/train_sft.jsonl": PINNED_REFERENCES["assets/sft_v5/train_sft.jsonl"],
       "sft_v6/train_sft.jsonl": "e544002fca4cbbd3fae3e22ae8c53f4fdd3c0a938300d93be95d6fdeca5fd26f",
       "sft_v6/eval_sft.jsonl": "cd118b468fb1d056616ec173b0f78d7fe421e43912eae5a904befc65bb62ab26"}
JUNK = re.compile(r"<\||\|>|\ufffd|\ufeff|\u200b|\b(?:TODO|TBD|XXX|lorem ipsum|placeholder|điền vào đây)\b|…|\.{3}", re.I)


def rank(value):
    return sha256(f"{VERSION}/{value}".encode()).digest()


def dialogues():
    for line in Path(__file__).with_name("code_tools_dialogues.txt").read_text("utf8").splitlines():
        if line.startswith("# "):
            family = line[2:]
        elif line:
            yield family, line.split("|")


def materialize():
    result = {split: [] for split in FILES}
    for pillar, generator in zip("ABCD", (python.cases, sql.cases, sheets.cases, None)):
        held = {min(group, key=lambda f: rank(pillar+"/"+f)) for group in TRANSFER[pillar]}
        pool = defaultdict(list)
        # Reserve separate inputs as well as separate mechanisms. In particular a held-out
        # SQL query must never see the inventory printed in a training prompt.
        entries = (dialogues() if generator is None else
                   ((family, turns) for i in range(32) for family, turns in generator(i)
                    if (family in held) == (i >= 16)))
        for family, turns in entries:
            pool[family].append(turns)
        for split, target in (("train", 125), ("eval", EVAL[pillar])):
            families = sorted((f for f in pool if (f in held) == (split == "eval")), key=rank)
            # Cycle over families before taking a second sibling. Split assignment precedes dedup.
            selected, seen = [], set()
            for i in range(max(len(pool[f]) for f in families)):
                for family in families:
                    if i >= len(pool[family]):
                        continue
                    turns = pool[family][i]
                    if turns[0] not in seen:
                        selected.append((family, turns))
                        seen.add(turns[0])
                    if len(selected) == target:
                        break
                if len(selected) == target:
                    break
            if len(selected) != target:
                raise ValueError((pillar, split, len(selected)))
            eligible = sorted((turns for _, turns in selected if len(turns) == 4), key=lambda t: rank(t[0]))
            goal = (43 if pillar == "D" else 44) if split == "train" else (5 if pillar in "AB" else 4)
            if len(eligible) < goal:
                raise ValueError((pillar, split, "follow-ups", len(eligible), goal))
            # Give distinct continuations priority over repeating one phrasing across variants.
            repeats = Counter()
            ranked = []
            for turns in eligible:
                ranked.append((repeats[turns[2]], rank(turns[0]), turns[0]))
                repeats[turns[2]] += 1
            follow = {key for _, _, key in sorted(ranked)[:goal]}
            for family, turns in selected:
                texts = turns if turns[0] in follow else turns[:2]
                messages = [dict(role=r, content=t) for r,t in zip(("user","assistant")*2,texts)]
                result[split].append(dict(source=VERSION, family_id=f"{VERSION}/{pillar}/{family}",
                                          pillar=pillar, split=split, domain_tag="<|hoithoai|>", messages=messages))
    for batch in result.values():
        batch.sort(key=lambda r: rank(r["messages"][0]["content"]))
    return result


def fenced(text, language):
    return re.findall(r"```" + language + r"\n([^\x60]*)\n```", text)


def replay(row):
    """Extract code, cell values, fixtures and claims from the actual SFT messages."""
    counts = Counter()
    texts = [m["content"] for m in row["messages"]]
    pillar = row["pillar"]
    if pillar == "A":
        for question, answer in zip(texts[::2], texts[1::2]):
            programs = fenced(question, "python") + fenced(answer, "python")
            if not programs and question == texts[0]:
                raise ValueError(question)
            claims = re.findall(r"(?:[Ii]n ra|Đoạn cũ in|Sau khi sửa, máy in) `([^`]+)`",answer)
            actual = [python.execute(code) for code in programs]
            if actual != claims or any(not 3 <= len(p.splitlines()) <= 6 for p in programs):
                raise ValueError((programs, actual, claims))
            counts["python_snippets"] += len(programs)
            counts["repairs"] += bool(fenced(answer, "python"))
    elif pillar == "B":
        fixture, = fenced(texts[0],"text")
        for answer in texts[1::2]:
            query, = fenced(answer,"sql")
            expected, = fenced(answer,"text")
            actual = sql.render(sql.run(fixture,query))
            if actual != expected:
                raise ValueError((query, actual, expected))
            counts["sql_queries"] += 1
    elif pillar == "C":
        cells = {}
        for line in texts[0].splitlines()[1:]:
            for pair in line.split(" | "):
                ref, raw = pair.split("=")
                cells[ref] = int(raw) if raw.isdecimal() else raw
        for answer in texts[1::2]:
            formula, expected = re.fullmatch(r"`(=[^`]+)` cho kết quả \*\*([0-9.]+)\*\*\. .+",answer).groups()
            if sheets.compute(formula,cells) != float(expected):
                raise ValueError((formula, cells, expected))
            counts["spreadsheet_formulas"] += 1
    return counts


def views(texts):
    return dict.fromkeys([*texts, " ".join(texts), " ".join(texts[::2]), " ".join(texts[1::2])])


def scan_references(rows, tok):
    # Index candidate windows only. A reported example is always from the authored pack.
    exact, word8, token8 = {}, {}, {}
    for row in rows:
        owner = row["family_id"]
        for t in views([m["content"] for m in row["messages"]]):
            ws = words(t)
            exact[tuple(ws)] = owner
            for index, seq in ((word8, ws), (token8,tok.encode(t,add_special_tokens=False).ids)):
                for g in grams(seq):
                    index[g] = owner
    stats, hits = {}, set()

    def scan(name, fields, digest, expected):
        if digest != expected:
            raise ValueError("Reference digest changed: "+name)
        n = nw = nt = 0
        for t, ids in fields:
            n += 1
            w = words(t)
            if tuple(w) in exact:
                hits.add((name,exact[tuple(w)],"exact",t))
            if ids is None:
                ids = tok.encode(t,add_special_tokens=False).ids
            nw += max(0,len(w)-7)
            nt += max(0,len(ids)-7)
            for g in grams(w):
                if g in word8:
                    hits.add((name,word8[g],"word8"," ".join(g)))
            for g in grams(ids):
                if g in token8:
                    hits.add((name,token8[g],"token8",tok.decode(list(g))))
        stats[name] = dict(sha256=digest, fields=n, word_windows=nw, token_windows=nt)
        if not n:
            raise ValueError(name)

    identity = "IDENTITY_EVAL_PROMPTS"
    scan(identity, ((s,None) for s in IDENTITY_EVAL_PROMPTS),
         sha256(json.dumps(IDENTITY_EVAL_PROMPTS,ensure_ascii=False).encode()).hexdigest(),
         PINNED_REFERENCES[identity])
    frozen = {identity:len(IDENTITY_EVAL_PROMPTS)}
    for rel in (*FROZEN,*SFT):
        path = pre_v64(ASSETS / rel)
        rows_in = read_rows(path)
        count = Counter()
        def fields():
            for r in rows_in:
                if "messages" in r:
                    texts = [m["content"] for m in r["messages"]]
                    count["messages"] += len(texts)
                    strings = [*views(texts), *text_fields({k:v for k,v in r.items() if k!="messages"})]
                else:
                    prompts = r.get("turns") or [r.get("question") or r["prompt"]]
                    choices = r.get("choices",[])
                    bare = [re.sub(r"^[A-Z][.)]\s*", "", c) for c in choices]
                    count.update(prompts=len(prompts),choices=len(choices))
                    strings = [*text_fields(r), *bare, " ".join(prompts), " ".join(prompts+bare)]
                yield from ((s,None) for s in dict.fromkeys(strings))
        name = "assets/"+rel
        scan(name, fields(), file_sha256(path), SFT[rel] if rel in SFT else PINNED_REFERENCES[name])
        stats[name].update(records=len(rows_in), **count)
        if rel in FROZEN:
            frozen[rel] = count["prompts"]
            if count["prompts"] != FROZEN[rel]:
                raise ValueError((rel,count))
    mid = MIDTRAIN.relative_to(ASSETS.parent).as_posix()
    docs = ((tok.decode(seq.tolist()),seq.tolist()) for _,seq in documents(MIDTRAIN,tok.get_vocab_size()))
    scan(mid,docs,file_sha256(MIDTRAIN),PINNED_REFERENCES[mid])
    if len(frozen)!=7 or sum(frozen.values())!=1158 or stats["assets/benchmarks/vmlu_valid.jsonl"]["choices"]!=2949:
        raise ValueError(frozen)
    if hits:
        raise ValueError("Reference matches (candidate fragments): "+repr(sorted(hits)))
    return frozen, stats


def audit(splits):
    tok = Tokenizer.from_file(str(TOKENIZER))
    seen, families, summaries = set(), {}, {}
    for split, batch in splits.items():
        sizes, turns, checked = Counter(), Counter(), Counter()
        lengths = []
        families[split] = set()
        for row in batch:
            ms = row["messages"]
            if row["split"] != split or [m["role"] for m in ms] not in (["user","assistant"],["user","assistant"]*2):
                raise ValueError(row)
            key = tuple(words(ms[0]["content"]))
            if key in seen:
                raise ValueError("Repeated opening question: "+ms[0]["content"])
            seen.add(key)
            for m in ms:
                t = m["content"]
                if (not t or t!=t.strip() or t!=unicodedata.normalize("NFC",t) or vietnamese_ai_slop_hits(t)
                        or CANNED.match(t) or JUNK.search(t)):
                    raise ValueError(t)
            families[split].add(row["family_id"])
            sizes[row["pillar"]] += 1
            turns[len(ms)//2] += 1
            packed = encode_multiturn_sft(tok,ms,max_len=768,require_complete_end=True)
            if packed is None or len(packed[0]) > 768 or packed[0][-1] != tok.token_to_id("<eos>"):
                raise ValueError("Overlength: "+row["family_id"])
            lengths.append(len(packed[0]))
            checked.update(replay(row))
        if sizes != (dict.fromkeys("ABCD",125) if split=="train" else EVAL) or turns[2] != (175 if split=="train" else 18):
            raise ValueError((split,sizes,turns))
        summaries[split] = dict(rows=len(batch),pillars=dict(sorted(sizes.items())),two_turn=turns[2],
                                families=sorted(families[split]),max_tokens=max(lengths),executed=dict(checked))
    if families["train"] & families["eval"]:
        raise ValueError("A mechanism crossed splits")
    frozen, refs = scan_references([*splits["train"],*splits["eval"]],tok)
    return dict(version=VERSION,tokenizer_sha256=file_sha256(TOKENIZER),splits=summaries,
                frozen_prompt_counts=frozen,references=refs,gates=dict(exact_overlap=0,word8_overlap=0,
                token8_overlap=0,family_overlap=0,vietnamese_ai_slop_hits=0,canned_openings=0,
                placeholders=0,over_768_tokens=0))


def review(train, report):
    rng = random.Random("DEEP-15/review")
    names = dict(zip("ABCD",("Python","SQL","Bảng tính","Gỡ lỗi và công cụ")))
    parts = ['''<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Meiiie · 12 bài thực hành</title><style>:root{color-scheme:light dark;--paper:Canvas;--ink:CanvasText;--link:LinkText;--line:GrayText}body{max-width:54rem;margin:auto;padding:1rem;color:var(--ink);background:var(--paper);font:1rem/1.5 system-ui}agent-embed{display:block}article{border-top:1px solid var(--line)}summary{cursor:pointer;color:var(--link)}pre{white-space:pre-wrap;overflow-wrap:anywhere}dt{font-weight:650}dd{margin-left:0;white-space:pre-wrap}</style>
<agent-embed><h1>12 bài thực hành lập trình và tin học</h1><p>Lấy ngẫu nhiên ba hội thoại huấn luyện ở mỗi trụ. Mở “Dòng JSONL gốc” để đối chiếu từng ký tự với tệp huấn luyện.</p>''']
    parts.append(f"<p>500 bài huấn luyện, 50 bài đánh giá. Hội thoại dài nhất lần lượt là {report['splits']['train']['max_tokens']} và {report['splits']['eval']['max_tokens']} token.</p>")
    lines = train.read_text("utf8").splitlines()
    for p, title in names.items():
        parts.append(f"<section><h2>{title}</h2>")
        for line in rng.sample([s for s in lines if json.loads(s)["pillar"]==p],3):
            row = json.loads(line)
            parts.append("<article><dl>")
            for m in row["messages"]:
                role = "Người hỏi" if m["role"]=="user" else "Meiiie"
                parts.append(f"<dt>{role}</dt><dd>{escape(m['content'])}</dd>")
            parts.append("</dl><details><summary>Dòng JSONL gốc</summary><pre>"+escape(line)+"</pre></details></article>")
        parts.append("</section>")
    return "\n".join(parts+["</agent-embed></html>\n"])


def build(out=OUT, review_path=REVIEW):
    out.mkdir(parents=True, exist_ok=True)
    # Keep staging outside the directory recursively scanned for published eval packs.
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp)
        for split, rows in materialize().items():
            raw = "".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows)
            (stage/FILES[split]).write_bytes(raw.encode())
        report = audit({s:read_rows(stage/f) for s,f in FILES.items()})
        report["sha256"] = {f:file_sha256(stage/f) for f in FILES.values()}
        (stage/MANIFEST).write_bytes((json.dumps(report,ensure_ascii=False,indent=2)+"\n").encode())
        html = review(stage/FILES["train"],report)
        for name in (*FILES.values(),MANIFEST):
            (stage/name).replace(out/name)
        review_path.write_bytes(html.encode())
    return report


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(build()["sha256"],indent=2))

