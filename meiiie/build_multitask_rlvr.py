"""Build and audit the Stage 4 RLVR training set on CPU."""

from collections import Counter
from functools import lru_cache
from hashlib import sha256
from itertools import islice
import json
from pathlib import Path
import re
import unicodedata
from urllib.request import urlopen

import pyarrow.parquet as pq

from meiiie.build_math_logic_vn import numbers
from meiiie.build_sft_data import IDENTITY_EVAL_PROMPTS, _norm_overlap_key, overlaps_eval
from meiiie.build_sft_v6 import ASSETS, ASTRA_COUNTS, FROZEN, read_rows, viquad_fields
from meiiie.build_vivid_bench import STEM as VIVID_STEM, _save
from meiiie.post_train import rlvr_passed, rlvr_reward
from meiiie.verifiers_vn import math_reference_final


OUT = ASSETS / "simpo_v5"
DATA = OUT / "rlvr_multitask_v1.jsonl"
MANIFEST = OUT / "manifest_rlvr_multitask_v1.json"
ASTRA = ASSETS / "astra_curriculum"
VIQUAD = ASSETS / "hf_cache/taidng__UIT-ViQuAD2.0"
REVISION = "406f09a45cc106a8f7b7fd0c25078883fe58cb1f"
VIQUAD_SPLITS = {
    "validation": (3814, "8c81bdd75bd39eeff98df769f2282453397fa8c7004085e4fe3fc6e419733ae0"),
    "test": (7301, "e6453e0fa0bc94128579b37a9ca4e8381c5301960944ca6399dccc85a785a805"),
}


def key(text):
    return _norm_overlap_key(unicodedata.normalize("NFC", text).casefold())


def frozen_fields():
    """Index source questions, individual turns and passages before selecting rows."""
    suites = {}

    def add(name, fields):
        suites[name] = {key(t) for t in fields if t.strip()}
        if not suites[name]:
            raise ValueError(f"Empty frozen suite: {name}")

    add("IDENTITY_EVAL", IDENTITY_EVAL_PROMPTS)
    for path, count in {**FROZEN, "benchmarks/vivid_idioms_eval_v1.jsonl": 200}.items():
        rows = read_rows(ASSETS / path)
        fields = [t for r in rows for t in r.get("turns", [r.get("question") or r.get("prompt")])]
        if len(fields) != count:
            raise ValueError(f"Incomplete frozen suite: {path}")
        add(Path(path).stem, fields)
        if "vivid" in path:
            add("vivid_clues", (t.removeprefix(VIVID_STEM) for t in fields))
    for name in ("math_logic_vn_v1", "vn_wiki_fact_qa_v1"):
        count = ASTRA_COUNTS[name]["eval"]
        rows = read_rows(ASTRA / f"eval_{name}.jsonl")
        if len(rows) != count:
            raise ValueError(f"Incomplete eval_{name}")
        add("eval_" + name, (m["content"] for r in rows for m in r["messages"]
                              if m["role"] == "user" or name.startswith("vn_wiki")))
        add(name + "_eval_families", (r["family_id"] for r in rows))
    post_stage4_evals = {"eval_vn_chat_luc_bat_v1"}
    for path in sorted(ASTRA.glob("eval_*.jsonl")):
        if path.stem in suites or path.stem in post_stage4_evals:
            continue
        rows = read_rows(path)
        add(path.stem, (m["content"] for r in rows for m in r["messages"] if m["role"] == "user"))
        add(path.stem + "_families", (r["family_id"] for r in rows))
    for version in ("sft_v5", "sft_v6"):
        rows = read_rows(ASSETS / version / "eval_sft.jsonl")
        add(version + "_viquad", (field for r in rows if r["source"].startswith("viquad2_")
                                   for field in viquad_fields(r)))
        add(version + "_poetry", (r["messages"][0]["content"].partition("\n")[2]
                                   for r in rows if r["source"] == "verified_luc_bat"))
    for split, (count, digest) in VIQUAD_SPLITS.items():
        filename = f"{split}-00000-of-00001.parquet"
        path = VIQUAD / ("data__" + filename)
        if not path.exists():
            url = f"https://huggingface.co/datasets/taidng/UIT-ViQuAD2.0/resolve/{REVISION}/data/{filename}"
            with urlopen(url, timeout=60) as response:
                payload = response.read()
            if sha256(payload).hexdigest() != digest:
                raise ValueError(f"Checksum mismatch: {url}")
            _save(path, payload)
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Checksum mismatch: {path}")
        tab = pq.read_table(path, columns=["question", "context"])
        if len(tab) != count:
            raise ValueError(f"Incomplete ViQuAD2 {split}")
        add("ViQuAD2_" + split, tab["question"].to_pylist() + tab["context"].to_pylist())
    return suites


def audit_fields(row):
    yield row["prompt"]
    yield from (m["content"] for m in row.get("messages", []))
    for name in ("source_prompt", "source_passage", "family_id"):
        if name in row:
            yield row[name]
    for name in ("prefix", "question", "passage"):
        if name in row["spec"]:
            yield row["spec"][name]


def stable_order(rows):
    return sorted(rows, key=lambda r: sha256(r["messages"][0]["content"].encode()).digest())


def poetry_rows(source):
    for r in read_rows(source):
        lines = [line for line in r["reference"].splitlines() if line.strip()]
        yield dict(task_type="luc_bat", prompt=r["prefix"], spec={}, reference="\n".join(lines[:2]),
                   source_id=r["id"])


def math_rows():
    for r in stable_order(read_rows(ASTRA / "math_logic_vn_v1.jsonl")):
        kind = r["family_id"].split("/")[2]
        if kind not in {"add", "sub", "mul", "div", "digits", "square", "rect", "triangle"}:
            continue
        q, a = [m["content"] for m in r["messages"][:2]]
        (answer,) = numbers(math_reference_final(a))
        prompt = q if kind == "digits" else q + " Chỉ ghi kết quả bằng số, bỏ đơn vị."
        yield dict(task_type="math", prompt=prompt, spec={"answer": answer}, reference=str(answer),
                   family_id=r["family_id"], source_prompt=q)


EVENTS = ("đọc thơ", "đổi sách", "kể chuyện", "gấp giấy", "tập hát", "vẽ ký họa",
          "học đánh cờ", "làm đèn lồng", "đan giỏ", "nặn tò he", "viết thư pháp",
          "chơi ô ăn quan", "vẽ tranh lụa", "hát dân ca")
VENUES = ("thư viện", "nhà văn hóa", "sân đình", "phòng sinh hoạt chung")


def synthetic_train_families(names):
    # Split before rendering. Keep all venues, paraphrases and evidence-removal pairs together.
    return islice((name for name in names if int(sha256(name.encode()).hexdigest()[:8], 16) % 20), 11)


def format_rows():
    for i, event in enumerate(synthetic_train_families(EVENTS)):
        for j, place in enumerate(VENUES):
            hour = f"{8 + (i + j) % 9} giờ"
            facts = f"Buổi {event} bắt đầu lúc {hour} tại {place}."
            count = 2 + (i + j) % 2
            bullet = [f"- Hoạt động: {event}", f"- Địa điểm: {place}"]
            if count == 3:
                bullet.append(f"- Giờ bắt đầu: {hour}")
            terms = {"required_keywords": [event, place]}
            variants = [
                ("Ghi lại tên hoạt động và địa điểm" + (", kèm giờ bắt đầu" if count == 3 else "")
                 + f". Dùng đúng {count} dòng gạch đầu dòng.",
                 dict(terms, exact_bullets=count), "\n".join(bullet)),
                ("Soạn lời mời gồm đúng hai câu, nêu đủ hoạt động, địa điểm và giờ.",
                 dict(terms, exact_sentences=2, required_keywords=[event, place, hour]),
                 f"Mời bạn đến {place} dự buổi {event}. Chúng mình bắt đầu lúc {hour}."),
                ("Viết tiêu đề từ 5 đến 12 từ, có tên hoạt động và địa điểm.",
                 dict(terms, min_words=5, max_words=12), f"Hẹn {event} tại {place}"),
                (f"Viết một lời nhắc có đủ ba cụm “{event}”, “{hour}” và “{place}”.",
                 {"required_keywords": [event, hour, place]}, f"Nhớ ghé {place} lúc {hour} để cùng {event} nhé."),
                ("Viết tin báo buổi này đã kết thúc, giữ tên hoạt động và địa điểm. Tránh hai từ “sắp” và “sẽ”.",
                 dict(terms, forbidden_words=["sắp", "sẽ"]), f"Buổi {event} ở {place} đã khép lại."),
            ]
            for instruction, spec, gold in variants:
                yield dict(task_type="format", prompt=facts + " " + instruction, spec=spec, reference=gold,
                           synthetic_family=event)


def reading(passage, question, answer, **source):
    instruction = "Trả lời bằng một cụm từ trong đoạn. Nếu thiếu dữ kiện, trả lời “Không đủ thông tin”."
    spec = dict(passage=passage, question=question, unanswerable=answer is None)
    if answer is not None:
        spec["answer"] = answer
    return dict(task_type="grounded", prompt=f"{passage}\n\n{question} {instruction}", spec=spec,
                reference=answer or "Không đủ thông tin.", **source)


def wiki_pairs():
    patterns = (
        (re.compile(r" thuộc (?:tỉnh|thành phố) ([A-ZĐÀ-Ỹ][^,.;()]{2,35})(?:, Việt Nam)?\b"),
         "Theo đoạn trích, {name} thuộc tỉnh hoặc thành phố nào?", re.compile(r"\btỉnh\b|thành phố", re.I)),
        (re.compile(r"\b(?:tại|ở) ([A-ZĐÀ-Ỹ][A-Za-zÀ-ỹĐđ\s\-]{2,32})(?:,|\.|;|$)"),
         "Theo đoạn trích, địa điểm nào gắn với {name}?", re.compile(r"\btại\b|\bở\b", re.I)),
        (re.compile(r"\bnăm (\d{4})\b"),
         "Theo đoạn trích, mốc năm nào được nhắc đến về {name}?", re.compile(r"\b\d{4}\b")),
        (re.compile(r" là (?:một )?([^,.;()]{8,40})(?:,|\.| của| tại| ở)"),
         "Theo đoạn trích, {name} được giới thiệu là gì?", re.compile(r" là (?:một )?", re.I)),
    )
    bad_tail = re.compile(r"\b(?:được|đặt|có|để|với|và|nhưng|còn|khi|trong|trên|dưới|của)$", re.I)
    for r in stable_order(read_rows(ASTRA / "vn_wiki_fact_qa_v1.jsonl")):
        if r["split"] != "train":
            raise ValueError("Non-training wiki source")
        first_msg = r["messages"][1]["content"]
        first, _, second = first_msg.partition(". ")
        if not second and len(r["messages"]) >= 4:
            second = r["messages"][3]["content"]
            first = first_msg.rstrip(".")
        if not second or len(second.split()) < 6:
            continue
        source = f"{first}. {second}"
        name = re.split(r" \(|,", r["title"])[0]
        for rx, qt, forbid_rx in patterns:
            match = rx.search(first)
            if not match:
                continue
            answer = match.group(1).strip()
            if not answer or bad_tail.search(answer) or key(answer) in key(second + " " + name) or forbid_rx.search(second):
                continue
            q = qt.format(name=name)
            meta = dict(family_id=r["family_id"], source_prompt=r["messages"][0]["content"], source_passage=source)
            yield [reading(first + ".", q, answer, **meta), reading(second, q, None, **meta)]
            break


def delivery_pairs():
    # Each pair asks the same question. Only the sentence containing the answer differs.
    goods = ("vở ô ly", "bút chì", "hộp màu", "sách ảnh", "giấy vẽ", "thước kẻ",
             "bản đồ", "đất nặn", "vở nhạc", "giấy màu", "truyện tranh", "mực tím", "phấn màu", "tẩy chì")
    for i, item in enumerate(synthetic_train_families(goods)):
        for j, person in enumerate(("Hạnh", "Dũng", "Hà", "Nga", "Tín")):
            place = ("thư viện", "phòng mỹ thuật", "văn phòng", "phòng nhạc", "kho")[j]
            time = f"{8 + i % 5} giờ {10 + j * 5} phút"
            name = ("Mai", "Tâm", "Phúc", "Linh", "Vân")[(i + j) % 5]
            first = f"{person} mang một thùng {item} đến trường."
            details = [(f"Thùng hàng được đặt ở {place}.", "Thùng hàng được để ở đâu?", place),
                       (f"{name} ký nhận hàng.", "Ai đã ký nhận thùng hàng?", name),
                       (f"Hàng đến lúc {time}.", "Thùng hàng đến trường lúc mấy giờ?", time)]
            k = (i + j) % len(details)
            sentence, q, answer = details[k]
            context = first + " " + details[(k + 1) % 3][0]
            yield [reading(context + " " + sentence, q, answer, synthetic_family=item),
                   reading(context, q, None, synthetic_family=item)]


def wrong_answer(row):
    if row["task_type"] == "math":
        return str(row["spec"]["answer"] + 1)
    if row["task_type"] == "luc_bat":
        return row["prompt"]
    if row["task_type"] == "format":
        if "forbidden_words" in row["spec"]:
            return row["reference"] + " Hẹn sẽ gặp lại."
        return "Thông báo."
    return "Không đủ thông tin." if not row["spec"]["unanswerable"] else "Đà Lạt"


def overlap_checker(suites):
    prompts = {name: sorted(fields) for name, fields in suites.items() if not name.endswith("_families")}

    @lru_cache(maxsize=12000)
    def hits(text):
        return frozenset(name for name, fields in suites.items()
                         if text in fields or (name in prompts and overlaps_eval(text, prompts[name])))

    def check(row):
        return set().union(*(hits(key(t)) for t in audit_fields(row)))
    return check


def validate(rows, suites, check=None):
    overlaps = Counter(dict.fromkeys(suites, 0))
    check = check or overlap_checker(suites)
    for row in rows:
        overlaps.update(check(row))
        for reply, expected in ((row["reference"], True), (wrong_answer(row), False)):
            reward = rlvr_reward(row, reply)
            if rlvr_passed(row, reply, reward) != expected or (not expected and reward >= 0):
                raise ValueError(f"Reference or negative control failed ({reward}): {row} / {reply}")
    if any(overlaps.values()):
        raise ValueError(f"Frozen overlap: {overlaps}")
    return dict(overlaps)


def build():
    suites = frozen_fields()
    check = overlap_checker(suites)
    poetry = OUT / "luc_bat_rlvr_prompts_v1.jsonl"
    if not poetry.exists():
        poetry = OUT / "luc_bat_rl_train.jsonl"
    rows = list(poetry_rows(poetry))
    seen = set()
    for row in math_rows():
        prompt = key(row["source_prompt"])
        if prompt not in seen and not check(row):
            seen.add(prompt)
            rows.append(row)
            if len(seen) == 275:
                break
    rows.extend(format_rows())
    n_wiki = 0
    for pair in wiki_pairs():
        if not any(check(r) for r in pair):
            rows.extend(pair)
            n_wiki += 1
            if n_wiki == 55:
                break
    for pair in delivery_pairs():
        rows.extend(pair)
    counts = Counter(r["task_type"] for r in rows)
    if counts != dict(luc_bat=428, math=275, format=220, grounded=220):
        raise ValueError(f"Incomplete training pool: {counts}")
    overlaps = validate(rows, suites, check)
    payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()
    report = dict(rows=len(rows), distinct_prompts=len({key(r["prompt"]) for r in rows}), tasks=counts,
                  poetry_source=poetry.name, poetry_distinct_prefixes=len({r["prompt"] for r in rows if r["task_type"] == "luc_bat"}),
                  wiki_train_pairs=n_wiki, synthetic_reading_pairs=55, viquad_revision=REVISION,
                  pass_rule="Poetry: positive reward and compliant prosody. Other tasks: reward == 1.",
                  gold_pass=len(rows), wrong_rejected=len(rows), sha256=sha256(payload).hexdigest(),
                  overlap_method="Normalized exact source-family and field matches plus the project's bidirectional "
                                 "substring check on prompts, individual turns, passages and source text.",
                  frozen_fields={k: len(v) for k, v in suites.items()}, overlaps=overlaps)
    _save(DATA, payload)
    _save(MANIFEST, (json.dumps(report, ensure_ascii=False, indent=2) + "\n").encode())
    return report


if __name__ == "__main__":
    print(json.dumps(build(), indent=2))
