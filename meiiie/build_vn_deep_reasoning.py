"""Build vn_deep_reasoning_v1 on CPU, then print a stratified sample verbatim."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random
import re
import sys
from tempfile import TemporaryDirectory
import unicodedata

from tokenizers import Tokenizer

from meiiie.curriculum_references import pre_v63, sft_reference_files
from meiiie.build_sft_data import IDENTITY_EVAL_PROMPTS
from meiiie.build_sft_v6 import ASSETS, FROZEN, FROZEN_SHA256, TOKENIZER, frozen_checker
from meiiie.chat_format import encode_multiturn_sft
from meiiie.dedup_audit import documents, file_sha256, grams, words
from meiiie.deep_reasoning_check import check_math
from meiiie.deep_reasoning_math import math_families
from meiiie.eval_vn import vietnamese_ai_slop_hits

VERSION = "vn_deep_reasoning_v1"
OUT = ASSETS / "astra_curriculum"
MIDTRAIN = ASSETS.parent / "runs/midtrain_pilot_v1/midtrain_eval.bin"
FILES = {"train": VERSION + ".jsonl", "eval": "eval_" + VERSION + ".jsonl"}
MANIFEST = "manifest_" + VERSION + ".json"
SOURCE = Path(__file__).parent
CANNED = re.compile(r"^\s*(?:chắc chắn rồi|chắc chắn!|vâng[, ]+tất nhiên|dĩ nhiên rồi|dưới đây là)", re.I)
JUNK = re.compile(r"<\||\|>|\ufffd|\{[^}]*\}|\[[^]]+\]|\b(?:TODO|TBD|XXX|lorem ipsum)\b|_{2,}|…|\.{3}", re.I)
HP = "https://archive.org/details/tudientiengviet_vnnh_2003"
VNTK = "https://github.com/vntk/dictionary/blob/2408c9d2c7e6908d166a773b60fd216492326d97/data/dictionary.json"
PINNED_REFERENCES = {
    **{"assets/" + name: FROZEN_SHA256["assets/" + name] for name in FROZEN},
    "assets/sft_v5/eval_identity.jsonl": "9be20c9b71291ff1431877674705f55519d9336e10b7e625253c3e46093fdf73",
    "assets/sft_v5/eval_sft.jsonl": "04ec41e6240771c3b2b8ccda1544d6de4156f5e66b91d2dd08193d3706d44827",
    "assets/sft_v5/luc_bat_prompts.jsonl": "c37f20cc5b45b040a7f013f27e4b38f9ffd6b2bd940d40f32f1cce907cdfb1ae",
    "assets/sft_v5/train_sft.jsonl": "2aff4b5281608176f97491c5f7fc85060837fedaa35a54dcce3ca41bc8fb7af9",
    "assets/sft_v6/eval_sft.jsonl": "f7e35cdb8299c469d459039219eb4062af95b8c1b1a1bb20f57ff7baaa15d4dc",
    "assets/sft_v6/train_sft.jsonl": "f7b098b34e094a3ddaa3173120df9b28c785df95fcd064936cf1b8bce33329c9",
    "runs/midtrain_pilot_v1/midtrain_eval.bin": "1876d2e6591a4373688366b7db0255568c33c297209e8ecd0b2e41b6288b0c0f",
    "IDENTITY_EVAL_PROMPTS": FROZEN_SHA256["IDENTITY_EVAL_PROMPTS"],
}
HEADWORDS = {
    "gianh_danh": "giành / dành", "sap_nhap": "sáp nhập / sát nhập", "bang_quan": "bàng quan / bàng quang",
    "chin_chan": "chín chắn", "tri_mang": "trí mạng / chí mạng", "bo_sung": "bổ sung",
    "tham_quan": "tham quan", "xu_ly": "xử lí / xử lý", "kiem_soat": "kiểm soát", "du_da": "dư dả",
    "suc_tich": "súc tích", "suong_sa": "suồng sã", "vo_hinh_trung": "vô hình trung",
    "cuu_canh": "cứu cánh", "yeu_diem": "yếu điểm", "tuu_trung": "tựu trung", "phong_phanh": "phong phanh / mong manh",
}
# Zero-based scan leaves in the cited 2003 edition, including cross-references.
DICTIONARY_LEAVES = {
    "gianh_danh": [406, 257], "sap_nhap": [863], "bang_quan": [48], "chin_chan": [176],
    "tri_mang": [1048, 169], "bo_sung": [93], "tham_quan": [924], "xu_ly": [1178],
    "kiem_soat": [537], "du_da": [282], "suc_tich": [886, 887], "suong_sa": [888],
    "vo_hinh_trung": [1137], "cuu_canh": [249], "yeu_diem": [1184], "tuu_trung": [1098],
    "phong_phanh": [796, 650],
}
NOTE_GROUPS = {
    "time": "ca_doc xe_thu gio_luyen bong_cot co_kho tu_thu nhan_cu ma_hen ve_muc lich_go",
    "measure": "can_cat tieng_go den_bong da_quyen nen_san tien_chi cho_ca duong_tuan cho_muoi kim_la",
    "rule": "vien_da giay_tham nuoc_len vuon_rong ong_am xep_chu muon_phong bien_vai xuong_diem hao_mau",
    "records": "ban_khac ban_sao thu_son anh_mau phien_dich tang_sach cam_co om_ruou hang_gach thuyen_day",
}


def authored(name):
    raw = (SOURCE / f"deep_reasoning_{name}.txt").read_text("utf-8-sig").strip()
    for block in re.split(r"\n\s*\n", raw):
        header, *lines = block.splitlines()
        if not header.startswith("@") or any(not line.strip() for line in lines):
            raise ValueError(header)
        yield header[1:].split("|"), lines


def families():
    for topic, family, cases in math_families():
        yield "A", topic, family, cases
    for (family, topic), lines in authored("causal"):
        premise, *items = lines
        if len(items) != 6:
            raise ValueError(family)
        pairs = [item.split("|") for item in items]
        cases = []
        for indices in [(0,), (1, 2), (3,), (4, 5)]:
            turns = [t for idx in indices for t in pairs[idx]]
            turns[0] = premise + " " + turns[0]
            cases.append((turns, {"task": topic}))
        yield "B", "condition_or_change" if topic in {"condition", "counter"} else topic, family, cases
    for (family,), lines in authored("notes"):
        p, evidence, first, second, changed, missing = lines
        q, a = first.split("|")
        q2, a2 = second.split("|")
        before, *alt_q, after = changed.split("|")
        partial, abstain = missing.split("|")
        cases = []
        for left, right, ask, answer, label in [
                (p, evidence, q, a, "synthesis"), (p, evidence, q2, a2, "synthesis"),
                (before, evidence, alt_q[0] if alt_q else q, after, "synthesis"),
                (p, partial, q, abstain, "missing_link")]:
            cases.append(([f"{left}\n\n{right}\n\n{ask}", answer], {"task": label}))
        topic = next((k for k, v in NOTE_GROUPS.items() if family in v.split()), "routing")
        yield "C", topic, family, cases
    for (family, topic), lines in authored("language"):
        meta = {"task": topic}
        if topic == "lex":
            meta["dictionary_headwords"] = HEADWORDS[family]
        yield "D", topic, family, [(line.split("|"), meta) for line in lines]


def stable_rank(value):
    return sha256(f"{VERSION}/{value}".encode()).hexdigest()


def materialize():
    groups = defaultdict(list)
    for pillar, topic, name, cases in families():
        groups[pillar, topic].append((f"{VERSION}/{pillar}/{name}", cases))
    result = {"train": [], "eval": []}
    for (pillar, topic), group in sorted(groups.items()):
        for i, (family, cases) in enumerate(sorted(group, key=lambda item: stable_rank(item[0]))):
            split = "eval" if i == 0 else "train"
            if len(cases) != 4:
                raise ValueError(family)
            for turns, meta in cases:
                if len(turns) not in (2, 4):
                    raise ValueError((family, turns))
                messages = [{"role": role, "content": s} for role, s in zip(["user", "assistant"]*2, turns)]
                result[split].append({"source": VERSION, "family_id": family, "pillar": pillar, **meta,
                                      "split": split, "domain_tag": "<|hoithoai|>", "messages": messages})
    for rows in result.values():
        rows.sort(key=lambda r: stable_rank(r["messages"][0]["content"]))
    return result


def text_fields(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for child in value.values():
            yield from text_fields(child)
    elif isinstance(value, list):
        for child in value:
            yield from text_fields(child)


def reference_audit(rows, tok):
    # Index the much smaller candidate, then scan every reference field/document.
    # Store owner IDs to make a collision actionable without retaining corpora.
    word_index, tok_index, exact = (defaultdict(set) for _ in range(3))
    hit, counts = frozen_checker()
    if len(counts) != 7 or sum(counts.values()) != 1158:
        raise ValueError(counts)
    issues = set()
    for row in rows:
        owner = row["family_id"]
        for msg in row["messages"]:
            content = msg["content"]
            for piece in dict.fromkeys([content, *content.split("\n\n")]):
                if hit(piece):
                    issues.add((owner, "frozen prompt substring", piece))
                exact[tuple(words(piece))].add(owner)
            for g in grams(words(content)):
                word_index[g].add(owner)
            for g in grams(tok.encode(content, add_special_tokens=False).ids):
                tok_index[g].add(owner)

    refs = {}
    def scan(texts, name, path=None):
        fields = windows = 0
        for s in texts:
            fields += 1
            w = words(s)
            key = tuple(w)
            for owner in exact.get(key, ()):
                issues.add((owner, name, " ".join(key)))
            windows += max(0, len(w)-7)
            for g in grams(w):
                for owner in word_index.get(g, ()):
                    issues.add((owner, name, " ".join(g)))
        if not fields:
            raise ValueError(f"Empty reference {name}")
        digest = file_sha256(path) if path else sha256(json.dumps(list(IDENTITY_EVAL_PROMPTS), ensure_ascii=False).encode()).hexdigest()
        refs[name] = {"sha256": digest, "text_fields_or_docs": fields, "word_windows": windows}

    scan(IDENTITY_EVAL_PROMPTS, "IDENTITY_EVAL_PROMPTS")
    paths = [ASSETS / name for name in FROZEN]
    for version in ("sft_v5", "sft_v6"):
        found = sft_reference_files(ASSETS / version)
        required = {"train_sft.jsonl", "eval_sft.jsonl"}
        if version == "sft_v5":
            required.update({"eval_identity.jsonl", "luc_bat_prompts.jsonl"})
        if not required <= {p.name for p in found}:
            raise ValueError(f"Incomplete {version}")
        paths.extend(found)
    for path in paths:
        with pre_v63(path).open(encoding="utf8") as f:
            scan((s for line in f for s in text_fields(json.loads(line))), path.relative_to(ASSETS.parent).as_posix(), pre_v63(path))

    token_windows = 0
    def decoded_docs():
        nonlocal token_windows
        for _, ids in documents(MIDTRAIN, tok.get_vocab_size()):
            seq = ids.tolist()
            token_windows += max(0, len(seq)-7)
            for g in grams(seq):
                for owner in tok_index.get(g, ()):
                    issues.add((owner, "midtrain BPE", tok.decode(list(g))))
            yield tok.decode(seq, skip_special_tokens=True)
    mid = MIDTRAIN.relative_to(ASSETS.parent).as_posix()
    scan(decoded_docs(), mid, MIDTRAIN)
    refs[mid]["token_windows"] = token_windows
    for name, expected in PINNED_REFERENCES.items():
        if refs.get(name, {}).get("sha256") != expected:
            raise ValueError(f"Missing or changed frozen reference: {name}")
    if issues:
        raise ValueError("\n".join(" | ".join(i) for i in sorted(issues)))
    return counts, refs


def audit(rows):
    tok = Tokenizer.from_file(str(TOKENIZER))
    splits, families_seen, prompts_seen = {}, set(), set()
    for split, batch in rows.items():
        counts = Counter(r["pillar"] for r in batch)
        target = 200 if split == "train" else 20
        if counts != dict.fromkeys("ABCD", target):
            raise ValueError(f"{split}: {counts}")
        ids = Counter(r["family_id"] for r in batch)
        if set(ids.values()) != {4} or families_seen.intersection(ids):
            raise ValueError("Family overlap or incomplete family")
        families_seen.update(ids)
        lengths = []
        for r in batch:
            ms = r["messages"]
            key = tuple(words(ms[0]["content"]))
            if key in prompts_seen:
                raise ValueError(f"Repeated opening question: {r}")
            prompts_seen.add(key)
            if r["pillar"] == "A":
                check_math(r)
            if r["pillar"] == "B" and any(not 2 <= len(re.split(r"(?<=[.!?]) +", m["content"])) <= 3 for m in ms[1::2]):
                raise ValueError(f"Expected two or three sentences: {r}")
            if r["pillar"] == "C" and len(ms[0]["content"].split("\n\n")) != 3:
                raise ValueError(f"Expected two evidence paragraphs followed by a question: {r}")
            for m in ms:
                s = m["content"]
                if (not s.strip() or s != unicodedata.normalize("NFC", s) or JUNK.search(s) or vietnamese_ai_slop_hits(s)
                        or (m["role"] == "assistant" and CANNED.search(s))):
                    raise ValueError(f"Text hygiene: {s}")
            packed = encode_multiturn_sft(tok, ms, max_len=768, require_complete_end=True)
            if packed is None or len(packed[0]) > 768 or packed != encode_multiturn_sft(tok, ms, max_len=8192):
                raise ValueError(f"Packing clipped {r['family_id']}")
            lengths.append(len(packed[0]))
        followups = sum(r["pillar"] == "B" and len(r["messages"]) == 4 for r in batch)
        missing = sum(r["task"] == "missing_link" for r in batch)
        if followups != target//2 or missing != target//4:
            raise ValueError((followups, missing))
        splits[split] = {"rows": len(batch), "families": len(ids), "pillars": dict(sorted(counts.items())),
                         "tasks": dict(sorted(Counter(r["task"] for r in batch).items())),
                         "B_two_turn": followups, "C_missing_link": missing, "max_encoded": max(lengths)}
    frozen, refs = reference_audit(rows["train"] + rows["eval"], tok)
    return {"dataset": VERSION, "splits": splits, "max_len": 768, "tokenizer_sha256": file_sha256(TOKENIZER),
            "split_rule": "Within each pillar and stratum hold out the family with least SHA-256 of version/family_id before auditing or packing.",
            "reference_scope": "All candidate turns, plus standalone note paragraphs/questions for exact matches. All JSON string fields and decoded EOS-delimited documents for normalized Unicode word 8-grams. Raw midtrain token 8-grams within each EOS-delimited document. Frozen prompt substring checker on turns and note components.",
            "frozen_prompt_counts": frozen, "reference_files": refs,
            "dictionary": {"edition": "Hoàng Phê (chủ biên), Từ điển tiếng Việt, 2003", "edition_url": HP,
                           "ocr_sha256": "ab86a0e5fdb6be34cf79ec6ca4c87daa8fd4043576d08c683c9627ac1e1d2bae",
                           "cross_check": VNTK, "vntk_sha256": "fb41663096d6a24de8854567e5a4c5aded5bf39ce7bc2172d3cd0211c360c763",
                           "headwords_by_family": HEADWORDS,
                           "scans_by_family": {k: [f"{HP}/page/n{leaf}/mode/1up" for leaf in v] for k, v in DICTIONARY_LEAVES.items()}},
            "checks": {"math_rows_resolved_from_prompt": len([r for batch in rows.values() for r in batch if r["pillar"] == "A"]),
                       "ai_slop_hits": 0, "canned_openings": 0, "placeholders": 0, "encoding_drops_or_clips": 0,
                       "reference_overlap": 0, "shared_families": 0, "duplicate_opening_prompts": 0}}


def build(out=OUT):
    rows = materialize()
    report = audit(rows)
    with TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)
        for split, name in FILES.items():
            raw = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows[split]).encode()
            (stage/name).write_bytes(raw)
            report["splits"][split]["sha256"] = sha256(raw).hexdigest()
        (stage/MANIFEST).write_bytes((json.dumps(report, indent=2, ensure_ascii=False)+"\n").encode())
        for name in [*FILES.values(), MANIFEST]:
            (stage/name).replace(out/name)
    return report


def samples(path, per_pillar=3, seed=16003):
    lines = path.read_text("utf8").splitlines()
    rng = random.Random(seed)
    for pillar in "ABCD":
        yield from rng.sample([line for line in lines if json.loads(line)["pillar"] == pillar], per_pillar)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    report = build()
    print(json.dumps(report["splits"], ensure_ascii=False))
    for line in samples(OUT / FILES["train"]):
        print(line)

