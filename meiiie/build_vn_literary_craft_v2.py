"""Build the authored Vietnamese literary craft conversations and audit their text on CPU."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
import unicodedata

from tokenizers import Tokenizer

from meiiie.build_vn_deep_reasoning import CANNED, JUNK, samples
from meiiie.build_vn_practical_writing import BANNED, REFERENCES as WRITING_REFS, reference_audit
from meiiie.chat_format import encode_multiturn_sft
from meiiie.dedup_audit import ASSETS, TOKENIZER, file_sha256, grams, words
from meiiie.eval_vn import vietnamese_ai_slop_hits
from meiiie.prosody import check_luc_bat

VERSION = "vn_literary_craft_v2"
OUT = ASSETS / "astra_curriculum"
FILES = {"train": VERSION + ".jsonl", "eval": "eval_" + VERSION + ".jsonl"}
MANIFEST = "manifest_" + VERSION + ".json"
BANKS = dict(zip("ABCD", ("poems", "idioms", "readings", "prose")))
TARGET = {"train": dict(zip("ABCD", (150, 150, 100, 100))),
          "eval": dict(zip("ABCD", (15, 15, 10, 10)))}
REFERENCES = {
    **WRITING_REFS,
    "assets/astra_curriculum/vn_literature_idioms_v1.jsonl": "237e24e785f1b76cb48b4ebfb182e391dd0c6cc221ccf4d3f32f719630ec68f1",
    "assets/astra_curriculum/eval_vn_literature_idioms_v1.jsonl": "051c43e398854dfe75fba53e772abd72a280379e364c01493c38a9508966d94d",
    "assets/astra_curriculum/vn_core_concepts_v1.jsonl": "e3d373e0d083674b391ab3b9f5a76935e29f390c9666007b3cae1aef11eb2e39",
    "assets/astra_curriculum/eval_vn_core_concepts_v1.jsonl": "bb3b60065a1bb4f2f66e749df385b7a05e8909f3f4e789ad6db3f0e8599281be",
    "assets/astra_curriculum/vn_practical_writing_v1.jsonl": "9a56ec57f6c30d944157f5e2fb39b4979d1b4c6a7421122ac98f96340278964a",
    "assets/astra_curriculum/eval_vn_practical_writing_v1.jsonl": "c83fe64ce96b444a797d4e677a661adcea12b6df549b25b0ea07731f07af277d",
}
VIVID = ASSETS / "benchmarks/vivid_idioms_eval_v1.jsonl"
READING_ANCHORS = {
    "Nguyễn Trãi": "https://www.thivien.net/Nguyễn-Trãi/Bảo-kính-cảnh-giới-bài-43/poem-uO4BSA84bP41cm7ycQrMeA",
    "Nguyễn Du": "https://www.nomfoundation.org/nom-project/Tale-of-Kieu?uiLang=vn",
    "Hồ Xuân Hương": "https://www.thivien.net/Hồ-Xuân-Hương/Bánh-trôi-nước/poem-uWq3KGCd3SUUse06kE6PYA",
    "Nguyễn Khuyến": "https://www.thivien.net/Nguyễn-Khuyến/Thu-điếu/poem-lb0C1LYxo0fcanV11dmAog",
    "Tú Xương": "https://vi.wikisource.org/wiki/Thương_vợ",
    "Ngô Tất Tố": "https://vi.wikisource.org/wiki/Tắt_đèn/XIX",
    "Nam Cao": "https://vi.wikisource.org/wiki/Lão_Hạc",
    "Vũ Trọng Phụng": "https://medialib.qlgd.edu.vn/Uploads/THU_VIEN/shn/2/828/UserFiles/So-Do---Vu-Trong-Phung-374a426f-1a7d-45c8-b920-29719c05deca.pdf#page=175",
    "Thạch Lam": "https://vi.wikisource.org/wiki/Hai_đứa_trẻ",
    "Tô Hoài": "https://cdn.thuvienphapluat.vn/phap-luat/2022-2/HQ/de-khao-sat-chat-luong-ngu-van-12-nam-2022-2023-so-gddt-hai-duong.pdf#page=2",
    "Xuân Diệu": "https://www.thivien.net/Xuân-Diệu/Vội-vàng/poem-IyS6PGZk72z5lfRoUlCUtg",
    "Huy Cận": "https://www.thivien.net/Huy-Cận/Tràng-giang/poem-tzEin01iG68zsm2nWGm0IQ",
    "Hàn Mặc Tử": "https://www.thivien.net/Hàn-Mặc-Tử/Đây-thôn-Vĩ-Dạ/poem-mYEcs2AZA6uARv-MA69oaA",
    "Quang Dũng": "https://www.thivien.net/Quang-Dũng/Tây-Tiến/poem-xTFdqZUSfE3riX2yNfcavA",
    "Nguyễn Đình Chiểu": "https://vi.wikisource.org/wiki/Lục_Vân_Tiên_(bản_Quốc_ngữ_2082_câu)"
}
# Keep closely related settings together even when written in different forms.
RELATED = {"sáng bãi biển": "biển sớm", "trời mưa đầu mùa": "ngõ mưa",
           "bến phà": "bến đò", "ruộng mùa gặt": "phơi thóc"}

def rank(key):
    return sha256((VERSION + "/" + key).encode()).hexdigest()


def turns(pillar, line, i):
    fields = line.split("|")
    if pillar == "B":
        idiom, question, gloss, first, example, second, next_example, third, last = fields
        variant = int(rank(idiom)[:4], 16) % 3
        follow = (f'Cho mình nghe một câu về chuyện {first} nhé.',
                  f'Nói về chuyện {first} thì đặt câu thế nào?',
                  f'Ví dụ về {first} thì nói sao nhỉ?')[variant]
        prompts = ((f'Chuyện {second}: dùng “{idiom}” sao cho xuôi tai?',
                    f'Nói về {second}, bạn dùng “{idiom}” thế nào?',
                    f'Thử dùng “{idiom}” trong câu nói về {second}.')[variant],
                   (f'Đặt câu với “{idiom}” nhé. Tình huống là {third}.',
                    f'Chuyện {third}: dùng “{idiom}” nhé.',
                    f'Gợi mình một câu về {third}, có dùng “{idiom}”.')[variant])
        yield [f'“{idiom}”: {question}', gloss, follow, example]
        yield [prompts[0], next_example]
        yield [prompts[1], last]
        return
    cue, reply = fields
    if pillar == "A":
        reply = reply.replace(" / ", "\n")
        length = "bốn" if reply.count("\n") == 3 else "hai"
        prompts = (f'Làm {length} câu lục bát về {cue}.', f'Thử tả {cue} bằng {length} dòng lục bát.',
                   f'Mình muốn đọc lục bát về {cue}, {length} dòng thôi.',
                   f'{length.capitalize()} dòng tả {cue}, theo nhịp lục bát nhé.', f'Lục bát về {cue}, {length} câu thôi.')
        cue = prompts[i]
    if pillar == "D":
        prompts = (f'Tả {cue} trong ba bốn câu.', f'Viết về {cue} bằng ba bốn câu tản văn.',
                   f'Phác cảnh {cue} trong ba, bốn câu nhé.', f'Kể bằng ba bốn câu về {cue}.',
                   f'Dành ba bốn câu tả {cue} nhé.')
        cue = prompts[i]
    yield [cue, reply]


def materialize():
    groups = defaultdict(list)
    for pillar, name in BANKS.items():
        family = None
        bank = Path(__file__).with_name(f"literary_craft_{name}.txt")
        for line in bank.read_text("utf8").splitlines():
            if line.startswith("@"):
                family = line[1:]
                continue
            if pillar == "B":
                family = line.split("|", 1)[0]
            if not family:
                raise ValueError(f"Missing family in {bank.name}")
            group = groups[pillar, RELATED.get(family, family)]
            group.extend(turns(pillar, line, len(group)))

    # Select by family hash before constructing/shuffling the two splits.
    # A/D have some shared settings. Hold those in or out together.
    held = set()
    assigned = set()
    for pillar, quota in zip("ABCD", (3, 5, 2, 2)):
        names = {family for p, family in groups if p == pillar}
        n = quota - len(names & held)
        if n < 0:
            raise ValueError("Shared settings exceed holdout quota")
        held.update(sorted(names - assigned, key=rank)[:n])
        assigned.update(names)
    splits = {"train": [], "eval": []}
    for (pillar, family), entries in groups.items():
        split = "eval" if family in held else "train"
        for entry in entries:
            splits[split].append({
                "source": VERSION, "family_id": VERSION + "/" + family,
                "pillar": pillar, "split": split, "domain_tag": "<|hoithoai|>",
                "messages": [{"role": ("user", "assistant")[i % 2], "content": s}
                             for i, s in enumerate(entry)],
            })
    for split, rows in splits.items():
        if Counter(r["pillar"] for r in rows) != TARGET[split]:
            raise ValueError(f"Wrong distribution in {split}")
        rows.sort(key=lambda r: rank(r["messages"][0]["content"]))
    return splits


def trigrams(s):
    w = words(s)
    return zip(w, w[1:], w[2:])


def vivid_trigrams():
    rows = [json.loads(line) for line in VIVID.read_text("utf8").splitlines()]
    if len(rows) != 200 or any(len(r["choices"]) != 4 for r in rows):
        raise ValueError("Incomplete VIVID")
    return {g for r in rows for s in [r["question"], *r["choices"]] for g in trigrams(s)}


def verify(row, tok, vivid):
    pillar = row["pillar"]
    messages = row["messages"]
    contents = [m["content"] for m in messages]
    for s in contents:
        if (not s or s != unicodedata.normalize("NFC", s) or CANNED.search(s)
                or BANNED.search(s) or JUNK.search(s) or vietnamese_ai_slop_hits(s)):
            raise ValueError(f"Text hygiene: {s}")
        hits = vivid.intersection(trigrams(s))
        if hits:
            raise ValueError(f"VIVID trigrams {sorted(hits)}: {s}")
    reply = contents[1]
    if pillar == "A":
        report = check_luc_bat(reply)
        if report.lines not in (2, 4) or not report.ok or report.score != 1.0:
            raise ValueError(f"Meter or rhyme: {reply}")
    if pillar == "B":
        head = words(row["family_id"].split("/")[-1])
        if " ".join(head) not in " ".join(words(contents[-1])):
            raise ValueError(f"Missing idiom: {contents[-1]}")
    if pillar == "C" and re.search(r"\b\d{3,4}\b", " ".join(contents)):
        raise ValueError(f"Unexpected date: {contents}")
    if pillar == "D" and not re.fullmatch(r"(?:[^.!?\n]+[.!?]\s*){3,4}", reply):
        raise ValueError(f"Expected three or four sentences: {reply}")
    packed = encode_multiturn_sft(tok, messages, domain_tag=row["domain_tag"], max_len=1_000_000)
    if packed is None or len(packed[0]) > 768:
        raise ValueError(f"Encoded length: {contents[0]}")
    return len(packed[0])


def check_old_idioms(rows):
    heads = {tuple(words(r["family_id"].split("/")[-1])) for r in rows if r["pillar"] == "B"}
    by_length = defaultdict(set)
    for head in heads:
        by_length[len(head)].add(head)
    for name in REFERENCES:
        if not name.endswith("literature_idioms_v1.jsonl"):
            continue
        with (ASSETS.parent / name).open(encoding="utf8") as source:
            for line in source:
                for m in json.loads(line)["messages"]:
                    w = words(m["content"])
                    for n, terms in by_length.items():
                        for i in range(len(w) - n + 1):
                            if tuple(w[i:i+n]) in terms:
                                raise ValueError(f"Old idiom in {name}: {w[i:i+n]}")


def build(out=OUT):
    splits = materialize()
    tok = Tokenizer.from_file(str(TOKENIZER))
    vivid = vivid_trigrams()
    rows = splits["train"] + splits["eval"]
    for encode in (words, lambda s: tok.encode(s, add_special_tokens=False).ids):
        windows = [{g for r in batch for m in r["messages"] for g in grams(encode(m["content"]))}
                   for batch in splits.values()]
        if not windows[0].isdisjoint(windows[1]):
            raise ValueError(f"Train/eval eight-gram: {min(windows[0] & windows[1])}")
    for pos in (0, 1, -1):
        texts = [tuple(words(r["messages"][pos]["content"])) for r in rows]
        if len(set(texts)) != len(texts):
            raise ValueError(f"Duplicate turn at {pos}")
    check_old_idioms(rows)
    manifest = {"dataset": VERSION, "tokenizer_sha256": file_sha256(TOKENIZER),
                "split_rule": "Ascending SHA-256 of version/family per pillar, with shared settings assigned together.",
                "reference_scope": "Within each message, NFC casefolded exact word sequence and 8-word windows, original BPE 8-token windows. All reference JSON string fields and EOS-separated packed documents. Also every word trigram of VIVID questions and choices and every complete B headword against former literature conversations.",
                "author_primary_text_anchors": READING_ANCHORS, "splits": {}}
    for split, batch in splits.items():
        lengths = [verify(r, tok, vivid) for r in batch]
        poems = [check_luc_bat(r["messages"][1]["content"]) for r in batch if r["pillar"] == "A"]
        manifest["splits"][split] = {
            "rows": len(batch), "pillars": TARGET[split], "families": len({r["family_id"] for r in batch}),
            "poem_lines_histogram": dict(sorted(Counter(p.lines for p in poems).items())),
            "exact_rhyme_links": sum(p.rhymes_chinh for p in poems),
            "two_turn_idiom_rows": sum(len(r["messages"]) == 4 for r in batch),
            "max_encoded_tokens": max(lengths),
        }
    counts, refs = reference_audit(rows, tok, REFERENCES)
    manifest.update(frozen_prompt_counts=counts, reference_files=refs,
                    checks={"verified_rows": len(rows), "vivid_questions": 200, "vivid_choices": 800,
                            "distinct_vivid_trigrams": len(vivid), "vivid_trigram_hits": 0,
                            "reference_exact_word8_token8_hits": 0, "train_eval_word8_token8_hits": 0, "old_idiom_hits": 0,
                            "vietnamese_ai_slop_hits": 0, "canned_openings": 0,
                            "placeholders": 0, "rows_over_768": 0, "shared_families": 0})
    with TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)
        for split, name in FILES.items():
            raw = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in splits[split]).encode()
            (stage / name).write_bytes(raw)
            manifest["splits"][split]["sha256"] = sha256(raw).hexdigest()
        (stage / MANIFEST).write_bytes((json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode())
        for name in (*FILES.values(), MANIFEST):
            (stage / name).replace(out / name)
    return manifest


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(build()["splits"], ensure_ascii=False))
    for sample in samples(OUT / FILES["train"], seed=16010):
        print(sample)
