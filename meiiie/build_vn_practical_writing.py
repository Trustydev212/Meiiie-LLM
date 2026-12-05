"""Build and audit the Vietnamese practical writing curriculum. CPU only."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
import unicodedata

from tokenizers import Tokenizer

from meiiie.curriculum_references import pre_v63, sft_reference_files
from meiiie.build_sft_v6 import frozen_suite
from meiiie.build_vn_deep_reasoning import (
    ASSETS, CANNED, IDENTITY_EVAL_PROMPTS, JUNK, MIDTRAIN, PINNED_REFERENCES,
    TOKENIZER, samples, text_fields,
)
from meiiie.chat_format import encode_multiturn_sft
from meiiie.dedup_audit import documents, file_sha256, grams, words
from meiiie.eval_vn import vietnamese_ai_slop_hits
from meiiie.verifiers_vn import verify_format_constraint

VERSION = "vn_practical_writing_v1"
OUT = ASSETS / "astra_curriculum"
FILES = {"train": VERSION + ".jsonl", "eval": "eval_" + VERSION + ".jsonl"}
MANIFEST = "manifest_" + VERSION + ".json"
REFERENCES = {
    **PINNED_REFERENCES,
    "assets/astra_curriculum/vn_deep_reasoning_v1.jsonl":
        "504912a9ee058ae325ccff078959fa3e6a8b12b706cc743019ef7c6e9158d427",
    "assets/astra_curriculum/eval_vn_deep_reasoning_v1.jsonl":
        "1402e7d955ec00c4b27bce1aec351fb553cc5da5650de8571da9219765a1d5a0",
}
BANNED = re.compile(r"[<>\[\]]|chắc chắn rồi|dưới đây là|không thể phủ nhận|"
                    r"(?:hy|hi) vọng bạn có một ngày tràn đầy năng lượng", re.I)
SENTENCE = re.compile(r"[^.!?\n]+[.!?]")
EDITS = re.compile(r"\{([^{}|]+)\|([^{}|]+)\}")
SUMMARY = (
    ("Tóm ý chính trong đúng 1 câu.", "Chép đúng 1 câu nêu tin chính.", "Rút bản tin còn đúng 1 câu."),
    ("Tóm tắt bằng đúng 2 câu.", "Giữ ý chính trong đúng 2 câu.", "Rút đoạn tin còn đúng 2 câu."),
    ("Tóm tin thành đúng 3 gạch đầu dòng.", "Ghi ý chính bằng đúng 3 gạch đầu dòng.",
     "Rút đoạn văn còn đúng 3 gạch đầu dòng."),
)
EDIT = ("Sửa cho gọn mà vẫn đủ ý.", "Gỡ chỗ rườm rà trong câu này.", "Viết câu này cho xuôi tai.",
        "Giữ nguyên ý, sửa lại lời văn.", "Biên tập lại câu trong bản nháp.", "Gọt câu này giúp tôi.")
PLAN = re.compile(r"(.+)\. (Đúng 3 gạch đầu dòng|Đúng 4 bước, đánh số từ 1 đến 4)\. "
                  r"Mỗi (?:ý|bước) tối đa (\d+) từ\. Tránh dùng từ “(\w+)”\.")


def rank(key):
    return sha256(f"{VERSION}/{key}".encode()).hexdigest()


def read_bank(kind):
    path = Path(__file__).with_name(f"practical_writing_{kind}.txt")
    bank = {}
    for block in path.read_text("utf-8").strip().split("@")[1:]:
        header, *lines = block.strip().splitlines()
        family, *titles = header.split("|")
        if family in bank:
            raise ValueError(f"Repeated {family} in {path}")
        bank[family] = (titles, lines)
    return bank


def edited(line):
    draft, *follow = line.split("~")
    direction, alternative = (follow[1], follow[0]) if len(follow) == 2 else ("", "")
    if not EDITS.search(draft):
        raise ValueError(line)
    return EDITS.sub(r"\1", draft), EDITS.sub(r"\2", draft), direction, alternative


def make_row(family, pillar, split, turns):
    return {"source": VERSION, "family_id": f"{VERSION}/{family}", "pillar": pillar,
            "split": split, "domain_tag": "<|hoithoai|>",
            "messages": [{"role": ("user", "assistant")[i % 2], "content": content}
                         for i, content in enumerate(turns)]}


def materialize():
    passages, messages, plans = (read_bank(k) for k in ("passages", "messages", "plans"))
    if not (passages.keys() == messages.keys() == plans.keys() and len(plans) == 55):
        raise ValueError("The three banks must cover the same 55 situations")
    batches = {"train": [], "eval": []}
    contracts = {}
    ordered = sorted(passages, key=rank)
    for pos, family in enumerate(ordered):
        split = "eval" if pos < 5 else "train"
        variation = int(rank(family)[:8], 16)
        _, (background, first, second, third, detail, one, two) = passages[family]
        drafts = [edited(line) for line in (first, second, third)]
        facts = [item[1] for item in drafts]
        paragraph = facts.copy()
        paragraph.insert(variation % 2, background)
        if variation % 3:
            paragraph.append(detail)
        titles, stages = plans[family]
        plans_for_scene = [stage.split("|") for stage in stages]
        for i in range(3):
            select = variation + i
            instruction = SUMMARY[i][select % 3]
            if i < 2:
                marked = (one, two)[i]
                extracts = [s[1:] for s in sentences(marked) if s.startswith("*")]
                source = marked.replace("*", "")
                answer = " ".join(extracts)
            else:
                extracts = facts
                source = " ".join(paragraph)
                answer = "\n".join("- " + s for s in facts)
            summary = [instruction + "\n\n" + source, answer]

            draft, clean, direction, alt = drafts[i]
            rewrite = [EDIT[select % len(EDIT)] + "\n\n" + draft, clean]
            if i == 0 and ((pos < 5 and pos != 4) or (pos >= 5 and (pos-5) % 10 != 9)):
                rewrite.extend([direction, alt])

            brief, answer = messages[family][1][i].split("|")
            anchors = re.findall(r"\^([^\^]+)\^", brief)
            note = [brief.replace("^", ""), answer.replace("\\n", "\n")]

            title = titles[i]
            steps = plans_for_scene[i]
            numbered = i == 2
            prefix = ("Ghi giúp tôi các việc cần làm để ", "Soạn danh sách để ",
                      "Tôi muốn ")[select % 3]
            shape = "Đúng 4 bước, đánh số từ 1 đến 4" if numbered else "Đúng 3 gạch đầu dòng"
            unit = "bước" if numbered else "ý"
            limit = (12, 14, 15)[select % 3]
            ban = ("hãy", "nên", "nhé", "nhớ")[select % 4]
            ask = f"{prefix}{title}. {shape}. Mỗi {unit} tối đa {limit} từ. Tránh dùng từ “{ban}”."
            listing = [ask, "\n".join((f"{j}. " if numbered else "- ") + s
                                      for j, s in enumerate(steps, 1))]
            for pillar, turns in zip("ABCD", (summary, rewrite, note, listing)):
                batch = batches[split]
                row = make_row(family, pillar, split, turns)
                prompt = turns[0]
                if prompt in contracts:
                    raise ValueError(f"Duplicate prompt: {prompt}")
                # Hand-edited spans and practical briefs are editorial evidence,
                # kept outside the conversations and unavailable to the learner.
                contracts[prompt] = {"A": extracts, "B": drafts[i], "C": anchors}.get(pillar)
                batch.append(row)
    for batch in batches.values():
        batch.sort(key=lambda r: rank(r["messages"][0]["content"]))
    return batches, contracts


def sentences(s):
    parts = [p.strip() for p in SENTENCE.findall(s)]
    if not parts or " ".join(parts) != s or any(not words(p) for p in parts):
        raise ValueError(f"Expected complete sentences: {s}")
    return parts


def bullets(s, n, numbered=False):
    lines = s.splitlines()
    items = []
    for j, line in enumerate(lines, 1):
        prefix = f"{j}. " if numbered else "- "
        if not line.startswith(prefix) or not line[len(prefix):].strip():
            raise ValueError(f"Bad list prefix: {line}")
        items.append(line[len(prefix):])
    if len(items) != n or len(set(items)) != n:
        raise ValueError(f"Bad list length or repeated item: {s}")
    return items


def verify_row(row, contracts):
    ms = row["messages"]
    q, a = (m["content"] for m in ms[:2])
    pillar = row["pillar"]
    if ([m["role"] for m in ms] != ["user", "assistant"] * (len(ms)//2)
            or len(ms) not in ((2, 4) if pillar == "B" else (2,))):
        raise ValueError("Unexpected turns")
    for m in ms:
        s = m["content"]
        if (not s.strip() or s != unicodedata.normalize("NFC", s)
                or JUNK.search(s) or BANNED.search(s) or CANNED.search(s)
                or vietnamese_ai_slop_hits(s)):
            raise ValueError(f"Text hygiene: {s}")
    if pillar == "A":
        rule, source = q.split("\n\n")
        n, = [j for j, variants in enumerate(SUMMARY, 1) if rule in variants]
        original = sentences(source)
        excerpts = bullets(a, n) if n == 3 else sentences(a)
        if not (4 <= len(original) <= 7 and len(excerpts) == n):
            raise ValueError("Wrong sentence count")
        # Complete, ordered source sentences preserve negation, entities, dates
        # and attribution, including names with no capitalization cue.
        indices = [original.index(s) for s in excerpts]
        if indices != sorted(set(indices)) or excerpts != contracts[q]:
            raise ValueError("Incorrect selection or order of source facts")
    elif pillar == "B":
        draft, clean, direction, alternative = contracts[q]
        if q.split("\n\n")[1] != draft or a != clean or len(sentences(a)) != 1 or a == draft:
            raise ValueError("Edit differs from its reviewed source/target pair")
        if len(ms) == 4 and (ms[2]["content"] != direction or ms[3]["content"] != alternative
                             or len(sentences(alternative)) != 1 or alternative == a
                             or ("gọn" in direction.lower() and len(words(alternative)) >= len(words(a)))):
            raise ValueError("Incorrect second edit")
    elif pillar == "C":
        anchors = contracts[q]
        if len(anchors) < 2 or any(t.casefold() not in a.casefold() for t in anchors):
            raise ValueError(f"Missing brief detail: {anchors}, {a}")
        if set(re.findall(r"\d+", a)) != set(re.findall(r"\d+", q)):
            raise ValueError(f"Changed numeric detail: {a}")
        if q.startswith("Viết email"):
            if not re.fullmatch(r"Tiêu đề: [^\n]+\n\n[^\n]+\n\n[^\n]+", a):
                raise ValueError("Expected subject, greeting and body")
        elif not 1 <= len(sentences(a)) <= 4:
            raise ValueError("Expected a short message")
    elif pillar == "D":
        match = PLAN.fullmatch(q)
        if not match:
            raise ValueError(f"Unknown instruction: {q}")
        _, shape, limit, ban = match.groups()
        numbered = "4" in shape
        for item in bullets(a, 4 if numbered else 3, numbered):
            if (verify_format_constraint("", item, {"type": "max_words", "n": int(limit)}) != 1
                    or ban.casefold() in words(item)):
                raise ValueError(f"Item violates brief: {item} / {q}")
    else:
        raise ValueError(pillar)


def reference_audit(rows, tok, references=None):
    word_index, token_index, exact = (defaultdict(set) for _ in range(3))
    for row in rows:
        for m in row["messages"]:
            s = m["content"]
            who = row["family_id"].split("/")[-1] + "/" + row["pillar"]
            for part in [s, *s.split("\n\n")]:
                exact[tuple(words(part))].add(who)
            for g in grams(words(s)):
                word_index[g].add(who)
            for g in grams(tok.encode(s, add_special_tokens=False).ids):
                token_index[g].add(who)

    refs, issues = {}, set()

    def compare(seq, index, name, kind):
        for g in grams(seq):
            if g in index:
                sample = " ".join(g) if kind == "words" else tok.decode(list(g))
                issues.add(f"{name} / {kind}: {sample} ({min(index[g])})")
        return max(0, len(seq)-7)

    # Scan every JSON string, including choices, turns, replies and notes. For
    # packed evaluation documents use their actual token IDs, before decoding.
    _, counts = frozen_suite()
    if sum(counts.values()) != 1158 or len(counts) != 7:
        raise ValueError(counts)
    required = dict(REFERENCES if references is None else references)
    for version in ("sft_v5", "sft_v6"):
        for path in sft_reference_files(ASSETS / version):
            required.setdefault(path.relative_to(ASSETS.parent).as_posix(), None)
    for name, pinned in required.items():
        path = pre_v63(ASSETS.parent / name)
        if name == "IDENTITY_EVAL_PROMPTS":
            digest = sha256(json.dumps(list(IDENTITY_EVAL_PROMPTS), ensure_ascii=False).encode()).hexdigest()
        else:
            digest = file_sha256(path)
        if pinned and digest != pinned:
            raise ValueError(f"Reference changed: {name}")
        totals = Counter()

        def scan(s, ids=None):
            w = words(s)
            if tuple(w) in exact:
                issues.add(f"{name} / exact: {s}")
            if ids is None:
                ids = tok.encode(s, add_special_tokens=False).ids
            totals["texts"] += 1
            totals["word_windows"] += compare(w, word_index, name, "words")
            totals["token_windows"] += compare(ids, token_index, name, "tokens")

        if name == "IDENTITY_EVAL_PROMPTS":
            for s in IDENTITY_EVAL_PROMPTS:
                scan(s)
        elif path == MIDTRAIN:
            for _, ids in documents(path, tok.get_vocab_size()):
                seq = ids.tolist()
                scan(tok.decode(seq), seq)
        else:
            with path.open(encoding="utf8") as source:
                for line in source:
                    for s in text_fields(json.loads(line)):
                        scan(s)
        if not totals["texts"]:
            raise ValueError(f"Empty reference: {name}")
        refs[name] = {"sha256": digest, **totals}
    if issues:
        raise ValueError("\n".join(sorted(issues)))
    return counts, refs


def build(out=OUT):
    batches, contracts = materialize()
    tok = Tokenizer.from_file(str(TOKENIZER))
    report = {"dataset": VERSION, "splits": {}, "tokenizer_sha256": file_sha256(TOKENIZER),
              "split_rule": "Hold out the five lowest SHA-256 ranks of version/situation across all four pillars.",
              "reference_scope": "All conversation turns. Exact normalized turns and standalone prompt paragraphs; normalized word and original BPE windows of length eight within turns, all reference JSON string fields, and EOS-delimited midtrain documents.",
              "verification": "A: count and ordered complete source sentences. B: authored edit spans and alternative readings. C: brief anchors, digits and message/email shape. D: printed count, marker sequence, forbidden word and written-word limit per item."}
    seen = set()
    for split, rows in batches.items():
        families = Counter(r["family_id"] for r in rows)
        pillars = Counter(r["pillar"] for r in rows)
        if (seen.intersection(families) or set(families.values()) != {12}
                or pillars != dict.fromkeys("ABCD", 150 if split == "train" else 15)):
            raise ValueError(f"Invalid {split} distribution")
        seen.update(families)
        lengths = []
        for r in rows:
            verify_row(r, contracts)
            packed = encode_multiturn_sft(tok, r["messages"], max_len=768)
            if packed is None or len(packed[0]) > 768:
                raise ValueError(f"Too long: {r['family_id']}")
            lengths.append(len(packed[0]))
        report["splits"][split] = {"rows": len(rows), "families": len(families), "pillars": dict(sorted(pillars.items())),
                                   "two_turn_edits": sum(len(r["messages"]) == 4 for r in rows),
                                   "max_encoded_tokens": max(lengths)}
    counts, refs = reference_audit(batches["train"] + batches["eval"], tok)
    report.update(frozen_prompt_counts=counts, reference_files=refs,
                  checks={"verified_rows": len(contracts), "exact_or_8gram_hits": 0, "shared_families": 0,
                          "vietnamese_ai_slop_hits": 0, "canned_openings": 0, "placeholders": 0,
                          "rows_over_768": 0})
    with TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)
        for split, filename in FILES.items():
            raw = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in batches[split]).encode()
            (stage/filename).write_bytes(raw)
            report["splits"][split]["sha256"] = sha256(raw).hexdigest()
        (stage/MANIFEST).write_bytes((json.dumps(report, ensure_ascii=False, indent=2) + "\n").encode())
        for filename in (*FILES.values(), MANIFEST):
            (stage/filename).replace(out/filename)
    return report


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(build()["splits"], ensure_ascii=False))
    for line in samples(OUT / FILES["train"], seed=16007):
        print(line)
