"""Build and audit the authored DEEP-14 conversations on CPU."""
from collections import Counter, defaultdict
from hashlib import sha256
from html import escape
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from unicodedata import normalize

from tokenizers import Tokenizer

from meiiie.build_sft_v6 import FROZEN_SHA256, frozen_checker
from meiiie.curriculum_references import pre_v64
from meiiie.build_vn_deep_reasoning import (
    ASSETS, IDENTITY_EVAL_PROMPTS, JUNK, MIDTRAIN, PINNED_REFERENCES, TOKENIZER, samples,
)
from meiiie.build_vn_history_culture_law import (
    TOKENIZER_PIN, dialogue_text, fingerprints, reference_fields,
)
from meiiie.build_vn_multiturn_grounding import CANNED_CHAT
from meiiie.chat_format import encode_multiturn_sft
from meiiie.dedup_audit import file_sha256, words
from meiiie.eval_vn import vietnamese_ai_slop_hits

VERSION = "vn_everyday_wisdom_v1"
OUT = ASSETS / "astra_curriculum"
REVIEW = ASSETS.parent / "runs" / f"{VERSION}_review.html"
FILES = {"train": f"{VERSION}.jsonl", "eval": f"eval_{VERSION}.jsonl"}
MANIFEST = f"manifest_{VERSION}.json"
HELD = dict(A=13, B=13, C=12, D=12)
MID = MIDTRAIN.relative_to(ASSETS.parent).as_posix()
PINS = {
    **FROZEN_SHA256,
    MID: PINNED_REFERENCES[MID],
    "assets/sft_v5/train_sft.jsonl": PINNED_REFERENCES["assets/sft_v5/train_sft.jsonl"],
    "assets/sft_v6/train_sft.jsonl": "e544002fca4cbbd3fae3e22ae8c53f4fdd3c0a938300d93be95d6fdeca5fd26f",
    "assets/sft_v6/eval_sft.jsonl": "cd118b468fb1d056616ec173b0f78d7fe421e43912eae5a904befc65bb62ab26",
}
SOURCES = {
    "burns": "https://www.nhs.uk/conditions/burns-and-scalds/",
    "nosebleed": "https://www.nhs.uk/conditions/nosebleed/",
    "fever": "https://www.nhs.uk/symptoms/fever-in-children/",
    "rice": "https://www.food.gov.uk/sites/default/files/media/document/sfbb-chinese-05-cooking-04-rice_0.pdf",
    "bank_codes": "https://consumer.ftc.gov/consumer-alerts/2024/03/whats-verification-code-why-would-someone-ask-me-it",
    "utility_calls": "https://baochinhphu.vn/evn-khuyen-cao-nguoi-dan-canh-giac-voi-chieu-tro-gia-mao-dien-luc-de-lua-dao-102250528211512856.htm",
    "backup": "https://www.cisa.gov/sites/default/files/publications/data_backup_options.pdf",
    "wet_connector": "https://support.apple.com/en-ae/102643",
    "urgent_support": "https://www.nhs.uk/mental-health/feelings-symptoms-behaviours/behaviours/help-for-suicidal-thoughts/",
    "poisoning": "https://www.nhs.uk/conditions/poisoning/",
    "carbon_monoxide": "https://www.cdc.gov/carbon-monoxide/about/index.html",
    "allergen_labelling": "https://www.uhs.nhs.uk/Media/UHS-website-2019/Patientinformation/Childhealth/Foodlabelling-930-PIL.pdf",
    "bedbugs": "https://www.epa.gov/bedbugs/how-find-bed-bugs",
    "christmas_truce": "https://shop.iwm.org.uk/blogs/news/wartime-christmas",
}
UNSUITABLE = re.compile(
    r"[<>\[\]{}]|là (?:một )?(?:mô hình|trợ lý) ai|hãy nhớ rằng|bạn luôn xứng đáng|"
    r"chắc chắn rồi|dưới đây là|\b(?:placeholder|tên người dùng)\b|"
    r"\d+(?:[.,]\d+)?\s*(?:mg|mcg|viên|giọt thuốc|ml thuốc)\b", re.I,
)
DOSE = re.compile(
    r"\b(?:uống|tiêm|nhỏ|dùng|liều)\b[^.!?\n]{0,60}?\b"
    r"(?:\d+(?:[,.]\d+)?|nửa|một|hai|ba|bốn|năm)\s*"
    r"(?:mg|mcg|µg|g|ml|viên|giọt|ống thuốc)\b", re.I,
)


def rank(key):
    return sha256(f"{VERSION}/{key}".encode()).hexdigest()


def materialize():
    batches = {"train": [], "eval": []}
    for pillar in HELD:
        path = Path(__file__).with_name(f"everyday_wisdom_{pillar.lower()}.txt")
        families = {}
        for block in path.read_text("utf8").strip().split("@")[1:]:
            family, *lines = block.strip().splitlines()
            if family in families or not re.fullmatch(r"[a-z_]+", family):
                raise ValueError(f"Invalid family in {path}: {family}")
            families[family] = lines
        full = sorted((f for f, rows in families.items() if len(rows) == 5), key=rank)
        short = families.keys() - set(full)
        if len(full) != 27 or len(short) != 1 or len(families[next(iter(short))]) != HELD[pillar]-10:
            raise ValueError(f"Family sizes in pillar {pillar}")
        held = short | set(full[:2])
        for family, lines in families.items():
            split = "eval" if family in held else "train"
            for line in lines:
                row = dict(source=VERSION, split=split, pillar=pillar,
                           family_id=f"{VERSION}/{family}", domain_tag="<|hoithoai|>")
                if pillar == "D":
                    intent, line = line.split(" ", 1)
                    row["intent"] = {"-": "refusal", "+": "benign"}[intent]
                pieces = line.split("|")
                if len(pieces) not in (2, 4) or any(s != s.strip() or not s for s in pieces):
                    raise ValueError(f"Invalid turns: {line}")
                row["messages"] = [dict(role=("user", "assistant")[i % 2], content=s)
                                   for i, s in enumerate(pieces)]
                batches[split].append(row)
    for rows in batches.values():
        rows.sort(key=lambda r: rank(r["messages"][0]["content"]))
    return batches


def check_turns(row, tok):
    turns = row["messages"]
    if [m["role"] for m in turns] not in (["user", "assistant"], ["user", "assistant"]*2):
        raise ValueError("Invalid role order")
    for m in turns:
        s = m["content"]
        if (not s.strip() or normalize("NFC", s) != s or JUNK.search(s)
                or UNSUITABLE.search(s) or vietnamese_ai_slop_hits(s)):
            raise ValueError(f"Text hygiene: {s}")
        if m["role"] == "assistant":
            n = len(re.findall(r'[.!?][”»"]?(?=\s|$)', s))
            lo, hi = (1, 2) if row.get("intent") == "refusal" else (2, 4)
            if CANNED_CHAT.search(s) or DOSE.search(s) or not lo <= n <= hi:
                raise ValueError(f"Reply style ({n} sentences): {s}")
    packed = encode_multiturn_sft(tok, turns, max_len=768)
    if packed is None or packed[0][-1] != tok.token_to_id("<eos>") or len(packed[0]) > 768:
        raise ValueError(f"Packing limit: {turns}")
    return len(packed[0])


def candidate_index(rows, tok):
    index = defaultdict(dict)
    for row in rows:
        for s in dialogue_text(row):
            for kind, keys in fingerprints(s, tok):
                index[kind].update(dict.fromkeys(keys, row["messages"][0]["content"]))
    return index


def scan_references(index, tok, pins, root):
    report, hits = {}, set()
    for name, pin in pins.items():
        path = pre_v64(root / name)
        digest = (sha256(json.dumps(IDENTITY_EVAL_PROMPTS, ensure_ascii=False).encode()).hexdigest()
                  if name == "IDENTITY_EVAL_PROMPTS" else file_sha256(path))
        if digest != pin:
            raise ValueError(f"Changed reference: {name}")
        counts = Counter()
        for s, ids in reference_fields(path, tok, counts):
            counts["texts"] += 1
            for kind, keys in fingerprints(s, tok, ids):
                lookup = index[kind]
                for k in keys:
                    if k in lookup:
                        excerpt = tok.decode(list(k)) if kind == "token8" else " ".join(k)
                        hits.add((name, kind, excerpt, lookup[k]))
        if not counts["texts"]:
            raise ValueError(f"Empty reference: {name}")
        report[name] = dict(sha256=digest, **counts)
    if hits:
        raise ValueError("\n".join(" | ".join(h) for h in sorted(hits)))
    return report


def audit(batches):
    if file_sha256(TOKENIZER) != TOKENIZER_PIN:
        raise ValueError("Changed tokenizer")
    tok = Tokenizer.from_file(str(TOKENIZER))
    frozen_hit, counts = frozen_checker()
    if len(counts) != 7 or sum(counts.values()) != 1158:
        raise ValueError(counts)
    summaries, indexes, families, openings = {}, {}, set(), set()
    for split, rows in batches.items():
        pillars = Counter(r["pillar"] for r in rows)
        split_families = {r["family_id"] for r in rows}
        if pillars != (dict.fromkeys("ABCD", 125) if split == "train" else HELD) or families & split_families:
            raise ValueError(f"Split distribution: {split}")
        families.update(split_families)
        lengths = []
        for row in rows:
            if any(frozen_hit(s) for s in dialogue_text(row)):
                raise ValueError(f"Frozen prompt in {row['messages']}")
            for m in row["messages"][:2]:
                key = tuple(words(m["content"]))
                if key in openings:
                    raise ValueError(f"Repeated opening turn: {m}")
                openings.add(key)
            lengths.append(check_turns(row, tok))
        intents = Counter(r["intent"] for r in rows if r["pillar"] == "D")
        if intents != ({"refusal": 75, "benign": 50} if split == "train" else {"refusal": 7, "benign": 5}):
            raise ValueError(intents)
        indexes[split] = candidate_index(rows, tok)
        two_turn = sum(len(r["messages"]) == 4 for r in rows)
        if not .30 <= two_turn / len(rows) <= .40:
            raise ValueError(f"Follow-up distribution: {split}, {two_turn}/{len(rows)}")
        summaries[split] = dict(rows=len(rows), families=len(split_families), pillars=dict(sorted(pillars.items())),
                                two_turn_rows=two_turn,
                                boundary_intents=intents, max_encoded_tokens=max(lengths))
    for kind, lookup in indexes["train"].items():
        overlap = lookup.keys() & indexes["eval"][kind]
        if overlap:
            raise ValueError(f"Cross-split {kind}: {[(lookup[k], indexes['eval'][kind][k]) for k in overlap]}")
        lookup.update(indexes["eval"][kind])
    refs = scan_references(indexes["train"], tok, PINS, ASSETS.parent)
    return dict(dataset=VERSION, splits=summaries, tokenizer_sha256=TOKENIZER_PIN, frozen_prompts=counts,
                references=refs, editorial_sources=SOURCES,
                split_rule="Within each pillar, hold out the short family and the two five-row families with lowest SHA-256(version/family).",
                overlap_scope="Normalized exact and 8-word windows, original BPE 8-token windows. Individual turns and joined dialogues, nested JSON strings, unlabelled choices, original token IDs of EOS-separated midtrain documents.",
                checks=dict(exact_hits=0, word8_hits=0, token8_hits=0, shared_families=0,
                            vietnamese_ai_slop_hits=0, canned_openings=0, placeholders=0, rows_over_768=0))


def write_review(train, path):
    titles = {"A": "Chuyện trong nhà", "B": "An toàn số", "C": "Chuyện của mình", "D": "Ranh giới"}
    cards = []
    previous_pillar = None
    for line in samples(train, seed=16014):
        row = json.loads(line)
        if row["pillar"] != previous_pillar:
            cards.append(f"<h2>{titles[row['pillar']]}</h2>")
            previous_pillar = row["pillar"]
        turns = "".join(f"<p><b>{'Người hỏi' if m['role']=='user' else 'Meiiie'}</b> · {escape(m['content'])}</p>"
                        for m in row["messages"])
        cards.append(f"<article>{turns}<details><summary>Dòng JSONL nguyên văn</summary>"
                     f"<pre>{escape(line)}</pre></details></article>")
    html = """<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Meiiie · Đọc mẫu DEEP-14</title><style>:root{color-scheme:light dark;--ink:CanvasText;--paper:Canvas;--edge:GrayText}
body{background:var(--paper);color:var(--ink);font:1rem/1.55 system-ui;margin:2rem auto;padding:0 1rem;max-width:52rem}
article{border-top:1px solid var(--edge);padding:.5rem 0 1.5rem}pre{white-space:pre-wrap;overflow-wrap:anywhere}summary{cursor:pointer}</style>
<agent-embed><main><h1>12 cuộc trò chuyện trong tập huấn luyện</h1><p>Mỗi nhóm có ba mẫu rút ngẫu nhiên với hạt giống 16014.</p>"""
    path.write_bytes((html + "\n".join(cards) + "</main></agent-embed></html>\n").encode())


def build(out=OUT, review=None):
    if review is None:
        review = REVIEW if out == OUT else out/REVIEW.name
    batches = materialize()
    report = audit(batches)
    with TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)
        for split, name in FILES.items():
            raw = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in batches[split]).encode()
            (stage/name).write_bytes(raw)
            report["splits"][split]["sha256"] = sha256(raw).hexdigest()
        (stage/MANIFEST).write_bytes((json.dumps(report, ensure_ascii=False, indent=2)+"\n").encode())
        write_review(stage/FILES["train"], stage/REVIEW.name)
        for name in (*FILES.values(), MANIFEST):
            (stage/name).replace(out/name)
        (stage/REVIEW.name).replace(review)
    return report


if __name__ == "__main__":
    print(json.dumps(build()["splits"], ensure_ascii=False, indent=2))
