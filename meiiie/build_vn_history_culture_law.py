"""Build the hand-authored DEEP-11 lessons and audit the published text on CPU."""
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
from meiiie.build_sft_v6 import ASSISTANT_CANNED_OPEN_RE, frozen_checker
from meiiie.build_vn_deep_reasoning import (
    ASSETS, CANNED, IDENTITY_EVAL_PROMPTS, JUNK, MIDTRAIN, TOKENIZER, samples,
)
from meiiie.build_vn_multiturn_grounding import CANNED_CHAT, dialogue_text, reference_text
from meiiie.build_vn_practical_writing import REFERENCES
from meiiie.chat_format import encode_multiturn_sft
from meiiie.dedup_audit import documents, file_sha256, grams, words
from meiiie.eval_vn import vietnamese_ai_slop_hits

VERSION = "vn_history_culture_law_v1"
OUT = ASSETS / "astra_curriculum"
FILES = {"train": VERSION + ".jsonl", "eval": "eval_" + VERSION + ".jsonl"}
MANIFEST = "manifest_" + VERSION + ".json"
TOKENIZER_PIN = "f45a9dd7b38a165f714415b5a48d817aef477653ecc50a4acdd229cd076905a4"
PINS = dict(REFERENCES)
for pack, train, held in (
    ("vn_core_concepts_v1", "e3d373e0d083674b391ab3b9f5a76935e29f390c9666007b3cae1aef11eb2e39",
     "bb3b60065a1bb4f2f66e749df385b7a05e8909f3f4e789ad6db3f0e8599281be"),
    ("vn_practical_writing_v1", "9a56ec57f6c30d944157f5e2fb39b4979d1b4c6a7421122ac98f96340278964a",
     "c83fe64ce96b444a797d4e677a661adcea12b6df549b25b0ea07731f07af277d"),
    ("vn_multiturn_grounding_v1", "4c70d72d9f4558cca2a1fa80d2ee9610e17e07111e2377c5290020e94ca85644",
     "90a297c24e26272c298648b935ffd84cf8a706d4f53ec6404e91ae0596d663df"),
):
    for prefix, digest in (("", train), ("eval_", held)):
        PINS[f"assets/astra_curriculum/{prefix}{pack}.jsonl"] = digest

QUOTAS = {"train": dict.fromkeys("ABCD", 125), "eval": dict(zip("ABCD", (13, 13, 12, 12)))}
# Hold out whole extension topics while keeping the requested core syllabus in training.
EXTENSIONS = {
    "A": ("au_lac", "van_xuan", "dong_son", "hau_le"),
    "B": ("bai_choi", "mua_roi", "cho_noi"),
    "C": ("tien_luong", "viec_an_toan", "nguon_nuoc", "mua_mang"),
    "D": ("gia_pha", "dia_danh", "hien_vat", "nghi_le"),
}


def rank(s):
    return sha256(f"{VERSION}/{s}".encode()).digest()


def lessons(pillar):
    path = Path(__file__).with_name(f"history_culture_{pillar.lower()}.txt")
    families = {}
    for line in path.read_text("utf8").splitlines():
        if not line.strip():
            continue
        if line.startswith("@"):
            family, *sources = line[1:].split()
            if family in families or not sources:
                raise ValueError(line)
            families[family] = []
            continue
        turns = line.split("|")
        if len(turns) not in (2, 4) or any(t != t.strip() or not t for t in turns):
            raise ValueError(line)
        families[family].append(dict(source=VERSION, pillar=pillar, family_id=family,
            source_keys=sources, domain_tag="<|hoithoai|>", messages=[
                dict(role=role, content=t) for role, t in zip(("user", "assistant")*2, turns)]))
    return families


def materialize():
    batches = {s: [] for s in FILES}
    for pillar in "ABCD":
        catalog = lessons(pillar)
        if not set(EXTENSIONS[pillar]) <= catalog.keys():
            raise ValueError(f"Missing extension family in {pillar}")
        held = set(sorted(EXTENSIONS[pillar], key=rank)[:2])
        for family, rows in catalog.items():
            split = "eval" if family in held else "train"
            batches[split].extend(dict(r, split=split, family_id=f"{VERSION}/{family}") for r in rows)
    return {s: sorted(rows, key=lambda r: rank(r["messages"][0]["content"])) for s, rows in batches.items()}


def reference_fields(path, tok, counts):
    if path.name == "IDENTITY_EVAL_PROMPTS":
        for prompt in IDENTITY_EVAL_PROMPTS:
            yield prompt, None
    elif path == MIDTRAIN:
        for _, ids in documents(path, tok.get_vocab_size()):
            seq = ids.tolist()
            yield tok.decode(seq), seq
    else:
        with path.open(encoding="utf8") as stream:
            for line in stream:
                r = json.loads(line)
                counts["records"] += 1
                if path.name == "vmlu_valid.jsonl":
                    counts["questions"] += bool(r["question"].strip())
                    counts["choices"] += sum(isinstance(c, str) and bool(c.strip()) for c in r["choices"])
                for s in reference_text(r):
                    yield s, None
                for choice in r.get("choices", ()):
                    if isinstance(choice, str) and (label := re.match(r"^[A-E][.)]\s+", choice)):
                        counts["unlabelled_choices"] += 1
                        yield choice[label.end():], None


def fingerprints(s, tok, seq=None):
    w = words(s)
    return (("exact", (tuple(w),)), ("word8", grams(w)),
            ("token8", grams(seq if seq is not None else tok.encode(s, add_special_tokens=False).ids)))


def reference_audit(rows, tok):
    index = defaultdict(dict)
    for r in rows:
        for s in dialogue_text(r):
            for kind, keys in fingerprints(s, tok):
                index[kind].update(dict.fromkeys(keys, r["messages"][0]["content"]))
    found, report = set(), {}
    for version in ("sft_v5", "sft_v6"):
        if any(p.relative_to(ASSETS.parent).as_posix() not in PINS for p in sft_reference_files(ASSETS / version)):
            raise ValueError(f"Unknown {version} reference")
    for name, pin in PINS.items():
        path = pre_v63(ASSETS.parent / name)
        digest = (sha256(json.dumps(IDENTITY_EVAL_PROMPTS, ensure_ascii=False).encode()).hexdigest()
                  if name == "IDENTITY_EVAL_PROMPTS" else file_sha256(path))
        if digest != pin:
            raise ValueError(f"Changed reference: {name}")
        counts = Counter()
        for s, seq in reference_fields(path, tok, counts):
            counts["texts"] += 1
            for kind, keys in fingerprints(s, tok, seq):
                lookup = index[kind]
                for k in keys:
                    if k in lookup:
                        excerpt = tok.decode(list(k)) if kind == "token8" else " ".join(k)
                        found.add((path.name, kind, excerpt, lookup[k]))
        if not counts["texts"]:
            raise ValueError(name)
        if path.name == "vmlu_valid.jsonl" and (
                counts["questions"], counts["choices"], counts["unlabelled_choices"]) != (744, 2949, 2949):
            raise ValueError(counts)
        report[name] = dict(sha256=digest, **counts)
    if found:
        raise ValueError("\n" + "\n".join(" | ".join(hit) for hit in sorted(found)))
    return report


def audit(batches):
    if file_sha256(TOKENIZER) != TOKENIZER_PIN:
        raise ValueError("Production tokenizer changed")
    tok = Tokenizer.from_file(str(TOKENIZER))
    sources = json.loads(Path(__file__).with_name("history_culture_sources.json").read_text("utf8"))
    report, seen, used = {}, set(), set()
    split_indexes, family_sets = {}, {}
    for split, rows in batches.items():
        counts = Counter(r["pillar"] for r in rows)
        if counts != QUOTAS[split]:
            raise ValueError((split, counts))
        lengths, index = [], defaultdict(set)
        for r in rows:
            turns = r["messages"]
            if (r["split"] != split or len(turns) not in (2, 4)
                    or [m["role"] for m in turns] != ["user", "assistant"]*(len(turns)//2)):
                raise ValueError(r)
            used.update(r["source_keys"])
            for m in turns:
                s = m["content"]
                if (s != unicodedata.normalize("NFC", s) or JUNK.search(s) or vietnamese_ai_slop_hits(s)
                        or re.search(r"[<>\[\]{}]", s)):
                    raise ValueError(f"Text hygiene: {s}")
                if m["role"] == "assistant":
                    if (any(rx.search(s) for rx in (CANNED, CANNED_CHAT, ASSISTANT_CANNED_OPEN_RE))
                            or not 2 <= len(re.findall(r"[.!?](?:$|\s)", s)) <= 4):
                        raise ValueError(f"Answer style: {s}")
            for m in turns[:2]:
                key = (m["role"], tuple(words(m["content"])))
                if key in seen:
                    raise ValueError(f"Repeated opening question or answer: {m}")
                seen.add(key)
            packed = encode_multiturn_sft(tok, turns, max_len=768)
            if packed is None or len(packed[0]) > 768 or packed[0][-1] != tok.token_to_id("<eos>"):
                raise ValueError(f"Row exceeds tokenizer budget: {r}")
            lengths.append(len(packed[0]))
            for s in dialogue_text(r):
                for kind, keys in fingerprints(s, tok):
                    index[kind].update(keys)
        family_sets[split] = {r["family_id"] for r in rows}
        split_indexes[split] = index
        two_turn = sum(len(r["messages"]) == 4 for r in rows)
        if not 0.32 <= two_turn/len(rows) <= 0.38:
            raise ValueError((split, two_turn))
        report[split] = dict(rows=len(rows), pillars=dict(sorted(counts.items())),
            families=len(family_sets[split]), two_turn=two_turn, max_encoded_tokens=max(lengths))
    if family_sets["train"] & family_sets["eval"] or used - sources.keys():
        raise ValueError("Shared family or unknown source")
    for kind, keys in split_indexes["train"].items():
        overlap = keys & split_indexes["eval"][kind]
        if overlap:
            hits = [tok.decode(list(k)) if kind == "token8" else " ".join(k) for k in overlap]
            raise ValueError(f"Cross-split {kind}: {sorted(hits)}")
    hit, frozen = frozen_checker()
    if len(frozen) != 7 or sum(frozen.values()) != 1158:
        raise ValueError(frozen)
    for batch in batches.values():
        for row in batch:
            if any(hit(s) for s in dialogue_text(row)):
                raise ValueError(f"Frozen prompt in {row}")
    refs = reference_audit(batches["train"] + batches["eval"], tok)
    return dict(dataset=VERSION, splits=report, tokenizer_sha256=TOKENIZER_PIN,
                frozen_prompts=frozen, references=refs, sources=sources,
                reference_scope="Each individual turn and joined dialogue versus every JSON string, "
                                "choice text both with and without its letter label, "
                                "joined reference turns, and EOS-delimited midtrain documents. "
                                "Exact NFC casefolded word sequences, sliding eight-word windows "
                                "and eight production-token IDs. Binary token comparisons use raw IDs.",
                split_rule="Per pillar reserve the two lowest SHA-256 extension topics before validation. "
                           "Keep every authored conversation in its topic's split.",
                checks=dict(exact=0, word8=0, token8=0, shared_families=0, cross_split_matches=0,
                            vietnamese_ai_slop_hits=0, canned_openings=0, placeholders=0, over_768=0))


def build(out=OUT):
    batches = materialize()
    report = audit(batches)
    with TemporaryDirectory(dir=out) as td:
        stage = Path(td)
        for split, name in FILES.items():
            raw = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in batches[split]).encode()
            (stage/name).write_bytes(raw)
            report["splits"][split]["sha256"] = sha256(raw).hexdigest()
        (stage/MANIFEST).write_bytes((json.dumps(report, ensure_ascii=False, indent=2) + "\n").encode())
        for name in (*FILES.values(), MANIFEST):
            (stage/name).replace(out/name)
    return report


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    print(json.dumps(build()["splits"], ensure_ascii=False))
    for line in samples(OUT / FILES["train"], seed=16011):
        print(line)
