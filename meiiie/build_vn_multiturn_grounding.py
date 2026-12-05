"""Build and audit the DEEP-8 Vietnamese dialogue pack on CPU."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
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
from meiiie.build_sft_v6 import ASSETS, TOKENIZER, frozen_checker
from meiiie.build_vn_deep_reasoning import CANNED, JUNK, MIDTRAIN, PINNED_REFERENCES, samples, text_fields
from meiiie.chat_format import encode_multiturn_sft
from meiiie.dedup_audit import documents, file_sha256, grams, words
from meiiie.eval_vn import vietnamese_ai_slop_hits

VERSION = "vn_multiturn_grounding_v1"
OUT = ASSETS / "astra_curriculum"
FILES = {"train": VERSION + ".jsonl", "eval": "eval_" + VERSION + ".jsonl"}
MANIFEST = "manifest_" + VERSION + ".json"
ROOT = ASSETS.parent
BANKS = ("roles", "revisions", "evidence", "followups")
NAMES = ("Diệp Nhiên", "Mộc Nghi", "Lam Túc", "Miên Khuê", "Viên Sam", "Mộc Sương",
         "Tịnh Khê", "Lục Miên", "Mộc Nhạn", "Sa Thêu", "Bạch Sênh", "Diệp Mơ")
QUOTAS = {"train": dict.fromkeys("ABCD", 125), "eval": dict(zip("ABCD", (13, 13, 12, 12)))}
SLOT = re.compile(r"\{(\w+)\}")
CANNED_CHAT = re.compile(r"^(?:tất nhiên|dĩ nhiên|chắc chắn rồi|vâng[,!]|rất sẵn lòng|cảm ơn bạn đã|dưới đây|là một (?:ai|trợ lý))", re.I)
DEEP_PINS = {
    "assets/astra_curriculum/vn_deep_reasoning_v1.jsonl": "504912a9ee058ae325ccff078959fa3e6a8b12b706cc743019ef7c6e9158d427",
    "assets/astra_curriculum/eval_vn_deep_reasoning_v1.jsonl": "1402e7d955ec00c4b27bce1aec351fb553cc5da5650de8571da9219765a1d5a0",
}


def rank(text):
    return sha256((VERSION + "/" + text).encode()).hexdigest()


@dataclass
class Scene:
    pillar: str
    family: str
    task: str
    choices: dict
    lines: list

    def turns(self, known):
        if self.pillar != "C":
            return self.lines
        first, reply, ask, found, missing, detail = self.lines
        first = first.replace("{detail}", " " + detail if known else "")
        return [first, reply, ask, found if known else missing]


def scenes():
    result = {}
    for bank in BANKS:
        path = Path(__file__).with_name(f"grounding_{bank}.txt")
        for block in path.read_text("utf-8").strip().split("\n\n"):
            head, *lines = block.splitlines()
            pillar, name, task = head.removeprefix("@").split()
            choices = {}
            while re.match(r"^[xvyz]=", lines[0]):
                key, values = lines.pop(0).split("=")
                choices[key] = values.split("|")
            family = f"{VERSION}/{pillar}/{name}"
            if family in result or len(lines) not in (4, 6):
                raise ValueError(head)
            result[family] = Scene(pillar, family, task, choices, [s.strip() for s in lines])
    return result


def family_splits(catalog):
    strata = defaultdict(list)
    for scene in catalog.values():
        strata[scene.pillar, scene.task].append(scene.family)
    split = {}
    for families in strata.values():
        held = min(families, key=rank)
        split.update({f: "eval" if f == held else "train" for f in families})
    return split


def derived(bindings):
    result = dict(bindings)
    for key in ("x", "y"):
        if key in result:
            s = result[key]
            result[key + "_cap"] = s[:1].upper() + s[1:]
    if "n" in result and "k" in result:
        n, k = int(result["n"]), int(result["k"])
        if not 0 < k < n:
            raise ValueError("Invalid transfer quantities")
        result.update(left=n-k, total=n+k)
    return result


def bindings(scene, rng):
    g, r = rng.sample(NAMES, 2)
    state = {"g": g, "r": r}
    for k, options in scene.choices.items():
        pool = [s.format(**state) for s in options]
        if k == "v":
            state["old"], state["new"] = rng.sample(pool, 2)
        else:
            state[k] = rng.choice(pool)
    k, n = sorted(rng.sample(range(2, 22), 2))
    if scene.family.endswith(("/tien_thua", "/gui_tien", "/tra_ho")):
        k, n = 5*k, 5*n
    state.update(k=k, n=n)
    return derived(state)


def render(scene, state, known, variant):
    lines = scene.turns(known)
    messages = []
    for i, line in enumerate(lines):
        variants = line.split(" ~ ")
        content = variants[variant % len(variants)].format(**state)
        messages.append({"role": ("user", "assistant")[i % 2], "content": content})
    return messages


def materialize(catalog):
    split_map = family_splits(catalog)
    result = {}
    for split, quotas in QUOTAS.items():
        rows = []
        for pillar, quota in quotas.items():
            families = sorted((f for f in catalog if split_map[f] == split and catalog[f].pillar == pillar), key=rank)
            for j, f in enumerate(families):
                scene = catalog[f]
                rng = random.Random(rank(f))
                size = quota // len(families) + int(j < quota % len(families))
                seen = set()
                for attempt in range(2048):
                    state = bindings(scene, rng)
                    cases = [(state, False)]
                    if pillar == "C":
                        recall_first = sum(r["task"] == "recall" for r in rows) <= sum(r["task"] == "abstain" for r in rows)
                        cases = [(state, recall_first), (state, not recall_first)]
                    elif pillar == "A" and not seen:
                        cases.append(({**state, "g": state["r"], "r": state["g"]}, False))
                    group = []
                    for case, known in cases:
                        msgs = render(scene, case, known, attempt)
                        key = tuple(m["content"] for m in msgs[::2])
                        task = ("recall" if known else "abstain") if pillar == "C" else scene.task
                        group.append((key, task, msgs))
                    if any(key in seen for key, _, _ in group):
                        continue
                    for key, task, msgs in group:
                        seen.add(key)
                        rows.append(dict(source=VERSION, split=split, pillar=pillar, family_id=f,
                                         task=task, domain_tag="<|hoithoai|>", messages=msgs))
                        if len(seen) == size:
                            break
                    if len(seen) == size:
                        break
                else:
                    raise ValueError(f"Insufficient distinct dialogues in {f}: {len(seen)}/{size}")
        result[split] = sorted(rows, key=lambda r: rank(str([m["content"] for m in r["messages"]])))
    return result


@lru_cache(maxsize=None)
def evidence_pattern(template, choices):
    """Capture bindings from displayed user evidence, including recipient-first phrasing."""
    parts = []
    keys = set()
    pos = 0
    for match in SLOT.finditer(template):
        key = match[1]
        parts.append(re.escape(template[pos:match.start()]))
        if key in ("n", "k"):
            value = r"\d+"
        else:
            pool = dict(choices).get("v" if key in ("old", "new") else key, NAMES)
            values = [name for s in pool for name in (NAMES if s in ("{g}", "{r}") else (s,))]
            value = "(?:" + "|".join(map(re.escape, values)) + ")"
        parts.append(f"(?P={key})" if key in keys else f"(?P<{key}>{value})")
        keys.add(key)
        pos = match.end()
    return re.compile("".join(parts) + re.escape(template[pos:]))


def replay(row, scene):
    """Read only user utterances into state. Resolve every answer from evidence available then."""
    ms = row["messages"]
    choices = tuple((k, tuple(v)) for k, v in scene.choices.items())
    for known in ((True, False) if scene.pillar == "C" else (False,)):
        lines = scene.turns(known)
        if len(lines) != len(ms):
            continue
        state = {}
        for i in range(0, len(lines), 2):
            match = next((m for t in lines[i].split(" ~ ")
                          if (m := evidence_pattern(t, choices).fullmatch(ms[i]["content"]))), None)
            if match is None:
                break
            fields = match.groupdict()
            if any(k in state and state[k] != v for k, v in fields.items()):
                break
            state.update(fields)
            if state.get("g") and state.get("g") == state.get("r"):
                break
            if "new" in state and state["new"] == state.get("old"):
                break
            if any(state[k] not in NAMES for k in ("g", "r") if k in state):
                break
            answer = lines[i+1].format(**derived(state))
            if answer != ms[i+1]["content"]:
                break
        else:
            if scene.pillar == "C" and row["task"] != ("recall" if known else "abstain"):
                break
            if scene.pillar == "B":
                final = ms[-1]["content"].casefold()
                present = lambda k: re.search(r"\b" + re.escape(state[k].casefold()) + r"\b", final)
                if not present("x") or not present("new") or present("old"):
                    break
            return derived(state)
    raise ValueError(f"Dialogue contradicts user evidence in {scene.family}: {ms}")


def dialogue_text(row):
    turns = [m["content"] for m in row["messages"]]
    return [*turns, " ".join(turns)]


def reference_text(row):
    yield from text_fields(row)
    if row.get("messages"):
        yield " ".join(m["content"] for m in row["messages"])
    if row.get("turns"):
        yield " ".join(row["turns"])


def reference_audit(rows, tok):
    """Index candidate turns, scan every pinned reference for both kinds of window."""
    hit, counts = frozen_checker()
    if sum(counts.values()) != 1158 or len(counts) != 7:
        raise ValueError(counts)
    exact, wi, ti = {}, {}, {}
    for row in rows:
        for s in dialogue_text(row):
            if hit(s):
                raise ValueError(f"Frozen prompt substring: {s}")
            w = words(s)
            exact[tuple(w)] = s
            wi.update(dict.fromkeys(grams(w), s))
            ti.update(dict.fromkeys(grams(tok.encode(s, add_special_tokens=False).ids), s))
    refs = {}
    names = re.compile(r"\b(?:" + "|".join(map(re.escape, NAMES)) + r")\b", re.I)
    issues = set()
    digest_identity = sha256(json.dumps(IDENTITY_EVAL_PROMPTS, ensure_ascii=False).encode()).hexdigest()
    pins = {**PINNED_REFERENCES, **DEEP_PINS}
    for version in ("sft_v5", "sft_v6"):
        for path in sft_reference_files(ASSETS / version):
            if path.relative_to(ROOT).as_posix() not in pins:
                raise ValueError(f"Unpinned SFT reference {path}")
    for name, pin in pins.items():
        path = pre_v63(ROOT / name)
        digest = digest_identity if name == "IDENTITY_EVAL_PROMPTS" else file_sha256(path)
        if digest != pin:
            raise ValueError(f"Changed reference {name}")
        def fields():
            if name == "IDENTITY_EVAL_PROMPTS":
                yield from ((v, None) for v in IDENTITY_EVAL_PROMPTS)
            elif path == MIDTRAIN:
                for _, ids in documents(path, tok.get_vocab_size()):
                    seq = ids.tolist()
                    yield tok.decode(seq, skip_special_tokens=True), seq
            else:
                with path.open(encoding="utf8") as src:
                    for line in src:
                        yield from ((s, None) for s in reference_text(json.loads(line)))
        field_count = nw = nt = 0
        for s, seq in fields():
            field_count += 1
            w = words(s)
            if tuple(w) in exact:
                issues.add((name, "exact", exact[tuple(w)]))
            if m := names.search(s):
                issues.add((name, "named entity", m[0]))
            ids = seq if seq is not None else tok.encode(s, add_special_tokens=False).ids
            nw += max(0, len(w)-7)
            nt += max(0, len(ids)-7)
            for label, index, units in (("word", wi, w), ("token", ti, ids)):
                for g in grams(units):
                    if g in index:
                        snippet = tok.decode(list(g)) if label == "token" else " ".join(g)
                        issues.add((name, label, snippet, index[g]))
        if not field_count:
            raise ValueError(f"Empty reference {name}")
        refs[name] = dict(sha256=digest, fields_or_documents=field_count, word_windows=nw, token_windows=nt)
    if issues:
        raise ValueError("\n" + "\n".join(" | ".join(item) for item in sorted(issues)))
    return counts, refs


def audit(rows, catalog):
    tok = Tokenizer.from_file(str(TOKENIZER))
    if file_sha256(TOKENIZER) != "f45a9dd7b38a165f714415b5a48d817aef477653ecc50a4acdd229cd076905a4":
        raise ValueError("Changed production tokenizer")
    assigned = family_splits(catalog)
    splits = {}
    seen = set()
    for split, batch in rows.items():
        counts = Counter(r["pillar"] for r in batch)
        if counts != QUOTAS[split]:
            raise ValueError(counts)
        lengths = []
        for r in batch:
            f = r["family_id"]
            ms = r["messages"]
            if (assigned[f] != split or r["split"] != split or catalog[f].pillar != r["pillar"]
                    or len(ms) not in (4, 6) or [m["role"] for m in ms] != ["user", "assistant"]*(len(ms)//2)):
                raise ValueError(f"Invalid split or dialogue {r}")
            key = tuple(tuple(words(m["content"])) for m in ms[::2])
            if key in seen:
                raise ValueError(f"Duplicate conversation: {key}")
            seen.add(key)
            replay(r, catalog[f])
            for m in ms:
                s = m["content"]
                if (not s.strip() or s != unicodedata.normalize("NFC", s) or JUNK.search(s)
                        or vietnamese_ai_slop_hits(s) or
                        (m["role"] == "assistant" and (CANNED.search(s) or CANNED_CHAT.search(s)))):
                    raise ValueError(f"Text hygiene: {s}")
            pack = encode_multiturn_sft(tok, ms, max_len=768)
            if pack is None or len(pack[0]) > 768 or pack[0][-1] != tok.token_to_id("<eos>"):
                raise ValueError(f"Clipped {f}")
            lengths.append(len(pack[0]))
        splits[split] = dict(rows=len(batch), families=len({r["family_id"] for r in batch}),
                             pillars=dict(sorted(counts.items())), max_encoded_tokens=max(lengths),
                             tasks=dict(sorted(Counter(r["task"] for r in batch).items())))
    for encode in (words, lambda s: tok.encode(s, add_special_tokens=False).ids):
        windows = {}
        for split, batch in rows.items():
            windows[split] = {g for r in batch for s in dialogue_text(r) for g in grams(encode(s))}
        if overlap := windows["train"] & windows["eval"]:
            raise ValueError(f"Cross-split eight-gram: {next(iter(overlap))}")
    frozen, refs = reference_audit(rows["train"] + rows["eval"], tok)
    return dict(dataset=VERSION, splits=splits, frozen_prompt_counts=frozen, references=refs,
                tokenizer_sha256=file_sha256(TOKENIZER), max_len=768,
                split_rule="Reserve the lowest SHA-256 family in each pillar/task before rendering variants.",
                reference_scope="Every turn and joined dialogue vs every JSON string field, joined messages/turns, and EOS-delimited midtrain document. Exact normalized words, 8 NFC casefolded words, 8 production BPE IDs and authored personal names. Raw IDs for binary documents.",
                checks=dict(dialogues_replayed=len(seen), ai_slop_hits=0, canned_openings=0, placeholders=0,
                            clipped=0, exact_matches=0, word_8gram_hits=0, token_8gram_hits=0, named_entity_hits=0,
                            shared_families=0, cross_split_word_or_token_8grams=0))


def build(out=OUT):
    catalog = scenes()
    rows = materialize(catalog)
    report = audit(rows, catalog)
    with TemporaryDirectory(dir=out) as temp:
        stage = Path(temp)
        for split, filename in FILES.items():
            raw = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows[split]).encode()
            (stage/filename).write_bytes(raw)
            report["splits"][split]["sha256"] = sha256(raw).hexdigest()
        (stage/MANIFEST).write_bytes((json.dumps(report, ensure_ascii=False, indent=2) + "\n").encode())
        for filename in (*FILES.values(), MANIFEST):
            (stage/filename).replace(out/filename)
    return report


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    result = build()
    print(json.dumps(result["splits"], ensure_ascii=False))
    for record in samples(OUT / FILES["train"], seed=16008):
        print(record)

