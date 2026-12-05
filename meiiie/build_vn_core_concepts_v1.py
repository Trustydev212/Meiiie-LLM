"""Build and audit the CPU-only DEEP-5 curriculum. Run as a module to review 15 rows."""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import chain
import json
from pathlib import Path
import random
import re
import sys
from tempfile import TemporaryDirectory

from tokenizers import Tokenizer

from meiiie import core_concept_cases as cases
from meiiie.curriculum_references import pre_v63
from meiiie.build_sft_data import IDENTITY_EVAL_PROMPTS
from meiiie.build_sft_v6 import ASSETS, FROZEN, MAX_LEN, TOKENIZER, read_rows
from meiiie.build_vn_deep_reasoning import CANNED, JUNK, MIDTRAIN, PINNED_REFERENCES, text_fields
from meiiie.chat_format import encode_multiturn_sft
from meiiie.data_clean import normalize_text
from meiiie.dedup_audit import documents, file_sha256, grams, words
from meiiie.eval_vn import vietnamese_ai_slop_hits

VERSION = "vn_core_concepts_v1"
OUT = ASSETS / "astra_curriculum"
FILES = {"train": VERSION + ".jsonl", "eval": "eval_" + VERSION + ".jsonl"}
AUDIT = VERSION + ".audit.json"
TARGET = {"math": 180, "chem": 160, "bio": 150, "econ": 160, "computer": 150}
GENERATORS = {
    "math": (cases.math_cases, cases.extra_math, cases.logic_cases, cases.more_math),
    "chem": (cases.chem_cases, cases.extra_chem, cases.more_chemistry),
    "bio": (cases.bio_cases, cases.extra_bio, cases.mechanism_cases, cases.more_biology),
    "econ": (cases.econ_cases, cases.extra_econ, cases.more_economics),
    "computer": (cases.computer_cases, cases.extra_computer, cases.more_computing),
}
# Transfer subjects extend the required core. Hash one entire subject per pair into eval.
TRANSFER = {
    "math": (("progressions", "median"), ("pigeonhole", "gcd")),
    "chem": (("solubility", "gas_volume"), ("calorimetry", "isotope_average")),
    "bio": (("osmosis", "enzyme_rate"), ("surface_volume", "population_density")),
    "econ": (("break_even", "comparative_advantage"), ("productivity", "simple_interest")),
    "computer": (("page_mapping", "sampling_audio"), ("parity", "compression")),
}
JUNK_EXTRA = re.compile(r"\ufffd|\u200b|\ufeff|\b(?:placeholder|điền vào đây)\b", re.I)


def rank(s):
    return sha256(f"{VERSION}/{s}".encode()).hexdigest()


def held_out(domain):
    return [min(pair, key=lambda f: rank(f"{domain}/{f}")) for pair in TRANSFER[domain]]


def dialogues():
    result = defaultdict(list)
    for line in Path(__file__).with_name("core_concept_dialogues.txt").read_text("utf8").splitlines():
        if line.startswith("# "):
            domain, family = line[2:].split("/")
        elif line:
            turns = line.split("|")
            if len(turns) not in (2, 4):
                raise ValueError(line)
            result[domain].append((family, "dialogue", turns))
    return result


def select_cases(domain, original, held, train_count):
    batches = {"train": [], "eval": []}
    for entry in original:
        batches["eval" if entry[0] in held else "train"].append(entry)
    seen = {tuple(words(turns[0])) for _, _, turns in original}
    quotas = dict(zip(held, divmod_quota(train_count//10)))
    for family, _, _ in batches["eval"]:
        quotas[family] -= 1
    answers = {tuple(words(turns[1])) for _, _, turns in original}
    for i in range(32):
        decks = [g(i) for g in GENERATORS[domain]] + [cases.transfer_cases(domain, i)]
        for family, lesson, turns in chain.from_iterable(decks):
            split = "eval" if family in quotas else "train"
            if split == "train" and len(batches[split]) >= train_count:
                continue
            if split == "eval" and quotas[family] == 0:
                continue
            key = tuple(words(turns[0]))
            answer = tuple(words(turns[1]))
            if key in seen or answer in answers:
                continue
            if split == "eval":
                quotas[family] -= 1
            seen.add(key)
            answers.add(answer)
            batches[split].append((family, lesson, turns))
        if len(batches["train"]) == train_count and not any(quotas.values()):
            return batches
    raise ValueError(f"Insufficient distinct cases for {domain}")


def divmod_quota(n):
    return ((n+1)//2, n//2)


def followup_counts(split):
    sizes = {d: n if split == 'train' else n//10 for d,n in TARGET.items()}
    counts = {d: n*35//100 for d,n in sizes.items()}
    priority = sorted(sizes, key=lambda d: (-(sizes[d]*35 % 100), rank(d)))
    for d in priority[:sum(sizes.values())*35//100-sum(counts.values())]:
        counts[d] += 1
    return counts


def materialize():
    result = {"train": [], "eval": []}
    written = dialogues()
    for domain, target in TARGET.items():
        for split, pool in select_cases(domain, written[domain], held_out(domain), target).items():
            # Spread continuations over different exercises before repeating any follow-up wording.
            goal = followup_counts(split)[domain]
            eligible = sorted((i for i, entry in enumerate(pool) if len(entry[2]) == 4),
                              key=lambda i: rank(pool[i][2][0]))
            uses = Counter()
            eligible_by_frequency = []
            for i in eligible:
                prompt = pool[i][2][2]
                eligible_by_frequency.append((uses[prompt], i))
                uses[prompt] += 1
            follow = set(i for _, i in sorted(eligible_by_frequency, key=lambda x: x[0])[:goal])
            for i, (family, lesson, turns) in enumerate(pool):
                texts = turns if i in follow else turns[:2]
                messages = [dict(role=role, content=content)
                            for role, content in zip(("user", "assistant")*2, texts)]
                result[split].append(dict(source=VERSION, domain=domain, family_id=f"{VERSION}/{domain}/{family}",
                                          lesson=lesson, split=split, domain_tag="<|hoithoai|>", messages=messages))
    for batch in result.values():
        batch.sort(key=lambda row: rank(row["messages"][0]["content"]))
    return result


def views(texts):
    return dict.fromkeys([*texts, " ".join(texts), " ".join(texts[::2]), " ".join(texts[1::2])])


def reference_scan(rows, tok):
    # Keep only candidate indexes in memory. Diagnostics identify our own row and offset.
    indexes = [defaultdict(set) for _ in range(3)]
    exact, word8, token8 = indexes
    for row in rows:
        texts = [m["content"] for m in row["messages"]]
        label = row["lesson"] + "/" + rank(texts[0])[:10]
        for t in views(texts):
            w = words(t)
            exact[tuple(w)].add(label)
            for index, seq in ((word8, w), (token8, tok.encode(t, add_special_tokens=False).ids)):
                for pos, gram in enumerate(grams(seq)):
                    index[gram].add((label, pos))
    stats = {}
    hits = set()

    def scan(name, fields, digest):
        if digest != PINNED_REFERENCES[name]:
            raise ValueError(f"Frozen reference changed: {name}")
        counts = Counter()
        for field, raw_ids in fields:
            counts["fields"] += 1
            key = words(field)
            if raw_ids is None:
                raw_ids = tok.encode(field, add_special_tokens=False).ids
            for owner in exact.get(tuple(key), ()):
                hits.add((owner, name, "exact", 0))
            for kind, index, seq in (("word8", word8, key), ("token8", token8, raw_ids)):
                if seq is None:
                    continue
                counts[kind + "_windows"] += max(0, len(seq)-7)
                for gram in grams(seq):
                    for owner, pos in index.get(gram, ()):
                        hits.add((owner, name, kind, pos))
        if not counts["fields"]:
            raise ValueError(name)
        stats[name] = dict(counts, sha256=digest)

    def json_fields(records, field_counts):
        for row in records:
            texts = [m["content"] for m in row.get("messages", [])]
            if texts:
                field_counts["messages"] += len(texts)
                metadata = {key: value for key,value in row.items() if key != "messages"}
                yield from ((s, None) for s in dict.fromkeys([*views(texts), *text_fields(metadata)]))
                continue
            prompts = row.get("turns") or [row.get("question") or row["prompt"]]
            choices = [re.sub(r"^[A-Z][.)]\s*", "", c) for c in row.get("choices", ())]
            field_counts["prompts"] += len(prompts)
            field_counts["choices"] += len(choices)
            fields = [*prompts, *choices, *row.get("must_any", ()), *row.get("forbid_any", ())]
            for s in dict.fromkeys([*fields, " ".join(prompts), " ".join([*prompts, *choices])]):
                yield s, None

    identity = "IDENTITY_EVAL_PROMPTS"
    scan(identity, ((s, None) for s in IDENTITY_EVAL_PROMPTS),
         sha256(json.dumps(IDENTITY_EVAL_PROMPTS, ensure_ascii=False).encode()).hexdigest())
    for rel in [*FROZEN, "sft_v5/eval_identity.jsonl", "sft_v6/train_sft.jsonl", "sft_v6/eval_sft.jsonl"]:
        path = pre_v63(ASSETS / rel)
        records = read_rows(path)
        field_counts = Counter()
        name = "assets/"+rel
        scan(name, json_fields(records, field_counts), file_sha256(path))
        stats[name].update(records=len(records), **field_counts)
    stats[identity]["records"] = len(IDENTITY_EVAL_PROMPTS)

    def decoded():
        for _, ids in documents(MIDTRAIN, tok.get_vocab_size()):
            seq = ids.tolist()
            yield tok.decode(seq), seq
    scan(MIDTRAIN.relative_to(ASSETS.parent).as_posix(), decoded(), file_sha256(MIDTRAIN))
    if hits:
        # Never emit a reference prompt, choice, or passage into authoring logs.
        raise ValueError(f"{len(hits)} reference matches: {sorted(hits)[:140]}")
    return stats


def audit(splits):
    from meiiie.core_concept_checks import check_row

    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    report = {"version": VERSION, "tokenizer_sha256": file_sha256(TOKENIZER), "max_len": MAX_LEN}
    seen, answers, families = set(), set(), {}
    for split, rows in splits.items():
        sizes, turns, checked = Counter(), Counter(), Counter()
        families[split] = set()
        longest = 0
        for row in rows:
            ms = row["messages"]
            roles = [m["role"] for m in ms]
            if roles not in (["user","assistant"], ["user","assistant"]*2):
                raise ValueError(roles)
            key = tuple(words(ms[0]["content"]))
            answer = tuple(words(ms[1]["content"]))
            if key in seen or answer in answers:
                raise ValueError(f"Duplicate exercise: {key}")
            seen.add(key)
            answers.add(answer)
            families[split].add(row["family_id"])
            sizes[row["domain"]] += 1
            turns[len(ms)//2] += 1
            for m in ms:
                t = m["content"]
                if (not t.strip() or t != normalize_text(t).strip() or vietnamese_ai_slop_hits(t)
                        or CANNED.match(t) or JUNK.search(t) or JUNK_EXTRA.search(t)):
                    raise ValueError(f"Unclean message: {t}")
            packed = encode_multiturn_sft(tokenizer, ms, max_len=MAX_LEN, domain_tag=row["domain_tag"],
                                          require_complete_end=True)
            if packed is None or len(packed[0]) > MAX_LEN or packed[0][-1] != tokenizer.token_to_id("<eos>"):
                raise ValueError(f"Incomplete dialogue: {row['family_id']}")
            longest = max(longest, len(packed[0]))
            checked.update(check_row(row))
        expected = {d: n if split=="train" else n//10 for d,n in TARGET.items()}
        if sizes != expected or turns[2]*100 != len(rows)*35:
            raise ValueError((sizes,turns))
        report[split] = dict(rows=len(rows), domains=dict(sizes), families=sorted(families[split]),
                             turns=dict(sorted(turns.items())), longest_encoded_tokens=longest,
                             verified=dict(sorted(checked.items())))
    if families["train"] & families["eval"]:
        raise ValueError("Concept families crossed splits")
    report["references"] = reference_scan(splits["train"]+splits["eval"], tokenizer)
    report["gates"] = dict(family_overlap=0, exact_overlap=0, word_8gram_overlap=0, token_8gram_overlap=0,
                           vietnamese_ai_slop_hits=0, canned_openings=0, placeholders=0, truncated_rows=0)
    return report


def build(target=OUT):
    splits = materialize()
    target.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target) as tmp:
        stage = Path(tmp)
        for split, name in FILES.items():
            path = stage / name
            path.write_bytes("".join(json.dumps(r, ensure_ascii=False)+"\n" for r in splits[split]).encode())
        stored = {split: read_rows(stage/name) for split,name in FILES.items()}
        report = audit(stored)
        report["sha256"] = {name: file_sha256(stage/name) for name in FILES.values()}
        (stage/AUDIT).write_bytes((json.dumps(report, ensure_ascii=False, indent=2)+"\n").encode())
        for name in (*FILES.values(), AUDIT):
            (stage/name).replace(target/name)
    return report


def sample(rows, seed="DEEP-5"):
    rng = random.Random(seed)
    return [r for d in TARGET for r in rng.sample([r for r in rows if r["domain"] == d], 3)]


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(build()["sha256"], indent=2))
    for item in sample(read_rows(OUT/FILES["train"])):
        print(json.dumps(item, ensure_ascii=False))

