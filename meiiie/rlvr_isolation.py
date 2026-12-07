"""Compare policy inputs with evaluation text. Index candidates and stream the references."""
from collections import Counter, defaultdict
from hashlib import sha256
import json

from tokenizers import Tokenizer

from meiiie.build_sft_data import IDENTITY_EVAL_PROMPTS
from meiiie.build_sft_v6 import ASSETS, FROZEN, TOKENIZER, frozen_suite
from meiiie.build_vn_deep_reasoning import MIDTRAIN, PINNED_REFERENCES, text_fields
from meiiie.dedup_audit import documents, file_sha256, grams, words
from meiiie.post_train import rlvr_prompt_text


def prompt_views(row):
    history = [m["content"] for m in row.get("messages", [])]
    texts = [row["prompt"], rlvr_prompt_text(row), *history]
    if history:
        texts.append(" ".join(history))
    for key in ("source_prompt", "source_passage"):
        if key in row:
            texts.append(row[key])
    for key in ("prefix", "passage", "question", "source_text"):
        if key in row["spec"]:
            texts.append(row["spec"][key])
    return dict.fromkeys(texts)


POST_RLVR_V2_EVALS = frozenset({
    "eval_vn_chat_luc_bat_v1.jsonl",
    "eval_vn_everyday_rich_chat_v1.jsonl",
    "eval_vn_multiturn_recovery_v1.jsonl",
})


def reference_paths():
    astra = ASSETS / "astra_curriculum"
    required = {
        p.with_name("eval_" + p.name)
        for p in astra.glob("*.jsonl")
        if not p.name.startswith("eval_") and ("eval_" + p.name) not in POST_RLVR_V2_EVALS
    }
    required.update(ASSETS / name for name in FROZEN)
    required.add(ASSETS / "sft_v6/eval_sft.jsonl")
    sft_dirs = [
        d for d in ASSETS.glob("sft_v[0-9]*")
        if d.name[5:].isdigit() and int(d.name[5:]) <= 6
    ]
    splits = [astra, *sft_dirs, *ASSETS.glob("simpo_v[0-9]*"), ASSETS / "curriculum_references"]
    for directory in splits:
        for p in directory.rglob("eval_*.jsonl"):
            if p.name not in POST_RLVR_V2_EVALS:
                required.add(p)
    return sorted(required)


def audit_inputs(rows):
    tok = Tokenizer.from_file(str(TOKENIZER))
    digest = file_sha256(TOKENIZER)
    if digest != "f45a9dd7b38a165f714415b5a48d817aef477653ecc50a4acdd229cd076905a4":
        raise ValueError("Production tokenizer changed")
    _, suites = frozen_suite()
    if len(suites) != 7 or sum(suites.values()) != 1158:
        raise ValueError(f"Incomplete frozen benchmark suite: {suites}")
    families, exact, word_index, token_index = (defaultdict(set) for _ in range(4))
    for i, row in enumerate(rows):
        if row.get("family_id"):
            families[row["family_id"]].add(i)
        for field in prompt_views(row):
            w = tuple(words(field))
            exact[w].add(i)
            for window in grams(w):
                word_index[window].add(i)
            for window in grams(tok.encode(field, add_special_tokens=False).ids):
                token_index[window].add(i)

    hits = defaultdict(dict)
    inventory = {}
    pins = dict(PINNED_REFERENCES)
    # SFT v6 is a versioned release. The older curriculum builders pin the
    # edition they were built against. Audit the currently published split.
    sft = json.loads((ASSETS / "sft_v6/manifest.json").read_bytes())
    pins["assets/sft_v6/eval_sft.jsonl"] = sft["sha256"]["eval_sft.jsonl"]

    def scan(name, checksum, records):
        if checksum != pins.get(name, checksum):
            raise ValueError(f"Frozen reference changed: {name}")
        counts = Counter()
        matches = defaultdict(set)

        def match(kind, key, owners):
            if owners:
                matches[kind].update(owners)
                for i in owners:
                    if kind not in hits[i]:
                        witness = tok.decode(list(key)) if kind == "token8" else key
                        hits[i][kind] = (name, witness)

        for family, fields in records:
            counts["records"] += 1
            match("family_id", family, families.get(family))
            for field, raw_ids in fields:
                counts["fields"] += 1
                w = tuple(words(field))
                match("exact", " ".join(w), exact.get(w))
                ids = raw_ids if raw_ids is not None else tok.encode(field, add_special_tokens=False).ids
                for kind, seq, index in (("word8", w, word_index), ("token8", ids, token_index)):
                    counts[kind + "_windows"] += max(0, len(seq) - 7)
                    for g in grams(seq):
                        if g in index:
                            match(kind, g, index[g])
        if not counts["fields"]:
            raise ValueError(f"Empty evaluation source: {name}")
        inventory[name] = dict(sha256=checksum, **counts,
                               candidate_rows_hit={k: len(v) for k, v in matches.items()})

    prompts = list(IDENTITY_EVAL_PROMPTS)
    scan("IDENTITY_EVAL_PROMPTS", sha256(json.dumps(prompts, ensure_ascii=False).encode()).hexdigest(),
         ((None, [(p, None)]) for p in prompts))
    for path in reference_paths():
        raw = path.read_bytes()
        def records():
            for line in raw.splitlines():
                row = json.loads(line)
                fields = list(text_fields(row))
                if "messages" in row:
                    turns = [m["content"] for m in row["messages"]]
                    fields.extend((" ".join(turns), " ".join(turns[::2])))
                if "turns" in row:
                    fields.append(" ".join(row["turns"]))
                yield row.get("family_id"), ((field, None) for field in fields)
        scan(path.relative_to(ASSETS.parent).as_posix(), sha256(raw).hexdigest(), records())
    scan(MIDTRAIN.relative_to(ASSETS.parent).as_posix(), file_sha256(MIDTRAIN),
         ((None, [(tok.decode(ids.tolist()), ids.tolist())]) for _, ids in documents(MIDTRAIN, tok.get_vocab_size())))
    return dict(hits), dict(frozen_prompts=suites, sft_release=sft["version"], tokenizer_sha256=digest,
                            references=inventory)
