"""Isolation checks shared by the two Night-2 CPU builders."""
from array import array
from collections import Counter
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from tokenizers import Tokenizer

from meiiie.build_sft_v6 import ASTRA_COUNTS, NEW_PACKS, frozen_suite
from meiiie.build_sft_data import IDENTITY_EVAL_PROMPTS
from meiiie.build_vn_deep_reasoning import MIDTRAIN, PINNED_REFERENCES
from meiiie.dedup_audit import ASSETS, TOKENIZER, documents, file_sha256, words
from meiiie.eval_vn import vietnamese_ai_slop_hits
from meiiie.vn_naturalness_gate import logic_flags

OUT = ASSETS / "astra_curriculum"
PACKS = ("vn_step_math_v2", "vn_creative_craft_v3")
FIELDS = ("messages", "question", "prompt", "turns", "choices", "must_any", "forbid_any",
          "user", "assistant", "full_text", "prompt_text", "chosen", "rejected", "reference",
          "prefix", "text_a", "text_b", "excerpt", "evidence", "answer", "spec",
          "source_prompt", "source_passage", "stale_reply", "reasoning", "records",
          "verification", "dictionary_headwords", "source_heading", "title", "titles")
FROZEN_HASHES = {
    "astra_curriculum/math_logic_vn_v1.jsonl": "afc2e12fa68b9a4b8dfae11579a362840fcc35b1a331ed7f24508affb98d5a35",
    "astra_curriculum/eval_math_logic_vn_v1.jsonl": "e942f7eb12bd5b62b60b44ed6679a6fd0986f2a3d5be2c4cba111e73432cb2c5",
    "curriculum_references/pre_sft_v64/sft_v6/train_sft.jsonl": "e544002fca4cbbd3fae3e22ae8c53f4fdd3c0a938300d93be95d6fdeca5fd26f",
    "curriculum_references/pre_sft_v64/sft_v6/eval_sft.jsonl": "cd118b468fb1d056616ec173b0f78d7fe421e43912eae5a904befc65bb62ab26",
}


def rank(key):
    return sha256(key.encode("utf8")).hexdigest()


def strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, list):
        for item in value:
            yield from strings(item)
    elif isinstance(value, dict):
        if "content" in value:
            yield value["content"]
        else:
            for item in value.values():
                yield from strings(item)


def fields(row):
    for key in FIELDS:
        yield from strings(row.get(key))
    for key in ("messages", "turns"):
        turns = list(strings(row.get(key)))
        if len(turns) > 1:
            yield " ".join(turns)
        if len(turns) > 2:
            yield " ".join(turns[::2])
            yield " ".join(turns[1::2])


def grams(seq, n):
    return zip(*(seq[i:] for i in range(n)))


@lru_cache(maxsize=1)
def tokenizer():
    return Tokenizer.from_file(str(TOKENIZER))


class Index:
    def __init__(self):
        self.exact = set()
        self.raw = set()
        self.word8 = set()
        self.token8 = set()
        self.vivid3 = set()
        self.families = set()

    def add(self, text, vivid=False):
        if text in self.raw and not vivid:
            return
        self.raw.add(text)
        ws = words(text)
        key = " ".join(ws)
        if vivid:
            self.vivid3.update(grams(ws, 3))
        self.exact.add(key)
        self.word8.update(" ".join(g) for g in grams(ws, 8))
        self.token8.update(self.bpe(text))

    @staticmethod
    def bpe(text):
        ids = tokenizer().encode(text, add_special_tokens=False).ids
        buf = array("H", ids).tobytes()
        return (buf[j:j+16] for j in range(0, len(buf)-14, 2))

    def hits(self, text):
        ws = words(text)
        hit = {}
        if " ".join(ws) in self.exact:
            hit["exact"] = text
        if g := next((g for g in grams(ws, 3) if g in self.vivid3), None):
            hit["vivid3"] = " ".join(g)
        if g := next((s for s in map(" ".join, grams(ws, 8)) if s in self.word8), None):
            hit["word8"] = g
        if g := next((s for s in self.bpe(text) if s in self.token8), None):
            hit["token8"] = tokenizer().decode(list(array("H", g)))
        return hit

    def add_rows(self, rows):
        for row in rows:
            self.families.add(row["family_id"])
            for s in fields(row):
                self.add(s)


POST_V65_CURRICULUM = frozenset({
    "vn_chat_luc_bat_v1",
    "vn_everyday_rich_chat_v1",
    "vn_multiturn_recovery_v1",
})
POST_V65_BENCHMARKS = frozenset({
    "vn_causal_science_50_v1.jsonl",
    "vn_short_ack_multiturn_30_v1.jsonl",
    "vn_strict_luc_bat_20_v1.jsonl",
})


def _is_downstream_sft_master(path: Path) -> bool:
    """Exclude top-level sft_v6+ masters that ingest PACKS downstream, keeping curriculum_references."""
    if not path.parts:
        return False
    top = path.parts[0]
    return top.startswith("sft_v") and top[5:].isdigit() and int(top[5:]) >= 6


def reference_paths():
    paths = set()
    for directory in [OUT, ASSETS/"benchmarks", ASSETS/"eval_prompts",
                      ASSETS/"curriculum_references", *ASSETS.glob("sft_v*"), ASSETS/"simpo_v5"]:
        paths.update(directory.rglob("*.jsonl"))
    for name in (*PACKS, *POST_V65_CURRICULUM):
        paths -= {OUT/f"{name}.jsonl", OUT/f"eval_{name}.jsonl"}
    for name in POST_V65_BENCHMARKS:
        paths.discard(ASSETS/"benchmarks"/name)
    # Once PACKS are published into sft_v6 (v6.5+) and inherited by sft_v7+, exclude downstream masters
    # from self-overlap checks; pre_sft_v63 and pre_sft_v64 preserve the frozen prior master baselines.
    paths = {p for p in paths if not _is_downstream_sft_master(p.relative_to(ASSETS))}
    required = {OUT/f"{prefix}{pack}.jsonl" for pack in (set(ASTRA_COUNTS) | set(NEW_PACKS)) - set(PACKS)
                for prefix in ("", "eval_")}
    required.update(ASSETS/"curriculum_references"/rev/"sft_v6"/f"{split}_sft.jsonl"
                    for rev in ("pre_sft_v63", "pre_sft_v64") for split in ("train", "eval"))
    if missing := required - paths:
        raise ValueError(f"Missing references: {missing}")
    return sorted(paths)


@lru_cache(maxsize=1)
def references():
    frozen_suite()  # Enforces the published hashes, including the identity tuple.
    idx = Index()
    ledger = {"IDENTITY_EVAL_PROMPTS": {"rows": len(IDENTITY_EVAL_PROMPTS),
              "sha256": sha256(json.dumps(IDENTITY_EVAL_PROMPTS, ensure_ascii=False).encode()).hexdigest()}}
    for s in IDENTITY_EVAL_PROMPTS:
        idx.add(s)
    for p in reference_paths():
        n = 0
        with p.open(encoding="utf8") as f:
            for n, line in enumerate(f, 1):
                row = json.loads(line)
                if "family_id" in row:
                    idx.families.add(row["family_id"])
                texts = list(fields(row))
                if not texts:
                    raise ValueError(f"Unindexed schema in {p}:{n}")
                for s in texts:
                    idx.add(s, vivid=p.name == "vivid_idioms_eval_v1.jsonl")
        if not n:
            raise ValueError(f"Empty reference: {p}")
        key = p.relative_to(ASSETS).as_posix()
        digest = file_sha256(p)
        if key in FROZEN_HASHES and digest != FROZEN_HASHES[key]:
            raise ValueError(f"Frozen JSONL changed: {key}")
        ledger[key] = dict(rows=n, sha256=digest)
    key = MIDTRAIN.relative_to(ASSETS.parent).as_posix()
    digest = file_sha256(MIDTRAIN)
    if digest != PINNED_REFERENCES[key]:
        raise ValueError(f"Frozen packed reference changed: {key}")
    n = 0
    tok = tokenizer()
    for n, (_, ids) in enumerate(documents(MIDTRAIN, tok.get_vocab_size()), 1):
        idx.add(tok.decode(ids.tolist()))
        buf = ids.tobytes()
        idx.token8.update(buf[i:i+16] for i in range(0, len(buf)-14, 2))
    ledger[key] = dict(rows=n, sha256=digest)
    idx.raw.clear()
    return idx, ledger


def style(row):
    msgs = row["messages"]
    for q, a in zip(msgs[::2], msgs[1::2]):
        reply, prompt = a["content"], q["content"]
        if (q["role"], a["role"]) != ("user", "assistant") or logic_flags(reply, prompt) or vietnamese_ai_slop_hits(reply):
            raise ValueError(f"Unclean turn: {reply}")


def check_rows(rows, index):
    for r in rows:
        if r["family_id"] in index.families:
            raise ValueError(r["family_id"])
        for s in fields(r):
            if hit := index.hits(s):
                raise ValueError((r["family_id"], s, hit))


def write_pack(name, splits, directory=OUT):
    ref, ledger = references()
    hold = Index()
    hold.add_rows(splits["eval"])
    check_rows(splits["train"], hold)
    peer = Index()
    other = next(p for p in PACKS if p != name)
    for prefix in ("", "eval_"):
        path = OUT/f"{prefix}{other}.jsonl"
        if path.exists():
            peer.add_rows(map(json.loads, path.read_bytes().splitlines()))
    directory.mkdir(parents=True, exist_ok=True)
    manifest = {"source": name, "tokenizer_sha256": file_sha256(TOKENIZER), "references": ledger,
                "isolation": "Compare individual turns, complete chats and same-role turns. "
                "Exact and word windows use NFC case-folded word runs. Token windows use raw BPE IDs. "
                "The VIVID three-word index covers questions and all choices. Check family IDs "
                "against references, held-out rows and available sibling-pack files.",
                "splits": {}, "hits": dict.fromkeys(("exact", "word8", "token8", "vivid3", "family_id"), 0)}
    with TemporaryDirectory(dir=directory) as tmp:
        stage = Path(tmp)
        for split, rows in splits.items():
            for r in rows:
                style(r)
            check_rows(rows, ref)
            check_rows(rows, peer)
            path = stage/(("" if split == "train" else "eval_") + name + ".jsonl")
            path.write_bytes(b"".join((json.dumps(r, ensure_ascii=False) + "\n").encode() for r in rows))
            manifest["splits"][split] = dict(rows=len(rows), families=len({r["family_id"] for r in rows}),
                assistant_turns=sum(len(r["messages"])//2 for r in rows),
                pillars=dict(sorted(Counter(r["pillar"] for r in rows).items())), sha256=file_sha256(path))
            if name == "vn_creative_craft_v3":
                manifest["splits"][split]["poems_by_lines"] = dict(sorted(Counter(
                    len(r["messages"][1]["content"].splitlines()) for r in rows if r["pillar"] == "poem").items()))
        manifest_path = stage/f"{name}.manifest.json"
        manifest_path.write_bytes((json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode())
        for p in sorted(stage.glob("*.jsonl")):
            p.replace(directory/p.name)
        manifest_path.replace(directory/manifest_path.name)
    return manifest
