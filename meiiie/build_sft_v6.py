"""Build the passage-disjoint SFT v6 curriculum from the local verified snapshots."""

from __future__ import annotations

from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import random
import re
from tempfile import TemporaryDirectory
import unicodedata

from tokenizers import Tokenizer

from meiiie.build_sft_data import IDENTITY_EVAL_PROMPTS, IDENTITY_TRAIN_DIALOGUES, _norm_overlap_key, overlaps_eval
from meiiie.build_sft_v5 import VIQUAD_PROMPTS
from meiiie import build_vivid_bench as vivid
from meiiie.chat_format import encode_multiturn_sft
from meiiie.eval_vn import vietnamese_ai_slop_hits
from meiiie.vn_pragmatics_v5 import VN_PRAGMATICS_EPISODES


ASSETS = Path(__file__).resolve().parents[1] / "assets"
TOKENIZER = ASSETS / "tokenizers/vn-bpe-32768-v2/tokenizer.json"
SEED = 20261202
MAX_LEN = 768
SPLITS = ("train", "eval")
ASTRA_COUNTS = {
    "math_logic_vn_v1": {"train": 1600, "eval": 120},
    "vn_wiki_fact_qa_v1": {"train": 1000, "eval": 100},
    "vn_geo_2025_2026_v1": {"train": 463, "eval": 40},
    "vn_science_multihop_v1": {"train": 1000, "eval": 100},
    "vn_literature_idioms_v1": {"train": 1000, "eval": 100},
    "vn_multiturn_constraints_v1": {"train": 900, "eval": 80},
    "vn_natural_dialogue_v1": {"train": 600, "eval": 60},
}
NEW_PACKS = {
    "vn_curated_gems_v1": {"train": 16, "eval": 2},
    "vn_deep_reasoning_v1": {"train": 800, "eval": 80},
    "vn_core_concepts_v1": {"train": 800, "eval": 80},
    "vn_practical_writing_v1": {"train": 600, "eval": 60},
    "vn_multiturn_grounding_v1": {"train": 500, "eval": 50},
    "vn_literary_craft_v2": {"train": 500, "eval": 50},
    "vn_history_culture_law_v1": {"train": 500, "eval": 50},
    "vn_everyday_wisdom_v1": {"train": 500, "eval": 50},
    "vn_code_tools_v1": {"train": 500, "eval": 50},
    "vn_public_books_sft_v1": {"train": 400, "eval": 40},
    "vn_step_math_v2": {"train": 1200, "eval": 120},
    "vn_creative_craft_v3": {"train": 600, "eval": 60},
}
# Numeric citations are common in source passages. Quarantine other bracketed
# fields conservatively rather than training on form slots or editorial notes.
PLACEHOLDER = re.compile(
    r"\[(?!\d+\])[^\]\n]*\]|\{[^{}\n]*\}|<[^<>\n]+>|_{3,}|\ufffd|"
    r"\b(?:todo|tbd|xxx|lorem ipsum|placeholder)\b", re.I,
)
LEGACY_5CD_BAD_RE = re.compile(
    r"người mẫu ngôn ngữ|mô hình ngôn ngữ|trí tuệ nhân tạo|là một ai\b|là một mô hình|"
    r"tôi không có (?:sở thích|cảm xúc|khả năng)|từ có vần|vần điệu với|đảo chữ|\banagram\b|\bpalindrome\b|"
    r"từ đồng âm|họ xanh để|từ in đậm|vâng tất nhiên|chắc chắn!\s*đây là|chắc chắn rồi",
    re.I,
)
LEGACY_HOANGHAI_BAD_RE = re.compile(
    r"người mẫu ngôn ngữ|mô hình ngôn ngữ|là một ai\b|là một mô hình|hypermamba|\[[^\]]{2,40}\]",
    re.I,
)
ASSISTANT_CANNED_OPEN_RE = re.compile(
    r"^\s*(?:chắc chắn rồi|chắc chắn!|vâng,?\s*tất nhiên|dĩ nhiên rồi)\b",
    re.I,
)
VIQUAD_TRAIN_CAPS = {"viquad2_reading": 1800, "viquad2_unanswerable": 600}
FROZEN = {
    "benchmarks/vmlu_valid.jsonl": 744,
    "benchmarks/harness_heldout_v2.jsonl": 25,
    "benchmarks/multiturn_eval_v1.jsonl": 17,
    "eval_prompts/vn_eval_v1.jsonl": 24,
    "benchmarks/blind_ab_100_v1.jsonl": 140,
    "benchmarks/vivid_idioms_eval_v1.jsonl": 200,
}

FROZEN_SHA256 = {
    "assets/benchmarks/vmlu_valid.jsonl": "02082d081e8e57b5a1c4c91b11e3caefea2f0f92937d649f5cc61b065bae5e8c",
    "assets/benchmarks/harness_heldout_v2.jsonl": "104bc57f66c7e2a162fcede4e3175bb6ef6b4f25a5f85334a3094e544d02f2a0",
    "assets/benchmarks/multiturn_eval_v1.jsonl": "85f2484a39cf04a0a0ac513e00ad3791bb2ffe80126025dd3e29136dcfdacba1",
    "assets/eval_prompts/vn_eval_v1.jsonl": "ed76999929901a9ddbf43e023a0d50486c17d22055bffcd7dd0058f494d5d466",
    "assets/benchmarks/blind_ab_100_v1.jsonl": "6911ac7fb26e25ca2bf31c59be6c4baa7bb41659f3602d2bd273e13b95bc97e7",
    "assets/benchmarks/vivid_idioms_eval_v1.jsonl": "d78b6583ff1d1af2762742363bdcf5adb23110964f6d2d5f2dbe6ab4473ae876",
    "IDENTITY_EVAL_PROMPTS": "ad98a2498a6e1fa8f89fec963ad22f255ed9860753beb659eea12d6c0caa2b4e"
}


def read_rows(path):
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def frozen_suite():
    prompts = list(IDENTITY_EVAL_PROMPTS)
    identity_bytes = json.dumps(prompts, ensure_ascii=False).encode()
    assert hashlib.sha256(identity_bytes).hexdigest() == FROZEN_SHA256["IDENTITY_EVAL_PROMPTS"]
    assert len(prompts) == 8
    counts = {"IDENTITY_EVAL_PROMPTS": len(prompts)}
    for name, expected in FROZEN.items():
        suite = []
        raw = (ASSETS / name).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == FROZEN_SHA256["assets/" + name], name
        for row in map(json.loads, raw.splitlines()):
            turns = row.get("turns", [row.get("question") or row.get("prompt")])
            assert isinstance(turns, list) and turns and all(isinstance(t, str) and t.strip() for t in turns), name
            suite.extend(turns)
        assert len(suite) == expected, f"Incomplete frozen suite {name}: {len(suite)} prompts"
        counts[Path(name).name] = len(suite)
        prompts.extend(suite)
    prompts = [unicodedata.normalize("NFC", p) for p in prompts]
    return prompts, counts


def frozen_checker(*, include_vivid_cores=False):
    prompts, counts = frozen_suite()
    if include_vivid_cores:
        for row in read_rows(ASSETS / "benchmarks/vivid_idioms_eval_v1.jsonl"):
            prompts.append(row["question"].removeprefix(vivid.STEM))
            prompts.extend(choice[3:] for choice in row["choices"])
    keys = {_norm_overlap_key(p) for p in prompts}

    @lru_cache(maxsize=65536)
    def hit(text):
        text = unicodedata.normalize("NFC", text)
        return _norm_overlap_key(text) in keys or overlaps_eval(text, prompts)

    return hit, counts


def audit_vivid(stage):
    raw = (ASSETS / "benchmarks/vivid_idioms_eval_v1.jsonl").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == vivid.FROZEN_SHA256
    clues, choices = [], []
    for line in raw.splitlines():
        row = json.loads(line)
        assert row["question"].startswith(vivid.STEM)
        clues.append(row["question"][len(vivid.STEM):])
        assert [c[:3] for c in row["choices"]] == ["A. ", "B. ", "C. ", "D. "]
        choices.extend(c[3:] for c in row["choices"])
    assert len(clues) == 200 and len(choices) == len(set(choices)) == 800
    hits, scanned = vivid.sft_overlap(clues + choices, [stage])
    assert not hits, sorted(hits)
    return {"clues": len(clues), "choices": len(choices), "phrase_hits": len(hits),
            "rows_scanned": {Path(name).name: count for name, count in scanned.items()}}


def viquad_fields(row):
    """Recover the entire original context and question from either v5 template."""
    prompt = row["messages"][0]["content"]
    for template in VIQUAD_PROMPTS:
        prefix, suffix = template.split("{ctx}")
        if prompt.startswith(prefix):
            passage, sep, question = prompt[len(prefix):].rpartition(suffix.removesuffix("{q}"))
            if sep and passage.strip() and question.strip():
                return passage, question
    raise ValueError(f"Unrecognized ViQuAD prompt in {row['family_id']}")


def passage_hash(passage):
    key = " ".join(unicodedata.normalize("NFKC", passage).casefold().split())
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def frozen_overlap(row, hit):
    texts = [m["content"] for m in row["messages"]]
    if row["source"].startswith("viquad2_") and any(hit(t) for t in viquad_fields(row)):
        return True
    return any(hit(text) for text in texts) or hit(" ".join(texts))


def legacy_quality_reject(row):
    source = row["source"]
    full = " ".join(m["content"] for m in row["messages"])
    assistants = [m["content"] for m in row["messages"] if m["role"] == "assistant"]
    if source == "5cd_multiturn_clean" and (
        LEGACY_5CD_BAD_RE.search(full) or any(ASSISTANT_CANNED_OPEN_RE.search(a) for a in assistants)
    ):
        return "5cd_translation_or_ai_slop"
    if source == "hoanghai_vn_chat" and (
        LEGACY_HOANGHAI_BAD_RE.search(full) or any(ASSISTANT_CANNED_OPEN_RE.search(a) for a in assistants)
    ):
        return "hoanghai_placeholder_or_ai_slop"
    if source == "viquad2_reading":
        ans = row["messages"][1]["content"].strip()
        if ans.isascii() or len(ans.split()) < 4:
            return "viquad2_short_or_ascii_fragment"
    return None


def collect_rows(hit):
    rows = {split: [] for split in SPLITS}
    excluded = Counter()
    purged = Counter()
    input_hashes = {}
    v5 = ASSETS / "sft_v5"
    baseline = json.loads((v5 / "manifest.json").read_text(encoding="utf-8"))
    viquad_train_buckets = {k: [] for k in VIQUAD_TRAIN_CAPS}
    for old_split in SPLITS:
        legacy = read_rows(v5 / f"{old_split}_sft.jsonl")
        assert Counter(r["source"] for r in legacy) == baseline[f"{old_split}_sources"]
        for row in legacy:
            source = row["source"]
            if source in {"curated_identity", "native_multiturn_state"}:
                continue  # Rebuild both below from the original unweighted dialogues.
            split = old_split
            if source.startswith("viquad2_"):
                digest = passage_hash(viquad_fields(row)[0])
                row["passage_sha256"] = digest
                split = "eval" if int(digest[:8], 16) % 20 == 0 else "train"
            if frozen_overlap(row, hit):
                excluded[source] += 1
                continue
            bad = legacy_quality_reject(row)
            if bad and split == "train":
                purged[bad] += 1
                continue
            if bad and source in {"5cd_multiturn_clean", "hoanghai_vn_chat"}:
                purged[f"eval_{bad}"] += 1
                continue
            if any(PLACEHOLDER.search(m["content"]) for m in row["messages"]):
                purged[f"{split}_{source}_placeholder_or_bracketed_text"] += 1
                continue
            if any(vietnamese_ai_slop_hits(m["content"]) for m in row["messages"]):
                purged[f"{split}_{source}_slop_pattern"] += 1
                continue
            if split == "train" and source in viquad_train_buckets:
                viquad_train_buckets[source].append(row)
                continue
            rows[split].append(row)

    for source, cap in VIQUAD_TRAIN_CAPS.items():
        pool = sorted(
            viquad_train_buckets[source],
            key=lambda r: (
                -len(r["messages"][1]["content"].split()),
                hashlib.sha256(r["family_id"].encode("utf-8")).hexdigest(),
            ),
        )
        rows["train"].extend(pool[:cap])
        if len(pool) > cap:
            purged[f"{source}_capped"] += len(pool) - cap

    for i, (user, assistant) in enumerate(IDENTITY_TRAIN_DIALOGUES):
        row = {"source": "curated_identity", "family_id": f"identity_{i:03d}", "domain_tag": "<|hoithoai|>",
               "messages": [{"role": "user", "content": user.strip()},
                            {"role": "assistant", "content": assistant.strip()}]}
        rows["train"].extend([row] * 2)
    for ep in VN_PRAGMATICS_EPISODES:
        if ep["bucket"] == "multiturn_state":
            family = ep["family_id"]
            h = hashlib.sha256(family.encode("utf-8")).hexdigest()
            split = "eval" if int(h[:8], 16) % 20 == 0 else "train"
            row = {"source": "native_multiturn_state", "family_id": family,
                   "domain_tag": "<|hoithoai|>", "messages": ep["messages"]}
            rows[split].extend([row] * (10 if split == "train" else 1))

    for source, expected in (ASTRA_COUNTS | NEW_PACKS).items():
        for split in SPLITS:
            prefix = "eval_" if split == "eval" else ""
            path = ASSETS / "astra_curriculum" / f"{prefix}{source}.jsonl"
            raw = path.read_bytes()
            input_hashes[path.name] = hashlib.sha256(raw).hexdigest()
            batch = list(map(json.loads, raw.splitlines()))
            assert len(batch) == expected[split], (source, split, len(batch))
            for row in batch:
                assert row.get("split", split) == split
                row["original_source"] = row["source"]
                row["source"] = source
                if not row.get("domain_tag"):
                    row["domain_tag"] = "<|vanhoc|>" if "wikisource" in str(row.get("dump_source", "")) else "<|hoithoai|>"
                    row["_added_domain_tag"] = True
            rows[split].extend(batch)
    random.Random(SEED).shuffle(rows["train"])
    return rows, dict(sorted(excluded.items())), dict(sorted(purged.items())), input_hashes


def prompt_key(text):
    return _norm_overlap_key(unicodedata.normalize("NFC", text))


def apply_review_edits(rows):
    edits = {(r["source"], r["family_id"]): r for r in
             json.loads(Path(__file__).with_name("sft_v63_review_edits.json").read_bytes())}
    applied = Counter()
    for row in rows["train"]:
        edit = edits.get((row["source"], row["family_id"]))
        if edit is None:
            continue
        messages = row["messages"]
        assert hashlib.sha256(json.dumps(messages, ensure_ascii=False).encode()).hexdigest() == edit["original_messages_sha256"]
        for i, content in edit["replacements"].items():
            messages[int(i)]["content"] = content
        applied[row["family_id"]] += 1
    assert set(applied) == {family for _, family in edits}
    return dict(applied)


def remove_legacy_prompt_overlap(rows):
    held = {prompt_key(m["content"]) for r in rows["eval"] for m in r["messages"][::2]}
    kept, trimmed, removed, turns = [], Counter(), Counter(), Counter()
    for row in rows["train"]:
        messages = row["messages"]
        collision = next((i for i in range(0, len(messages), 2)
                          if prompt_key(messages[i]["content"]) in held), None)
        if collision is not None:
            source = row["source"]
            assert source not in NEW_PACKS, ("new pack prompt overlap", row["family_id"])
            turns[source] += (len(messages) - collision) // 2
            if collision == 0:
                removed[source] += 1
                continue
            # A suffix may depend on the removed turn. Keep only the complete prefix.
            row = {**row, "messages": messages[:collision]}
            row.pop("verification", None)  # The upstream contract describes the full dialogue.
            trimmed[source] += 1
        kept.append(row)
    rows["train"] = kept
    return {"rows_trimmed": dict(trimmed), "rows_removed": dict(removed),
            "user_assistant_pairs_removed": dict(turns)}


def audit_split(batch, hit, tokenizer):
    tokens, counts = Counter(), Counter()
    digests = defaultdict(hashlib.sha256)
    domains = Counter()
    lengths = []
    slop = assistant_slop = overlaps = dropped = placeholders = 0
    for row in batch:
        source, messages = row["source"], row["messages"]
        counts[source] += 1
        digests[source].update((json.dumps(row, ensure_ascii=False) + "\n").encode())
        tag = row["domain_tag"]
        assert tag in {"<|hoithoai|>", "<|vanhoc|>", "<|tho|>", "<|kienthuc|>"}
        assert tokenizer.token_to_id(tag) is not None
        domains[tag] += 1
        assert messages and [m["role"] for m in messages] == ["user", "assistant"] * (len(messages) // 2)
        assert all(m["content"].strip() for m in messages), row["family_id"]
        overlaps += frozen_overlap(row, hit)
        for m in messages:
            hits = vietnamese_ai_slop_hits(m["content"])
            if m["role"] == "assistant" or source != "vn_public_books_sft_v1":
                slop += hits
            assistant_slop += hits if m["role"] == "assistant" else 0
            prose = re.sub(r"```.*?```|`[^`\n]+`", "", m["content"], flags=re.S) if source == "vn_code_tools_v1" else m["content"]
            placeholders += bool(PLACEHOLDER.search(prose))
        encoded = encode_multiturn_sft(tokenizer, messages, max_len=MAX_LEN,
                                       domain_tag=row["domain_tag"], require_complete_end=True)
        if encoded is None:
            dropped += 1
        else:
            tokens[source] += sum(encoded[1])
            lengths.append(len(encoded[0]))
    assert not any((overlaps, slop, dropped, placeholders)), (overlaps, slop, dropped, placeholders)
    total = sum(tokens.values())
    return {
        "rows": len(batch), "unique_families": len({r["family_id"] for r in batch}),
        "frozen_overlap_rows": overlaps, "assistant_ai_slop_hits": assistant_slop,
        "vietnamese_ai_slop_hits": slop, "placeholder_hits": placeholders, "dropped_rows": dropped,
        "encoded_tokens": sum(lengths), "avg_encoded_tokens": sum(lengths) / len(batch),
        "max_encoded_tokens": max(lengths), "domain_tags": dict(domains),
        "supervised_tokens": total,
        "sources": {s: {"rows": counts[s], "supervised_tokens": tokens[s], "sha256": digests[s].hexdigest(),
                        "supervised_token_share_pct": 100 * tokens[s] / total} for s in sorted(counts)},
    }


def audit_isolation(rows):
    families, conversations, passages = {}, {}, {}
    prompts = {}
    for split, batch in rows.items():
        families[split] = {r["family_id"] for r in batch}
        prompts[split] = {prompt_key(m["content"]) for r in batch for m in r["messages"][::2]}
        conversations[split] = {tuple(prompt_key(m["content"])
                                      for m in r["messages"]) for r in batch}
        passages[split] = set()
        for row in batch:
            if row["source"].startswith("viquad2_"):
                digest = passage_hash(viquad_fields(row)[0])
                assert digest == row["passage_sha256"]
                assert (int(digest[:8], 16) % 20 == 0) == (split == "eval")
                passages[split].add(digest)
    audit = {
        "normalized_user_prompt_overlap": len(prompts["train"] & prompts["eval"]),
        "family_overlap": len(families["train"] & families["eval"]),
        "normalized_conversation_overlap": len(conversations["train"] & conversations["eval"]),
        "viquad_passage_overlap": len(passages["train"] & passages["eval"]),
    }
    assert not any(audit.values()), audit
    return {**audit, "viquad_unique_passages": {s: len(passages[s]) for s in SPLITS}}


def build_sft_v6():
    if not __debug__:
        raise RuntimeError("Run without -O to enable all dataset assertions")
    target = ASSETS / "sft_v6"
    hit, suites = frozen_checker(include_vivid_cores=True)
    rows, excluded, purged, input_hashes = collect_rows(hit)
    review_edits = apply_review_edits(rows)
    prompt_cleanup = remove_legacy_prompt_overlap(rows)
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    # Audit serialized output before publishing it.
    with TemporaryDirectory(dir=ASSETS) as tmp:
        stage = Path(tmp)
        hashes = {}
        for split in SPLITS:
            path = stage / f"{split}_sft.jsonl"
            with path.open("w", encoding="utf-8", newline="\n") as file:
                for row in rows[split]:
                    file.write(json.dumps(row, ensure_ascii=False) + "\n")
            rows[split] = read_rows(path)
            hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        isolation = audit_isolation(rows)
        vivid_audit = audit_vivid(stage)
        stats = {split: audit_split(rows[split], hit, tokenizer) for split in SPLITS}
        identity = Counter(r["family_id"] for r in rows["train"] if r["source"] == "curated_identity")
        assert len(identity) == len(IDENTITY_TRAIN_DIALOGUES) and set(identity.values()) == {2}
        assert sum(identity.values()) <= 80 and "curated_identity" not in stats["eval"]["sources"]
        state = Counter(r["family_id"] for r in rows["train"] if r["source"] == "native_multiturn_state")
        assert set(state.values()) == {10} and sum(state.values()) >= 130
        manifest = {
            "version": "sft_v6.5", "seed": SEED, "tokenizer": TOKENIZER.relative_to(ASSETS).as_posix(),
            "tokenizer_sha256": hashlib.sha256(TOKENIZER.read_bytes()).hexdigest(),
            "source_sha256_scope": "UTF-8 master JSONL lines for that source in split order, including LF.",
            "max_len": MAX_LEN, "require_complete_end": True,
            "frozen_prompt_counts": suites, "v5_rows_excluded_for_frozen_overlap": excluded,
            "v5_rows_purged_for_quality": purged,
            "legacy_prompt_cleanup": prompt_cleanup, "vivid_audit": vivid_audit,
            "reviewed_legacy_rows_updated": review_edits,
            "frozen_sha256": FROZEN_SHA256, "astra_input_sha256": input_hashes,
            "isolation": isolation, **stats, "sha256": hashes,
        }
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
        if target.exists():
            for name in (*hashes, "manifest.json"):
                (stage / name).replace(target / name)
        else:
            stage.rename(target)
    return manifest


if __name__ == "__main__":
    print(json.dumps(build_sft_v6(), indent=2))
