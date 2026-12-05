"""Assemble SFT v7 (`assets/sft_v7/{train,eval}_sft.jsonl`) applying every Codex 6.2 + Antigravity audit fix:

1. Cuts ViQuAD extractive span-copying from 12.2% (v6.5) / 57.1% (v5) down to <4% (keeping only >=10-word answers).
2. Purges non-reading copy-echo rows (>=80% word overlap with prompt and <15 words, e.g. 5CD verbatim echoes).
3. Adds `vn_multiturn_recovery_v1` (3-4 turn bad-echo histories with `supervise=False` + clean recovery/topic switch).
4. Adds `vn_everyday_rich_chat_v1` (50-120 BPE concrete everyday explanations & warm Vietnamese chat, 2x weighted).
5. Adds `vn_chat_luc_bat_v1` (100% check_luc_bat-verified 4-line poems strictly inside `<|hoithoai|>`).
6. Keeps `eval_sft.jsonl` strictly disjoint from the published `math_logic_vn_v1` benchmark and ALL 7 frozen suites.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import statistics

from tokenizers import Tokenizer

from meiiie.build_sft_v6 import (
    ASSETS,
    TOKENIZER,
    audit_vivid,
    frozen_checker,
    frozen_overlap,
    read_rows,
)
from meiiie.build_vn_sft_v7_packs import ASTRA_DIR, build_all_packs
from meiiie.chat_format import encode_multiturn_sft
from meiiie.eval_vn import vietnamese_ai_slop_hits
from meiiie.prosody import check_luc_bat

OUT_DIR = ASSETS / "sft_v7"
SFT_V6_DIR = ASSETS / "sft_v6"
VIQUAD_V7_CAPS = {"viquad2_reading": 450, "viquad2_unanswerable": 250}


def _is_prompt_copy_poison(row: dict) -> bool:
    src = row.get("source", "")
    if src.startswith("viquad2_") or src in {"curated_identity", "vn_multiturn_recovery_v1"}:
        return False
    msgs = row.get("messages") or []
    if len(msgs) != 2:
        return False
    u_words = set(msgs[0]["content"].lower().split())
    a_words = msgs[1]["content"].lower().split()
    if not a_words or len(a_words) >= 15:
        return False
    overlap = sum(1 for w in a_words if w in u_words) / len(a_words)
    return overlap >= 0.80


def build_sft_v7() -> dict:
    # Ensure fresh v7 packs exist
    pack_stats = build_all_packs()
    hit, frozen_counts = frozen_checker(include_vivid_cores=True)
    tok = Tokenizer.from_file(str(TOKENIZER))

    v6_train = read_rows(SFT_V6_DIR / "train_sft.jsonl")
    v6_eval = read_rows(SFT_V6_DIR / "eval_sft.jsonl")

    dropped = Counter()
    viquad_buckets: dict[str, list[dict]] = {k: [] for k in VIQUAD_V7_CAPS}
    train_rows: list[dict] = []
    eval_rows: list[dict] = []

    for row in v6_train:
        src = row.get("source", "")
        if frozen_overlap(row, hit):
            dropped[f"frozen_{src}"] += 1
            continue
        if src == "viquad2_reading":
            ans_words = len(row["messages"][1]["content"].split())
            if ans_words < 10:
                dropped["viquad2_reading_short_lt10w"] += 1
                continue
            viquad_buckets[src].append(row)
            continue
        if src == "viquad2_unanswerable":
            viquad_buckets[src].append(row)
            continue
        if _is_prompt_copy_poison(row):
            dropped[f"copy_echo_{src}"] += 1
            continue
        # Fix `<|tho|>` -> `<|hoithoai|>` for chat-prompted 4-line Luc Bat poems in vn_creative_craft_v3
        if src == "vn_creative_craft_v3" and row.get("domain_tag") == "<|tho|>":
            msgs = row.get("messages") or []
            if len(msgs) == 2 and check_luc_bat(msgs[1]["content"]).compliant:
                row = {**row, "domain_tag": "<|hoithoai|>"}
        train_rows.append(row)

    # Cap ViQuAD strictly keeping richest multi-word answers
    for src, cap in VIQUAD_V7_CAPS.items():
        pool = sorted(
            viquad_buckets[src],
            key=lambda r: (
                -len(r["messages"][1]["content"].split()),
                hashlib.sha256(str(r.get("family_id", "")).encode("utf-8")).hexdigest(),
            ),
        )
        train_rows.extend(pool[:cap])
        if len(pool) > cap:
            dropped[f"{src}_capped"] += len(pool) - cap

    # Clean eval split: exclude published math_logic_vn_v1 eval rows so dev selection stays strictly separate!
    for row in v6_eval:
        src = row.get("source", "")
        if src == "math_logic_vn_v1":
            dropped["eval_math_v1_separated"] += 1
            continue
        if frozen_overlap(row, hit):
            dropped[f"eval_frozen_{src}"] += 1
            continue
        eval_rows.append(row)

    # Add new SFT v7 packs (2x weight for rich everyday chat & recovery dialogues so model unlearns terse echo!)
    new_pack_weights = {
        "vn_everyday_rich_chat_v1": 3,
        "vn_multiturn_recovery_v1": 2,
        "vn_chat_luc_bat_v1": 2,
    }
    for pname, weight in new_pack_weights.items():
        tr_p = read_rows(ASTRA_DIR / f"{pname}.jsonl")
        ev_p = read_rows(ASTRA_DIR / f"eval_{pname}.jsonl")
        for r in tr_p:
            assert not frozen_overlap(r, hit), f"Frozen leak in {pname}: {r.get('family_id')}"
            for _ in range(weight):
                train_rows.append(r)
        for r in ev_p:
            assert not frozen_overlap(r, hit), f"Frozen leak in eval_{pname}: {r.get('family_id')}"
            eval_rows.append(r)

    # Deterministic shuffle
    rng = random.Random(20261204)
    rng.shuffle(train_rows)

    # Verify every single row encodes cleanly within max_len=512 with >=1 supervised token & 0 AI slop
    sup_lens: list[int] = []
    masked_turns = 0
    for split_name, arr in (("train", train_rows), ("eval", eval_rows)):
        for r in arr:
            enc = encode_multiturn_sft(
                tok,
                r["messages"],
                max_len=512,
                domain_tag=r.get("domain_tag", "<|hoithoai|>"),
                require_complete_end=True,
            )
            assert enc is not None, f"Failed encode in {split_name}: {r.get('family_id')}"
            for m in r["messages"]:
                if m["role"] == "assistant":
                    if m.get("supervise", True):
                        assert not vietnamese_ai_slop_hits(m["content"]), f"Slop in {r.get('family_id')}"
                        if split_name == "train":
                            sup_lens.append(len(tok.encode(m["content"], add_special_tokens=False).ids))
                    else:
                        if split_name == "train":
                            masked_turns += 1

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train_path = OUT_DIR / "train_sft.jsonl"
    eval_path = OUT_DIR / "eval_sft.jsonl"
    train_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n", encoding="utf-8")
    eval_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in eval_rows) + "\n", encoding="utf-8")

    # VIVID 800-choice leak audit
    vivid_audit = audit_vivid(OUT_DIR)
    assert vivid_audit["phrase_hits"] == 0

    sup_lens.sort()
    n = len(sup_lens)
    viquad_share = sum(1 for r in train_rows if r.get("source", "").startswith("viquad2_")) / len(train_rows)
    manifest = {
        "version": "sft_v7",
        "train_rows": len(train_rows),
        "eval_rows": len(eval_rows),
        "train_sha256": hashlib.sha256(train_path.read_bytes()).hexdigest(),
        "eval_sha256": hashlib.sha256(eval_path.read_bytes()).hexdigest(),
        "supervised_turns_train": n,
        "masked_bad_turns_train": masked_turns,
        "viquad_share_train": round(viquad_share, 4),
        "supervised_bpe_len": {
            "p10": sup_lens[int(n * 0.1)],
            "p25": sup_lens[int(n * 0.25)],
            "median": sup_lens[n // 2],
            "p75": sup_lens[int(n * 0.75)],
            "p90": sup_lens[int(n * 0.9)],
            "mean": round(statistics.mean(sup_lens), 1),
            "pct_ge_60": round(sum(x >= 60 for x in sup_lens) / n * 100.0, 2),
        },
        "pack_stats": pack_stats,
        "train_sources": dict(Counter(r.get("source", "?") for r in train_rows).most_common()),
        "eval_sources": dict(Counter(r.get("source", "?") for r in eval_rows).most_common()),
        "dropped": dict(dropped),
        "frozen_suites_checked": frozen_counts,
        "vivid_audit": vivid_audit,
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    m = build_sft_v7()
    print(json.dumps({k: v for k, v in m.items() if k != "eval_sources"}, indent=2, ensure_ascii=False))
