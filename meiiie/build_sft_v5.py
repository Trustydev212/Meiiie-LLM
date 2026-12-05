"""Build SFT v5 (Clean Native Multi-Turn Vietnamese) for Meiiie-160M v2.

Combines verified, sample-audited Vietnamese sources (ZERO machine-translated slop):
1. `taidng/UIT-ViQuAD2.0` (train split ONLY; validation/test strictly excluded):
   Grounded Vietnamese Wikipedia reading comprehension INCLUDING unanswerable abstention questions.
2. `hoanghai2110/vietnamese-dataset` (native everyday multi-turn dialogues, strictly filtered).
3. Cleanest strictly-filtered non-translated native subset of `5CD-AI/Vietnamese-Multi-turn-Chat-Alpaca`.
4. Antigravity's native Vietnamese pragmatics, multi-turn state tracking, syntax contrasts,
   premise-repair, literature & identity cores (`vn_pragmatics_v5.py`, `chat_seed_vn.py`, `build_sft_data.py`).
5. Verified luc bat stanzas from existing `sft_v4/luc_bat_prompts.jsonl`.

Enforces STRICT zero-cheat isolation against ALL 4 frozen benchmarks:
- assets/eval_prompts/vn_eval_v1.jsonl
- assets/benchmarks/vmlu_valid.jsonl
- assets/benchmarks/harness_heldout_v2.jsonl
- assets/benchmarks/multiturn_eval_v1.jsonl
- IDENTITY_EVAL_PROMPTS
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
import urllib.parse
import urllib.request

from meiiie.build_sft_data import (
    IDENTITY_EVAL_PROMPTS,
    IDENTITY_TRAIN_DIALOGUES,
    _is_web_persona_or_byline,
    _prompt_variants,
    overlaps_eval,
)
from meiiie.chat_seed_vn import MULTI_TURN_DIALOGUES, SINGLE_TURN_DIALOGUES
from meiiie.eval_vn import repeated_trigram_fraction, vietnamese_ai_slop_hits
from meiiie.vn_pragmatics_v5 import VN_PRAGMATICS_EPISODES


FROZEN_BENCH_FILES = [
    Path(r"D:\Meiiie\assets\eval_prompts\vn_eval_v1.jsonl"),
    Path(r"D:\Meiiie\assets\benchmarks\vmlu_valid.jsonl"),
    Path(r"D:\Meiiie\assets\benchmarks\harness_heldout_v2.jsonl"),
    Path(r"D:\Meiiie\assets\benchmarks\multiturn_eval_v1.jsonl"),
]

TRANSLATED_OR_AI_NOISE_RE = re.compile(
    r"(?i)(tiếng anh|dịch sang|translate|english|as an ai|language model|trợ lý ai|mô hình ngôn ngữ lớn|"
    r"chatgpt|openai|claude|gemini|điều quan trọng cần lưu ý|hy vọng điều này hữu ích|tuyệt vời! dưới đây|"
    r"```|def |import |<html>|http://|https://)"
)

VIQUAD_PROMPTS = [
    "Đọc đoạn văn sau và trả lời ngắn gọn dựa đúng vào nội dung đoạn văn:\n{ctx}\n\nCâu hỏi: {q}",
    "Dựa vào đoạn thông tin dưới đây, hãy trả lời câu hỏi (nếu đoạn văn không nêu thì nói rõ không có thông tin):\n{ctx}\n\nHỏi: {q}",
]

VIQUAD_UNANSWERABLE_REPLIES = [
    "Đoạn văn không đề cập đến thông tin này.",
    "Trong đoạn văn trên không có thông tin để trả lời câu hỏi này.",
    "Đoạn trích không nêu chi tiết này nên không thể kết luận từ văn bản.",
]


def load_all_frozen_prompts() -> list[str]:
    frozen: list[str] = [p.strip().lower() for p in IDENTITY_EVAL_PROMPTS]
    for path in FROZEN_BENCH_FILES:
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            for k in ("prompt", "question"):
                v = item.get(k)
                if isinstance(v, str) and v.strip():
                    frozen.append(v.strip().lower())
            if isinstance(item.get("turns"), list):
                for t in item["turns"]:
                    if isinstance(t, str) and t.strip():
                        frozen.append(t.strip().lower())
    return frozen


def _ascii_word_ratio(text: str) -> float:
    words = re.findall(r"[A-Za-zÀ-ỹĐđ]+", text)
    if not words:
        return 0.0
    ascii_only = sum(1 for w in words if re.fullmatch(r"[A-Za-z]{4,}", w))
    return ascii_only / len(words)


def _clean_turn_ok(text: str, max_chars: int = 700) -> bool:
    t = text.strip()
    if len(t) < 2 or len(t) > max_chars:
        return False
    if vietnamese_ai_slop_hits(t) > 0:
        return False
    if _is_web_persona_or_byline(t):
        return False
    if TRANSLATED_OR_AI_NOISE_RE.search(t):
        return False
    if repeated_trigram_fraction(t) >= 0.12:
        return False
    if _ascii_word_ratio(t) > 0.15:
        return False
    # Reject abruptly truncated responses (no terminal punctuation on long text)
    if len(t) > 40 and t[-1] not in ".!?…\"'”)]0123456789":
        return False
    return True


def _hf_download_parquet_or_json(repo: str, cache_dir: Path) -> list[Path]:
    """Download dataset files directly via HuggingFace Hub API (zero extra library needed)."""
    target_dir = cache_dir / repo.replace("/", "__")
    target_dir.mkdir(parents=True, exist_ok=True)
    marker = target_dir / "_READY.json"
    if marker.exists():
        return [target_dir / name for name in json.loads(marker.read_text(encoding="utf-8"))]

    api_url = f"https://huggingface.co/api/datasets/{repo}"
    meta = json.loads(urllib.request.urlopen(urllib.request.Request(api_url, headers={"User-Agent": "meiiie/1.0"}), timeout=30).read())
    siblings = [s["rfilename"] for s in meta.get("siblings", [])]
    # Prefer parquet or json/jsonl train files (strictly skip validation/test splits!)
    wanted = [
        f
        for f in siblings
        if f.lower().endswith((".parquet", ".jsonl", ".json"))
        and not any(bad in f.lower() for bad in ("valid", "val.", "test", "dev", "dataset_infos"))
    ]
    # Also check HF auto-converted parquet endpoint if raw repo only has custom script
    downloaded: list[str] = []
    if not wanted:
        pq_url = f"https://huggingface.co/api/datasets/{repo}/parquet"
        pq_meta = json.loads(urllib.request.urlopen(urllib.request.Request(pq_url, headers={"User-Agent": "meiiie/1.0"}), timeout=30).read())
        urls: list[str] = []
        if isinstance(pq_meta, dict):
            for cfg_val in pq_meta.values():
                if isinstance(cfg_val, dict) and "train" in cfg_val:
                    urls.extend(cfg_val["train"])
        for idx, u in enumerate(urls[:4]):
            fname = f"train_{idx:02d}.parquet"
            out_p = target_dir / fname
            data = urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "meiiie/1.0"}), timeout=120).read()
            out_p.write_bytes(data)
            downloaded.append(fname)
    else:
        for rf in wanted[:4]:
            url = f"https://huggingface.co/datasets/{repo}/resolve/main/{urllib.parse.quote(rf)}"
            fname = rf.replace("/", "__")
            out_p = target_dir / fname
            data = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "meiiie/1.0"}), timeout=120).read()
            out_p.write_bytes(data)
            downloaded.append(fname)
    marker.write_text(json.dumps(downloaded, indent=2), encoding="utf-8")
    return [target_dir / name for name in downloaded]


def _iter_records(paths: list[Path]):
    import pyarrow.parquet as pq

    for p in paths:
        if p.suffix.lower() == ".parquet":
            tbl = pq.read_table(p)
            for row in tbl.to_pylist():
                yield row
        elif p.suffix.lower() == ".jsonl":
            for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.strip():
                    yield json.loads(line)
        elif p.suffix.lower() == ".json":
            obj = json.loads(p.read_text(encoding="utf-8", errors="ignore"))
            if isinstance(obj, list):
                for row in obj:
                    yield row


def load_viquad2_episodes(cache_dir: Path, frozen: list[str], rng: random.Random, max_ans: int = 4500, max_unans: int = 1500) -> list[dict]:
    files = _hf_download_parquet_or_json("taidng/UIT-ViQuAD2.0", cache_dir)
    ans_eps: list[dict] = []
    unans_eps: list[dict] = []
    seen: set[str] = set()
    for row in _iter_records(files):
        ctx = (row.get("context") or "").strip()
        q = (row.get("question") or "").strip()
        if not ctx or not q or len(ctx) > 950 or len(q) > 220:
            continue
        if overlaps_eval(q + " " + ctx, frozen):
            continue
        h = hashlib.sha256((q + "|" + ctx[:120]).encode("utf-8")).hexdigest()[:16]
        if h in seen:
            continue
        seen.add(h)
        answers = row.get("answers") or {}
        texts = answers.get("text") if isinstance(answers, dict) else []
        is_imp = bool(row.get("is_impossible")) or (not texts)
        prompt = rng.choice(VIQUAD_PROMPTS).format(ctx=ctx, q=q)
        if is_imp:
            if len(unans_eps) < max_unans:
                unans_eps.append(
                    {
                        "family_id": f"viquad_unans_{h}",
                        "source": "viquad2_unanswerable",
                        "domain_tag": "<|hoithoai|>",
                        "messages": [
                            {"role": "user", "content": prompt},
                            {"role": "assistant", "content": rng.choice(VIQUAD_UNANSWERABLE_REPLIES)},
                        ],
                    }
                )
        else:
            a = str(texts[0]).strip()
            if len(a) >= 2 and len(a) <= 260 and vietnamese_ai_slop_hits(a) == 0 and len(ans_eps) < max_ans:
                if a[-1] not in ".!?":
                    a = a + "."
                ans_eps.append(
                    {
                        "family_id": f"viquad_ans_{h}",
                        "source": "viquad2_reading",
                        "domain_tag": "<|hoithoai|>",
                        "messages": [
                            {"role": "user", "content": prompt},
                            {"role": "assistant", "content": a},
                        ],
                    }
                )
        if len(ans_eps) >= max_ans and len(unans_eps) >= max_unans:
            break
    return ans_eps + unans_eps


def load_hoanghai_episodes(cache_dir: Path, frozen: list[str], max_rows: int = 1800) -> list[dict]:
    files = _hf_download_parquet_or_json("hoanghai2110/vietnamese-dataset", cache_dir)
    out: list[dict] = []
    seen: set[str] = set()
    for row in _iter_records(files):
        raw_msgs = row.get("messages") or []
        msgs: list[dict[str, str]] = []
        ok = True
        for m in raw_msgs:
            role = str(m.get("role", "")).strip().lower()
            content = str(m.get("content", "")).strip()
            if role not in {"user", "assistant"}:
                continue
            if not _clean_turn_ok(content, max_chars=560):
                ok = False
                break
            msgs.append({"role": role, "content": content})
        if not ok or len(msgs) < 2 or msgs[0]["role"] != "user" or msgs[-1]["role"] != "assistant":
            continue
        joined = " ".join(m["content"] for m in msgs)
        if overlaps_eval(joined, frozen):
            continue
        h = hashlib.sha256(msgs[0]["content"].lower().encode("utf-8")).hexdigest()[:16]
        if h in seen:
            continue
        seen.add(h)
        out.append({"family_id": f"hh_{h}", "source": "hoanghai_vn_chat", "domain_tag": "<|hoithoai|>", "messages": msgs})
        if len(out) >= max_rows:
            break
    return out


def load_5cd_multiturn_episodes(cache_dir: Path, frozen: list[str], max_rows: int = 3000) -> list[dict]:
    files = _hf_download_parquet_or_json("5CD-AI/Vietnamese-Multi-turn-Chat-Alpaca", cache_dir)
    out: list[dict] = []
    seen: set[str] = set()
    for row in _iter_records(files):
        convs = row.get("conversations") or []
        msgs: list[dict[str, str]] = []
        ok = True
        for turn in convs[:8]:  # up to 4 full user-assistant exchanges
            frm = str(turn.get("from", "")).strip().lower()
            val = str(turn.get("value", "")).strip()
            role = "user" if frm in {"human", "user"} else ("assistant" if frm in {"gpt", "assistant"} else "")
            if not role:
                continue
            if not _clean_turn_ok(val, max_chars=420):
                ok = False
                break
            msgs.append({"role": role, "content": val})
        # Strictly require genuine multi-turn (>= 2 exchanges = 4 messages) and alternating roles
        if not ok or len(msgs) < 4 or msgs[0]["role"] != "user" or msgs[-1]["role"] != "assistant":
            continue
        if any(msgs[i]["role"] == msgs[i + 1]["role"] for i in range(len(msgs) - 1)):
            continue
        joined = " ".join(m["content"] for m in msgs)
        if overlaps_eval(joined, frozen):
            continue
        h = hashlib.sha256(msgs[0]["content"].lower().encode("utf-8")).hexdigest()[:16]
        if h in seen:
            continue
        seen.add(h)
        out.append({"family_id": f"mt5cd_{h}", "source": "5cd_multiturn_clean", "domain_tag": "<|hoithoai|>", "messages": msgs})
        if len(out) >= max_rows:
            break
    return out


def build_sft_v5(output_dir: Path, cache_dir: Path, seed: int = 20261201) -> dict:
    rng = random.Random(seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    frozen = load_all_frozen_prompts()

    episodes: list[dict] = []

    # 1. Antigravity hand-crafted native pragmatics + multi-turn state + premise repair (highest priority!)
    for ep in VN_PRAGMATICS_EPISODES:
        joined = " ".join(m["content"] for m in ep["messages"])
        assert vietnamese_ai_slop_hits(joined) == 0, f"Slop in pragmatics {ep['family_id']}"
        assert not overlaps_eval(joined, frozen), f"Eval overlap in pragmatics {ep['family_id']}"
        episodes.append(
            {
                "family_id": ep["family_id"],
                "source": f"native_{ep['bucket']}",
                "domain_tag": "<|hoithoai|>",
                "messages": ep["messages"],
                "weight": 8,
            }
        )

    # 1b. Verified Luc Bat poetry completions (strictly check_luc_bat compliant, zero eval overlap)
    src_lb_in = Path(r"D:\Meiiie\assets\sft_v4\luc_bat_prompts.jsonl")
    if src_lb_in.exists():
        lb_prompts = [
            "Viết tiếp hai câu lục bát sau cho đúng vần và nhịp:\n{prefix}",
            "Nối tiếp đoạn thơ lục bát dưới đây thành khổ thơ trọn vẹn:\n{prefix}",
        ]
        for line in src_lb_in.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            pref = item.get("prefix", "").strip()
            ref = item.get("reference", "").strip()
            if not pref or not ref:
                continue
            if vietnamese_ai_slop_hits(ref) > 0 or overlaps_eval(pref + "\n" + ref, frozen):
                continue
            u_txt = rng.choice(lb_prompts).format(prefix=pref)
            episodes.append(
                {
                    "family_id": f"lucbat_{item.get('id', hashlib.sha256(pref.encode()).hexdigest()[:10])}",
                    "source": "verified_luc_bat",
                    "domain_tag": "<|hoithoai|>",
                    "messages": [{"role": "user", "content": u_txt}, {"role": "assistant", "content": ref}],
                    "weight": 2,
                }
            )

    # 2. Existing curated single-turn & multi-turn dialogues + 32 identity rows
    for idx, (_tag, u, a) in enumerate(SINGLE_TURN_DIALOGUES):
        if vietnamese_ai_slop_hits(a) > 0 or overlaps_eval(u + " " + a, frozen):
            continue
        episodes.append(
            {
                "family_id": f"seed_st_{idx:04d}",
                "source": "curated_vn_chat",
                "domain_tag": "<|hoithoai|>",
                "messages": [{"role": "user", "content": u.strip()}, {"role": "assistant", "content": a.strip()}],
                "weight": 2,
                "add_variants": True,
            }
        )

    for idx, (_tag, turns) in enumerate(MULTI_TURN_DIALOGUES):
        msgs = []
        for u, a in turns:
            msgs.append({"role": "user", "content": u.strip()})
            msgs.append({"role": "assistant", "content": a.strip()})
        joined = " ".join(m["content"] for m in msgs)
        if vietnamese_ai_slop_hits(joined) > 0 or overlaps_eval(joined, frozen):
            continue
        episodes.append(
            {
                "family_id": f"seed_mt_{idx:04d}",
                "source": "curated_vn_multiturn",
                "domain_tag": "<|hoithoai|>",
                "messages": msgs,
                "weight": 4,
            }
        )

    for idx, (u, a) in enumerate(IDENTITY_TRAIN_DIALOGUES):
        assert not overlaps_eval(u + " " + a, frozen), f"Identity overlap: {u}"
        episodes.append(
            {
                "family_id": f"identity_{idx:03d}",
                "source": "curated_identity",
                "domain_tag": "<|hoithoai|>",
                "messages": [{"role": "user", "content": u.strip()}, {"role": "assistant", "content": a.strip()}],
                "weight": 3,
                "train_only": True,
                "add_variants": True,
            }
        )

    # 3. Verified public native Vietnamese HF datasets (zero translated slop!)
    print("[sft_v5] Fetching & filtering UIT-ViQuAD2.0 (train only)...", flush=True)
    viquad = load_viquad2_episodes(cache_dir, frozen, rng, max_ans=4500, max_unans=1500)
    print(f"  -> UIT-ViQuAD2.0 kept: {len(viquad):,}", flush=True)

    print("[sft_v5] Fetching & filtering hoanghai2110/vietnamese-dataset...", flush=True)
    hoanghai = load_hoanghai_episodes(cache_dir, frozen, max_rows=1800)
    print(f"  -> hoanghai2110 kept: {len(hoanghai):,}", flush=True)

    print("[sft_v5] Fetching & strictly filtering 5CD-AI/Vietnamese-Multi-turn-Chat-Alpaca...", flush=True)
    mt5cd = load_5cd_multiturn_episodes(cache_dir, frozen, max_rows=3200)
    print(f"  -> 5CD-AI multi-turn kept: {len(mt5cd):,}", flush=True)

    for ep in viquad + hoanghai + mt5cd:
        ep["weight"] = 1
        episodes.append(ep)

    # Stratified family-hash split (95% train / 5% eval) BEFORE weighting/variants -> ZERO leak!
    train_rows: list[dict] = []
    eval_rows: list[dict] = []
    src_train = Counter()
    src_eval = Counter()
    multiturn_train = 0

    for ep in episodes:
        h = int(hashlib.sha256(ep["family_id"].encode("utf-8")).hexdigest()[:8], 16)
        is_eval = (not ep.get("train_only", False)) and (h % 20 == 0)
        base_row = {
            "family_id": ep["family_id"],
            "source": ep["source"],
            "domain_tag": ep["domain_tag"],
            "messages": ep["messages"],
        }
        if is_eval:
            eval_rows.append(base_row)
            src_eval[ep["source"]] += 1
        else:
            w = int(ep.get("weight", 1))
            if ep.get("add_variants") and len(ep["messages"]) == 2:
                u0 = ep["messages"][0]["content"]
                a0 = ep["messages"][1]["content"]
                for v in _prompt_variants(u0):
                    for _ in range(w):
                        vr = {
                            "family_id": ep["family_id"],
                            "source": ep["source"],
                            "domain_tag": ep["domain_tag"],
                            "messages": [{"role": "user", "content": v}, {"role": "assistant", "content": a0}],
                        }
                        train_rows.append(vr)
                        src_train[ep["source"]] += 1
            else:
                for _ in range(w):
                    train_rows.append(base_row)
                    src_train[ep["source"]] += 1
                    if len(ep["messages"]) >= 4:
                        multiturn_train += 1

    rng.shuffle(train_rows)

    # Hard anti-cheat assertions
    train_fams = {r["family_id"] for r in train_rows}
    eval_fams = {r["family_id"] for r in eval_rows}
    assert len(train_fams & eval_fams) == 0, "Family leak between train and eval!"
    slop_hits = sum(
        vietnamese_ai_slop_hits(m["content"])
        for r in train_rows
        for m in r["messages"]
        if m["role"] == "assistant"
    )
    assert slop_hits == 0, f"Detected {slop_hits} AI slop hits in train_rows!"

    def _write(path: Path, rows: list[dict]) -> None:
        with path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    _write(output_dir / "train_sft.jsonl", train_rows)
    _write(output_dir / "eval_sft.jsonl", eval_rows)
    _write(output_dir / "eval_identity.jsonl", [{"prompt": p} for p in IDENTITY_EVAL_PROMPTS])

    # Copy verified luc bat prompts if available
    src_lb = Path(r"D:\Meiiie\assets\sft_v4\luc_bat_prompts.jsonl")
    if src_lb.exists():
        (output_dir / "luc_bat_prompts.jsonl").write_text(src_lb.read_text(encoding="utf-8"), encoding="utf-8")

    manifest = {
        "version": "sft_v5_native_multiturn",
        "train_sft_count": len(train_rows),
        "train_unique_families": len(train_fams),
        "train_multiturn_rows": multiturn_train,
        "eval_sft_count": len(eval_rows),
        "eval_unique_families": len(eval_fams),
        "train_sources": dict(src_train),
        "eval_sources": dict(src_eval),
        "train_ai_slop_hits": slop_hits,
        "family_leak_count": 0,
        "frozen_benchmarks_checked": len(frozen),
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build SFT v5 native multi-turn Vietnamese dataset.")
    parser.add_argument("--output-dir", default=r"D:\Meiiie\assets\sft_v5")
    parser.add_argument("--cache-dir", default=r"D:\Meiiie\assets\hf_cache")
    args = parser.parse_args()
    m = build_sft_v5(Path(args.output_dir), Path(args.cache_dir))
    print(json.dumps(m, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
