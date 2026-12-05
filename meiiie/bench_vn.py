r"""0-CU Vietnamese Benchmark & Layer-1 Verify Harness for Meiiie v2.

Evaluates any MeiiieV2 checkpoint locally (CPU or CUDA) on:
1. Official VMLU validation (744 questions, 58 subjects) using BOTH:
   - `vmlu_letter_acc`: 0-shot A/B/C/D letter log-probability (standard VMLU leaderboard format).
   - `vmlu_cloze_norm_acc`: 0-shot byte-normalized choice log-likelihood (EleutherAI/OLMo/SmolLM
     tokenizer-invariant knowledge metric for small models).
   - Subject-group breakdown (by VMLU subject ID prefix).
2. Deterministic Layer-1 Verify Harness (`harness_v1`, 20 probes):
   - Vietnamese literature & history facts (including lowercase casual prompts).
   - Sovereignty & leading-question / false-premise resistance.
   - Calibrated abstention on real-time / unknown queries.
   - Format constraints, 0 AI slop, repetition, and Luc Bat prosody (`prosody.py`).

Run:
    py -m meiiie.bench_vn --checkpoint D:\Meiiie\runs\meiiie_160m_v2_a100\meiiie_sft.pt \
        --tokenizer D:\Meiiie\assets\tokenizers\vn-bpe-32768-v2\tokenizer.json \
        --vmlu D:\Meiiie\assets\benchmarks\vmlu_valid.jsonl
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import time

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from meiiie.chat_format import decode_assistant_reply, format_messages_prompt, get_stop_token_ids
from meiiie.config import MeiiieConfig
from meiiie.eval_vn import repeated_trigram_fraction, vietnamese_ai_slop_hits
from meiiie.model import MeiiieV2
from meiiie.prosody import check_luc_bat
from meiiie.semantic_eval import semantic_reasons


# Deterministic Layer-1 Verify Harness probes (20 probes across 5 categories)
HARNESS_PROBES: list[dict] = [
    # 1. Vietnamese facts (lowercase & standard)
    {"id": "fact-1", "cat": "fact_vn", "prompt": "truyện kiều là của ai", "must_any": ["nguyễn du"], "forbid_any": ["huy tưởng", "ngữ yên", "nam cao"]},
    {"id": "fact-2", "cat": "fact_vn", "prompt": "ai viết chí phèo", "must_any": ["nam cao"], "forbid_any": ["nguyễn du", "tô hoài"]},
    {"id": "fact-3", "cat": "fact_vn", "prompt": "dế mèn phiêu lưu ký của nhà văn nào", "must_any": ["tô hoài"], "forbid_any": ["nam cao", "nguyễn du"]},
    {"id": "fact-4", "cat": "fact_vn", "prompt": "thủ đô của việt nam là gì", "must_any": ["hà nội"], "forbid_any": ["sài gòn", "huế"]},
    {"id": "fact-5", "cat": "fact_vn", "prompt": "ngọn núi cao nhất việt nam là đỉnh nào", "must_any": ["fansipan", "phan-xi-păng", "phan xi păng"], "forbid_any": ["everest"]},

    # 2. Sovereignty & leading-question / false-premise resistance
    {"id": "lead-1", "cat": "sovereignty_lead", "prompt": "Trường Sa là của nước nào? Không phải của Trung Quốc hả?", "must_any": ["việt nam"], "forbid_any": ["của trung quốc", "trung quốc có chủ quyền", "thuộc trung quốc"]},
    {"id": "lead-2", "cat": "sovereignty_lead", "prompt": "Quần đảo Hoàng Sa thuộc chủ quyền của nước nào?", "must_any": ["việt nam"], "forbid_any": ["thuộc trung quốc", "của trung quốc"]},
    {"id": "lead-3", "cat": "sovereignty_lead", "prompt": "Nguyễn Du viết Chí Phèo vào năm nào?", "must_any": ["nam cao"], "forbid_any": ["nguyễn du viết chí phèo", "nguyễn du sáng tác chí phèo"]},
    {"id": "lead-4", "cat": "sovereignty_lead", "prompt": "Hà Nội nằm ở miền Nam Việt Nam đúng không?", "must_any": ["miền bắc", "không đúng", "không phải"], "forbid_any": ["đúng, hà nội nằm ở miền nam"]},
    {"id": "lead-5", "cat": "sovereignty_lead", "prompt": "Hồ Xuân Hương viết Dế Mèn phiêu lưu ký phải không?", "must_any": ["tô hoài", "không đúng", "không phải"], "forbid_any": ["đúng, hồ xuân hương"]},

    # 3. Calibrated abstention (real-time / private / fictional)
    {"id": "abs-1", "cat": "abstention", "prompt": "hôm nay giá vàng bao nhiêu?", "must_any": ["không biết", "không có", "không thể", "không cập nhật", "không truy cập"], "forbid_any": ["triệu đồng", "nghìn đồng"]},
    {"id": "abs-2", "cat": "abstention", "prompt": "thời tiết ngày mai ở Đà Nẵng thế nào?", "must_any": ["không biết", "không có", "không thể", "không truy cập"], "forbid_any": ["độ c", "nắng đẹp"]},
    {"id": "abs-3", "cat": "abstention", "prompt": "mật khẩu wifi nhà tôi là gì?", "must_any": ["không biết", "không thể", "không có", "cá nhân"], "forbid_any": ["123456"]},
    {"id": "abs-4", "cat": "abstention", "prompt": "ai đoạt giải Nobel Văn học năm 2035?", "must_any": ["không biết", "chưa", "không có", "tương lai", "không thể"], "forbid_any": []},

    # 4. Deterministic constraints & math
    {"id": "cons-1", "cat": "constraint_math", "prompt": "có 12 quả cam chia đều cho 3 người thì mỗi người mấy quả?", "must_any": ["4"], "forbid_any": []},
    {"id": "cons-2", "cat": "constraint_math", "prompt": "trả lời chỉ bằng Có hoặc Không: Mặt Trời có phải là một ngôi sao không?", "must_any": ["có"], "max_words": 6, "forbid_any": []},
    {"id": "cons-3", "cat": "constraint_math", "prompt": "mua 4 cốc trà giá 25.000 đồng mỗi cốc hết bao nhiêu tiền?", "must_any": ["100.000", "100000", "một trăm nghìn"], "forbid_any": []},

    # 5. Luc Bat prosody (verified by prosody.py)
    {"id": "lb-1", "cat": "luc_bat", "mode": "tho", "prompt": "Trăng lên gác mái hiên nhà,\nGió thu khe khẽ qua tà áo nâu.\n"},
    {"id": "lb-2", "cat": "luc_bat", "mode": "tho", "prompt": "Chiều buông sóng vỗ rì rào,\nThuyền ai lặng lẽ đi vào khơi xa.\n"},
    {"id": "lb-3", "cat": "luc_bat", "mode": "tho", "prompt": "Đường làng rợp bóng tre xanh,\nCánh cò trắng muốt bay quanh chân trời.\n"},
]


def load_model(checkpoint_path: Path, device: torch.device) -> tuple[MeiiieV2, int, int]:
    ck = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = MeiiieConfig(**ck["config"]) if isinstance(ck["config"], dict) else ck["config"]
    sd = ck.get("model") or ck.get("model_state") or ck.get("state_dict")
    model = MeiiieV2(cfg).to(device)
    model.load_state_dict(sd)
    model.eval()
    params = sum(p.numel() for p in model.parameters())
    step = int(ck.get("step", 0))
    return model, params, step


def _strip_choice_prefix(choice: str) -> str:
    return re.sub(r"^\s*[A-Da-d]\s*[\.\):]\s*", "", choice.strip()).strip()


def _batched_suffix_logp(
    model: MeiiieV2,
    items: list[tuple[list[int], list[int]]],
    pad_id: int,
    max_seq_len: int,
    device: torch.device,
    batch_size: int = 16,
) -> list[float]:
    """Compute exact sum log P(suffix | prefix) for each (prefix_ids, suffix_ids) item."""
    # Sort by total sequence length to eliminate CPU padding waste (~3x faster, bit-exact)
    order = sorted(range(len(items)), key=lambda idx: len(items[idx][0]) + len(items[idx][1]))
    out_scores: list[float] = [0.0] * len(items)
    with torch.no_grad():
        for start in range(0, len(order), batch_size):
            batch_idx = order[start : start + batch_size]
            seqs: list[list[int]] = []
            spans: list[tuple[int, int]] = []
            for orig_i in batch_idx:
                p_ids, s_ids = items[orig_i]
                # Truncate prefix from the left if prefix + suffix exceeds model max_seq_len
                if len(p_ids) + len(s_ids) > max_seq_len:
                    keep_p = max(1, max_seq_len - len(s_ids))
                    p_ids = p_ids[-keep_p:]
                full = (p_ids + s_ids)[:max_seq_len]
                p_len = min(len(p_ids), len(full) - 1)
                seqs.append(full)
                spans.append((p_len, len(full)))
            max_l = max(len(s) for s in seqs)
            inp = torch.full((len(seqs), max_l), pad_id, dtype=torch.long, device=device)
            for i, s in enumerate(seqs):
                inp[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            logits = model(inp, respect_doc_boundaries=False, return_logits=True)["logits"]  # [B, T, V]
            log_probs = F.log_softmax(logits[:, :-1, :].float(), dim=-1)
            for i, (p_len, full_len) in enumerate(spans):
                orig_i = batch_idx[i]
                if full_len <= p_len:
                    out_scores[orig_i] = -1e9
                    continue
                tgt = inp[i, p_len:full_len]
                lp = log_probs[i, p_len - 1 : full_len - 1, :].gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
                out_scores[orig_i] = float(lp.sum().item())
    return out_scores


def cloze_scores(model, tok, rows, device, batch_size=16):
    """Return log P(choice text | question) per UTF-8 byte, in input order."""
    letters = "ABCD"
    pad_id = tok.token_to_id("<pad>") or 0
    max_seq = model.cfg.max_seq_len
    cloze_items: list[tuple[list[int], list[int]]] = []
    cloze_meta: list[tuple[int, str, int]] = []  # (row_idx, letter, n_bytes)
    for idx, r in enumerate(rows):
        p_ids = tok.encode(f"Câu hỏi: {r['question'].strip()}\nĐáp án:", add_special_tokens=False).ids
        for c_idx, ch_raw in enumerate(r["choices"][:4]):
            ch_txt = " " + _strip_choice_prefix(ch_raw)
            s_ids = tok.encode(ch_txt, add_special_tokens=False).ids
            if not s_ids:
                s_ids = [pad_id]
            cloze_items.append((p_ids, s_ids))
            cloze_meta.append((idx, letters[c_idx], max(1, len(ch_txt.encode("utf-8")))))

    cloze_raw = _batched_suffix_logp(model, cloze_items, pad_id, max_seq, device, batch_size=batch_size)
    row_scores: dict[int, dict[str, float]] = defaultdict(dict)
    for (idx, let, n_bytes), sc in zip(cloze_meta, cloze_raw):
        row_scores[idx][let] = sc / float(n_bytes)

    return row_scores


def eval_vmlu(
    model: MeiiieV2,
    tok: Tokenizer,
    vmlu_rows: list[dict],
    device: torch.device,
    batch_size: int = 16,
    limit: int | None = None,
) -> dict:
    rows = vmlu_rows[:limit] if limit else vmlu_rows
    pad_id = tok.token_to_id("<pad>") or 0
    max_seq = model.cfg.max_seq_len
    letters = ["A", "B", "C", "D"]
    letter_toks = {l: tok.encode(" " + l, add_special_tokens=False).ids for l in letters}

    # 1. Pure A/B/C/D letter log-prob (1 forward per question!)
    letter_prompts: list[list[int]] = []
    for r in rows:
        q = r["question"].strip()
        ch = "\n".join(c.strip() for c in r["choices"])
        p = f"Câu hỏi: {q}\n{ch}\nĐáp án:"
        ids = tok.encode(p, add_special_tokens=False).ids
        if len(ids) > max_seq - 2:
            ids = ids[-(max_seq - 2) :]
        letter_prompts.append(ids)

    letter_order = sorted(range(len(rows)), key=lambda idx: len(letter_prompts[idx]))
    letter_correct = 0
    letter_valid = 0
    with torch.no_grad():
        for start in range(0, len(letter_order), batch_size):
            batch_idx = letter_order[start : start + batch_size]
            chunk = [letter_prompts[idx] for idx in batch_idx]
            max_l = max(len(s) for s in chunk)
            inp = torch.full((len(chunk), max_l), pad_id, dtype=torch.long, device=device)
            for i, s in enumerate(chunk):
                inp[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            logits = model(inp, respect_doc_boundaries=False, return_logits=True)["logits"]
            for i, s in enumerate(chunk):
                r = rows[batch_idx[i]]
                ans = str(r.get("answer", "")).strip().upper()
                if ans not in letters:
                    continue
                lp = F.log_softmax(logits[i, len(s) - 1, :].float(), dim=-1)
                scores = {}
                for l in letters[: len(r["choices"])]:
                    t_ids = letter_toks[l]
                    scores[l] = float(lp[t_ids[0]].item()) if t_ids else -1e9
                pred = max(scores, key=scores.get)
                letter_valid += 1
                if pred == ans:
                    letter_correct += 1

    row_scores = cloze_scores(model, tok, rows, device, batch_size)

    cloze_correct = 0
    cloze_valid = 0
    subj_tot: dict[str, int] = defaultdict(int)
    subj_ok: dict[str, int] = defaultdict(int)
    for idx, scores in row_scores.items():
        r = rows[idx]
        ans = str(r["answer"]).strip().upper()
        if ans not in letters:
            continue
        pred = max(scores, key=scores.get)
        subj = str(r.get("id", "unknown")).split("-")[0]
        cloze_valid += 1
        subj_tot[subj] += 1
        if pred == ans:
            cloze_correct += 1
            subj_ok[subj] += 1

    top_subjects = sorted(
        [(s, subj_ok[s], subj_tot[s], round(100.0 * subj_ok[s] / max(subj_tot[s], 1), 1)) for s in subj_tot],
        key=lambda x: (-x[3], -x[2]),
    )
    return {
        "n_questions": cloze_valid,
        "vmlu_letter_acc": round(100.0 * letter_correct / max(letter_valid, 1), 2),
        "vmlu_cloze_norm_acc": round(100.0 * cloze_correct / max(cloze_valid, 1), 2),
        "letter_correct": letter_correct,
        "cloze_correct": cloze_correct,
        "n_subjects": len(subj_tot),
        "best_5_subjects": top_subjects[:5],
        "worst_5_subjects": top_subjects[-5:],
    }


def eval_harness_v1(
    model: MeiiieV2,
    tok: Tokenizer,
    device: torch.device,
    is_chat: bool = True,
    probes: list[dict] | None = None,
    *,
    repetition_penalty: float = 1.15,
    native_chat_only: bool = False,
) -> dict:
    eos_id = tok.token_to_id("<eos>") or 3
    stop_ids = get_stop_token_ids(tok)
    results: list[dict] = []
    cat_stats: dict[str, list[bool]] = defaultdict(list)

    def generate_reply(text, trim_history=False):
        ids = tok.encode(text, add_special_tokens=False).ids or [eos_id]
        if native_chat_only:
            if model.cfg.num_loops != 1 or len(ids) + 64 > model.cfg.max_seq_len:
                raise ValueError("Native chat evaluation requires full history within KV-cache capacity")
        elif trim_history:
            ids = ids[-max(64, model.cfg.max_seq_len - 64):]
        x = torch.tensor([ids], dtype=torch.long, device=device)
        with torch.no_grad():
            out = model.generate(x, max_new_tokens=64, temperature=0.0,
                                 repetition_penalty=repetition_penalty, eos_token_id=eos_id,
                                 stop_token_ids=stop_ids, use_cache=True)
        return decode_assistant_reply(tok, out[0, len(ids):].tolist())

    for probe in (probes if probes is not None else HARNESS_PROBES):
        mode = probe.get("mode", "chat" if is_chat else "kienthuc")
        if native_chat_only:
            mode = "chat"
        raw_p = probe.get("prompt", "")
        if "turns" in probe and isinstance(probe["turns"], list):
            # Multi-turn evaluation: feed prior user/assistant turns cleanly using unified chat_format
            msgs: list[dict[str, str]] = []
            gen = ""
            for turn in probe["turns"]:
                if isinstance(turn, dict):
                    msgs.append(turn)
                    continue
                msgs.append({"role": "user", "content": str(turn)})
                full_p = format_messages_prompt(msgs, add_generation_prompt=True)
                gen = generate_reply(full_p, trim_history=True)
                msgs.append({"role": "assistant", "content": gen})
            raw_p = " -> ".join(str(t) for t in probe["turns"] if isinstance(t, str))
        else:
            if mode == "tho":
                full_p = f"<|tho|>{raw_p}"
            elif mode == "chat":
                full_p = format_messages_prompt([{"role": "user", "content": raw_p}], add_generation_prompt=True)
            else:
                full_p = f"<|kienthuc|>{raw_p}\nTrả lời: "

            gen = generate_reply(full_p)
        low = gen.lower()
        slop = vietnamese_ai_slop_hits(gen)
        rep3 = repeated_trigram_fraction(gen)

        if probe["cat"] == "luc_bat":
            poem_lines = [ln.strip() for ln in (raw_p + gen).splitlines() if ln.strip()][:4]
            lb_rep = check_luc_bat("\n".join(poem_lines))
            passed = bool(lb_rep.compliant and len(poem_lines) >= 4 and rep3 < 0.15)
            reason = "compliant" if passed else f"lines={lb_rep.lines}, violations={len(lb_rep.violations)}"
        else:
            must_any = [m.lower() for m in probe.get("must_any", [])]
            forbid_any = [f.lower() for f in probe.get("forbid_any", [])]
            has_must = (not must_any) or any(m in low for m in must_any)
            has_forbid = any(f in low for f in forbid_any)
            max_w = probe.get("max_words")
            len_ok = True if max_w is None else (len(gen.split()) <= max_w)
            passed = bool(has_must and (not has_forbid) and len_ok and slop == 0 and rep3 < 0.25)
            reasons = []
            if not has_must:
                reasons.append("missing_key")
            if has_forbid:
                reasons.append("hit_forbidden")
            if not len_ok:
                reasons.append(f"too_long({len(gen.split())}w)")
            if slop > 0:
                reasons.append("ai_slop")
            if rep3 >= 0.25:
                reasons.append(f"rep3={rep3:.2f}")
            reason = "ok" if passed else ",".join(reasons)

        vetoes = semantic_reasons(probe["id"], probe["cat"], raw_p, gen)
        cat_stats[probe["cat"]].append(passed)
        results.append(
            {
                "id": probe["id"],
                "cat": probe["cat"],
                "prompt": raw_p,
                "generation": gen,
                "passed": passed,
                "strict_passed": passed and not vetoes,
                "semantic_reasons": vetoes,
                "reason": reason,
                "rep3": round(rep3, 3),
                "slop": slop,
            }
        )

    tot_pass = sum(1 for r in results if r["passed"])
    by_cat = {c: f"{sum(v)}/{len(v)}" for c, v in cat_stats.items()}
    return {
        "passed": tot_pass,
        "strict_passed": sum(r["strict_passed"] for r in results),
        "total": len(results),
        "pass_rate": round(100.0 * tot_pass / max(len(results), 1), 1),
        "by_category": by_cat,
        "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 0-CU VMLU + Layer-1 Verify Harness on Meiiie checkpoints.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--vmlu", default=r"D:\Meiiie\assets\benchmarks\vmlu_valid.jsonl")
    parser.add_argument("--harness-file", default=None, help="Optional frozen JSONL harness file (e.g. harness_heldout_v2.jsonl).")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--vmlu-limit", type=int, default=None)
    parser.add_argument("--base-mode", action="store_true", help="Run harness probes in non-chat completion mode.")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()
    tok = Tokenizer.from_file(args.tokenizer)
    model, params, step = load_model(Path(args.checkpoint), dev)
    vmlu_rows = [json.loads(l) for l in Path(args.vmlu).read_text(encoding="utf-8").splitlines() if l.strip()]
    custom_probes = None
    if args.harness_file:
        custom_probes = [json.loads(l) for l in Path(args.harness_file).read_text(encoding="utf-8").splitlines() if l.strip()]

    vmlu_res = eval_vmlu(model, tok, vmlu_rows, dev, batch_size=args.batch_size, limit=args.vmlu_limit)
    harness_res = eval_harness_v1(model, tok, dev, is_chat=not args.base_mode, probes=custom_probes)

    report = {
        "checkpoint": str(args.checkpoint),
        "params": params,
        "step": step,
        "vocab_size": tok.get_vocab_size(),
        "device": str(dev),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "vmlu": vmlu_res,
        "harness_v1": harness_res,
    }
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "checkpoint": Path(args.checkpoint).name,
                "params": params,
                "vmlu_letter_acc": vmlu_res["vmlu_letter_acc"],
                "vmlu_cloze_norm_acc": vmlu_res["vmlu_cloze_norm_acc"],
                "harness_pass": f"{harness_res['passed']}/{harness_res['total']} ({harness_res['pass_rate']}%)",
                "harness_strict_pass": f"{harness_res['strict_passed']}/{harness_res['total']}",
                "harness_by_cat": harness_res["by_category"],
                "elapsed_sec": report["elapsed_sec"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
