"""Phase 5 Blackwell Qwen4-MTP Factory: Olympiad Math + FineMath-4+ Textbooks + Hard Python Algorithms.

Pushes Meiiie-1B v4's Vietnamese mathematical, STEM, and algorithmic reasoning past Qwen3.5-4B:
  1. Stage 1 — `AI-MO/NuminaMath-CoT` (High-School & Olympiad Math `<nghi>`):
     Extracts clean numeric `\\boxed{...}` ground-truth problems, synthesizes crystal-clear
     Vietnamese `<nghi>` derivations, and verifies exact numerical equality in Python (0% drift).
  2. Stage 2 — `HuggingFaceTB/finemath` (`finemath-4plus` Pure-Vietnamese Math Textbooks):
     Transcreates the world's highest-scoring (`score >= 4.2`) math web tutorials into spotless
     Vietnamese LaTeX pretrain textbooks, strictly gated by `audit_vietnamese_satire_and_stem(..., mode='stem')`
     and `audit_openstax_row()` (0% em-dash, 0% slop, 0% CJK, 0% stripped-equation holes).
  3. Stage 3 — `m-a-p/CodeFeedback-Filtered-Instruction` (Harder Python Algorithms & Debugging):
     Filters `lang == 'python'`, synthesizes Vietnamese `<de_bai>` / `<nghi>` / `<tra_loi>`,
     and verifies 100% valid Python 3 AST syntax via `verify_vietnamese_code_solution()`.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import shutil
import time
from typing import Any

from meiiie.audit_diamond_assets_v1 import audit_openstax_row
from meiiie.build_qwen4_math_code_logic_factory_v3 import (
    _code_system_prompt,
    _math_system_prompt,
    verify_vietnamese_code_solution,
)
from meiiie.build_satire_and_stem_transcreate_v2 import audit_vietnamese_satire_and_stem
from meiiie.build_vn_quality_classifier_g4 import _upload_to_drive
from meiiie.build_vn_stem_and_wit_megafactory import (
    _write_zst_jsonl,
    normalize_numeric_str,
    verify_gsm8k_vietnamese_trace,
)

_BOXED_NUM_RE = re.compile(r"\\boxed\{\s*([-+]?\d[\d,]*(?:\.\d+)?)\s*\}")


def extract_numinamath_numeric_boxed(solution: str) -> str | None:
    """Extract clean deterministic numeric answer from final \\boxed{...} in NuminaMath-CoT."""
    matches = _BOXED_NUM_RE.findall(solution or "")
    if not matches:
        return None
    return normalize_numeric_str(matches[-1])


def _finemath_system_prompt() -> str:
    return (
        "Bạn là biên tập viên sách giáo khoa toán học và STEM người Việt sắc sảo.\n"
        "Hãy chuyển ngữ nguyên vẹn tài liệu toán học tiếng Anh dưới đây sang tiếng Việt chuẩn xác, "
        "tự nhiên, giữ NGUYÊN 100% mọi công thức LaTeX, con số, biến số và mạch chứng minh.\n\n"
        "QUY TẮC BẮT BUỘC:\n"
        "1. CHỈ xuất trực tiếp nội dung bài giảng tiếng Việt, không thêm lời mở đầu/kết luận.\n"
        "2. CẤM dùng gạch ngang dài '—', CẤM AI slop ('không chỉ... mà còn...', 'tóm lại'), CẤM dịch thiếu công thức."
    )


def verify_finemath_vietnamese_textbook(vi_text: str, source_text: str) -> dict[str, Any] | None:
    txt = (vi_text or "").strip()
    if len(txt) < 200 or "\u2014" in txt:
        return None
    ok_hole, _ = audit_openstax_row({"text": txt})
    if not ok_hole:
        return None
    lint = audit_vietnamese_satire_and_stem(txt, source_text=source_text, mode="stem")
    if not lint.passed:
        return None
    return {"text": txt, "lint_score": lint.score}


def run_factory_v4(args: argparse.Namespace) -> None:
    from datasets import load_dataset
    from vllm import SamplingParams

    from meiiie.build_qwen4_dual_gold_blackwell import build_turbo_vllm

    out_dir = pathlib.Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rclone_bin = shutil.which("rclone") or "rclone"

    print(f"[phase5-qwen4] Loading {args.model} (kv={args.kv_cache_dtype}, mtp=True, max_len={args.max_model_len})...", flush=True)
    llm, profile = build_turbo_vllm(
        args.model,
        gpu_util=args.gpu_util,
        max_model_len=args.max_model_len,
        kv_cache_dtype=args.kv_cache_dtype,
        max_num_batched_tokens=32768,
        max_num_seqs=256,
        use_mtp=True,
    )
    tok = llm.get_tokenizer()
    max_prompt_tok = args.max_model_len - 1600

    def _chat(messages: list[dict[str, str]]) -> str:
        for kw in ({"enable_thinking": False}, {}):
            try:
                return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **kw)
            except TypeError:
                continue
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    summary: dict[str, Any] = {"profile": profile, "stages": {}}

    # ------------------------------------------------------------------
    # STAGE 1: AI-MO/NuminaMath-CoT (Hard High-School & Olympiad Math)
    # ------------------------------------------------------------------
    if args.numina_total > 0:
        t0 = time.perf_counter()
        ds = load_dataset("AI-MO/NuminaMath-CoT", split="train", streaming=True)
        items: list[dict[str, str]] = []
        for idx, ex in enumerate(ds):
            if len(items) >= args.numina_total:
                break
            prob = (ex.get("problem") or "").strip()
            sol = (ex.get("solution") or "").strip()
            if len(prob) < 30 or len(prob) > 1500 or len(sol) < 40 or len(sol) > 3000:
                continue
            gold = extract_numinamath_numeric_boxed(sol)
            if not gold:
                continue
            items.append({
                "id": f"numina_{idx:06d}",
                "source": str(ex.get("source") or "numina"),
                "problem": prob,
                "solution": sol,
                "gold": gold,
            })

        sys_math = _math_system_prompt()
        shard_size = 4000
        total_ok = 0
        for s_idx, start in enumerate(range(0, len(items), shard_size), 1):
            chunk = items[start : start + shard_size]
            prompts, valid_meta = [], []
            for it in chunk:
                p_str = _chat([
                    {"role": "system", "content": sys_math},
                    {
                        "role": "user",
                        "content": (
                            f"Bài toán gốc:\n{it['problem']}\n\n"
                            f"Lời giải tham khảo (chỉ dùng để kiểm chứng, viết lại mạch lạc hoàn toàn bằng tiếng Việt):\n"
                            f"{it['solution'][:2200]}"
                        ),
                    },
                ])
                if len(tok.encode(p_str)) <= max_prompt_tok:
                    prompts.append(p_str)
                    valid_meta.append(it)
            outs = llm.generate(prompts, SamplingParams(temperature=0.2, top_p=0.9, max_tokens=1150), use_tqdm=False)
            verified_rows = []
            for it, o in zip(valid_meta, outs):
                parsed = verify_gsm8k_vietnamese_trace(o.outputs[0].text if o.outputs else "", it["gold"])
                if parsed is not None:
                    verified_rows.append({
                        "id": it["id"],
                        "source": it["source"],
                        "license": "Apache-2.0 (NuminaMath-CoT)",
                        **parsed,
                    })
            total_ok += len(verified_rows)
            shard_p = out_dir / f"vn_numinamath_verified_nghi_shard_{s_idx:04d}.jsonl.zst"
            _write_zst_jsonl(verified_rows, shard_p)
            print(f"[phase5-qwen4][NuminaMath shard {s_idx:04d}] verified={len(verified_rows)}/{len(valid_meta)} ({len(verified_rows)/max(len(valid_meta),1)*100:.1f}%)", flush=True)
            if args.drive_root:
                _upload_to_drive(shard_p, f"{args.drive_root}/rlvr_math_vi_v1", rclone_bin, args.rclone_conf, compress=False)
        summary["stages"]["numinamath_verified_nghi"] = {
            "requested": len(items),
            "verified": total_ok,
            "verify_rate": round(total_ok / max(len(items), 1), 4),
            "elapsed_sec": round(time.perf_counter() - t0, 1),
        }

    # ------------------------------------------------------------------
    # STAGE 2: HuggingFaceTB/finemath (finemath-4plus VN Math Textbooks)
    # ------------------------------------------------------------------
    if args.finemath_total > 0:
        t0 = time.perf_counter()
        ds_fm = load_dataset("HuggingFaceTB/finemath", "finemath-4plus", split="train", streaming=True)
        fm_items: list[dict[str, Any]] = []
        for idx, ex in enumerate(ds_fm):
            if len(fm_items) >= args.finemath_total:
                break
            txt = (ex.get("text") or "").strip()
            sc = float(ex.get("score") or 0.0)
            if sc < 4.2 or len(txt) < 600 or len(txt) > 3200:
                continue
            fm_items.append({"id": f"finemath4p_{idx:07d}", "score": round(sc, 3), "text": txt})

        sys_fm = _finemath_system_prompt()
        shard_size = 2500
        fm_ok = 0
        fm_chars = 0
        for s_idx, start in enumerate(range(0, len(fm_items), shard_size), 1):
            chunk = fm_items[start : start + shard_size]
            prompts, valid_meta = [], []
            for it in chunk:
                p_str = _chat([
                    {"role": "system", "content": sys_fm},
                    {"role": "user", "content": it["text"]},
                ])
                if len(tok.encode(p_str)) <= max_prompt_tok:
                    prompts.append(p_str)
                    valid_meta.append(it)
            outs = llm.generate(prompts, SamplingParams(temperature=0.2, top_p=0.9, max_tokens=1400), use_tqdm=False)
            rows = []
            for it, o in zip(valid_meta, outs):
                parsed = verify_finemath_vietnamese_textbook(o.outputs[0].text if o.outputs else "", it["text"])
                if parsed is not None:
                    fm_chars += len(parsed["text"])
                    rows.append({
                        "id": it["id"],
                        "source_score": it["score"],
                        "license": "ODC-By (FineMath-4plus)",
                        **parsed,
                    })
            fm_ok += len(rows)
            shard_p = out_dir / f"vn_finemath4plus_textbook_shard_{s_idx:04d}.jsonl.zst"
            _write_zst_jsonl(rows, shard_p)
            print(f"[phase5-qwen4][FineMath-4+ shard {s_idx:04d}] passed={len(rows)}/{len(valid_meta)} (~{sum(len(r['text']) for r in rows)/4.2/1e3:.0f}k tok)", flush=True)
            if args.drive_root:
                _upload_to_drive(shard_p, f"{args.drive_root}/finemath_vi_diamond_v1", rclone_bin, args.rclone_conf, compress=False)
        summary["stages"]["finemath_4plus_vi"] = {
            "requested": len(fm_items),
            "passed": fm_ok,
            "est_tokens": int(fm_chars / 4.2),
            "elapsed_sec": round(time.perf_counter() - t0, 1),
        }

    # ------------------------------------------------------------------
    # STAGE 3: m-a-p/CodeFeedback-Filtered-Instruction (Harder Python AST)
    # ------------------------------------------------------------------
    if args.code_total > 0:
        t0 = time.perf_counter()
        ds_cf = load_dataset("m-a-p/CodeFeedback-Filtered-Instruction", split="train", streaming=True)
        cf_items: list[dict[str, str]] = []
        for idx, ex in enumerate(ds_cf):
            if len(cf_items) >= args.code_total:
                break
            if str(ex.get("lang") or "").strip().lower() != "python":
                continue
            q = (ex.get("query") or "").strip()
            a = (ex.get("answer") or "").strip()
            if len(q) < 40 or len(q) > 1600 or len(a) < 80 or len(a) > 3200:
                continue
            cf_items.append({"id": f"codefb_{idx:06d}", "resource": str(ex.get("resource") or ""), "query": q, "answer": a})

        sys_code = _code_system_prompt()
        shard_size = 4000
        code_ok = 0
        for s_idx, start in enumerate(range(0, len(cf_items), shard_size), 1):
            chunk = cf_items[start : start + shard_size]
            prompts, valid_meta = [], []
            for it in chunk:
                p_str = _chat([
                    {"role": "system", "content": sys_code},
                    {
                        "role": "user",
                        "content": (
                            f"Bài tập Python gốc:\n{it['query']}\n\n"
                            f"Mã tham khảo (viết lại sáng rõ và giải thích bằng tiếng Việt):\n{it['answer'][:2000]}"
                        ),
                    },
                ])
                if len(tok.encode(p_str)) <= max_prompt_tok:
                    prompts.append(p_str)
                    valid_meta.append(it)
            outs = llm.generate(prompts, SamplingParams(temperature=0.2, top_p=0.9, max_tokens=1150), use_tqdm=False)
            rows = []
            for it, o in zip(valid_meta, outs):
                parsed = verify_vietnamese_code_solution(o.outputs[0].text if o.outputs else "")
                if parsed is not None:
                    rows.append({
                        "id": it["id"],
                        "resource": it["resource"],
                        "license": "Apache-2.0 (CodeFeedback)",
                        **parsed,
                    })
            code_ok += len(rows)
            shard_p = out_dir / f"vn_codefeedback_python_ast_shard_{s_idx:04d}.jsonl.zst"
            _write_zst_jsonl(rows, shard_p)
            print(f"[phase5-qwen4][CodeFeedback shard {s_idx:04d}] ast_verified={len(rows)}/{len(valid_meta)} ({len(rows)/max(len(valid_meta),1)*100:.1f}%)", flush=True)
            if args.drive_root:
                _upload_to_drive(shard_p, f"{args.drive_root}/rlvr_code_vi_v1", rclone_bin, args.rclone_conf, compress=False)
        summary["stages"]["codefeedback_python_ast"] = {
            "requested": len(cf_items),
            "verified": code_ok,
            "verify_rate": round(code_ok / max(len(cf_items), 1), 4),
            "elapsed_sec": round(time.perf_counter() - t0, 1),
        }

    rep = out_dir / "phase5_olympiad_finemath_code_report.json"
    rep.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.drive_root:
        _upload_to_drive(rep, f"{args.drive_root}/finemath_vi_diamond_v1", rclone_bin, args.rclone_conf, compress=False)
    print(f"[phase5-qwen4] ALL 3 STAGES COMPLETE: {json.dumps(summary, ensure_ascii=False)}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Phase 5 Qwen4-MTP Factory: NuminaMath + FineMath-4+ + CodeFeedback Python")
    p.add_argument("--model", default="Qwen/Qwen4-35B-A3B-FP8")
    p.add_argument("--output-dir", default="/content/meiiie_lab/phase5_olympiad_finemath_code")
    p.add_argument("--gpu-util", type=float, default=0.90)
    p.add_argument("--max-model-len", type=int, default=6144)
    p.add_argument("--kv-cache-dtype", default="nvfp4")
    p.add_argument("--numina-total", type=int, default=20000)
    p.add_argument("--finemath-total", type=int, default=15000)
    p.add_argument("--code-total", type=int, default=12000)
    p.add_argument("--drive-root", default="meiiie_gdrive:Meiiie_Data_Vault")
    p.add_argument("--rclone-conf", default="/root/.config/rclone/rclone.conf")
    run_factory_v4(p.parse_args())


if __name__ == "__main__":
    main()
