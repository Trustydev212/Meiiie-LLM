"""Qwen4-35B-A3B-FP8 (nvfp4 + MTP 3-token) Deep Causal Science, Verified Reasoning & Vietnamese Wit Factory v2.

Designed for `g4b` (Blackwell 96 GB) to build the exact high-density reasoning & cultural-soul
corpora that push `Meiiie-1B v4` to `Qwen3.5-4B` parity in Vietnamese:
  1. Stage 1 — `allenai/sciq` (11,679 CC-BY Physics/Chemistry/Biology causal Q&A + explanations):
     Synthesizes crisp Vietnamese `<nghi>...</nghi>` causal science traces and deterministically
     verifies exact choice match (`A/B/C/D`) + zero AI slop / zero convert.
  2. Stage 2 — `allenai/ai2_arc` (`ARC-Challenge` + `ARC-Easy` train, ~3,370 tricky causal science
     reasoning problems, CC-BY): deterministically verified Vietnamese `<nghi>` reasoning traces.
  3. Stage 3 — OpenStax CC-BY-4.0 Expansion (`Daniel-P-Gonzalez/CCOpenBooks`, passages 20,000..45,000,
     25,000 MORE university STEM textbook passages in rolling 2,500-passage shards -> ~9M pure LaTeX tokens).
  4. Stage 4 — Vietnamese Cultural Satire & Active-Reading Reasoning (`0%` AI slop, Nam Cao / Vu Trong Phung
     understated dry-wit DNA): feeds our verified pure-Vietnamese World Satire & Literary Classics passages
     to generate incisive literary/human-psychology active-reading Q&A gated by `audit_vietnamese_satire_and_stem`.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import random
import re
import shutil
import time
from typing import Any

from meiiie.build_satire_and_stem_transcreate_v2 import (
    audit_vietnamese_satire_and_stem,
    build_stem_transcreate_prompt,
)
from meiiie.build_vn_quality_classifier_g4 import _upload_to_drive
from meiiie.build_vn_stem_and_wit_megafactory import (
    _safe_split_stem_text,
    _write_zst_jsonl,
)

_MC_LETTER_RE = re.compile(r"<dap_an>\s*([A-E])\s*</dap_an>", re.IGNORECASE)
_TAG_DE_RE = re.compile(r"<de_bai>([\s\S]*?)</de_bai>", re.IGNORECASE)
_TAG_NGHI_RE = re.compile(r"<nghi>([\s\S]*?)</nghi>", re.IGNORECASE)
_TAG_TL_RE = re.compile(r"<tra_loi>([\s\S]*?)</tra_loi>", re.IGNORECASE)


def verify_vietnamese_science_mc(raw_output: str, gold_letter: str) -> dict[str, Any] | None:
    """Deterministically verify Vietnamese causal science MC `<nghi>` trace + exact choice letter."""
    text = (raw_output or "").strip()
    if not text or "\u2014" in text:
        return None
    m_ans = _MC_LETTER_RE.search(text)
    m_q = _TAG_DE_RE.search(text)
    m_nghi = _TAG_NGHI_RE.search(text)
    m_tl = _TAG_TL_RE.search(text)
    if not (m_ans and m_q and m_nghi and m_tl):
        return None
    if m_ans.group(1).upper() != gold_letter.upper():
        return None
    q_vi = m_q.group(1).strip()
    nghi_vi = m_nghi.group(1).strip()
    tl_vi = m_tl.group(1).strip()
    if len(q_vi) < 25 or len(nghi_vi) < 40 or len(tl_vi) < 12:
        return None
    lint = audit_vietnamese_satire_and_stem(f"{q_vi}\n{nghi_vi}\n{tl_vi}", mode="stem")
    if not lint.passed:
        return None
    return {
        "question_vi": q_vi,
        "nghi_vi": nghi_vi,
        "answer_vi": tl_vi,
        "gold_letter": gold_letter.upper(),
        "lint_score": lint.score,
    }


def _science_mc_system_prompt() -> str:
    return (
        "Bạn là giáo sư khoa học tự nhiên (Vật lý, Hóa học, Sinh học) người Việt giảng bài cực sáng rõ, "
        "đi thẳng vào cơ chế nhân quả (vì sao đúng, vì sao các phương án khác sai).\n"
        "Hãy dịch câu hỏi trắc nghiệm sang tiếng Việt tự nhiên, lập luận cơ chế khoa học trong `<nghi>...</nghi>`, "
        "trả lời gọn trong `<tra_loi>...</tra_loi>` và ghi ĐÚNG 1 chữ cái đáp án trong `<dap_an>A/B/C/D</dap_an>`.\n\n"
        "QUY TẮC:\n"
        "1. Đúng 4 thẻ: `<de_bai>...</de_bai>`, `<nghi>...</nghi>`, `<tra_loi>...</tra_loi>`, `<dap_an>X</dap_an>`.\n"
        "2. Giữ nguyên ký hiệu hóa học, công thức, đơn vị SI. CẤM gạch ngang dài '—', CẤM AI slop ('không chỉ... mà còn...'), CẤM để sót tiếng Anh."
    )


def _satire_qa_system_prompt() -> str:
    return (
        "Bạn là nhà phê bình văn học kiêm người đối thoại tiếng Việt cực sắc sảo, thấm nhuần chất duyên ngầm, "
        "châm biếm tiết chế và thấu hiểu nhân tình của Nam Cao và Vũ Trọng Phụng.\n"
        "Từ đoạn văn kinh điển dưới đây, hãy tạo ĐÚNG 1 cặp hỏi-đáp tiếng Việt tinh tế (hỏi về nghịch lý tâm lý, "
        "nét mỉa mai ẩn sau chi tiết đời sống, hoặc câu đùa duyên ngầm của đoạn văn).\n\n"
        "QUY TẮC TUYỆT ĐỐI:\n"
        "1. Định dạng đúng 2 thẻ: `<hoi>Câu hỏi tự nhiên, sắc sảo như người Việt trò chuyện</hoi>` và "
        "`<dap>Câu trả lời gọn 2-5 câu, thông minh, tiết chế, có duyên ngầm, tuyệt đối không giảng đạo lý</dap>`.\n"
        "2. CẤM gạch ngang dài '—', CẤM danh sách gạch đầu dòng, CẤM từ convert Hán-Việt, CẤM AI slop "
        "('không chỉ... mà còn...', 'giá trị nhân văn sâu sắc', 'rút ra bài học')."
    )


def verify_satire_qa(raw_output: str) -> dict[str, Any] | None:
    text = (raw_output or "").strip()
    if not text or "\u2014" in text:
        return None
    m_h = re.search(r"<hoi>([\s\S]*?)</hoi>", text, re.IGNORECASE)
    m_d = re.search(r"<dap>([\s\S]*?)</dap>", text, re.IGNORECASE)
    if not (m_h and m_d):
        return None
    h, d = m_h.group(1).strip(), m_d.group(1).strip()
    if len(h) < 25 or len(d) < 140:
        return None
    rep = audit_vietnamese_satire_and_stem(f"{h}\n\n{d}", mode="satire")
    if not rep.passed:
        return None
    return {"question_vi": h, "answer_vi": d, "lint_score": rep.score}


def run_factory(args: argparse.Namespace) -> None:
    from datasets import load_dataset
    from vllm import SamplingParams
    import zstandard as zstd

    from meiiie.build_qwen4_dual_gold_blackwell import build_turbo_vllm

    out_dir = pathlib.Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rclone_bin = shutil.which("rclone") or "rclone"

    print(f"[sci-wit-v2] Loading {args.model} (kv={args.kv_cache_dtype}, mtp=True, max_len={args.max_model_len})...", flush=True)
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
    max_p_toks = max(1024, args.max_model_len - 1300)

    def _chat(messages: list[dict[str, str]]) -> str:
        for kw in ({"enable_thinking": False}, {}):
            try:
                return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **kw)
            except TypeError:
                continue
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    rng = random.Random(20261206)
    summary: dict[str, Any] = {"profile": profile, "stages": {}}
    sys_mc = _science_mc_system_prompt()

    # =========================================================================
    # STAGE 1: allenai/sciq (11,679 Causal Science MC + Support -> Verified <nghi>)
    # =========================================================================
    if args.sciq_max > 0:
        t0 = time.perf_counter()
        ds_sciq = load_dataset("allenai/sciq", split="train")
        items: list[dict[str, Any]] = []
        prompts: list[str] = []
        for idx, row in enumerate(ds_sciq):
            if len(items) >= args.sciq_max:
                break
            opts = [row["correct_answer"], row["distractor1"], row["distractor2"], row["distractor3"]]
            order = list(range(4))
            rng.shuffle(order)
            gold_idx = order.index(0)
            gold_letter = "ABCD"[gold_idx]
            choices_str = "\n".join(f"{'ABCD'[i]}. {opts[order[i]]}" for i in range(4))
            sup = (row.get("support") or "").strip()[:700]
            u_msg = f"Câu hỏi khoa học:\n{row['question']}\n\nCác lựa chọn:\n{choices_str}"
            if sup:
                u_msg += f"\n\nGợi ý cơ chế khoa học (tài liệu tham khảo):\n{sup}"
            p_str = _chat([{"role": "system", "content": sys_mc}, {"role": "user", "content": u_msg}])
            if len(tok.encode(p_str)) <= max_p_toks:
                items.append({"id": f"sciq_{idx:05d}", "gold_letter": gold_letter})
                prompts.append(p_str)
        outs = llm.generate(prompts, SamplingParams(temperature=0.1, top_p=0.90, max_tokens=768), use_tqdm=False)
        verified = []
        for it, o in zip(items, outs):
            res = verify_vietnamese_science_mc(o.outputs[0].text if o.outputs else "", it["gold_letter"])
            if res is not None:
                verified.append({"id": it["id"], "license": "CC-BY-3.0 (SciQ)", **res})
        f_out = out_dir / "vn_sciq_verified_nghi_v1.jsonl.zst"
        _write_zst_jsonl(verified, f_out)
        if args.drive_root:
            _upload_to_drive(f_out, f"{args.drive_root}/rlvr_science_vi_v1", rclone_bin, args.rclone_conf, compress=False)
        summary["stages"]["sciq_verified_nghi"] = {
            "total": len(items),
            "verified": len(verified),
            "verify_rate": round(len(verified) / max(len(items), 1), 4),
            "elapsed_sec": round(time.perf_counter() - t0, 1),
        }
        print(f"[sci-wit-v2][SciQ] DONE: {json.dumps(summary['stages']['sciq_verified_nghi'])}", flush=True)

    # =========================================================================
    # STAGE 2: allenai/ai2_arc (ARC-Challenge + ARC-Easy train -> Verified <nghi>)
    # =========================================================================
    if args.run_arc:
        t0 = time.perf_counter()
        items_arc: list[dict[str, Any]] = []
        prompts_arc: list[str] = []
        for cfg in ("ARC-Challenge", "ARC-Easy"):
            ds_arc = load_dataset("allenai/ai2_arc", cfg, split="train")
            for idx, row in enumerate(ds_arc):
                labels = row["choices"]["label"]
                texts = row["choices"]["text"]
                ans_key = str(row["answerKey"]).strip().upper()
                # Normalize numeric labels (1/2/3/4 -> A/B/C/D)
                map_num = {"1": "A", "2": "B", "3": "C", "4": "D", "5": "E"}
                norm_labels = [map_num.get(str(l).strip(), str(l).strip().upper()) for l in labels]
                gold_l = map_num.get(ans_key, ans_key)
                if gold_l not in ("A", "B", "C", "D", "E"):
                    continue
                choices_str = "\n".join(f"{l}. {t}" for l, t in zip(norm_labels, texts))
                u_msg = f"Câu hỏi suy luận khoa học ({cfg}):\n{row['question']}\n\nCác lựa chọn:\n{choices_str}"
                p_str = _chat([{"role": "system", "content": sys_mc}, {"role": "user", "content": u_msg}])
                if len(tok.encode(p_str)) <= max_p_toks:
                    items_arc.append({"id": f"{cfg.lower()}_{idx:04d}", "gold_letter": gold_l})
                    prompts_arc.append(p_str)
        outs_arc = llm.generate(prompts_arc, SamplingParams(temperature=0.1, top_p=0.90, max_tokens=768), use_tqdm=False)
        verified_arc = []
        for it, o in zip(items_arc, outs_arc):
            res = verify_vietnamese_science_mc(o.outputs[0].text if o.outputs else "", it["gold_letter"])
            if res is not None:
                verified_arc.append({"id": it["id"], "license": "CC-BY-SA-4.0 (AI2-ARC)", **res})
        f_arc = out_dir / "vn_arc_verified_nghi_v1.jsonl.zst"
        _write_zst_jsonl(verified_arc, f_arc)
        if args.drive_root:
            _upload_to_drive(f_arc, f"{args.drive_root}/rlvr_science_vi_v1", rclone_bin, args.rclone_conf, compress=False)
        summary["stages"]["arc_verified_nghi"] = {
            "total": len(items_arc),
            "verified": len(verified_arc),
            "verify_rate": round(len(verified_arc) / max(len(items_arc), 1), 4),
            "elapsed_sec": round(time.perf_counter() - t0, 1),
        }
        print(f"[sci-wit-v2][ARC] DONE: {json.dumps(summary['stages']['arc_verified_nghi'])}", flush=True)

    # =========================================================================
    # STAGE 3: OpenStax CC-BY-4.0 Expansion (passages 20,000 -> 45,000)
    # =========================================================================
    if args.stem_total > 0:
        t0 = time.perf_counter()
        stem_dir = out_dir / "openstax_wave2"
        stem_dir.mkdir(parents=True, exist_ok=True)
        ds = load_dataset("Daniel-P-Gonzalez/CCOpenBooks", split="train", streaming=True)
        seen = 0
        collected = 0
        shard_idx = args.stem_start_shard
        tot_passed = 0
        tot_tokens = 0
        buf: list[dict[str, Any]] = []

        def _flush(items_b: list[dict[str, Any]], s_i: int) -> tuple[int, int]:
            v_items, ps = [], []
            for it in items_b:
                p_str = _chat([
                    {"role": "system", "content": build_stem_transcreate_prompt(it["subject"])},
                    {"role": "user", "content": f"Dịch chính xác đoạn sách giáo khoa khoa học sau sang tiếng Việt (giữ nguyên LaTeX và số liệu):\n\n{it['source_text']}"},
                ])
                if len(tok.encode(p_str)) <= max_p_toks:
                    v_items.append(it)
                    ps.append(p_str)
            if not ps:
                return 0, 0
            outs = llm.generate(ps, SamplingParams(temperature=0.15, top_p=0.90, max_tokens=1200), use_tqdm=False)
            passed = []
            for it, o in zip(v_items, outs):
                vi = (o.outputs[0].text if o.outputs else "").strip()
                rep = audit_vietnamese_satire_and_stem(vi, source_text=it["source_text"], mode="stem")
                if rep.passed:
                    passed.append({**it, "text": vi, "lint_score": rep.score})
            sf = stem_dir / f"vn_openstax_stem_mega_shard_{s_i:04d}.jsonl.zst"
            _write_zst_jsonl(passed, sf)
            toks = int(sum(len(r["text"]) for r in passed) / 4.2)
            print(f"[sci-wit-v2][OpenStax shard {s_i:04d}] passed={len(passed)}/{len(v_items)} (~{toks/1e3:.0f}k tok)", flush=True)
            if args.drive_root:
                _upload_to_drive(sf, f"{args.drive_root}/openstax_stem_vi_megafactory", rclone_bin, args.rclone_conf, compress=False)
            return len(passed), toks

        for row in ds:
            txt = (row.get("text") or row.get("content") or "").strip()
            if len(txt) < 450:
                continue
            subject = str(row.get("subject") or row.get("book") or row.get("title") or "Khoa học tự nhiên (OpenStax)")[:120]
            for ch in _safe_split_stem_text(txt, min_chars=500, max_chars=1800, limit=8):
                seen += 1
                if seen <= args.stem_skip:
                    continue
                buf.append({"passage_id": seen, "subject": subject, "source_text": ch, "license": "CC-BY-4.0 (OpenStax)"})
                collected += 1
                if len(buf) >= args.stem_shard_size:
                    shard_idx += 1
                    pc, pt = _flush(buf, shard_idx)
                    tot_passed += pc
                    tot_tokens += pt
                    buf = []
                if collected >= args.stem_total:
                    break
            if collected >= args.stem_total:
                break
        if buf:
            shard_idx += 1
            pc, pt = _flush(buf, shard_idx)
            tot_passed += pc
            tot_tokens += pt
        summary["stages"]["openstax_wave2"] = {
            "requested": collected,
            "passed": tot_passed,
            "est_tokens": tot_tokens,
            "elapsed_sec": round(time.perf_counter() - t0, 1),
        }

    # =========================================================================
    # STAGE 4: Vietnamese Satire & Active-Reading Literary Wit Q&A (from Waves 1-3)
    # =========================================================================
    if args.run_satire_qa:
        t0 = time.perf_counter()
        sat_dir = out_dir / "satire_src"
        sat_dir.mkdir(parents=True, exist_ok=True)
        if args.drive_root:
            import subprocess
            subprocess.run([rclone_bin, "--config", args.rclone_conf, "copy", f"{args.drive_root}/literary_and_stem_gold_v2", str(sat_dir)], check=False)
        passages: list[dict[str, Any]] = []
        dctx = zstd.ZstdDecompressor()
        for f in sorted(sat_dir.glob("*.jsonl.zst")):
            with f.open("rb") as fp, dctx.stream_reader(fp) as r:
                for ln in r.read().decode("utf-8", "replace").splitlines():
                    if not ln.strip():
                        continue
                    try:
                        obj = json.loads(ln)
                        if len(obj.get("text", "")) >= 300:
                            passages.append(obj)
                    except Exception:
                        continue
        sys_wit = _satire_qa_system_prompt()
        v_p, p_list = [], []
        for obj in passages:
            p_str = _chat([
                {"role": "system", "content": sys_wit},
                {"role": "user", "content": f"Tác giả: {obj.get('author','Kinh điển')}\n\nĐoạn văn:\n{obj['text'][:1600]}"},
            ])
            if len(tok.encode(p_str)) <= max_p_toks:
                v_p.append(obj)
                p_list.append(p_str)
        qa_rows = []
        if p_list:
            outs_qa = llm.generate(p_list, SamplingParams(temperature=0.45, top_p=0.90, max_tokens=512), use_tqdm=False)
            for obj, o in zip(v_p, outs_qa):
                parsed = verify_satire_qa(o.outputs[0].text if o.outputs else "")
                if parsed is not None:
                    qa_rows.append({"author": obj.get("author", ""), "title": obj.get("title", ""), **parsed})
        f_qa = out_dir / "vn_satire_active_reading_qa_v1.jsonl.zst"
        _write_zst_jsonl(qa_rows, f_qa)
        if args.drive_root:
            _upload_to_drive(f_qa, f"{args.drive_root}/sft_and_rlvr", rclone_bin, args.rclone_conf, compress=False)
        summary["stages"]["satire_active_reading_qa"] = {
            "total": len(v_p),
            "passed": len(qa_rows),
            "pass_rate": round(len(qa_rows) / max(len(v_p), 1), 4),
            "elapsed_sec": round(time.perf_counter() - t0, 1),
        }
        print(f"[sci-wit-v2][Satire-QA] DONE: {json.dumps(summary['stages']['satire_active_reading_qa'])}", flush=True)

    rep = out_dir / "science_wit_factory_v2_report.json"
    rep.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.drive_root:
        _upload_to_drive(rep, f"{args.drive_root}/rlvr_science_vi_v1", rclone_bin, args.rclone_conf, compress=False)
    print(f"[sci-wit-v2] ALL DONE: {json.dumps(summary, ensure_ascii=False)}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Qwen4-MTP Deep Causal Science + Verified Reasoning + Satire Wit Factory v2")
    p.add_argument("--model", default="Qwen/Qwen4-35B-A3B-FP8")
    p.add_argument("--output-dir", default="/content/meiiie_lab/science_wit_v2")
    p.add_argument("--gpu-util", type=float, default=0.90)
    p.add_argument("--max-model-len", type=int, default=6144)
    p.add_argument("--kv-cache-dtype", default="nvfp4")
    p.add_argument("--sciq-max", type=int, default=11679)
    p.add_argument("--run-arc", action="store_true", default=True)
    p.add_argument("--stem-skip", type=int, default=20000)
    p.add_argument("--stem-total", type=int, default=25000)
    p.add_argument("--stem-shard-size", type=int, default=2500)
    p.add_argument("--stem-start-shard", type=int, default=10)
    p.add_argument("--run-satire-qa", action="store_true", default=True)
    p.add_argument("--drive-root", default="meiiie_gdrive:Meiiie_Data_Vault")
    p.add_argument("--rclone-conf", default="/root/.config/rclone/rclone.conf")
    run_factory(p.parse_args())


if __name__ == "__main__":
    main()
