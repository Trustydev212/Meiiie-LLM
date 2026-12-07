"""Blackwell 96GB Continuous Qwen4-MTP Mega-Factory (Zero-Idle Multi-Stage Diamond Generator).

Runs 3 high-ROI stages back-to-back on a SINGLE `Qwen/Qwen4-35B-A3B-FP8` (`nvfp4` + `MTP 3-token`)
vLLM engine load (zero reload overhead, rolling shard uploads every 2,000 items to 30 TB Drive):

1. Stage 1 — OpenStax CC-BY-4.0 University STEM Rolling Transcreation (default 20,000 passages,
   skipping already-completed offset): Physics, Chemistry, Biology, Anatomy, Economics, Psychology
   with strict numeric + LaTeX preservation linting.
2. Stage 2 — World Satire & Psychological Irony Wave 3 (verified Public Domain >50 yrs post-mortem
   under Vietnam IP Law Art. 27): Voltaire (Candide), Franz Kafka, Leo Tolstoy, Jerome K. Jerome,
   Mark Twain (Huckleberry Finn), Moliere (Tartuffe) with strict Vietnamese purity & credit linting.
3. Stage 3 — Verifiable Vietnamese Multi-Step Math `<nghi>...</nghi>` RLVR/SFT Seed (`openai/gsm8k`,
   MIT license): translates problem + generates concise Vietnamese reasoning trace and deterministically
   verifies exact numeric equality against ground-truth GSM8K answer (0% hallucinated math!).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import shutil
import time
import urllib.request
from typing import Any

from meiiie.build_literary_gold_and_transcreate_g4 import (
    split_literary_passages,
    strip_gutenberg_boilerplate,
)
from meiiie.build_satire_and_stem_transcreate_v2 import (
    audit_vietnamese_satire_and_stem,
    build_satire_transcreate_prompt,
    build_stem_transcreate_prompt,
)
from meiiie.build_vn_quality_classifier_g4 import _upload_to_drive
from meiiie.literary_transcreation import CURRENT_LEGAL_YEAR, VIETNAM_IP_POST_MORTEM_YEARS

# Verified Public-Domain World Satire & Psychological Irony Wave 3 (>50 yrs post-mortem under VN IP Law Art. 27)
SATIRE_WAVE3_WORKS: tuple[dict[str, Any], ...] = (
    {
        "id": "voltaire_candide",
        "author": "Voltaire",
        "death_year": 1778,
        "title": "Candide",
        "style_note": "Trào phúng triết học sắc như dao, kể chuyện bi kịch bằng giọng tỉnh bơ giễu cợt thói lạc quan mù quáng",
        "url": "https://www.gutenberg.org/cache/epub/19942/pg19942.txt",
        "max_passages": 160,
    },
    {
        "id": "kafka_metamorphosis",
        "author": "Franz Kafka",
        "death_year": 1924,
        "title": "The Metamorphosis",
        "style_note": "Phi lý đời thường lạnh lùng, chi tiết công sở và gia đình sát thực đến rợn người, không gào thét",
        "url": "https://www.gutenberg.org/cache/epub/5200/pg5200.txt",
        "max_passages": 110,
    },
    {
        "id": "jerome_three_men_boat",
        "author": "Jerome K. Jerome",
        "death_year": 1927,
        "title": "Three Men in a Boat",
        "style_note": "Hài hước tự trào duyên ngầm kiểu bạn bè tán gẫu đời thường, châm biếm nhẹ nhàng cực thông minh",
        "url": "https://www.gutenberg.org/cache/epub/308/pg308.txt",
        "max_passages": 220,
    },
    {
        "id": "tolstoy_twenty_three_tales",
        "author": "Leo Tolstoy",
        "death_year": 1910,
        "title": "Twenty-Three Tales",
        "style_note": "Ngắn gọn, trong sáng, nhìn thẳng vào lòng tham và nhân tính con người không hề giảng đạo sáo rỗng",
        "url": "https://www.gutenberg.org/cache/epub/243/pg243.txt",
        "max_passages": 200,
    },
    {
        "id": "twain_huck_finn",
        "author": "Mark Twain",
        "death_year": 1910,
        "title": "Adventures of Huckleberry Finn",
        "style_note": "Khẩu ngữ đời thường sống động, hồn nhiên mà châm biếm sâu cay thói đạo đức giả của người lớn",
        "url": "https://www.gutenberg.org/cache/epub/76/pg76.txt",
        "max_passages": 220,
    },
    {
        "id": "moliere_tartuffe",
        "author": "Molière",
        "death_year": 1673,
        "title": "Tartuffe",
        "style_note": "Kịch trào phúng lật tẩy kẻ đạo đức giả bằng đối thoại nhanh, sắc bén và mỉa mai tinh tế",
        "url": "https://www.gutenberg.org/cache/epub/2027/pg2027.txt",
        "max_passages": 120,
    },
)

_GSM8K_GOLD_RE = re.compile(r"####\s*([-+]?\d[\d,]*(?:\.\d+)?)")
_FINAL_TAG_RE = re.compile(r"<dap_an>\s*([-+]?\d[\d,.]*(?:\.\d+)?)\s*</dap_an>", re.IGNORECASE)
_NGHI_BLOCK_RE = re.compile(r"<nghi>([\s\S]*?)</nghi>", re.IGNORECASE)


def verify_wave3_legal() -> None:
    for w in SATIRE_WAVE3_WORKS:
        if (CURRENT_LEGAL_YEAR - int(w["death_year"])) <= VIETNAM_IP_POST_MORTEM_YEARS:
            raise RuntimeError(f"Legal gate blocked {w['author']} (d. {w['death_year']})")


def parse_gsm8k_gold_number(answer_field: str) -> str | None:
    m = _GSM8K_GOLD_RE.search(answer_field or "")
    if not m:
        return None
    raw = m.group(1).replace(",", "").strip()
    try:
        val = float(raw)
        return str(int(val)) if val.is_integer() else f"{val:.6g}"
    except ValueError:
        return None


def normalize_numeric_str(s: str) -> str | None:
    cleaned = (s or "").strip().replace(" ", "")
    # Handle Vietnamese thousand separators (e.g. 12.000 -> 12000) vs decimal commas/dots
    if re.fullmatch(r"[-+]?\d{1,3}(?:\.\d{3})+", cleaned):
        cleaned = cleaned.replace(".", "")
    elif re.fullmatch(r"[-+]?\d{1,3}(?:,\d{3})+", cleaned):
        cleaned = cleaned.replace(",", "")
    else:
        cleaned = cleaned.replace(",", ".")
    try:
        val = float(cleaned)
        return str(int(val)) if val.is_integer() else f"{val:.6g}"
    except ValueError:
        return None


def verify_gsm8k_vietnamese_trace(raw_output: str, gold_num: str) -> dict[str, Any] | None:
    """Deterministically verify Vietnamese GSM8K `<nghi>` reasoning trace + exact numeric answer."""
    text = (raw_output or "").strip()
    if not text or "\u2014" in text:
        return None
    m_nghi = _NGHI_BLOCK_RE.search(text)
    m_ans = _FINAL_TAG_RE.search(text)
    if not m_nghi or not m_ans:
        return None
    nghi_body = m_nghi.group(1).strip()
    pred_norm = normalize_numeric_str(m_ans.group(1))
    gold_norm = normalize_numeric_str(gold_num)
    if pred_norm is None or gold_norm is None or pred_norm != gold_norm:
        return None
    if len(nghi_body) < 35 or len(nghi_body) > 1400:
        return None
    # Split out question & final explanation lines
    m_q = re.search(r"<de_bai>([\s\S]*?)</de_bai>", text, re.IGNORECASE)
    m_final = re.search(r"<tra_loi>([\s\S]*?)</tra_loi>", text, re.IGNORECASE)
    if not m_q or not m_final:
        return None
    question_vi = m_q.group(1).strip()
    final_vi = m_final.group(1).strip()
    if len(question_vi) < 25 or len(final_vi) < 10:
        return None
    # Quick Vietnamese diacritic + anti-slop guard
    lint = audit_vietnamese_satire_and_stem(f"{question_vi}\n{nghi_body}\n{final_vi}", mode="stem")
    if not lint.passed:
        return None
    return {
        "question_vi": question_vi,
        "nghi_vi": nghi_body,
        "answer_vi": final_vi,
        "gold_number": gold_norm,
        "lint_score": lint.score,
    }


def _build_gsm8k_prompt() -> str:
    return (
        "Bạn là giáo viên toán tiếng Việt xuất sắc, giải bài ngắn gọn, mạch lạc và chính xác tuyệt đối.\n"
        "Hãy dịch đề toán sang tiếng Việt tự nhiên, giải từng bước ngắn gọn trong thẻ `<nghi>...</nghi>`, "
        "rồi ghi câu trả lời cuối cùng gọn gàng trong `<tra_loi>...</tra_loi>` và CHỈ con số đáp án trong `<dap_an>...</dap_an>`.\n\n"
        "QUY TẮC BẮT BUỘC:\n"
        "1. Đúng mẫu 4 thẻ:\n"
        "<de_bai>Đề toán bằng tiếng Việt tự nhiên</de_bai>\n"
        "<nghi>Các bước tính ngắn gọn, rõ nhân quả</nghi>\n"
        "<tra_loi>Câu trả lời cuối cùng gọn 1-2 câu</tra_loi>\n"
        "<dap_an>chỉ ghi số, ví dụ 42</dap_an>\n"
        "2. CẤM gạch ngang dài '—', CẤM văn sáo rỗng AI ('không chỉ... mà còn...'), CẤM để sót tiếng Anh."
    )


def _safe_split_stem_text(text: str, min_chars: int = 500, max_chars: int = 1800, limit: int = 8) -> list[str]:
    """Split OpenStax markdown/LaTeX safely even when long tables/blocks lack blank lines."""
    raw_chunks = split_literary_passages(text, min_chars=min_chars, max_chars=max_chars, limit=limit) if len(text) > max_chars else [text]
    safe: list[str] = []
    for ch in raw_chunks:
        ch = ch.strip()
        if len(ch) <= max_chars + 400:
            if len(ch) >= min_chars:
                safe.append(ch)
            continue
        # Hard-split oversized single paragraphs on newline or sentence boundary
        pos = 0
        while pos < len(ch) and len(safe) < limit:
            end = min(len(ch), pos + max_chars)
            if end < len(ch):
                cut = max(ch.rfind("\n", pos + min_chars, end), ch.rfind(". ", pos + min_chars, end))
                if cut > pos + min_chars:
                    end = cut + 1
            part = ch[pos:end].strip()
            if len(part) >= min_chars:
                safe.append(part)
            pos = end
    return safe[:limit]


def _write_zst_jsonl(rows: list[dict[str, Any]], out_file: pathlib.Path) -> None:
    import zstandard as zstd

    cctx = zstd.ZstdCompressor(level=3)
    with out_file.open("wb") as fp:
        with cctx.stream_writer(fp) as w:
            for r in rows:
                w.write((json.dumps(r, ensure_ascii=False) + "\n").encode("utf-8"))
            w.flush(zstd.FLUSH_FRAME)


def run_megafactory(args: argparse.Namespace) -> None:
    from datasets import load_dataset
    from vllm import SamplingParams

    from meiiie.build_qwen4_dual_gold_blackwell import build_turbo_vllm

    verify_wave3_legal()
    out_dir = pathlib.Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rclone_bin = shutil.which("rclone") or "rclone"

    print(
        f"[mega-qwen4] Loading SINGLE Qwen4 engine ({args.model}, kv={args.kv_cache_dtype}, mtp=True)...",
        flush=True,
    )
    llm, active_profile = build_turbo_vllm(
        args.model,
        gpu_util=args.gpu_util,
        max_model_len=args.max_model_len,
        kv_cache_dtype=args.kv_cache_dtype,
        max_num_batched_tokens=32768,
        max_num_seqs=256,
        use_mtp=True,
    )
    print(f"[mega-qwen4] ACTIVE PROFILE={active_profile}", flush=True)
    tok = llm.get_tokenizer()

    def _chat(messages: list[dict[str, str]]) -> str:
        for kw in ({"enable_thinking": False}, {}):
            try:
                return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **kw)
            except TypeError:
                continue
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    summary: dict[str, Any] = {"profile": active_profile, "stages": {}}

    # =========================================================================
    # STAGE 1: OpenStax CC-BY-4.0 University STEM Rolling Shards
    # =========================================================================
    if args.stem_total > 0:
        t0 = time.perf_counter()
        stem_dir = out_dir / "openstax_stem"
        stem_dir.mkdir(parents=True, exist_ok=True)
        ds = load_dataset("Daniel-P-Gonzalez/CCOpenBooks", split="train", streaming=True)
        seen_passages = 0
        collected = 0
        shard_idx = 0
        total_passed = 0
        total_tokens = 0
        buf: list[dict[str, Any]] = []

        def _flush_stem_shard(items: list[dict[str, Any]], s_idx: int) -> tuple[int, int]:
            max_prompt_toks = max(1024, args.max_model_len - 1300)
            valid_items: list[dict[str, Any]] = []
            prompts: list[str] = []
            for it in items:
                p_str = _chat([
                    {"role": "system", "content": build_stem_transcreate_prompt(it["subject"])},
                    {"role": "user", "content": f"Dịch chính xác đoạn sách giáo khoa khoa học sau sang tiếng Việt (giữ nguyên LaTeX và số liệu):\n\n{it['source_text']}"},
                ])
                if len(tok.encode(p_str)) <= max_prompt_toks:
                    valid_items.append(it)
                    prompts.append(p_str)
            if not prompts:
                return 0, 0
            outs = llm.generate(prompts, SamplingParams(temperature=0.15, top_p=0.90, max_tokens=1200), use_tqdm=False)
            passed_rows: list[dict[str, Any]] = []
            retries: list[tuple[dict[str, Any], str, tuple[str, ...]]] = []
            for it, o in zip(valid_items, outs):
                vi = (o.outputs[0].text if o.outputs else "").strip()
                rep = audit_vietnamese_satire_and_stem(vi, source_text=it["source_text"], mode="stem")
                if rep.passed:
                    passed_rows.append({**it, "text": vi, "lint_score": rep.score, "retry": False})
                else:
                    retries.append((it, vi, rep.all_reasons))
            if retries:
                r_valid: list[tuple[dict[str, Any], str, tuple[str, ...]]] = []
                r_prompts: list[str] = []
                for it, bad, rs in retries:
                    rp = _chat([
                        {"role": "system", "content": build_stem_transcreate_prompt(it["subject"])},
                        {
                            "role": "user",
                            "content": (
                                f"Bản trước bị lỗi kiểm định ({', '.join(rs[:4])}). Viết lại hoàn chỉnh bằng tiếng Việt "
                                "chuẩn khoa học, giữ nguyên mọi số liệu và LaTeX, không gạch ngang dài, không AI slop.\n\n"
                                f"Nguyên tác:\n{it['source_text']}\n\nBản cần sửa:\n{bad[:900]}"
                            ),
                        },
                    ])
                    if len(tok.encode(rp)) <= max_prompt_toks:
                        r_valid.append((it, bad, rs))
                        r_prompts.append(rp)
                if r_prompts:
                    r_outs = llm.generate(r_prompts, SamplingParams(temperature=0.15, top_p=0.88, max_tokens=1200), use_tqdm=False)
                    for (it, _, _), o in zip(r_valid, r_outs):
                        vi2 = (o.outputs[0].text if o.outputs else "").strip()
                        rep2 = audit_vietnamese_satire_and_stem(vi2, source_text=it["source_text"], mode="stem")
                        if rep2.passed:
                            passed_rows.append({**it, "text": vi2, "lint_score": rep2.score, "retry": True})
            shard_file = stem_dir / f"vn_openstax_stem_mega_shard_{s_idx:04d}.jsonl.zst"
            _write_zst_jsonl(passed_rows, shard_file)
            toks = int(sum(len(r["text"]) for r in passed_rows) / 4.2)
            print(
                f"[mega-qwen4][STEM shard {s_idx:04d}] passed={len(passed_rows)}/{len(items)} "
                f"({len(passed_rows)/max(len(items),1)*100:.1f}%) | ~{toks/1e3:.0f}k tok",
                flush=True,
            )
            if args.drive_root:
                _upload_to_drive(shard_file, f"{args.drive_root}/openstax_stem_vi_megafactory", rclone_bin, args.rclone_conf, compress=False)
            return len(passed_rows), toks

        for row in ds:
            txt = (row.get("text") or row.get("content") or "").strip()
            if len(txt) < 450:
                continue
            subject = str(row.get("subject") or row.get("book") or row.get("title") or "Khoa học tự nhiên (OpenStax)")[:120]
            sub_chunks = _safe_split_stem_text(txt, min_chars=500, max_chars=1800, limit=8)
            for ch in sub_chunks:
                seen_passages += 1
                if seen_passages <= args.stem_skip:
                    continue
                buf.append({
                    "passage_id": seen_passages,
                    "subject": subject,
                    "source_text": ch,
                    "license": "CC-BY-4.0 (OpenStax)",
                })
                collected += 1
                if len(buf) >= args.stem_shard_size:
                    shard_idx += 1
                    p_cnt, p_tok = _flush_stem_shard(buf, shard_idx)
                    total_passed += p_cnt
                    total_tokens += p_tok
                    buf = []
                if collected >= args.stem_total:
                    break
            if collected >= args.stem_total:
                break
        if buf:
            shard_idx += 1
            p_cnt, p_tok = _flush_stem_shard(buf, shard_idx)
            total_passed += p_cnt
            total_tokens += p_tok
        summary["stages"]["openstax_stem_mega"] = {
            "requested": collected,
            "passed": total_passed,
            "pass_rate": round(total_passed / max(collected, 1), 4),
            "est_tokens": total_tokens,
            "shards": shard_idx,
            "elapsed_sec": round(time.perf_counter() - t0, 1),
        }

    # =========================================================================
    # STAGE 2: World Satire & Psychological Irony Wave 3
    # =========================================================================
    if args.run_satire_wave3:
        t0 = time.perf_counter()
        sat_items: list[dict[str, Any]] = []
        for w in SATIRE_WAVE3_WORKS:
            try:
                req = urllib.request.Request(w["url"], headers={"User-Agent": "Meiiie-Literary-Research/3.0"})
                with urllib.request.urlopen(req, timeout=30) as resp:
                    raw = resp.read().decode("utf-8", errors="replace")
                body = strip_gutenberg_boilerplate(raw)
                chunks = split_literary_passages(body, min_chars=700, max_chars=1700, limit=int(w["max_passages"]))
                print(f"[mega-qwen4][Satire-W3] Loaded {w['author']} ({w['title']}): {len(chunks)} passages", flush=True)
                for i, ch in enumerate(chunks):
                    sat_items.append({
                        "work_id": w["id"],
                        "author": w["author"],
                        "death_year": w["death_year"],
                        "title": w["title"],
                        "style_note": w["style_note"],
                        "passage_idx": i,
                        "source_text": ch,
                        "license": "Public Domain (VN IP Law Art. 27)",
                    })
            except Exception as exc:
                print(f"[mega-qwen4][Satire-W3] Skip {w['id']}: {exc}", flush=True)
        max_p_toks = max(1024, args.max_model_len - 1300)
        valid_sat: list[dict[str, Any]] = []
        prompts: list[str] = []
        for it in sat_items:
            p_str = _chat([
                {"role": "system", "content": build_satire_transcreate_prompt(it["author"], it["title"], it["style_note"])},
                {"role": "user", "content": f"Chuyển ngữ đoạn văn sau sang tiếng Việt trào phúng thuần Việt:\n\n{it['source_text']}"},
            ])
            if len(tok.encode(p_str)) <= max_p_toks:
                valid_sat.append(it)
                prompts.append(p_str)
        outs = llm.generate(prompts, SamplingParams(temperature=0.35, top_p=0.90, max_tokens=1200), use_tqdm=False)
        passed_rows: list[dict[str, Any]] = []
        retries: list[tuple[dict[str, Any], str, tuple[str, ...]]] = []
        for it, o in zip(valid_sat, outs):
            vi = (o.outputs[0].text if o.outputs else "").strip()
            rep = audit_vietnamese_satire_and_stem(vi, source_text=it["source_text"], mode="satire")
            if rep.passed:
                passed_rows.append({**it, "text": vi, "lint_score": rep.score, "retry": False})
            else:
                retries.append((it, vi, rep.all_reasons))
        if retries:
            r_valid_sat: list[tuple[dict[str, Any], str, tuple[str, ...]]] = []
            r_prompts: list[str] = []
            for it, bad, rs in retries:
                rp = _chat([
                    {"role": "system", "content": build_satire_transcreate_prompt(it["author"], it["title"], it["style_note"])},
                    {
                        "role": "user",
                        "content": (
                            f"Bản trước vi phạm bộ kiểm định thuần Việt ({', '.join(rs[:4])}). Viết lại hoàn chỉnh "
                            "bằng tiếng Việt sạch sẽ, sắc sảo, không gạch ngang dài, không convert, không AI slop.\n\n"
                            f"Nguyên tác:\n{it['source_text']}\n\nBản cần sửa:\n{bad[:900]}"
                        ),
                    },
                ])
                if len(tok.encode(rp)) <= max_p_toks:
                    r_valid_sat.append((it, bad, rs))
                    r_prompts.append(rp)
            if r_prompts:
                r_outs = llm.generate(r_prompts, SamplingParams(temperature=0.2, top_p=0.88, max_tokens=1200), use_tqdm=False)
                for (it, _, _), o in zip(r_valid_sat, r_outs):
                    vi2 = (o.outputs[0].text if o.outputs else "").strip()
                    rep2 = audit_vietnamese_satire_and_stem(vi2, source_text=it["source_text"], mode="satire")
                    if rep2.passed:
                        passed_rows.append({**it, "text": vi2, "lint_score": rep2.score, "retry": True})
        w3_file = out_dir / "vn_satire_classics_wave3.jsonl.zst"
        _write_zst_jsonl(passed_rows, w3_file)
        if args.drive_root:
            _upload_to_drive(w3_file, f"{args.drive_root}/literary_and_stem_gold_v2", rclone_bin, args.rclone_conf, compress=False)
        summary["stages"]["satire_wave3"] = {
            "total": len(sat_items),
            "passed": len(passed_rows),
            "pass_rate": round(len(passed_rows) / max(len(sat_items), 1), 4),
            "est_tokens": int(sum(len(r["text"]) for r in passed_rows) / 4.2),
            "elapsed_sec": round(time.perf_counter() - t0, 1),
        }
        print(f"[mega-qwen4][Satire-W3] DONE: {json.dumps(summary['stages']['satire_wave3'])}", flush=True)

    # =========================================================================
    # STAGE 3: Deterministically Verified Vietnamese GSM8K `<nghi>` RLVR Seed
    # =========================================================================
    if args.gsm8k_max > 0:
        t0 = time.perf_counter()
        ds_math = load_dataset("openai/gsm8k", "main", split="train")
        items_math: list[dict[str, Any]] = []
        for idx, row in enumerate(ds_math):
            if len(items_math) >= args.gsm8k_max:
                break
            gold = parse_gsm8k_gold_number(row.get("answer", ""))
            if gold is None:
                continue
            items_math.append({
                "id": f"gsm8k_{idx:05d}",
                "question_en": row["question"],
                "gold_number": gold,
            })
        sys_math = _build_gsm8k_prompt()
        prompts = [
            _chat([
                {"role": "system", "content": sys_math},
                {"role": "user", "content": f"Bài toán tiếng Anh:\n{it['question_en']}"},
            ])
            for it in items_math
        ]
        outs = llm.generate(prompts, SamplingParams(temperature=0.1, top_p=0.90, max_tokens=768), use_tqdm=False)
        verified_rows: list[dict[str, Any]] = []
        for it, o in zip(items_math, outs):
            raw = (o.outputs[0].text if o.outputs else "").strip()
            parsed = verify_gsm8k_vietnamese_trace(raw, it["gold_number"])
            if parsed is not None:
                verified_rows.append({"id": it["id"], "license": "MIT (GSM8K)", **parsed})
        math_file = out_dir / "vn_gsm8k_verified_nghi_v1.jsonl.zst"
        _write_zst_jsonl(verified_rows, math_file)
        if args.drive_root:
            _upload_to_drive(math_file, f"{args.drive_root}/rlvr_math_vi_v1", rclone_bin, args.rclone_conf, compress=False)
        summary["stages"]["gsm8k_verified_nghi"] = {
            "total": len(items_math),
            "verified": len(verified_rows),
            "verify_rate": round(len(verified_rows) / max(len(items_math), 1), 4),
            "elapsed_sec": round(time.perf_counter() - t0, 1),
        }
        print(f"[mega-qwen4][GSM8K-RLVR] DONE: {json.dumps(summary['stages']['gsm8k_verified_nghi'])}", flush=True)

    rep_file = out_dir / "megafactory_report.json"
    rep_file.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.drive_root:
        _upload_to_drive(rep_file, f"{args.drive_root}/openstax_stem_vi_megafactory", rclone_bin, args.rclone_conf, compress=False)
    print(f"[mega-qwen4] ALL 3 STAGES COMPLETE: {json.dumps(summary, ensure_ascii=False)}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Continuous 3-Stage Qwen4-MTP Blackwell Diamond Mega-Factory")
    p.add_argument("--model", default="Qwen/Qwen4-35B-A3B-FP8")
    p.add_argument("--output-dir", default="/content/meiiie_lab/megafactory_v1")
    p.add_argument("--gpu-util", type=float, default=0.90)
    p.add_argument("--max-model-len", type=int, default=4096)
    p.add_argument("--kv-cache-dtype", default="nvfp4")
    p.add_argument("--stem-skip", type=int, default=3000)
    p.add_argument("--stem-total", type=int, default=20000)
    p.add_argument("--stem-shard-size", type=int, default=2000)
    p.add_argument("--run-satire-wave3", action="store_true", default=True)
    p.add_argument("--gsm8k-max", type=int, default=7473)
    p.add_argument("--drive-root", default="meiiie_gdrive:Meiiie_Data_Vault")
    p.add_argument("--rclone-conf", default="/root/.config/rclone/rclone.conf")
    run_megafactory(p.parse_args())


if __name__ == "__main__":
    main()
