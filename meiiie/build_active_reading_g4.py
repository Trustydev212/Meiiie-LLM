"""VN-ActiveReading & VN-Wit Data Factory on G4 (96 GB VRAM Blackwell) using vLLM + Qwen2.5-14B-Instruct.

Grounded in:
- Meta FAIR "Active Reading" (2025) & Zeyuan Allen-Zhu "Physics of Language Models Part 3.1/3.3":
  Passive single-view web reading yields ~0% QA extraction even when facts are in pretraining.
  Rewriting REAL source documents into 4 diverse cognitive views (causal why, entity profile,
  natural 2-turn Q&A dialogue, contrast/comparison) multiplies factual extraction 5x-10x.
- Strict Anti-Hallucination & Anti-Model-Collapse Guards:
  1. 100% anchored to real Vietnamese Wikipedia / science excerpts (never free-form synthetic).
  2. Strict lexical source-grounding check (>= 18% content-word overlap with source doc).
  3. Zero CJK/foreign leakage, zero AI-slop templates, zero Benchmark v2/v3 leakage.
  4. Streams compressed `.jsonl.zst` chunks to 30TB Google Drive Vault (`rclone`) every N docs.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import shutil
import subprocess
import sys
import time
import unicodedata

from meiiie.stream_pack_vn_corpus import (
    VN_DIACRITIC_CHARS,
    WORD_RE,
    WS_RE,
    build_frozen_leak_filter,
    clean_vietnamese_document,
)
from meiiie.vn_naturalness_gate import vietnamese_ai_slop_hits

CJK_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")
AI_ASSISTANT_OPENING_RE = re.compile(
    r"^\s*(?:chắc\s+chắn\s+rồi|dưới\s+đây\s+là|tất\s+nhiên\s+rồi|đây\s+là\s+(?:bản|câu\s+trả\s+lời|tóm\s+tắt)|"
    r"dựa\s+trên\s+(?:văn\s+bản|đoạn\s+văn|nguồn)|theo\s+đoạn\s+văn\s+trên)",
    re.I,
)
TOXIC_VULGAR_RE = re.compile(
    r"\b(?:địt|đụ|lồn|cặc|buồi|đéo|vãi\s+lồn|vãi\s+cặc|đm|đcm|vl\b|óc\s+chó|ngu\s+như\s+chó|chết\s+tiệt)\b",
    re.I,
)

VN_STOPWORDS = frozenset(
    {
        "và", "của", "là", "có", "trong", "cho", "với", "được", "một", "các", "những", "này", "đó",
        "khi", "từ", "đến", "về", "như", "để", "hay", "hoặc", "tại", "theo", "trên", "dưới", "cũng",
        "đã", "đang", "sẽ", "không", "rất", "nhiều", "hơn", "nhất", "vì", "nên", "mà", "thì", "lại",
        "bởi", "do", "bị", "vào", "ra", "qua", "nhưng", "tuy", "nếu", "còn", "người", "năm", "ngày",
    }
)

ACTIVE_READING_MODES: list[tuple[str, str]] = [
    (
        "causal_why",
        "Đọc kỹ tài liệu tiếng Việt dưới đây và viết 2 đến 3 câu hỏi-đáp ngắn theo dạng 'Tại sao / Cơ chế nào?' "
        "giải thích rõ nguyên nhân và kết quả bằng tiếng Việt tự nhiên, dễ hiểu. "
        "QUY TẮC BẮT BUỘC: Chỉ dùng kiến thức có trong tài liệu, tuyệt đối không bịa thêm số liệu hay sự kiện ngoài; "
        "không mở đầu bằng câu xã giao ('Dưới đây là...', 'Dựa trên văn bản...'); không dùng chữ Trung Quốc hay tiếng Anh thừa.",
    ),
    (
        "grounded_profile",
        "Dựa hoàn toàn vào tài liệu tiếng Việt dưới đây, hãy viết một đoạn hồ sơ kiến thức ngắn gọn (120-220 từ) "
        "mô tả rõ đối tượng/khái niệm chính: nó là gì, đặc điểm nổi bật, vai trò hoặc cách nhận biết trong thực tế. "
        "QUY TẮC BẮT BUỘC: 100% bám sát sự thật trong tài liệu, văn phong tự nhiên như sách phổ biến khoa học Việt Nam, "
        "không mở đầu kiểu trợ lý AI, không dùng chữ Hán/Trung.",
    ),
    (
        "topic_dialogue",
        "Dựa hoàn toàn vào tài liệu tiếng Việt dưới đây, viết một đoạn hội thoại tự nhiên 4 lượt giữa hai người (Người hỏi / Người giải thích) "
        "trao đổi dễ hiểu về kiến thức trong bài, có 1 lượt đáp ngắn gọn tự nhiên ('ra vậy à', 'thế còn... thì sao?'). "
        "QUY TẮC BẮT BUỘC: Bám 100% thông tin gốc trong bài, không bịa thêm, không dùng câu sáo rỗng AI.",
    ),
    (
        "contrast_summary",
        "Dựa hoàn toàn vào tài liệu tiếng Việt dưới đây, hãy tóm tắt cấu trúc kiến thức cốt lõi kèm so sánh hoặc phân biệt rõ "
        "giữa các khái niệm/giai đoạn/đặc điểm có trong bài (nêu rõ 'không phải A mà là B vì...' nếu phù hợp). "
        "QUY TẮC BẮT BUỘC: Bám sát nguồn 100%, viết tiếng Việt chuẩn tự nhiên, không câu dẫn mở đầu thừa.",
    ),
]


def content_words(text: str) -> set[str]:
    words = WORD_RE.findall(unicodedata.normalize("NFC", text).casefold())
    return {w for w in words if len(w) >= 3 and w not in VN_STOPWORDS}


def validate_active_reading_output(
    source_text: str,
    generated_text: str,
    *,
    exact_frozen: set[str],
    frozen_shingles: set[tuple[str, ...]],
    frozen_first_w: set[str],
) -> tuple[bool, str, float]:
    """Deterministic zero-GPU quality + grounding + anti-slop + anti-leak gate."""
    out = unicodedata.normalize("NFC", generated_text or "").strip()
    if len(out) < 160:
        return False, "too_short", 0.0
    if len(out) > 4500:
        return False, "too_long", 0.0
    if CJK_RE.search(out):
        return False, "cjk_leak", 0.0
    if AI_ASSISTANT_OPENING_RE.search(out):
        return False, "ai_assistant_opening", 0.0
    if vietnamese_ai_slop_hits(out) >= 1:
        return False, "ai_slop", 0.0
    if TOXIC_VULGAR_RE.search(out):
        return False, "toxic", 0.0

    letters = [c for c in out if c.isalpha()]
    if len(letters) < 100:
        return False, "low_alpha", 0.0
    diac_ratio = sum(1 for c in letters if c in VN_DIACRITIC_CHARS) / len(letters)
    if diac_ratio < 0.22:
        return False, "low_vn_diacritics", 0.0

    # Frozen benchmark leak quarantine (exact + 6-word shingle)
    norm_cf = WS_RE.sub(" ", out.casefold()).strip()
    if norm_cf in exact_frozen:
        return False, "benchmark_leak", 0.0
    ws = WORD_RE.findall(norm_cf)
    if len(ws) >= 6:
        for i in range(len(ws) - 5):
            if ws[i] in frozen_first_w and tuple(ws[i : i + 6]) in frozen_shingles:
                return False, "benchmark_leak", 0.0

    # Source-grounding lexical overlap: ensures rewrite stays anchored to real source text
    src_cw = content_words(source_text)
    out_cw = content_words(out)
    if not out_cw or not src_cw:
        return False, "empty_content_words", 0.0
    overlap = len(src_cw & out_cw) / len(out_cw)
    if overlap < 0.18:
        return False, "ungrounded_hallucination", round(overlap, 3)

    # Guard against lazy verbatim copy-paste (>0.92 overlap + very similar length)
    if overlap > 0.94 and abs(len(out) - len(source_text)) < 120:
        return False, "verbatim_copy", round(overlap, 3)

    return True, "ok", round(overlap, 3)


def _upload_chunk_to_drive(local_file: pathlib.Path, remote_dir: str, rclone_bin: str, rclone_conf: str) -> None:
    if not rclone_conf or not pathlib.Path(rclone_conf).exists():
        return
    # Compress with zstd if available
    to_push = local_file
    if shutil.which("zstd") is not None and not local_file.name.endswith(".zst"):
        zst_file = local_file.with_suffix(local_file.suffix + ".zst")
        subprocess.run(["zstd", "-3", "-T4", "-q", "-f", "-o", str(zst_file), str(local_file)], check=True)
        to_push = zst_file
    cmd = [rclone_bin, "--config", rclone_conf, "copy", str(to_push), remote_dir]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print(f"[active-reading-rclone-warn] {res.stderr[-300:]}", flush=True)
    else:
        print(f"[active-reading-rclone] Uploaded {to_push.name} ({to_push.stat().st_size/1e6:.2f} MB) -> {remote_dir}", flush=True)
        if to_push != local_file:
            local_file.unlink(missing_ok=True)


def run_active_reading_generation(args: argparse.Namespace) -> None:
    from datasets import load_dataset
    try:
        from vllm import LLM, SamplingParams
    except ImportError:
        print("[active-reading] vllm not found; installing vllm via pip...", flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm"], check=True)
        from vllm import LLM, SamplingParams

    out_dir = pathlib.Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    exact_frozen, _ = build_frozen_leak_filter()
    frozen_shingles: set[tuple[str, ...]] = set()
    frozen_first_w: set[str] = set()
    for p in exact_frozen:
        ws = WORD_RE.findall(p)
        if len(ws) >= 6:
            t = tuple(ws[:6])
            frozen_shingles.add(t)
            frozen_first_w.add(t[0])

    print(f"[active-reading] Loading vLLM model={args.model} (BF16, util={args.gpu_util})...", flush=True)
    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        gpu_memory_utilization=args.gpu_util,
        max_model_len=args.max_model_len,
        enable_prefix_caching=True,
        trust_remote_code=False,
    )
    tok = llm.get_tokenizer()
    sampling = SamplingParams(
        temperature=0.55,
        top_p=0.90,
        repetition_penalty=1.08,
        max_tokens=args.max_new_tokens,
    )

    print("[active-reading] Opening streaming Vietnamese Wikipedia (20231101.vi)...", flush=True)
    ds = load_dataset("wikimedia/wikipedia", "20231101.vi", split="train", streaming=True)

    kept_total = 0
    rejected_counts: dict[str, int] = {}
    chunk_rows: list[dict] = []
    audit_kept: list[dict] = []
    audit_rej: list[dict] = []
    chunk_idx = 0
    t0 = time.perf_counter()

    batch_prompts: list[str] = []
    batch_meta: list[tuple[str, str, str]] = []  # (title, mode_name, src_excerpt)

    def _flush_batch() -> None:
        nonlocal kept_total, chunk_idx
        if not batch_prompts:
            return
        outputs = llm.generate(batch_prompts, sampling, use_tqdm=False)
        for (title, mode_name, src_excerpt), out_obj in zip(batch_meta, outputs):
            gen = out_obj.outputs[0].text.strip() if out_obj.outputs else ""
            ok, reason, overlap = validate_active_reading_output(
                src_excerpt,
                gen,
                exact_frozen=exact_frozen,
                frozen_shingles=frozen_shingles,
                frozen_first_w=frozen_first_w,
            )
            if ok:
                rec = {
                    "source": "wikipedia_vi_20231101",
                    "title": title,
                    "mode": mode_name,
                    "grounding_overlap": overlap,
                    "domain_tag": "<|kienthuc|>",
                    "text": gen,
                }
                chunk_rows.append(rec)
                kept_total += 1
                if len(audit_kept) < 30:
                    audit_kept.append({"status": "kept", **rec, "source_preview": src_excerpt[:240]})
            else:
                rejected_counts[reason] = rejected_counts.get(reason, 0) + 1
                if len(audit_rej) < 30:
                    audit_rej.append(
                        {"status": "rejected", "reason": reason, "overlap": overlap, "title": title, "mode": mode_name, "preview": gen[:240]}
                    )
        batch_prompts.clear()
        batch_meta.clear()

        if len(chunk_rows) >= args.chunk_size:
            chunk_idx += 1
            cf = out_dir / f"vn_active_reading_chunk_{chunk_idx:04d}.jsonl"
            cf.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in chunk_rows) + "\n", encoding="utf-8")
            chunk_rows.clear()
            elapsed_m = (time.perf_counter() - t0) / 60.0
            rate = kept_total / max(elapsed_m, 1e-3)
            print(
                f"[active-reading] chunk={chunk_idx} | kept={kept_total}/{args.target_docs} | {rate:.0f} docs/min | rej={rejected_counts}",
                flush=True,
            )
            if args.drive_remote_dir:
                _upload_chunk_to_drive(cf, args.drive_remote_dir, args.rclone_bin, args.rclone_conf)
                if chunk_idx == 1 and (audit_kept or audit_rej):
                    early_audit = out_dir / "sample_audit_active_reading.jsonl"
                    early_audit.write_text(
                        "\n".join(json.dumps(r, ensure_ascii=False) for r in audit_kept + audit_rej) + "\n",
                        encoding="utf-8",
                    )
                    _upload_chunk_to_drive(early_audit, args.drive_remote_dir, args.rclone_bin, args.rclone_conf)

    seen_src = 0
    for row in ds:
        if kept_total >= args.target_docs:
            break
        title = str(row.get("title") or "").strip()
        raw = str(row.get("text") or "").strip()
        if len(raw) < 550:
            continue
        # Skip stub / disambiguation / list-only Wikipedia pages
        if title.startswith(("Danh sách ", "Bản mẫu:", "Thể loại:")) or "(định hướng)" in title:
            continue
        seen_src += 1
        if seen_src <= args.skip_docs:
            continue
        src_clean = clean_vietnamese_document(raw)[:2600]
        mode_name, mode_instr = ACTIVE_READING_MODES[seen_src % len(ACTIVE_READING_MODES)]
        messages = [
            {
                "role": "system",
                "content": "Bạn là biên tập viên khoa học tiếng Việt chuẩn mực. Chỉ viết lại tri thức bám 100% tài liệu nguồn, không bịa, không mở bài xã giao AI.",
            },
            {
                "role": "user",
                "content": f"{mode_instr}\n\n--- TÀI LIỆU NGUỒN ({title}) ---\n{src_clean}",
            },
        ]
        prompt_str = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        batch_prompts.append(prompt_str)
        batch_meta.append((title, mode_name, src_clean))
        if len(batch_prompts) >= args.batch_size:
            _flush_batch()

    _flush_batch()
    if chunk_rows:
        chunk_idx += 1
        cf = out_dir / f"vn_active_reading_chunk_{chunk_idx:04d}.jsonl"
        cf.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in chunk_rows) + "\n", encoding="utf-8")
        if args.drive_remote_dir:
            _upload_chunk_to_drive(cf, args.drive_remote_dir, args.rclone_bin, args.rclone_conf)

    audit_path = out_dir / "sample_audit_active_reading.jsonl"
    audit_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in audit_kept + audit_rej) + "\n", encoding="utf-8"
    )
    manifest = {
        "model": args.model,
        "source": "wikimedia/wikipedia:20231101.vi",
        "target_docs": args.target_docs,
        "kept_docs": kept_total,
        "chunks": chunk_idx,
        "rejected": rejected_counts,
        "elapsed_min": round((time.perf_counter() - t0) / 60.0, 2),
        "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    manifest_path = out_dir / "manifest_active_reading.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.drive_remote_dir:
        _upload_chunk_to_drive(audit_path, args.drive_remote_dir, args.rclone_bin, args.rclone_conf)
        _upload_chunk_to_drive(manifest_path, args.drive_remote_dir, args.rclone_bin, args.rclone_conf)
    print("[active-reading] DONE:", json.dumps(manifest, indent=2, ensure_ascii=False), flush=True)


def main() -> None:
    switch_flag = pathlib.Path("/content/meiiie_g4_factory/PHASE2_MODE_CLASSIFIER.flag")
    if switch_flag.exists():
        print(
            "[g4-phase2-switch] PHASE2_MODE_CLASSIFIER.flag detected -> delegating to 3-Tier VN Quality Grader & CPU Classifier (0% AI text)!",
            flush=True,
        )
        from meiiie.build_vn_quality_classifier_g4 import main as clf_main

        clf_main([])
        return

    ap = argparse.ArgumentParser(description="Build grounded VN-ActiveReading dataset on G4 via vLLM.")
    ap.add_argument("--model", default="Qwen/Qwen2.5-14B-Instruct")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--target-docs", type=int, default=60_000)
    ap.add_argument("--skip-docs", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--chunk-size", type=int, default=2_000)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--max-new-tokens", type=int, default=420)
    ap.add_argument("--gpu-util", type=float, default=0.88)
    ap.add_argument("--drive-remote-dir", default="meiiie_gdrive:Meiiie_Data_Vault/active_reading/vn_wiki_active_reading_v1")
    ap.add_argument("--rclone-bin", default="rclone")
    ap.add_argument("--rclone-conf", default="/root/.config/rclone/rclone.conf")
    args = ap.parse_args()
    run_active_reading_generation(args)


if __name__ == "__main__":
    main()
