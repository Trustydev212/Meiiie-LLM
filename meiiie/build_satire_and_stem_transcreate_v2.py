"""Blackwell MTP Transcreation Factory v2: World Satire Classics + OpenStax CC-BY STEM into Pure Vietnamese.

Design goals (Meiiie-1B v4 -> Qwen3.5-4B Parity + Authentic Vietnamese Cultural Soul):
1. **Satire & Irony Track (`mode="satire"`):**
   Transcreates verified Public-Domain masters (>50 yrs post-mortem under Vietnam IP Law Art. 27)
   whose sharp social irony and understated wit mirror Nam Cao & Vu Trong Phung:
   - Nikolai Gogol (d. 1852): The Mantle (The Overcoat) & Other Stories
   - Mark Twain (d. 1910): Sketches New and Old
   - Oscar Wilde (d. 1900): Lord Arthur Savile's Crime and Other Stories
   - Ambrose Bierce (d. 1914): The Devil's Dictionary (razor-sharp dry wit)
   - Jonathan Swift (d. 1745): A Modest Proposal & Satirical Essays
2. **Causal STEM Track (`mode="stem"`):**
   Transcreates CC-BY-4.0 OpenStax university textbooks (`Daniel-P-Gonzalez/CCOpenBooks` with
   fallback `HuggingFaceTB/openstax_paragraphs`: Physics, Chemistry, Biology, Anatomy) into
   crystal-clear Vietnamese preserving equations, LaTeX, units, and step-by-step causal reasoning.
3. **Strict Deterministic Linter (`audit_vietnamese_satire_and_stem`):**
   Zero Chinese convert slang, zero English calque translationese, zero AI slop / em-dash,
   zero meta-leakage, verified Vietnamese diacritic density, verified LaTeX/number preservation
   in STEM mode, and zero bullet-list slop in literary satire mode. Any passage failing lint gets
   at most 1 targeted correction retry and is dropped if it still fails.
4. **Blackwell Speed Stack:**
   Runs `Qwen/Qwen4-35B-A3B-FP8` on `vLLM` with `kv_cache_dtype="nvfp4"`, prefix caching,
   and 3-token MTP speculative decoding (`index_share_for_mtp_iteration=True`).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import pathlib
import re
import shutil
import time
import unicodedata
import urllib.request
from typing import Any

from meiiie.build_literary_gold_and_transcreate_g4 import (
    split_literary_passages,
    strip_gutenberg_boilerplate,
)
from meiiie.build_vn_quality_classifier_g4 import _upload_to_drive
from meiiie.literary_transcreation import (
    CURRENT_LEGAL_YEAR,
    VIETNAM_IP_POST_MORTEM_YEARS,
    audit_vietnamese_literary_purity,
)

# Verified Public-Domain World Satire & Dry-Wit Classics (>50 yrs post-mortem under VN IP Law Art. 27)
SATIRE_GUTENBERG_WORKS: tuple[dict[str, Any], ...] = (
    {
        "id": "gogol_overcoat_stories",
        "author": "Nikolai Gogol",
        "death_year": 1852,
        "source_lang": "Tiếng Anh (dịch từ tiếng Nga nguyên tác)",
        "title": "The Mantle (The Overcoat) and Other Stories",
        "style_note": "Châm biếm quan liêu sắc lạnh mà thương cảm sâu xa, gần tinh thần Nam Cao và Vũ Trọng Phụng",
        "url": "https://www.gutenberg.org/cache/epub/36238/pg36238.txt",
        "max_passages": 140,
    },
    {
        "id": "twain_sketches",
        "author": "Mark Twain",
        "death_year": 1910,
        "source_lang": "Tiếng Anh",
        "title": "Sketches New and Old",
        "style_note": "Hài hước tỉnh queo (deadpan), khẩu ngữ sinh động, đá xéo thói đạo đức giả rất duyên",
        "url": "https://www.gutenberg.org/cache/epub/3189/pg3189.txt",
        "max_passages": 160,
    },
    {
        "id": "wilde_savile_stories",
        "author": "Oscar Wilde",
        "death_year": 1900,
        "source_lang": "Tiếng Anh",
        "title": "Lord Arthur Savile's Crime and Other Stories",
        "style_note": "Trào phúng quý tộc dí dỏm, câu thoại ngắn sắc như dao cạo, nghịch lý thông minh",
        "url": "https://www.gutenberg.org/cache/epub/773/pg773.txt",
        "max_passages": 120,
    },
    {
        "id": "bierce_devils_dictionary",
        "author": "Ambrose Bierce",
        "death_year": 1914,
        "source_lang": "Tiếng Anh",
        "title": "The Devil's Dictionary",
        "style_note": "Định nghĩa châm biếm siêu ngắn, thâm thúy, lật tẩy thói đời không cần lên giọng dạy đời",
        "url": "https://www.gutenberg.org/cache/epub/972/pg972.txt",
        "max_passages": 160,
    },
    {
        "id": "swift_modest_proposal",
        "author": "Jonathan Swift",
        "death_year": 1745,
        "source_lang": "Tiếng Anh",
        "title": "A Modest Proposal and Satirical Essays",
        "style_note": "Lập luận nghiêm trang lạnh tanh để phơi bày sự phi lý tàn nhẫn, chuẩn mực trào phúng đỉnh cao",
        "url": "https://www.gutenberg.org/cache/epub/1080/pg1080.txt",
        "max_passages": 40,
    },
)

# Extra AI-slop & meta-leakage patterns beyond literary_transcreation.py
_EXTRA_META_AND_SLOP_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("meta_here_is", re.compile(r"(?:^|\n)\s*(?:here\s+is|below\s+is|sure[,!]|translation\s*:|dưới\s+đây\s+là\s+bản\s+dịch|bản\s+chuyển\s+ngữ\s*:)", re.IGNORECASE)),
    ("meta_translator_note", re.compile(r"\b(?:ghi\s+chú\s+của\s+người\s+dịch|lưu\s+ý\s+của\s+ai|với\s+tư\s+cách\s+là\s+một\s+mô\s+hình)\b", re.IGNORECASE)),
    ("meta_gutenberg_credit", re.compile(r"(?:pgdp\.net|project\s+gutenberg|internet\s+archive|distributed\s+proofreaders|american\s+libraries)", re.IGNORECASE)),
    ("slop_tom_lai_la", re.compile(r"\b(?:tóm\s+lại,\s+câu\s+chuyện|trong\s+thế\s+giới\s+hiện\s+đại\s+ngày\s+nay|đóng\s+vai\s+trò\s+vô\s+cùng\s+quan\s+trọng)\b", re.IGNORECASE)),
    ("slop_bullet_list", re.compile(r"(?:^|\n)\s*(?:[-*•]|\d+\.)\s+\*\*[^*\n]{2,48}\*\*\s*:?")),
)

# Common English function words that should NOT survive untranslated in Vietnamese prose
_ENGLISH_STOPWORD_RE = re.compile(
    r"\b(?:the|and|that|with|from|this|have|were|which|their|would|there|about|because|however|therefore|although|between|through|without|before|after|should|could)\b",
    re.IGNORECASE,
)

# Vietnamese diacritic characters (NFC)
_VN_DIACRITIC_RE = re.compile(
    r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ"
    r"ÀÁẠẢÃÂẦẤẬẨẪĂẰẮẶẲẴÈÉẸẺẼÊỀẾỆỂỄÌÍỊỈĨÒÓỌỎÕÔỒỐỘỔỖƠỜỚỢỞỠÙÚỤỦŨƯỪỨỰỬỮỲÝỴỶỸĐ]"
)
_LATIN_LETTER_RE = re.compile(r"[A-Za-zÀ-ỹĐđ]")
_LATEX_BLOCK_RE = re.compile(r"\$\$[\s\S]*?\$\$|\$[^$\n]{1,240}\$|\\\([\s\S]*?\\\)|\\\[[\s\S]*?\\\]")
_CODE_SPAN_RE = re.compile(r"`[^`\n]{1,120}`")
_NUM_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9])\d+(?:[.,]\d+)?(?![A-Za-z0-9])")


@dataclass(frozen=True)
class TranscreationLintReport:
    passed: bool
    mode: str  # "satire" | "stem"
    score: float
    vn_diacritic_ratio: float
    english_leak_count: int
    numeric_preservation: float
    base_reasons: tuple[str, ...]
    extra_reasons: tuple[str, ...]

    @property
    def all_reasons(self) -> tuple[str, ...]:
        return self.base_reasons + self.extra_reasons


def _strip_math_and_code(text: str) -> str:
    s = _LATEX_BLOCK_RE.sub(" ", text)
    s = _CODE_SPAN_RE.sub(" ", s)
    return s


def _extract_numbers(text: str) -> set[str]:
    return {m.replace(",", ".") for m in _NUM_TOKEN_RE.findall(text)}


def audit_vietnamese_satire_and_stem(
    vi_text: str,
    *,
    source_text: str = "",
    mode: str = "satire",
) -> TranscreationLintReport:
    """Strict deterministic linter for Vietnamese satire transcreation and OpenStax STEM translation.

    - `mode="satire"`: zero convert slang, zero English calque, zero AI slop/em-dash/meta-leak,
      zero ChatGPT bullet lists, >=18% VN diacritic density, <=1 stray English stopword,
      and faithful length ratio vs source (0.45..1.90).
    - `mode="stem"`: preserves LaTeX/formulas/units while forbidding convert slang, AI slop/em-dash,
      meta-leakage, untranslated English prose, and dropped numeric constants / equations.
    """
    if mode not in ("satire", "stem"):
        raise ValueError(f"Unsupported lint mode: {mode!r}")

    clean = unicodedata.normalize("NFC", vi_text or "").strip()
    extra_reasons: list[str] = []

    if len(clean) < 160:
        extra_reasons.append("too_short")

    # 1. Base purity audit (convert slang, AI slop, em-dash, English calques)
    base_rep = audit_vietnamese_literary_purity(clean)
    base_reasons = list(base_rep.reasons)
    if base_rep.ai_slop_hits:
        base_reasons.extend(base_rep.ai_slop_hits)
    if mode == "stem":
        # In STEM textbooks, occasional "một cách" (e.g., "tăng một cách tuyến tính") is acceptable;
        # still strictly reject CN convert, AI slop, em-dash, and clunky English calques!
        non_mot_cach_en = [h for h in base_rep.en_calque_hits if not h.startswith("en_mot_cach_adverb")]
        if not non_mot_cach_en:
            base_reasons = [r for r in base_reasons if r != "english_translationese"]

    # 2. Extra meta-leakage & AI slop checks
    for tag, pat in _EXTRA_META_AND_SLOP_PATTERNS:
        if tag == "slop_bullet_list" and mode == "stem":
            continue
        if pat.search(clean):
            extra_reasons.append(tag)

    # 3. Strip LaTeX/code before checking prose diacritic density & English leaks
    prose_only = _strip_math_and_code(clean) if mode == "stem" else clean
    latin_cnt = len(_LATIN_LETTER_RE.findall(prose_only))
    vn_cnt = len(_VN_DIACRITIC_RE.findall(prose_only))
    diac_ratio = (vn_cnt / latin_cnt) if latin_cnt > 0 else 0.0
    min_diac = 0.17 if mode == "satire" else 0.14
    if diac_ratio < min_diac:
        extra_reasons.append(f"low_vn_diacritic_ratio:{diac_ratio:.3f}")

    en_hits = _ENGLISH_STOPWORD_RE.findall(prose_only)
    max_en_hits = 1 if mode == "satire" else 3
    if len(en_hits) > max_en_hits:
        extra_reasons.append(f"english_leak:{len(en_hits)}")

    # 4. Source alignment: length ratio + STEM numeric/equation preservation
    num_pres = 1.0
    if source_text.strip():
        src_len = len(source_text.strip())
        ratio = len(clean) / max(src_len, 1)
        lo, hi = (0.42, 1.95) if mode == "satire" else (0.45, 2.15)
        if ratio < lo:
            extra_reasons.append(f"truncated_vs_source:{ratio:.2f}")
        elif ratio > hi:
            extra_reasons.append(f"bloated_vs_source:{ratio:.2f}")

        if mode == "stem":
            src_nums = _extract_numbers(source_text)
            if len(src_nums) >= 2:
                vi_nums = _extract_numbers(clean)
                matched = len(src_nums & vi_nums)
                num_pres = matched / len(src_nums)
                if num_pres < 0.60:
                    extra_reasons.append(f"dropped_numbers:{matched}/{len(src_nums)}")
            src_math = len(_LATEX_BLOCK_RE.findall(source_text))
            vi_math = len(_LATEX_BLOCK_RE.findall(clean))
            if src_math >= 2 and vi_math == 0:
                extra_reasons.append(f"dropped_latex_equations:0/{src_math}")

    all_r = tuple(base_reasons) + tuple(extra_reasons)
    penalty = 0.25 * len(all_r)
    score = max(0.0, round(1.0 - penalty, 3))
    passed = len(all_r) == 0

    return TranscreationLintReport(
        passed=passed,
        mode=mode,
        score=score,
        vn_diacritic_ratio=round(diac_ratio, 4),
        english_leak_count=len(en_hits),
        numeric_preservation=round(num_pres, 3),
        base_reasons=tuple(base_reasons),
        extra_reasons=tuple(extra_reasons),
    )


def build_satire_transcreate_prompt(author: str, work_title: str, style_note: str) -> str:
    """System prompt tuned for authentic Vietnamese satirical prose (Nam Cao / Vu Trong Phung DNA)."""
    return (
        "Bạn là dịch giả văn chương trào phúng thuần Việt bậc thầy, thấm nhuần khí chất sắc sảo, "
        "duyên ngầm và tiết chế của Nam Cao, Vũ Trọng Phụng và Ngô Tất Tố.\n"
        f"Tác giả nguyên tác: {author} | Tác phẩm: {work_title}.\n"
        f"Mạch giọng cần giữ: {style_note}.\n\n"
        "KỶ LUẬT CHUYỂN NGỮ TUYỆT ĐỐI:\n"
        "1. Chuyển ngữ sang tiếng Việt đời thường giàu nhạc điệu, sắc bén và tự nhiên như người Việt kể chuyện cười thầm, "
        "giữ trọn ý châm biếm, độ tỉnh táo lạnh lùng và chi tiết đắt giá của nguyên tác.\n"
        "2. CẤM TUYỆT ĐỐI văn dịch kiểu Anh ('một cách + tính từ', 'đưa ra một quyết định', 'có một cái nhìn', 'nó là một... mà...').\n"
        "3. CẤM TUYỆT ĐỐI văn convert Hán-Việt ('hắn đem', 'cư nhiên', 'liền là', 'cười lạnh một tiếng', 'một màn này', 'tại đây nhất khắc').\n"
        "4. CẤM TUYỆT ĐỐI AI slop ('không chỉ... mà còn...', 'rút ra bài học', 'giá trị nhân văn sâu sắc', gạch ngang dài '—', "
        "gạch đầu dòng kiểu báo cáo, hoặc lời bình mở đầu/kết thúc).\n"
        "5. Chỉ trả về DUY NHẤT đoạn văn tiếng Việt đã chuyển ngữ. Không giải thích, không tiêu đề thừa."
    )


def build_stem_transcreate_prompt(subject: str) -> str:
    """System prompt tuned for crystal-clear Vietnamese university STEM textbooks (OpenStax CC-BY)."""
    return (
        "Bạn là giáo sư đại học kiêm dịch giả sách giáo khoa khoa học tiếng Việt chuẩn mực "
        f"(chuyên ngành: {subject}).\n\n"
        "KỶ LUẬT DỊCH KHOA HỌC CHÍNH XÁC TUYỆT ĐỐI:\n"
        "1. Dịch trọn vẹn mạch lập luận nhân quả (vì sao, cơ chế, hệ quả) sang tiếng Việt sáng rõ, chính xác, tự nhiên như sách giáo khoa đại học Việt Nam.\n"
        "2. GIỮ NGUYÊN 100% mọi công thức toán học LaTeX ($...$, $$...$$), ký hiệu hóa học (H2O, CO2, ATP, DNA...), hằng số, số liệu và đơn vị SI.\n"
        "3. KHÔNG bỏ sót số liệu, KHÔNG bịa thêm công thức, KHÔNG thêm câu giảng đạo lý kiểu AI ('không chỉ... mà còn...', 'điều này cho thấy tầm quan trọng...', gạch ngang dài '—').\n"
        "4. CẤM văn convert Hán-Việt và CẤM giữ nguyên câu tiếng Anh chưa dịch (chỉ giữ thuật ngữ ký hiệu quốc tế cần thiết).\n"
        "5. Chỉ trả về DUY NHẤT phần nội dung tiếng Việt đã dịch sạch sẽ, không viết lời mở đầu hay ghi chú thừa."
    )


def verify_satire_canon_legal() -> None:
    """Fail fast if any satire work violates Vietnam IP Law Art. 27 (>50 years post-mortem)."""
    for w in SATIRE_GUTENBERG_WORKS:
        years = CURRENT_LEGAL_YEAR - int(w["death_year"])
        if years <= VIETNAM_IP_POST_MORTEM_YEARS:
            raise RuntimeError(
                f"Legal gate blocked {w['author']} (death_year={w['death_year']}, {years} yrs <= {VIETNAM_IP_POST_MORTEM_YEARS})."
            )


def _load_openstax_passages(max_passages: int) -> list[dict[str, Any]]:
    """Stream CC-BY-4.0 OpenStax STEM textbook passages from HuggingFace."""
    from datasets import load_dataset

    passages: list[dict[str, Any]] = []
    # Primary: Daniel-P-Gonzalez/CCOpenBooks (clean OpenStax Markdown + LaTeX)
    candidates = [
        ("Daniel-P-Gonzalez/CCOpenBooks", None, "train"),
        ("HuggingFaceTB/openstax_paragraphs", None, "train"),
    ]
    for repo, cfg, split in candidates:
        try:
            ds = load_dataset(repo, cfg, split=split, streaming=True) if cfg else load_dataset(repo, split=split, streaming=True)
            print(f"[satire-stem-v2] Streaming OpenStax STEM from {repo}...", flush=True)
            for row in ds:
                text = (row.get("text") or row.get("content") or row.get("paragraph") or "").strip()
                if len(text) < 450:
                    continue
                subject = str(row.get("subject") or row.get("book") or row.get("title") or row.get("source") or "Khoa học tự nhiên (OpenStax CC-BY-4.0)")
                # Chunk oversized chapters cleanly to 900..1900 chars
                if len(text) > 2100:
                    sub_chunks = split_literary_passages(text, min_chars=700, max_chars=1800, limit=6)
                else:
                    sub_chunks = [text]
                for idx, ch in enumerate(sub_chunks):
                    passages.append({
                        "work_id": f"openstax_{repo.split('/')[-1].lower()}",
                        "subject": subject[:120],
                        "passage_idx": len(passages),
                        "sub_idx": idx,
                        "source_text": ch,
                        "license": "CC-BY-4.0 (OpenStax)",
                    })
                    if len(passages) >= max_passages:
                        return passages
            if passages:
                return passages
        except Exception as exc:
            print(f"[satire-stem-v2] OpenStax source {repo} failed ({exc}), trying next...", flush=True)
    return passages


def run_factory_v2(args: argparse.Namespace) -> None:
    import zstandard as zstd
    from vllm import SamplingParams

    from meiiie.build_qwen4_dual_gold_blackwell import build_turbo_vllm

    verify_satire_canon_legal()
    out_dir = pathlib.Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rclone_bin = shutil.which("rclone") or "rclone"

    print(
        f"[satire-stem-v2] Loading {args.model} (kv={args.kv_cache_dtype}, mtp={args.use_mtp})...",
        flush=True,
    )
    llm, active_profile = build_turbo_vllm(
        args.model,
        gpu_util=args.gpu_util,
        max_model_len=args.max_model_len,
        kv_cache_dtype=args.kv_cache_dtype,
        max_num_batched_tokens=32768,
        max_num_seqs=256,
        use_mtp=bool(args.use_mtp),
    )
    print(f"[satire-stem-v2] Active vLLM profile={active_profile}", flush=True)
    tok = llm.get_tokenizer()

    def _chat(messages: list[dict[str, str]]) -> str:
        for kw in ({"enable_thinking": False}, {}):
            try:
                return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **kw)
            except TypeError:
                continue
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    summary: dict[str, Any] = {"profile": active_profile, "tracks": {}}

    def _run_track(
        *,
        track_name: str,
        mode: str,
        items: list[dict[str, Any]],
        out_file: pathlib.Path,
        temperature: float,
    ) -> dict[str, Any]:
        if not items:
            return {"total": 0, "passed": 0, "rejected": 0}
        t0 = time.perf_counter()
        sampling = SamplingParams(temperature=temperature, top_p=0.90, max_tokens=1200)
        prompts = []
        for it in items:
            if mode == "satire":
                sys_p = build_satire_transcreate_prompt(it["author"], it["title"], it["style_note"])
                user_p = f"Chuyển ngữ đoạn văn sau sang tiếng Việt trào phúng thuần Việt:\n\n{it['source_text']}"
            else:
                sys_p = build_stem_transcreate_prompt(it["subject"])
                user_p = f"Dịch chính xác đoạn sách giáo khoa khoa học sau sang tiếng Việt (giữ nguyên LaTeX và số liệu):\n\n{it['source_text']}"
            prompts.append(_chat([{"role": "system", "content": sys_p}, {"role": "user", "content": user_p}]))

        raw_outs = llm.generate(prompts, sampling, use_tqdm=False)
        passed_rows: list[dict[str, Any]] = []
        retry_queue: list[tuple[dict[str, Any], str, tuple[str, ...]]] = []

        for it, out in zip(items, raw_outs):
            vi = (out.outputs[0].text if out.outputs else "").strip()
            rep = audit_vietnamese_satire_and_stem(vi, source_text=it["source_text"], mode=mode)
            if rep.passed:
                passed_rows.append({**it, "text": vi, "lint_score": rep.score, "vn_diac": rep.vn_diacritic_ratio, "retry": False})
            else:
                retry_queue.append((it, vi, rep.all_reasons))

        # 1 strict targeted lint-fix retry
        rejected = 0
        fail_reason_counts: dict[str, int] = {}
        if retry_queue:
            retry_prompts = []
            for it, bad_vi, reasons in retry_queue:
                if mode == "satire":
                    sys_p = build_satire_transcreate_prompt(it["author"], it["title"], it["style_note"])
                else:
                    sys_p = build_stem_transcreate_prompt(it["subject"])
                fix_msg = (
                    f"Bản trước vi phạm bộ kiểm định thuần Việt ({', '.join(reasons[:5])}).\n"
                    "Hãy viết lại hoàn chỉnh bằng tiếng Việt sạch sẽ, sửa triệt để các lỗi trên, "
                    "không gạch ngang dài, không từ convert, không AI slop, không lời giải thích thừa.\n\n"
                    f"Nguyên tác:\n{it['source_text']}\n\nBản cần sửa:\n{bad_vi[:1200]}"
                )
                retry_prompts.append(_chat([{"role": "system", "content": sys_p}, {"role": "user", "content": fix_msg}]))

            retry_outs = llm.generate(retry_prompts, SamplingParams(temperature=0.2, top_p=0.88, max_tokens=1200), use_tqdm=False)
            for (it, _, _), out in zip(retry_queue, retry_outs):
                vi2 = (out.outputs[0].text if out.outputs else "").strip()
                rep2 = audit_vietnamese_satire_and_stem(vi2, source_text=it["source_text"], mode=mode)
                if rep2.passed:
                    passed_rows.append({**it, "text": vi2, "lint_score": rep2.score, "vn_diac": rep2.vn_diacritic_ratio, "retry": True})
                else:
                    rejected += 1
                    for r in rep2.all_reasons:
                        k = r.split(":")[0]
                        fail_reason_counts[k] = fail_reason_counts.get(k, 0) + 1

        cctx = zstd.ZstdCompressor(level=3)
        with out_file.open("wb") as fp:
            with cctx.stream_writer(fp) as w:
                for row in passed_rows:
                    w.write((json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8"))
                w.flush(zstd.FLUSH_FRAME)

        dt = max(time.perf_counter() - t0, 1.0)
        est_tokens = sum(len(r["text"]) for r in passed_rows) / 4.2
        track_stats = {
            "total": len(items),
            "passed": len(passed_rows),
            "pass_rate": round(len(passed_rows) / max(len(items), 1), 4),
            "rejected": rejected,
            "est_tokens": int(est_tokens),
            "elapsed_sec": round(dt, 1),
            "docs_per_sec": round(len(items) / dt, 2),
            "top_reject_reasons": dict(sorted(fail_reason_counts.items(), key=lambda kv: -kv[1])[:8]),
            "file": str(out_file),
        }
        print(f"[satire-stem-v2] {track_name} DONE: {json.dumps(track_stats, ensure_ascii=False)}", flush=True)
        if args.drive_remote_dir:
            _upload_to_drive(out_file, args.drive_remote_dir, rclone_bin, args.rclone_conf, compress=False)
        return track_stats

    # Track A: World Satire & Irony Classics
    if args.max_satire_passages > 0:
        satire_items: list[dict[str, Any]] = []
        for w in SATIRE_GUTENBERG_WORKS:
            try:
                req = urllib.request.Request(w["url"], headers={"User-Agent": "Meiiie-Literary-Research/2.0"})
                with urllib.request.urlopen(req, timeout=30) as resp:
                    raw = resp.read().decode("utf-8", errors="replace")
                body = strip_gutenberg_boilerplate(raw)
                cap = min(int(w["max_passages"]), max(1, args.max_satire_passages - len(satire_items)))
                chunks = split_literary_passages(body, min_chars=700, max_chars=1700, limit=cap)
                print(f"[satire-stem-v2] Loaded {w['author']} ({w['title']}): {len(chunks)} passages", flush=True)
                for i, ch in enumerate(chunks):
                    satire_items.append({
                        "work_id": w["id"],
                        "author": w["author"],
                        "death_year": w["death_year"],
                        "title": w["title"],
                        "style_note": w["style_note"],
                        "passage_idx": i,
                        "source_text": ch,
                        "license": "Public Domain (VN IP Law Art. 27)",
                    })
                if len(satire_items) >= args.max_satire_passages:
                    break
            except Exception as exc:
                print(f"[satire-stem-v2] Skip {w['id']}: {exc}", flush=True)
        summary["tracks"]["satire_classics_v2"] = _run_track(
            track_name="satire_classics_v2",
            mode="satire",
            items=satire_items,
            out_file=out_dir / "vn_satire_classics_v2.jsonl.zst",
            temperature=0.35,
        )

    # Track B: OpenStax CC-BY-4.0 University STEM Textbooks
    if args.max_stem_passages > 0:
        stem_items = _load_openstax_passages(args.max_stem_passages)
        print(f"[satire-stem-v2] Collected {len(stem_items)} OpenStax CC-BY STEM passages", flush=True)
        summary["tracks"]["openstax_stem_v1"] = _run_track(
            track_name="openstax_stem_v1",
            mode="stem",
            items=stem_items,
            out_file=out_dir / "vn_openstax_stem_v1.jsonl.zst",
            temperature=0.15,
        )

    rep_path = out_dir / "satire_and_stem_v2_report.json"
    rep_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.drive_remote_dir:
        _upload_to_drive(rep_path, args.drive_remote_dir, rclone_bin, args.rclone_conf, compress=False)
    print(f"[satire-stem-v2] ALL DONE: {json.dumps(summary, ensure_ascii=False)}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Blackwell MTP Satire Classics + OpenStax STEM Vietnamese Transcreator v2")
    p.add_argument("--model", default="Qwen/Qwen4-35B-A3B-FP8")
    p.add_argument("--output-dir", default="/content/meiiie_lab/satire_and_stem_v2")
    p.add_argument("--max-satire-passages", type=int, default=600)
    p.add_argument("--max-stem-passages", type=int, default=2500)
    p.add_argument("--gpu-util", type=float, default=0.90)
    p.add_argument("--max-model-len", type=int, default=4096)
    p.add_argument("--kv-cache-dtype", default="nvfp4")
    p.add_argument("--use-mtp", action="store_true", default=True)
    p.add_argument("--drive-remote-dir", default="meiiie_gdrive:Meiiie_Data_Vault/literary_and_stem_gold_v2")
    p.add_argument("--rclone-conf", default="/root/.config/rclone/rclone.conf")
    run_factory_v2(p.parse_args())


if __name__ == "__main__":
    main()
