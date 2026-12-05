"""Streaming Zero-Leak Vietnamese Pretraining Corpus Packer (15B-50B+ token scale for Meiiie Stage 6+).

Streams directly from open HuggingFace Vietnamese corpora (FineWeb2 `vie_Latn` ~65B tok,
FinePDFs `vie_Latn` textbooks/academic PDFs, HPLT 3.0 `vie_Latn`, plus local Wikimedia Books),
applies deterministic Vietnamese quality & diacritic filtering, enforces 0-leak isolation
against ALL 7 frozen benchmark suites + VIVID 800 choices, splits train/eval by stable hash
BEFORE exact deduplication, and packs directly into uint16 `.bin` shards (default 1.0B tok/shard).

Example (run directly on Colab G4 / datacenter link):
    python -m meiiie.stream_pack_vn_corpus \\
        --output-dir /content/stage6_vn_5b \\
        --target-tokens 5000000000 \\
        --shard-tokens 1000000000 \\
        --sources fineweb2:0.70,finepdfs:0.20,hplt3:0.10
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import time
import unicodedata
from typing import Iterator

import numpy as np
from tokenizers import Tokenizer

from meiiie.build_sft_v6 import ASSETS, TOKENIZER, frozen_suite
from meiiie.eval_vn import vietnamese_ai_slop_hits

VN_DIACRITIC_CHARS = set(
    "àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ"
    "ÀÁẢÃẠĂẰẮẲẴẶÂẦẤẨẪẬÈÉẺẼẸÊỀẾỂỄỆÌÍỈĨỊÒÓỎÕỌÔỒỐỔỖỘƠỜỚỞỠỢÙÚỦŨỤƯỪỨỬỮỰỲÝỶỸỴĐ"
)
URL_SPAM_RE = re.compile(r"https?://\S+", re.I)
WS_RE = re.compile(r"\s+")
WORD_RE = re.compile(r"[0-9A-Za-zÀ-ỹĐđ]+")

# Ruthless Vietnamese web-junk, gambling, SEO, adult, and black-credit spam filter (0 GPU cost)
VN_HARD_SPAM_RE = re.compile(
    r"\b(?:"
    r"nhà\s+cái|cá\s+cược|tài\s+xỉu|lô\s+đề|soi\s+cầu|kèo\s+nhà\s+cái|"
    r"nổ\s+hũ|bắn\s+cá\s+đổi\s+thưởng|xổ\s+số\s+miền|đá\s+gà\s+trực\s+tiếp|"
    r"kubet|789bet|jun88|fb88|hi88|new88|shbet|okvip|ae888|mb66|f8bet|sv388|w88|"
    r"vay\s+tiền\s+nhanh|tín\s+dụng\s+đen|phim\s+người\s+lớn|clip\s+nóng|gái\s+gọi"
    r")\b",
    re.I,
)
VN_BOILERPLATE_RE = re.compile(
    r"(?:"
    r"thêm\s+vào\s+giỏ\s+hàng|mua\s+ngay|liên\s+hệ\s+hotline|đăng\s+nhập\s+để\s+bình\s+luận|"
    r"chính\s+sách\s+bảo\s+mật|điều\s+khoản\s+sử\s+dụng|bản\s+quyền\s+thuộc\s+về|"
    r"xem\s+thêm\s+bài\s+viết|chia\s+sẻ\s+bài\s+viết|từ\s+khóa\s+liên\s+quan|"
    r"bình\s+luận\s+của\s+bạn|đặt\s+hàng\s+ngay|giá\s+khuyến\s+mãi|miễn\s+phí\s+vận\s+chuyển"
    r")",
    re.I,
)
BOILERPLATE_LINE_RE = re.compile(
    r"^(?:xem\s+thêm|bài\s+viết\s+liên\s+quan|từ\s+khóa|tags?|nguồn\s*:|chia\s+sẻ\s*:|"
    r"bản\s+quyền|copyright|all\s+rights\s+reserved|chính\s+sách\s+bảo\s+mật|liên\s+hệ\s*:)",
    re.I,
)

# Stage 6B VN-Edu deterministic educational density filter (Direction A: Phi / SmolLM-Edu style)
VN_NON_EDU_NEWS_RE = re.compile(
    r"\b(?:"
    r"tỷ\s+số|vòng\s+bảng|ngoại\s+hạng\s+anh|chuyển\s+nhượng|cầu\s+thủ|huấn\s+luyện\s+viên|bàn\s+thắng|"
    r"showbiz|hoa\s+hậu|scandal|thảm\s+đỏ|bạn\s+gái\s+cũ|đám\s+cưới\s+của|tử\s+vi\s+hôm\s+nay|con\s+giáp\s+may\s+mắn|"
    r"giá\s+vàng\s+hôm\s+nay|mua\s+bán\s+nhà\s+đất|căn\s+hộ\s+chung\s+cư|tuyển\s+dụng\s+gấp|mức\s+lương\s+thỏa\s+thuận|"
    r"bảng\s+giá\s+xe|khởi\s+tố\s+bị\s+can|bắt\s+giữ\s+đối\s+tượng|va\s+chạm\s+giao\s+thông|tai\s+nạn\s+liên\s+hoàn"
    r")\b",
    re.I,
)
VN_EDU_CAUSAL_RE = re.compile(
    r"\b(?:"
    r"nguyên\s+nhân|cơ\s+chế|quá\s+trình|hiện\s+tượng|định\s+nghĩa|khái\s+niệm|"
    r"đặc\s+điểm|cấu\s+tạo|chức\s+năng|vai\s+trò|tác\s+dụng|phân\s+loại|so\s+sánh|"
    r"nguyên\s+lý|định\s+luật|công\s+thức|phương\s+pháp|ví\s+dụ|giải\s+thích|"
    r"vì\s+sao|kết\s+quả\s+là|do\s+đó|bởi\s+vì|dẫn\s+đến|hình\s+thành|biến\s+đổi"
    r")\b",
    re.I,
)
VN_EDU_DOMAIN_RE = re.compile(
    r"\b(?:"
    r"sinh\s+học|vật\s+lý|hóa\s+học|toán\s+học|địa\s+lý|lịch\s+sử|thiên\s+văn|y\s+học|"
    r"dinh\s+dưỡng|sinh\s+thái|động\s+vật|thực\s+vật|gia\s+cầm|tế\s+bào|năng\s+lượng|"
    r"nhiệt\s+độ|áp\s+suất|ánh\s+sáng|âm\s+thanh|khí\s+quyển|hệ\s+mặt\s+trời|điện\s+từ|"
    r"văn\s+học|ngữ\s+pháp|triết\s+học|kinh\s+tế\s+học|giải\s+phẫu|tiến\s+hóa|tự\s+nhiên|"
    r"khoa\s+học|nghiên\s+cứu|thí\s+nghiệm|phản\s+ứng|chất\s+lỏng|chất\s+khí|kim\s+loại|"
    r"hệ\s+thống|kiến\s+thức|giáo\s+dục|sách\s+giáo\s+khoa|bài\s+học|tác\s+phẩm"
    r")\b",
    re.I,
)


def score_vietnamese_edu(nfc: str, source_key: str) -> tuple[bool, int, str]:
    """Deterministic Vietnamese educational density gate (0 GPU cost, Phi/SmolLM-Edu style)."""
    if source_key == "wikipedia_vi":
        return True, 6, "ok"
    sample = nfc[:8000]
    non_edu_hits = len(VN_NON_EDU_NEWS_RE.findall(sample))
    if non_edu_hits >= 2:
        return False, 0, "non_edu_news_gossip"
    causal_hits = len({m.group(0).casefold() for m in VN_EDU_CAUSAL_RE.finditer(sample)})
    domain_hits = len({m.group(0).casefold() for m in VN_EDU_DOMAIN_RE.finditer(sample)})
    paras = [p for p in sample.split("\n\n") if len(p.strip()) >= 80]
    struct_bonus = 1 if len(paras) >= 3 else 0
    score = min(10, causal_hits + domain_hits + struct_bonus - non_edu_hits)
    min_req = 2 if source_key == "finepdfs" else 4
    if score < min_req:
        return False, score, "low_edu_density"
    return True, score, "ok"

SOURCE_RECIPES: dict[str, dict[str, str]] = {
    "fineweb2": {
        "dataset": "HuggingFaceFW/fineweb-2",
        "config": "vie_Latn",
        "split": "train",
        "text_field": "text",
        "domain_tag": "<|kienthuc|>",
    },
    "finepdfs": {
        "dataset": "HuggingFaceFW/finepdfs",
        "config": "vie_Latn",
        "split": "train",
        "text_field": "text",
        "domain_tag": "<|kienthuc|>",
    },
    "wikipedia_vi": {
        "dataset": "wikimedia/wikipedia",
        "config": "20231101.vi",
        "split": "train",
        "text_field": "text",
        "domain_tag": "<|kienthuc|>",
    },
    "hplt3": {
        "dataset": "HPLT/HPLT3.0_cleaned",
        "config": "vie_Latn",
        "split": "train",
        "text_field": "text",
        "domain_tag": "<|kienthuc|>",
    },
}


def build_frozen_leak_filter() -> tuple[set[str], re.Pattern[str] | None]:
    """Load ALL frozen benchmark prompts (v2 + VIVID + Benchmark v3) for strict 0-leak quarantine."""
    prompts, _ = frozen_suite()
    vivid_path = ASSETS / "benchmarks/vivid_idioms_eval_v1.jsonl"
    for line in vivid_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        prompts.extend(c[3:] for c in row.get("choices", []) if len(c) > 3)
    try:
        from meiiie.benchmark_v3 import CAUSAL_SCIENCE_50, SHORT_ACK_MULTITURN_30, STRICT_LUC_BAT_20

        prompts.extend(p for _, p, _ in CAUSAL_SCIENCE_50)
        prompts.extend(item["prompt"] for item in STRICT_LUC_BAT_20)
        for item in SHORT_ACK_MULTITURN_30:
            prompts.extend(item["turns"])
    except Exception:
        pass
    norm_prompts = [WS_RE.sub(" ", unicodedata.normalize("NFC", p).casefold()).strip() for p in prompts]
    exact_set = {p for p in norm_prompts if len(p) >= 24}
    anchors = sorted({p[:64] for p in norm_prompts if len(p) >= 48})
    anchor_re = re.compile("|".join(re.escape(a) for a in anchors)) if anchors else None
    return exact_set, anchor_re


def clean_vietnamese_document(text: str) -> str:
    """Strip trailing/standalone web boilerplate lines and normalize NFC cleanly."""
    nfc = unicodedata.normalize("NFC", text).strip()
    cleaned_lines: list[str] = []
    for ln in nfc.splitlines():
        s = ln.strip()
        if not s:
            if cleaned_lines and cleaned_lines[-1] != "":
                cleaned_lines.append("")
            continue
        if BOILERPLATE_LINE_RE.match(s) and len(s) < 160:
            continue
        cleaned_lines.append(s)
    return "\n".join(cleaned_lines).strip()


def is_high_quality_vietnamese(
    text: str,
    *,
    min_chars: int = 400,
    max_chars: int = 40_000,
    min_vn_diacritic_ratio: float = 0.14,
) -> tuple[bool, str]:
    """Ruthless, deterministic Vietnamese purity & anti-junk quality gate (0 GPU cost)."""
    if not text:
        return False, "empty"
    nfc = clean_vietnamese_document(text)
    n = len(nfc)
    if n < min_chars:
        return False, "too_short"
    if n > max_chars:
        return False, "too_long"
    if "\ufffd" in nfc:
        return False, "utf8_corrupt"
    if VN_HARD_SPAM_RE.search(nfc) is not None:
        return False, "hard_spam_gambling_adult"
    if len(VN_BOILERPLATE_RE.findall(nfc)) >= 2:
        return False, "ecommerce_boilerplate"
    digits = sum(1 for c in nfc if c.isdigit())
    if (digits / n) > 0.12:
        return False, "numeric_table_dump"
    letters = [c for c in nfc if c.isalpha()]
    if len(letters) < 220:
        return False, "low_alpha"
    alpha_ratio = len(letters) / n
    if alpha_ratio < 0.65:
        return False, "noisy_symbols"
    uppers = sum(1 for c in letters if c.isupper())
    if (uppers / len(letters)) > 0.25:
        return False, "excessive_all_caps"
    vn_diac = sum(1 for c in letters if c in VN_DIACRITIC_CHARS)
    if (vn_diac / len(letters)) < min_vn_diacritic_ratio:
        return False, "low_vn_diacritics"
    if len(URL_SPAM_RE.findall(nfc)) > 3:
        return False, "url_spam"
    lines = [ln.strip() for ln in nfc.splitlines() if ln.strip()]
    if len(lines) >= 6:
        unique_lines = len(set(lines))
        if unique_lines / len(lines) < 0.68:
            return False, "boilerplate_repeat"
    if len(lines) >= 8:
        short_lines = sum(1 for ln in lines if len(ln) < 28)
        if short_lines / len(lines) > 0.55:
            return False, "ocr_or_toc_fragments"
    words = WORD_RE.findall(nfc.casefold())
    if len(words) < 70:
        return False, "too_few_words"
    mean_word_len = sum(len(w) for w in words) / len(words)
    if mean_word_len < 2.6 or mean_word_len > 9.0:
        return False, "garbled_ocr_spacing"
    if len(words) >= 40:
        ngrams = [tuple(words[i : i + 5]) for i in range(len(words) - 4)]
        if len(set(ngrams)) / len(ngrams) < 0.72:
            return False, "seo_5gram_repeat"
    if vietnamese_ai_slop_hits(nfc) >= 2:
        return False, "ai_slop"
    return True, "ok"


def doc_hash_64(text: str) -> int:
    norm = WS_RE.sub(" ", unicodedata.normalize("NFC", text).casefold()).strip()
    return int.from_bytes(hashlib.blake2b(norm.encode("utf-8"), digest_size=8).digest(), "little")


def stable_split(h64: int, eval_permille: int = 5) -> str:
    """Stable hash split BEFORE exact deduplication (0.5% eval by default)."""
    return "eval" if (h64 % 1000) < eval_permille else "train"


def stream_hf_source(
    source_key: str,
    *,
    num_shards: int = 1,
    shard_index: int = 0,
    skip_docs: int = 0,
    repeat_epochs: int = 1,
) -> Iterator[tuple[str, str]]:
    """Yield (text, domain_tag) streaming from HuggingFace without downloading full 120GB Parquet."""
    from datasets import load_dataset

    spec = SOURCE_RECIPES[source_key]
    field = spec["text_field"]
    tag = spec["domain_tag"]
    for epoch in range(max(1, repeat_epochs)):
        ds = load_dataset(spec["dataset"], spec["config"], split=spec["split"], streaming=True)
        effective_skip = skip_docs
        if num_shards > 1:
            n_files = int(getattr(ds, "n_shards", None) or getattr(ds, "num_shards", None) or 0)
            if skip_docs > 0 and n_files >= num_shards * 2:
                # Jump straight to the disjoint second half of HF Parquet files in 0s (zero wasted downloads!)
                ds = ds.shard(num_shards=num_shards * 2, index=num_shards + shard_index)
                use_stride = False
                effective_skip = 0
            elif n_files >= num_shards:
                ds = ds.shard(num_shards=num_shards, index=shard_index)
                use_stride = False
                effective_skip = min(skip_docs, 200 if source_key == "finepdfs" else 1_000)
            else:
                use_stride = True
                effective_skip = min(skip_docs, 200 if source_key == "finepdfs" else 1_000)
        else:
            n_files = int(getattr(ds, "n_shards", None) or getattr(ds, "num_shards", None) or 0)
            use_stride = False
        if shard_index == 0 and epoch == 0:
            print(
                f"[stream] {source_key}: n_shards={n_files} | num_workers={num_shards} | stride={use_stride} | skip_docs={effective_skip}",
                flush=True,
            )
        skipped = 0
        for idx, row in enumerate(ds):
            if use_stride and (idx % num_shards) != shard_index:
                continue
            if epoch == 0 and effective_skip > 0 and skipped < effective_skip:
                skipped += 1
                continue
            txt = row.get(field)
            if isinstance(txt, str) and txt:
                yield txt, tag


def parse_source_mix(spec: str) -> list[tuple[str, float]]:
    items: list[tuple[str, float]] = []
    for part in spec.split(","):
        k, _, w = part.partition(":")
        k = k.strip()
        if k not in SOURCE_RECIPES:
            raise ValueError(f"Unknown source '{k}'. Available: {sorted(SOURCE_RECIPES)}")
        items.append((k, float(w or "1.0")))
    total = sum(w for _, w in items)
    return [(k, w / total) for k, w in items]


def pack_streaming_corpus(
    *,
    output_dir: Path,
    target_tokens: int,
    shard_tokens: int = 1_000_000_000,
    eval_target_tokens: int = 5_000_000,
    sources_spec: str = "fineweb2:0.70,finepdfs:0.20,hplt3:0.10",
    tokenizer_path: Path = TOKENIZER,
    source_streams: dict[str, Iterator[tuple[str, str]]] | None = None,
    num_shards: int = 1,
    shard_index: int = 0,
    edu_mode: bool = False,
    skip_docs_offset: int = 0,
    wiki_epochs: int = 1,
    seen_bloom_in: Path | None = None,
    seen_bloom_out: Path | None = None,
    lsh_bloom_in: Path | None = None,
    lsh_bloom_out: Path | None = None,
    quality_clf_path: Path | None = None,
    quality_min_score: float = 2.5,
    block_sensitive_politics: bool = False,
) -> dict:
    """Stream, filter, 0-leak check, hash-split, exact-dedup, and write uint16 `.bin` shards."""
    t0 = time.perf_counter()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(tokenizer_path))
    eos_id = int(tok.token_to_id("<eos>") or 3)
    exact_frozen, _ = build_frozen_leak_filter()
    frozen_shingles: set[tuple[str, ...]] = set()
    frozen_first_w: set[str] = set()
    for _p in exact_frozen:
        _ws = WORD_RE.findall(_p)
        if len(_ws) >= 6:
            _t = tuple(_ws[:6])
            frozen_shingles.add(_t)
            frozen_first_w.add(_t[0])

    def _is_frozen_leak(norm_cf: str) -> bool:
        if norm_cf in exact_frozen:
            return True
        ws = WORD_RE.findall(norm_cf)
        n_w = len(ws)
        if n_w < 6:
            return False
        for i in range(n_w - 5):
            if ws[i] in frozen_first_w and tuple(ws[i : i + 6]) in frozen_shingles:
                return True
        return False

    mix = parse_source_mix(sources_spec)
    streams = source_streams or {
        k: stream_hf_source(
            k,
            num_shards=num_shards,
            shard_index=shard_index,
            skip_docs=(0 if k == "wikipedia_vi" else skip_docs_offset),
            repeat_epochs=(wiki_epochs if k == "wikipedia_vi" else 1),
        )
        for k, _ in mix
    }
    schedule: list[str] = []
    for k, frac in mix:
        schedule.extend([k] * max(1, round(frac * 100)))

    seen_train: set[int] = set()
    seen_eval: set[int] = set()
    exact_bloom = None
    lsh_bloom = None
    if seen_bloom_in or seen_bloom_out:
        from meiiie.data_ledger import ExactBloomFilter

        exact_bloom = (
            ExactBloomFilter.load(Path(seen_bloom_in))
            if (seen_bloom_in and Path(seen_bloom_in).exists())
            else ExactBloomFilter.create(capacity=25_000_000, fpr=0.001)
        )
    if lsh_bloom_in or lsh_bloom_out:
        from meiiie.data_ledger import LSHBloomIndex

        lsh_bloom = (
            LSHBloomIndex.load(Path(lsh_bloom_in))
            if (lsh_bloom_in and Path(lsh_bloom_in).exists())
            else LSHBloomIndex.create(capacity_docs=10_000_000, fpr_per_band=0.0005)
        )
    quality_scorer = None
    if quality_clf_path is not None and Path(quality_clf_path).exists():
        from meiiie.build_vn_quality_classifier_g4 import load_vn_quality_scorer

        quality_scorer = load_vn_quality_scorer(Path(quality_clf_path))
    politics_checker = None
    if block_sensitive_politics:
        from meiiie.web_chat.safety_guard import check_sensitive_text

        politics_checker = check_sensitive_text
    rejects = Counter()
    kept_by_source = Counter()
    tokens_by_source = Counter()

    train_tokens_written = 0
    eval_tokens_written = 0
    shard_idx = 0
    shard_tok_count = 0
    shard_files: list[str] = []

    def _open_shard(idx: int):
        p = output_dir / f"train_shard_{idx:03d}.bin"
        shard_files.append(p.name)
        return p.open("wb")

    train_fh = _open_shard(shard_idx)
    eval_fh = (output_dir / "eval_stage6.bin").open("wb")
    train_buf: list[int] = []
    eval_buf: list[int] = []
    FLUSH_CHUNK = 262_144
    BATCH_DOCS = 256

    def _flush(buf: list[int], fh) -> None:
        if buf:
            np.asarray(buf, dtype="<u2").tofile(fh)
            buf.clear()

    pending_train: list[tuple[str, str]] = []
    pending_eval: list[str] = []
    pending_clf: list[tuple[str, str, str, str, int]] = []  # (src_key, domain_tag, nfc, norm_cf, h64)
    CLF_BATCH = 64
    audit_kept: list[dict] = []
    audit_rejected: list[dict] = []
    next_log_tok = 100_000_000

    def _encode_and_commit_train() -> None:
        nonlocal train_tokens_written, shard_idx, shard_tok_count, train_fh, next_log_tok
        if not pending_train:
            return
        texts = [t for _, t in pending_train]
        srcs = [s for s, _ in pending_train]
        pending_train.clear()
        encs = tok.encode_batch(texts, add_special_tokens=False)
        for src_k, enc in zip(srcs, encs):
            ids = enc.ids
            train_buf.extend(ids)
            train_buf.append(eos_id)
            n_ids = len(ids) + 1
            train_tokens_written += n_ids
            shard_tok_count += n_ids
            kept_by_source[src_k] += 1
            tokens_by_source[src_k] += n_ids
            if len(train_buf) >= FLUSH_CHUNK:
                _flush(train_buf, train_fh)
            if train_tokens_written >= next_log_tok:
                elapsed = max(time.perf_counter() - t0, 1e-3)
                rate_m_min = (train_tokens_written / 1e6) / (elapsed / 60.0)
                print(
                    f"[pack] {train_tokens_written/1e9:.3f}B/{target_tokens/1e9:.2f}B tok "
                    f"| eval={eval_tokens_written/1e6:.2f}M | {rate_m_min:.1f}M tok/min "
                    f"| kept={sum(kept_by_source.values())} | rej={sum(rejects.values())} "
                    f"| top_rej={rejects.most_common(4)}",
                    flush=True,
                )
                next_log_tok += 100_000_000
            if shard_tok_count >= shard_tokens and train_tokens_written < target_tokens:
                _flush(train_buf, train_fh)
                train_fh.close()
                shard_idx += 1
                shard_tok_count = 0
                train_fh = _open_shard(shard_idx)
                print(
                    f"[pack] shard {shard_idx:03d} opened | total_train={train_tokens_written/1e9:.3f}B tok "
                    f"| eval={eval_tokens_written/1e6:.2f}M tok | elapsed={time.perf_counter()-t0:.1f}s",
                    flush=True,
                )

    def _encode_and_commit_eval() -> None:
        nonlocal eval_tokens_written
        if not pending_eval:
            return
        texts = list(pending_eval)
        pending_eval.clear()
        for enc in tok.encode_batch(texts, add_special_tokens=False):
            ids = enc.ids
            eval_buf.extend(ids)
            eval_buf.append(eos_id)
            eval_tokens_written += len(ids) + 1
            if len(eval_buf) >= FLUSH_CHUNK:
                _flush(eval_buf, eval_fh)

    def _commit_candidate(src_key: str, domain_tag: str, nfc: str, norm_cf: str, h64: int, clf_sc: float | None = None) -> None:
        sp = stable_split(h64)
        if sp == "eval":
            if h64 in seen_eval or h64 in seen_train:
                rejects["dedup_eval"] += 1
                return
            if eval_tokens_written >= eval_target_tokens:
                return
            seen_eval.add(h64)
            pending_eval.append(f"{domain_tag}{nfc}")
            if len(pending_eval) >= 64:
                _encode_and_commit_eval()
        else:
            allow_wiki_repeat = src_key == "wikipedia_vi" and wiki_epochs > 1
            if (h64 in seen_eval) or (not allow_wiki_repeat and h64 in seen_train):
                rejects["dedup_train"] += 1
                return
            if not allow_wiki_repeat and exact_bloom is not None:
                if exact_bloom.add_normalized(norm_cf):
                    rejects["dedup_cross_stage_exact"] += 1
                    return
            if not allow_wiki_repeat and lsh_bloom is not None:
                if lsh_bloom.check_and_add_normalized(norm_cf):
                    rejects["dedup_cross_stage_lsh"] += 1
                    return
            seen_train.add(h64)
            if len(audit_kept) < 30:
                rec = {"status": "kept", "source": src_key, "chars": len(nfc), "preview": nfc[:320]}
                if clf_sc is not None:
                    rec["clf_score"] = round(float(clf_sc), 3)
                audit_kept.append(rec)
            pending_train.append((src_key, f"{domain_tag}{nfc}"))
            if len(pending_train) >= BATCH_DOCS:
                _encode_and_commit_train()

    def _flush_clf_batch() -> None:
        if not pending_clf:
            return
        batch = list(pending_clf)
        pending_clf.clear()
        scores, _ = quality_scorer([c[2] for c in batch])
        for (src_k, dtag, nfc_t, ncf, h64_v), sc_val in zip(batch, scores):
            sc_f = float(sc_val)
            if sc_f < quality_min_score and src_k != "wikipedia_vi":
                rejects["clf_low_quality"] += 1
                if len(audit_rejected) < 30:
                    audit_rejected.append(
                        {
                            "status": "rejected",
                            "source": src_k,
                            "reason": f"clf_low_quality(sc={sc_f:.2f})",
                            "preview": nfc_t[:280],
                        }
                    )
                continue
            _commit_candidate(src_k, dtag, nfc_t, ncf, h64_v, clf_sc=sc_f)

    slot = 0
    exhausted: set[str] = set()
    try:
        while train_tokens_written < target_tokens and len(exhausted) < len(streams):
            src_key = schedule[slot % len(schedule)]
            slot += 1
            if src_key in exhausted:
                continue
            try:
                raw_text, domain_tag = next(streams[src_key])
            except StopIteration:
                exhausted.add(src_key)
                continue

            ok, reason = is_high_quality_vietnamese(raw_text)
            if not ok:
                rejects[reason] += 1
                if len(audit_rejected) < 30:
                    audit_rejected.append(
                        {"status": "rejected", "source": src_key, "reason": reason, "preview": raw_text[:280]}
                    )
                continue

            nfc = clean_vietnamese_document(raw_text)
            if politics_checker is not None:
                p_blocked, p_cat, _ = politics_checker(nfc[:2500])
                if p_blocked:
                    rejects[f"policy_{p_cat}"] += 1
                    if len(audit_rejected) < 30:
                        audit_rejected.append(
                            {"status": "rejected", "source": src_key, "reason": f"policy_{p_cat}", "preview": nfc[:280]}
                        )
                    continue
            if edu_mode:
                edu_ok, edu_sc, edu_reason = score_vietnamese_edu(nfc, src_key)
                if not edu_ok:
                    rejects[edu_reason] += 1
                    if len(audit_rejected) < 30:
                        audit_rejected.append(
                            {
                                "status": "rejected",
                                "source": src_key,
                                "reason": f"{edu_reason}(sc={edu_sc})",
                                "preview": nfc[:280],
                            }
                        )
                    continue
            norm_cf = WS_RE.sub(" ", nfc.casefold()).strip()
            if _is_frozen_leak(norm_cf):
                rejects["frozen_benchmark_leak"] += 1
                continue

            h64 = int.from_bytes(hashlib.blake2b(norm_cf.encode("utf-8"), digest_size=8).digest(), "little")
            if quality_scorer is not None:
                pending_clf.append((src_key, domain_tag, nfc, norm_cf, h64))
                if len(pending_clf) >= CLF_BATCH:
                    _flush_clf_batch()
            else:
                _commit_candidate(src_key, domain_tag, nfc, norm_cf, h64)
    finally:
        if quality_scorer is not None:
            _flush_clf_batch()
        _encode_and_commit_train()
        _encode_and_commit_eval()
        _flush(train_buf, train_fh)
        _flush(eval_buf, eval_fh)
        train_fh.close()
        eval_fh.close()

    assert len(seen_train & seen_eval) == 0, "Train/eval exact hash leak!"
    if exact_bloom is not None and seen_bloom_out is not None:
        exact_bloom.save(Path(seen_bloom_out))
    if lsh_bloom is not None and lsh_bloom_out is not None:
        lsh_bloom.save(Path(lsh_bloom_out))
    with (output_dir / "sample_audit_kept_rejected.jsonl").open("w", encoding="utf-8") as af:
        for rec in audit_kept + audit_rejected:
            af.write(json.dumps(rec, ensure_ascii=False) + "\n")
    manifest = {
        "target_tokens": target_tokens,
        "train_tokens_written": train_tokens_written,
        "eval_tokens_written": eval_tokens_written,
        "train_docs": len(seen_train),
        "eval_docs": len(seen_eval),
        "train_eval_overlap": 0,
        "frozen_leak_blocked": int(rejects["frozen_benchmark_leak"]),
        "shards": shard_files,
        "sources_spec": sources_spec,
        "kept_by_source": dict(kept_by_source),
        "tokens_by_source": dict(tokens_by_source),
        "rejects": dict(rejects),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    (output_dir / "stage6_corpus_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="Stream & pack 15B-50B+ pure Vietnamese pretraining shards.")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--target-tokens", type=int, default=5_000_000_000)
    ap.add_argument("--shard-tokens", type=int, default=1_000_000_000)
    ap.add_argument("--eval-target-tokens", type=int, default=5_000_000)
    ap.add_argument("--sources", default="fineweb2:0.70,finepdfs:0.20,hplt3:0.10")
    ap.add_argument("--tokenizer", type=Path, default=TOKENIZER)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--edu-mode", action="store_true", help="Enable Stage 6B VN-Edu high-educational-density filter")
    ap.add_argument("--skip-docs-offset", type=int, default=0, help="Skip first N docs per web/PDF stream for fresh shards")
    ap.add_argument("--wiki-epochs", type=int, default=1, help="Upsample clean Wikipedia VI across N epochs (eval still isolated)")
    ap.add_argument("--seen-bloom-in", type=Path, default=None, help="Historical ExactBloomFilter to block cross-stage exact repeats")
    ap.add_argument("--seen-bloom-out", type=Path, default=None, help="Output path for updated ExactBloomFilter")
    ap.add_argument("--lsh-bloom-in", type=Path, default=None, help="Historical LSHBloomIndex to block cross-stage/cross-source near-dups")
    ap.add_argument("--lsh-bloom-out", type=Path, default=None, help="Output path for updated LSHBloomIndex")
    ap.add_argument("--quality-clf", type=Path, default=None, help="Trained Tier-3 CPU quality classifier (.joblib) to filter out SEO/spam/MT/admin")
    ap.add_argument("--quality-min-score", type=float, default=2.5, help="Minimum Ridge quality score (0..5) required to keep non-wiki docs")
    ap.add_argument("--block-sensitive-politics", action="store_true", help="Exclude sensitive political commentary & severe NSFW docs from pretraining")
    args = ap.parse_args()
    m = pack_streaming_corpus(
        output_dir=args.output_dir,
        target_tokens=args.target_tokens,
        shard_tokens=args.shard_tokens,
        eval_target_tokens=args.eval_target_tokens,
        sources_spec=args.sources,
        tokenizer_path=args.tokenizer,
        num_shards=args.num_shards,
        shard_index=args.shard_index,
        edu_mode=args.edu_mode,
        skip_docs_offset=args.skip_docs_offset,
        wiki_epochs=args.wiki_epochs,
        seen_bloom_in=args.seen_bloom_in,
        seen_bloom_out=args.seen_bloom_out,
        lsh_bloom_in=args.lsh_bloom_in,
        lsh_bloom_out=args.lsh_bloom_out,
        quality_clf_path=args.quality_clf,
        quality_min_score=args.quality_min_score,
        block_sensitive_politics=args.block_sensitive_politics,
    )
    print(json.dumps(m, indent=2, ensure_ascii=False), flush=True)
    # Bypass HuggingFace streaming / pyarrow background HTTP thread exit hang
    import os
    os._exit(0)


if __name__ == "__main__":
    main()
