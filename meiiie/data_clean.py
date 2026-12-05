"""Streaming Vietnamese text cleaner, quality tagger, and hash-stable split for Meiiie v2."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import glob
import hashlib
import os
import re
import unicodedata
from typing import Iterator

import pyarrow.parquet as pq

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
BOILER_LINE_RE = re.compile(
    r"(xem thêm|đăng ký ngay|liên hệ ngay|hotline|bình luận|chia sẻ bài viết|"
    r"copyright|bản quyền thuộc|theo dõi chúng tôi|quảng cáo|mua ngay|giá bán|"
    r"tư vấn miễn phí|điện thoại:\s*\d|zalo\s*:|facebook\.com|từ khóa:|tags?:|"
    r"bài viết liên quan|tin liên quan|nguồn ảnh:|ảnh minh họa)",
    re.IGNORECASE,
)
NAV_DUMP_RE = re.compile(
    r"(thời sự\s*[-–|]\s*xã hội|kinh doanh\s+quốc tế\s+thể thao|chủ đề hay|nhóm chủ đề)",
    re.IGNORECASE,
)
VI_DIACRITIC_RE = re.compile(
    r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ"
    r"ÀÁẠẢÃÂẦẤẬẨẪĂẰẮẶẢÃÈÉẸẺẼÊỀẾỆỂỄÌÍỊỈĨÒÓỌỎÕÔỒỐỘỔỖƠỜỚỢỞỠÙÚỤỦŨƯỪỨỰỬỮỲÝỴỶỸĐ]"
)
CN_WEBNOVEL_RE = re.compile(
    r"\b(?:tiên hiệp|tu tiên|pháp lực|linh khí|linh lực|túi trữ vật|nguyên anh|kim đan|trúc cơ|"
    r"luyện khí|tông môn|đồng môn|tổng tài|xuyên không|trọng sinh|vương phi|nương tử|phu quân|"
    r"sư huynh|sư muội|bản tọa|tại hạ(?!\s+viện\b)|kiếm khí|ma tông|thánh nữ|đan điền|cảnh giới|tu vi|"
    r"huyền huyễn|truyện convert|ngôn tình|sủng thê|đam mỹ|trạch đấu|cung đấu|hoàng thúc|bệ hạ)\b",
    re.IGNORECASE,
)
WIKI_MT_SCAR_RE = re.compile(r"\(\s*\)\s+là một|''[a-zA-Z]+''\s+in the\s+", re.IGNORECASE)
DROP_DOMAINS = frozenset({"Online_Communities", "Shopping", "Real_Estate", "Internet_and_Telecom"})


@dataclass
class CleanResult:
    kept: bool
    reason: str
    text: str
    doc_hash: str
    split: str  # "train" or "eval"
    is_cn_webnovel: bool
    trigram_rep: float
    domain: str = ""
    domain_tag: str = "<|kienthuc|>"


def map_domain_tag(domain: str) -> str:
    d = (domain or "").lower()
    if "books" in d or "literature" in d:
        return "<|vanhoc|>"
    if "arts" in d or "people" in d or "society" in d:
        return "<|tanvan|>"
    return "<|kienthuc|>"


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\u2028", "\n")
    return text


def repeated_trigram_fraction(text: str, max_words: int = 500) -> float:
    words = text.lower().split()[:max_words]
    if len(words) < 6:
        return 0.0
    trigrams = [tuple(words[i : i + 3]) for i in range(len(words) - 2)]
    counts = Counter(trigrams)
    dup = sum(v - 1 for v in counts.values() if v > 1)
    return dup / len(trigrams)


def stable_split(doc_hash: str, eval_mod: int = 1000) -> str:
    """Deterministic split assigned strictly from content hash before dedup/packing."""
    bucket = int(doc_hash[:8], 16) % eval_mod
    return "eval" if bucket == 0 else "train"


def strip_web_boilerplate(text: str) -> str:
    lines = text.split("\n")
    kept_lines: list[str] = []
    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            if kept_lines and kept_lines[-1] != "":
                kept_lines.append("")
            continue
        if NAV_DUMP_RE.search(line):
            continue
        if len(line) < 220 and (BOILER_LINE_RE.search(line) or URL_RE.search(line)):
            continue
        # Remove inline trailing URLs
        line = URL_RE.sub("", line).strip()
        if line:
            kept_lines.append(line)
    return "\n".join(kept_lines).strip()


def clean_document(
    raw_text: str,
    domain: str = "",
    min_chars: int = 250,
    max_trigram_rep: float = 0.15,
    drop_cn_webnovel: bool = True,
    drop_noisy_domains: bool = False,
) -> CleanResult:
    norm = normalize_text(raw_text or "")
    doc_hash = hashlib.sha256(norm.encode("utf-8")).hexdigest()
    split = stable_split(doc_hash)

    if drop_noisy_domains and domain in DROP_DOMAINS:
        return CleanResult(False, "noisy_domain", "", doc_hash, split, False, 0.0)
    if WIKI_MT_SCAR_RE.search(norm[:400]):
        return CleanResult(False, "mt_wiki_scar", "", doc_hash, split, False, 0.0)

    cleaned = strip_web_boilerplate(norm)
    if len(cleaned) < min_chars:
        return CleanResult(False, "too_short", "", doc_hash, split, False, 0.0)

    sample = cleaned[:1500]
    non_space = len(sample) - sample.count(" ") - sample.count("\n")
    vi_chars = len(VI_DIACRITIC_RE.findall(sample))
    if non_space == 0 or (vi_chars / non_space) < 0.12:
        return CleanResult(False, "low_vietnamese", "", doc_hash, split, False, 0.0)

    is_cn = bool(CN_WEBNOVEL_RE.search(sample))
    if drop_cn_webnovel and is_cn:
        return CleanResult(False, "cn_webnovel", "", doc_hash, split, True, 0.0)

    rep = repeated_trigram_fraction(cleaned)
    if rep > max_trigram_rep:
        return CleanResult(False, "high_repetition", "", doc_hash, split, is_cn, rep)

    return CleanResult(
        True,
        "kept",
        cleaned,
        doc_hash,
        split,
        is_cn,
        rep,
        domain=domain,
        domain_tag=map_domain_tag(domain),
    )


def iter_clean_parquet(
    parquet_dir: str,
    max_rows: int | None = None,
    drop_cn_webnovel: bool = True,
) -> Iterator[CleanResult]:
    files = sorted(glob.glob(os.path.join(parquet_dir, "*.parquet")))
    seen = 0
    for path in files:
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=4096, columns=["text", "domain"]):
            texts = batch.column(0).to_pylist()
            doms = batch.column(1).to_pylist()
            for t, d in zip(texts, doms):
                yield clean_document(t or "", d or "", drop_cn_webnovel=drop_cn_webnovel)
                seen += 1
                if max_rows is not None and seen >= max_rows:
                    return


def main() -> None:
    parser = argparse.ArgumentParser(description="Dry-run Vietnamese data cleaner on VTSNLP Parquet.")
    parser.add_argument(
        "--parquet-dir",
        default=r"D:\Meiiie\data\vietnamese_curated_postfilter_v3_3_exact_dedup_v1\data",
    )
    parser.add_argument("--dry-run-sample", type=int, default=2000)
    args = parser.parse_args()

    reasons = Counter()
    splits = Counter()
    kept_chars = 0
    total = 0
    for res in iter_clean_parquet(args.parquet_dir, max_rows=args.dry_run_sample):
        total += 1
        reasons[res.reason] += 1
        if res.kept:
            splits[res.split] += 1
            kept_chars += len(res.text)

    kept = reasons["kept"]
    print(f"Sampled {total:,} docs -> kept {kept:,} ({kept / max(total, 1) * 100:.1f}%), {kept_chars / 1e6:.2f}M clean chars")
    print(f"Splits (kept): train={splits['train']:,}, eval={splits['eval']:,}")
    print("Drop breakdown:", dict(reasons))


if __name__ == "__main__":
    main()
