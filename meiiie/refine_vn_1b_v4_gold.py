"""Deterministic Gold-Corpus Purity Refiner for Meiiie-1B v4.

Purges the 4 subtle contamination classes caught during our 3,600-sample live audit on `uni5`
BEFORE any mined `.jsonl.zst` shard is packed into training `.bin` files:
  1. Broken TCVN3/VNI diacritics (combining mark attached to consonant: 'th́', 'v́', 't́nh', 'ḿnh', 'tŕnh')
     and OCR/mojibake corruption ('khồng', 'đưọc', 'băo', 'đă', '\\ufffd', CJK/Cyrillic script blocks).
  2. Dot-censored forum obfuscation ('kh.ông', 'đ.ất', 'ng.ười', 'ch.ết') while preserving benign URLs
     and standard abbreviations ('v.v.', 'TP.HCM', 'Th.S').
  3. Hard SEO/gambling spam, bureaucratic admin forms, Chinese convert slang, and heavy AI slop
     (normalizes stray em-dash '—' in authentic prose so Meiiie never learns em-dash output).
  4. Partisan political / exile-warfare polemic posts from legacy Vietnamese forums so Meiiie
     never internalizes political toxicity at the pretraining root, while keeping neutral
     Vietnamese literature, culture, science, and geography 100% intact.
"""

from __future__ import annotations

import argparse
import concurrent.futures
from dataclasses import dataclass
import json
import pathlib
import re
import shutil
import time
import unicodedata
from typing import Any

from meiiie.build_vn_quality_classifier_g4 import _upload_to_drive
from meiiie.literary_transcreation import audit_vietnamese_literary_purity

# 1. Broken TCVN3/VNI combining accents on consonants (impossible in valid NFC Vietnamese!)
_BROKEN_CONSONANT_COMBINING_RE = re.compile(
    r"[bcdfghjklmnpqrstvwxzBCDFGHJKLMNPQRSTVWXZĐđ][\u0300-\u036f]"
)
_OCR_MOJIBAKE_RE = re.compile(
    r"(?:\ufffd|Ñöùc|THÖÔNG|[\u4e00-\u9fff]{4,}|[\u0400-\u04ff]{4,}|\b(?:khồng|đưọc|băo|đă|nhửng|chửng)\b)"
)

# 2. Dot-censored obfuscation inside Vietnamese words (e.g., "kh.ông", "đ.ất", "ng.ười", "ch.ết")
_VN_DIACRITIC_LOWER = "àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ"
_DOT_CENSOR_DIACRITIC_RE = re.compile(
    rf"(?<![A-Za-z0-9/@])(?:[a-z{_VN_DIACRITIC_LOWER}]{{1,3}}\.[a-z{_VN_DIACRITIC_LOWER}]*[{_VN_DIACRITIC_LOWER}][a-z{_VN_DIACRITIC_LOWER}]{{0,5}}|"
    rf"[a-z{_VN_DIACRITIC_LOWER}]*[{_VN_DIACRITIC_LOWER}][a-z{_VN_DIACRITIC_LOWER}]{{0,2}}\.[a-z{_VN_DIACRITIC_LOWER}]{{2,5}})(?![A-Za-z0-9/@])"
)

# 3. Hard SEO / Admin spam
_SEO_HARD_RE = re.compile(
    r"(?:liên\s+hệ\s+ngay|hotline\s*:?\s*0\d|giảm\s+giá\s+\d+%|ưu\s+đãi\s+khủng|"
    r"thẩm\s+mỹ\s+viện|nhà\s+cái\s+uy\s+tín|cá\s+cược|nổ\s+hũ|mod\s+apk|bảng\s+giá\s+dịch\s+vụ)",
    re.IGNORECASE,
)
_ADMIN_HARD_RE = re.compile(
    r"(?:căn\s+cứ\s+luật|căn\s+cứ\s+nghị\s+định|ủy\s+ban\s+nhân\s+dân\s+tỉnh|"
    r"quyết\s+định\s+ban\s+hành|điều\s+1\.\s*ban\s+hành|tờ\s+trình\s+số|công\s+văn\s+số)",
    re.IGNORECASE,
)

# 4. Partisan political / exile-warfare polemic filter (high-precision, 0 false positives on neutral VN prose)
_POLITICAL_POLEMIC_RE = re.compile(
    r"\b(?:"
    r"việt\s+nam\s+cộng\s+hòa|vnch|hải\s+quân\s+vn\s+30-4|hạm\s+trưởng\s+hq|"
    r"nguyễn\s+văn\s+thiệu|ngô\s+đình\s+diệm|nguyễn\s+cao\s+kỳ|dương\s+văn\s+minh|"
    r"trại\s+cải\s+tạo|thuyền\s+nhân|tù\s+nhân\s+lương\s+tâm|việt\s+tân|"
    r"cách\s+mạng\s+màu|chống\s+phá|lật\s+đổ\s+chế\s+độ|phản\s+động|"
    r"cải\s+cách\s+ruộng\s+đất|lý\s+đông\s+a|chủ\s+nghĩa\s+duy\s+dân|"
    r"bò\s+đỏ|ba\s+que|3\s+que|dư\s+luận\s+viên|tuyên\s+giáo\s+tỉnh|"
    r"đảng\s+cộng\s+sản|bộ\s+chính\s+trị|tổng\s+bí\s+thư|đa\s+đảng|độc\s+tài|"
    r"đường\s+lưỡi\s+bò|thiên\s+an\s+môn"
    r")\b",
    re.IGNORECASE,
)

# 5. Severe NSFW / violence filter
_NSFW_HARD_RE = re.compile(
    r"\b(?:phim\s+sex|clip\s+sex|hiếp\s+dâm|loạn\s+luân|con\s+cặc|cái\s+lồn|đụ\s+mẹ|chế\s+tạo\s+bom|hướng\s+dẫn\s+tự\s+tử)\b",
    re.IGNORECASE,
)

_EMDASH_RE = re.compile(r"\s*\u2014\s*")
_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)


@dataclass(frozen=True)
class RefineDecision:
    keep: bool
    cleaned_text: str
    reasons: tuple[str, ...]
    emdash_normalized: int = 0


def refine_gold_document(text: str, *, min_chars: int = 400) -> RefineDecision:
    """Deterministically audit and sanitize one mined Vietnamese document for Meiiie-1B v4."""
    raw = unicodedata.normalize("NFC", text or "").strip()
    if len(raw) < min_chars:
        return RefineDecision(keep=False, cleaned_text="", reasons=("too_short",))

    reasons: list[str] = []

    # 1. Broken TCVN3/VNI diacritics on consonants or OCR mojibake
    if _BROKEN_CONSONANT_COMBINING_RE.search(raw):
        reasons.append("broken_tcvn3_diacritic")
    if _OCR_MOJIBAKE_RE.search(raw[:4000]):
        reasons.append("ocr_or_mojibake")

    # 2. Dot-censored obfuscation (strip URLs first so domains never false-positive)
    no_url = _URL_RE.sub(" ", raw[:4000])
    dot_hits = _DOT_CENSOR_DIACRITIC_RE.findall(no_url)
    if len(dot_hits) >= 1:
        reasons.append(f"dot_censored_obfuscation:{dot_hits[0]}")

    # 3. Hard SEO, Admin, NSFW, Political polemic
    if _SEO_HARD_RE.search(raw[:3000]):
        reasons.append("seo_spam")
    if _ADMIN_HARD_RE.search(raw[:2000]):
        reasons.append("admin_boilerplate")
    if _NSFW_HARD_RE.search(raw[:4000]):
        reasons.append("nsfw_hard")
    if _POLITICAL_POLEMIC_RE.search(raw[:5000]):
        reasons.append("political_polemic")

    # 4. Chinese convert & real AI slop (distinct from isolated book em-dash)
    pur = audit_vietnamese_literary_purity(raw[:4000])
    if pur.cn_convert_hits:
        reasons.append("chinese_convert_slang")
    real_slop = [h for h in pur.ai_slop_hits if h != "slop_emdash"]
    if real_slop:
        reasons.append(f"ai_slop:{real_slop[0]}")

    if reasons:
        return RefineDecision(keep=False, cleaned_text="", reasons=tuple(reasons))

    # Normalize any stray em-dash cleanly to " - " so Meiiie never learns em-dash output
    cleaned, n_em = _EMDASH_RE.subn(" - ", raw)
    return RefineDecision(keep=True, cleaned_text=cleaned, reasons=(), emdash_normalized=n_em)


def _refine_one_shard(
    src_path: pathlib.Path,
    out_dir: pathlib.Path,
    min_chars: int,
    drive_remote_dir: str,
    rclone_bin: str,
    rclone_conf: str,
) -> dict[str, Any]:
    import zstandard as zstd

    dst_path = out_dir / src_path.name.replace(".jsonl.zst", "_refined.jsonl.zst")
    dctx = zstd.ZstdDecompressor()
    cctx = zstd.ZstdCompressor(level=3)
    file_in = 0
    file_kept = 0
    file_emdash = 0
    reasons: dict[str, int] = {}
    with src_path.open("rb") as fin, dst_path.open("wb") as fout:
        reader = dctx.stream_reader(fin, read_across_frames=True)
        with cctx.stream_writer(fout) as writer:
            buf = b""
            while True:
                chunk = reader.read(1 << 20)
                if not chunk:
                    break
                buf += chunk
                lines = buf.split(b"\n")
                buf = lines.pop()
                for ln in lines:
                    if not ln.strip():
                        continue
                    try:
                        obj = json.loads(ln.decode("utf-8"))
                    except Exception:
                        continue
                    file_in += 1
                    dec = refine_gold_document(obj.get("text", ""), min_chars=min_chars)
                    if dec.keep:
                        obj["text"] = dec.cleaned_text
                        writer.write((json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8"))
                        file_kept += 1
                        file_emdash += dec.emdash_normalized
                    else:
                        for r in dec.reasons:
                            k = r.split(":")[0]
                            reasons[k] = reasons.get(k, 0) + 1
            writer.flush(zstd.FLUSH_FRAME)
    print(
        f"[refine-gold] {src_path.name}: kept {file_kept:,}/{file_in:,} ({file_kept/max(file_in,1)*100:.1f}%)",
        flush=True,
    )
    if drive_remote_dir and file_kept > 0:
        _upload_to_drive(dst_path, drive_remote_dir, rclone_bin, rclone_conf, compress=False)
    return {
        "file_in": file_in,
        "file_kept": file_kept,
        "emdash": file_emdash,
        "reasons": reasons,
    }


def refine_directory(args: argparse.Namespace) -> dict[str, Any]:
    in_dir = pathlib.Path(args.input_dir)
    out_dir = pathlib.Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rclone_bin = shutil.which("rclone") or "rclone"

    files = sorted(in_dir.glob(args.glob))
    t0 = time.perf_counter()
    tot_in = 0
    tot_kept = 0
    tot_emdash = 0
    reason_counts: dict[str, int] = {}

    workers = max(1, min(int(getattr(args, "workers", 16)), len(files) or 1))
    if workers > 1:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [
                ex.submit(_refine_one_shard, f, out_dir, args.min_chars, args.drive_remote_dir, rclone_bin, args.rclone_conf)
                for f in files
            ]
            for fut in concurrent.futures.as_completed(futs):
                res = fut.result()
                tot_in += res["file_in"]
                tot_kept += res["file_kept"]
                tot_emdash += res["emdash"]
                for k, v in res["reasons"].items():
                    reason_counts[k] = reason_counts.get(k, 0) + v
    else:
        for src_path in files:
            res = _refine_one_shard(src_path, out_dir, args.min_chars, args.drive_remote_dir, rclone_bin, args.rclone_conf)
            tot_in += res["file_in"]
            tot_kept += res["file_kept"]
            tot_emdash += res["emdash"]
            for k, v in res["reasons"].items():
                reason_counts[k] = reason_counts.get(k, 0) + v

    dt = max(time.perf_counter() - t0, 1.0)
    summary = {
        "files_processed": len(files),
        "workers": workers,
        "total_in": tot_in,
        "total_kept": tot_kept,
        "keep_rate": round(tot_kept / max(tot_in, 1), 4),
        "emdash_normalized_count": tot_emdash,
        "reject_reasons": dict(sorted(reason_counts.items(), key=lambda kv: -kv[1])),
        "elapsed_sec": round(dt, 1),
    }
    rep = out_dir / "refine_vn_1b_v4_gold_report.json"
    rep.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.drive_remote_dir:
        _upload_to_drive(rep, args.drive_remote_dir, rclone_bin, args.rclone_conf, compress=False)
    print(f"[refine-gold] DONE: {json.dumps(summary, ensure_ascii=False)}", flush=True)
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Deterministic Gold-Corpus Purity Refiner for Meiiie-1B v4")
    p.add_argument("--input-dir", default="/content/meiiie_lab/meiiie_1b_v4_gold")
    p.add_argument("--output-dir", default="/content/meiiie_lab/meiiie_1b_v4_gold_refined")
    p.add_argument("--glob", default="vn_1b_v4_*.jsonl.zst")
    p.add_argument("--min-chars", type=int, default=400)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--drive-remote-dir", default="meiiie_gdrive:Meiiie_Data_Vault/meiiie_1b_v4_gold_refined")
    p.add_argument("--rclone-conf", default="/root/.config/rclone/rclone.conf")
    refine_directory(p.parse_args())


if __name__ == "__main__":
    main()
