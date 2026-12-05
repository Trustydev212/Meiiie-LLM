"""Pack Stage 3 Mid-Training Pilot binaries (`uint16`) for Meiiie-160M v2.

Exact joint Antigravity + Codex CLI (gpt-6.2-astra) specification:
- Target: ~155M premixed unique tokens (>= 150,994,944 = 1,152 steps x 16 x 8 x 1,024, 0 repeats)
- Mix by packed tokens:
    * 35% Clean Vietnamese Wikipedia (`lantian520/vietnamese-wikipedia-clean`, >=2000c, >=5 links, <|kienthuc|>)
    * 60% Strictly UNUSED raw Parquet shards (`set(range(132)) - set(base_48_manifest["shard_indices"])`,
           `vn_quality_v2.final_score >= 0.75`, menu/breadcrumb stripped, `drop_cn_webnovel=True`)
    * 5% Structured Vietnamese reading/QA (`UIT-ViQuAD2.0` train split ONLY, passage-disjoint from eval;
          any shortfall automatically transferred to unused high-quality shards without repeating passages)
- Zero-leak discipline:
    * Article/passage-level deterministic hash split BEFORE deduplication & packing
    * Separate article-disjoint `midtrain_eval.bin` (~2-3M tokens from held-out Wiki + unused shards)
    * Exact hash overlap between train and eval asserted == 0
    * Full-document 8-gram screen against all frozen benchmarks and decoded eval paragraph exclusion
"""

from __future__ import annotations

import argparse
import array
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import random
import re
import time

import pyarrow.parquet as pq
from tokenizers import Tokenizer

from meiiie.dedup_audit import ASSETS, TAGS, BenchmarkIndex, normalized_paragraphs
from meiiie.chat_format import END_TOKEN
USER_TOKEN = "<|user|>"
ASSISTANT_TOKEN = "<|assistant|>"
from meiiie.data_clean import clean_document, normalize_text
from meiiie.eval_vn import vietnamese_ai_slop_hits
from meiiie.quality_filter import VietnameseQualityScorer


BASE_48_MANIFEST = Path(r"D:\Meiiie\runs\meiiie_160m_v2_dataset_48s\manifest.json")
RAW_PARQUET_DIR = Path(r"D:\Meiiie\data\vietnamese_curated_postfilter_v3_3_exact_dedup_v1\data")
WIKI_CACHE_DIR = Path(r"D:\Meiiie\assets\hf_cache\viet_wiki_clean")
VIQUAD_TRAIN_PARQUET = Path(r"D:\Meiiie\assets\hf_cache\taidng__UIT-ViQuAD2.0\data__train-00000-of-00001.parquet")
QUALITY_FILTER_PATH = Path(r"D:\Meiiie\assets\filters\vn_quality_v2.pkl")
TOKENIZER_32K = Path(r"D:\Meiiie\assets\tokenizers\vn-bpe-32768-v2\tokenizer.json")
SFT_V5_EVAL = Path(r"D:\Meiiie\assets\sft_v5\eval_sft.jsonl")

MENU_NOISE_RE = re.compile(
    r"(?:chọn tỉnh|trang chủ\s*>|nhà sách trực tuyến|giỏ hàng|đăng nhập\s*/\s*đăng ký|chính sách bảo mật|bản quyền thuộc về|cookie)",
    re.IGNORECASE,
)


WIKI_STUB_LEAD_RE = re.compile(
    r"\b(?:tiểu hành tinh|vành đai chính|là một loài (?:cá|bọ|côn trùng|nhện|ốc|bướm|chim|"
    r"thực vật|nấm|tảo|giun|sâu|ếch|nhái|thằn lằn|rắn|ruồi|ong|kiến|muỗi)|"
    r"từng là một (?:xã|phường|thị trấn|thị xã)|là một (?:xã|phường|thị trấn) thuộc)\b",
    re.IGNORECASE,
)
WIKI_MIRROR_TITLE_RE = re.compile(r"\s+[-–|]\s+Wikipedia tiếng Việt\s*$", re.I)
WIKI_BROKEN_ALIAS_RE = re.compile(r"\([\s,;]*[,;][\s,;]*\)")
TABLOID_SITE = r"(?:phụ nữ & gia đình|kienthuc\.net\.vn|eva\.vn|(?:afamily|kenh14|2sao|saostar)(?:\.vn)?|soha\.vn)"
TABLOID_CREDIT_RE = re.compile(
    rf"(?:^|\s[|/–-]\s*|\(|\bđọc tin t[ứu]c tại\s+)(?:[\w-]+\.)*{TABLOID_SITE}(?=$|\)|\s*[-+:|–])",
    re.IGNORECASE,
)
TABLOID_BYLINE_RE = re.compile(rf"^\s*\({TABLOID_SITE}\)\s*[-–:]", re.IGNORECASE)
CLICKBAIT_RE = re.compile(
    r"\b(?:giờ ra sao\s*\?|tiết lộ gây sốc\b|gây bão mạng\b|nhìn lại nhan sắc\b|tá hỏa\b)|"
    r"^(?:chấn động|ngỡ ngàng|xôn xao|dậy sóng)(?:\s*[:!]|$|\s+(?:khi|vì|trước|với|vụ|chuyện|"
    r"hình ảnh|clip|tin đồn|mạng|dư luận|showbiz|nhan sắc|đám cưới|sao việt|tìm thấy|loài|khả năng)\b)|"
    r"\b(?:sự thật ngỡ ngàng|bí mật chấn động|(?:vợ|chồng) ngỡ ngàng|xôn xao vì|"
    r"bị chê [^\n]{1,42} trong phim mới)\b|"
    r"\b(?:dân mạng|cư dân mạng|dân tình|dư luận|showbiz|cộng đồng mạng|netizen)\s+"
    r"(?:chấn động|ngỡ ngàng|xôn xao|dậy sóng)\b", re.IGNORECASE,
)
SITE_SUFFIX_RE = re.compile(
    r"\s+\|\s+(?:[\w.-]+\.(?:vn|com|org|net)|nghiên cứu lịch sử|(?:báo|tạp chí|trang tin|"
    r"diễn đàn|nhà xuất bản|thư viện) [\w &.-]{1,64})$", re.IGNORECASE,
)
ENGLISH_DATE_RE = re.compile(
    r"(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday), \d{1,2} [A-Za-z]+ \d{4} \d\d:\d\d", re.I
)
NEWS_ENTRY_RE = re.compile(r"(?m)^\d{1,2}/\d{1,2}/\d{4} \d\d:\d\d\n+\(([\w.]+)\) [-–]")
FORUM_CREDIT_RE = re.compile(r"""^Thảo luận trong ['"][^\n]{1,100}['"] bắt đầu bởi [^\n]+\n""", re.I)
CHAPTER_RE = re.compile(r"\bchương\s+\d+\b", re.I)
CHAPTER_UPDATE_RE = re.compile(r"^\s*chương\s+\d+\s*\(cập nhật lúc:\s*\d\d?:\d\d", re.I)
SERIAL_CREDIT_RE = re.compile(r"(?im)^(?:editor|edit(?:or)?\s*[-&/]\s*beta|convert(?:er)?)\s*:")
PROGRAM_LIST_RE = re.compile(r"^so sánh \d+ (?:các )?chương trình\b", re.I)
NEWS_DATE_RE = re.compile(r"^(?:Thứ [^\n,]+|Chủ nhật), \d{1,2}/\d{1,2}/\d{4}\s*\|\s*\d\d?:\d\d GMT[+-]\d+\n+", re.I)


def wiki_stub(title: str, lead: str) -> bool:
    return bool(re.match(r"^\(\d{3,6}\)", title) or WIKI_STUB_LEAD_RE.search(lead))


def clean_shard_title(text: str) -> str | None:
    """Check the headline and publisher credit. Preserve prose and literal pipes in the body."""
    title, sep, body = text.lstrip().partition("\n")
    title = title.rstrip()
    standalone = len(title) <= 240
    if sep and TABLOID_BYLINE_RE.match(body):
        return None
    if standalone and (TABLOID_CREDIT_RE.search(title) or CLICKBAIT_RE.search(title)):
        return None
    if standalone and sep:
        title = SITE_SUFFIX_RE.sub("", title)
    return title + sep + body


def clean_shard_publication(text: str) -> str | None:
    """Remove publication metadata. Reject confirmed listings and formulaic web-serial pages."""
    title, sep, body = text.partition("\n")
    if ENGLISH_DATE_RE.fullmatch(title):
        if re.search(r"(?:…|\.\.\.)\s*\n\S", body[:2000]):
            return None  # A truncated teaser followed by another item.
        text = clean_shard_title(body.lstrip())
        if text is None:
            return None
        title, sep, body = text.partition("\n")
    credits = NEWS_ENTRY_RE.findall(body[:2400])
    if len(credits) >= 3 and len(set(credits)) < len(credits):
        return None
    if "chương trình" in title.casefold() and PROGRAM_LIST_RE.match(body):
        return None
    if CHAPTER_RE.search(title):
        lead = body[:2000].casefold()
        if CHAPTER_RE.search(body.partition("\n")[0]) and SERIAL_CREDIT_RE.search(body[:350]):
            return None
        if CHAPTER_UPDATE_RE.match(body) and "ôn nhu" in lead and "khóe môi" in lead:
            return None
    dateline = NEWS_DATE_RE.match(body)
    if dateline:
        rest = body[dateline.end():]
        repeated, nl, prose = rest.partition("\n")
        if nl and repeated and (title == repeated or title.startswith(repeated + " - ")):
            return repeated + nl + prose
    if sep:
        following = body.removeprefix(title + "\n")
        credit = FORUM_CREDIT_RE.match(following)
        if credit:
            body = following[credit.end():]
    return title + sep + body


def stable_bucket(key: str, mod: int = 1000) -> int:
    return int(hashlib.blake2b(key.encode("utf-8"), digest_size=8).hexdigest(), 16) % mod


def doc_sha1(text: str) -> str:
    return hashlib.sha1(text.strip().encode("utf-8")).hexdigest()


def load_unused_shard_paths(
    raw_dir: Path = RAW_PARQUET_DIR,
    base_manifest: Path = BASE_48_MANIFEST,
) -> tuple[list[int], list[Path]]:
    all_shards = sorted(raw_dir.glob("*.parquet"))
    assert len(all_shards) == 132, f"Expected 132 raw shards, found {len(all_shards)}"
    used = set(json.loads(base_manifest.read_text(encoding="utf-8"))["shard_indices"])
    unused_indices = sorted(set(range(len(all_shards))) - used)
    assert len(unused_indices) == 84, f"Expected 84 unused shards, found {len(unused_indices)}"
    return unused_indices, [all_shards[i] for i in unused_indices]


def load_v5_eval_passage_hashes() -> set[str]:
    """Collect normalized passage prefixes from sft_v5 eval so QA midtrain is strictly passage-disjoint."""
    hashes: set[str] = set()
    if not SFT_V5_EVAL.exists():
        return hashes
    for line in SFT_V5_EVAL.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        for m in row.get("messages", []):
            txt = m.get("content", "")
            if len(txt) >= 120:
                norm = " ".join(normalize_text(txt).lower().split())
                hashes.add(doc_sha1(norm[:240]))
    return hashes


def collect_wiki_docs(
    tok: Tokenizer,
    wiki_dir: Path,
    target_train_tokens: int,
    target_eval_tokens: int,
    screener: BenchmarkIndex,
    seed: int = 20261202,
    wiki_min_chars: int = 2000,
) -> tuple[list[array.array], list[array.array], set[str], set[str], dict]:
    tag_id = tok.token_to_id("<|kienthuc|>")
    eos_id = tok.token_to_id("<eos>") or 3
    files = sorted(wiki_dir.glob("*.parquet"))
    assert files, f"No Wikipedia Parquet files found under {wiki_dir}"

    train_docs: list[array.array] = []
    eval_docs: list[array.array] = []
    train_hashes: set[str] = set()
    eval_hashes: set[str] = set()
    tr_toks = ev_toks = scanned = leaked_skipped = 0
    stub_dropped = short_dropped = malformed_dropped = 0

    rng = random.Random(seed)
    order = list(files)
    rng.shuffle(order)

    for pf_path in order:
        if tr_toks >= target_train_tokens and ev_toks >= target_eval_tokens:
            break
        pf = pq.ParquetFile(pf_path)
        for batch in pf.iter_batches(batch_size=2048, columns=["page_id", "title", "text", "n_links"]):
            pids = batch.column(0).to_pylist()
            titles = batch.column(1).to_pylist()
            texts = batch.column(2).to_pylist()
            nlinks = batch.column(3).to_pylist()

            cand_texts: list[str] = []
            cand_meta: list[tuple[bool, str]] = []
            for pid, title, text, nl in zip(pids, titles, texts, nlinks):
                scanned += 1
                if not text:
                    continue
                title_s = normalize_text(str(title or "")).strip()
                body_s = normalize_text(str(text)).strip()
                lead = body_s[:350].partition("\n")[0]
                if wiki_stub(title_s, lead):
                    stub_dropped += 1
                    continue
                if WIKI_BROKEN_ALIAS_RE.search(lead):
                    malformed_dropped += 1
                    continue
                # Empty parenthetical aliases in a definition are safe to remove.
                body_s = re.sub(r" \(\s*\)(?= (?:còn gọi là|là|hay còn gọi là)\b)", "", body_s)
                if len(body_s) < wiki_min_chars:
                    short_dropped += 1
                    continue
                if (nl or 0) < 5 or MENU_NOISE_RE.search(body_s[:300]):
                    continue
                full = f"{title_s}\n\n{body_s}" if title_s else body_s
                h = doc_sha1(full)
                is_eval = stable_bucket(f"wiki:{pid}:{title_s}", 1000) < 25  # 2.5% article-disjoint eval
                if is_eval and ev_toks >= target_eval_tokens:
                    continue
                if (not is_eval) and tr_toks >= target_train_tokens:
                    continue
                if h in train_hashes or h in eval_hashes:
                    continue
                if screener.overlaps(full):
                    leaked_skipped += 1
                    continue
                cand_texts.append(full)
                cand_meta.append((is_eval, h))

            if not cand_texts:
                continue
            encs = tok.encode_batch(cand_texts, add_special_tokens=False)
            for enc, (is_eval, h) in zip(encs, cand_meta):
                if h in train_hashes or h in eval_hashes:
                    continue
                ids = array.array("H", ([tag_id] if tag_id is not None else []) + enc.ids + [eos_id])
                if is_eval:
                    if ev_toks < target_eval_tokens:
                        eval_docs.append(ids)
                        eval_hashes.add(h)
                        ev_toks += len(ids)
                else:
                    if tr_toks < target_train_tokens:
                        train_docs.append(ids)
                        train_hashes.add(h)
                        tr_toks += len(ids)
            if tr_toks >= target_train_tokens and ev_toks >= target_eval_tokens:
                break

    stats = {
        "wiki_scanned": scanned,
        "wiki_stub_dropped": stub_dropped,
        "wiki_short_dropped": short_dropped,
        "wiki_malformed_lead_dropped": malformed_dropped,
        "wiki_train_docs": len(train_docs),
        "wiki_train_tokens": tr_toks,
        "wiki_eval_docs": len(eval_docs),
        "wiki_eval_tokens": ev_toks,
        "wiki_leaked_skipped": leaked_skipped,
    }
    print("[pack_midtrain] Wiki:", json.dumps(stats), flush=True)
    return train_docs, eval_docs, train_hashes, eval_hashes, stats


def collect_viquad_qa_docs(
    tok: Tokenizer,
    viquad_path: Path,
    target_train_tokens: int,
    screener: BenchmarkIndex,
    v5_eval_passages: set[str],
    seed: int = 20261202,
) -> tuple[list[array.array], set[str], dict]:
    """Pack train-only UIT-ViQuAD2.0 grouped by unique passage (zero repeat, passage-disjoint from eval)."""
    tag_id = tok.token_to_id("<|hoithoai|>")
    eos_id = tok.token_to_id("<eos>") or 3
    if not viquad_path.exists():
        return [], set(), {"qa_train_docs": 0, "qa_train_tokens": 0}

    tbl = pq.read_table(viquad_path)
    by_ctx: dict[str, list[tuple[str, str]]] = {}
    skipped_eval_ctx = 0
    for i in range(tbl.num_rows):
        ctx = normalize_text(str(tbl["context"][i].as_py() or "")).strip()
        q = normalize_text(str(tbl["question"][i].as_py() or "")).strip()
        if len(ctx) < 120 or len(q) < 8:
            continue
        ctx_norm = " ".join(ctx.lower().split())
        ctx_key = doc_sha1(ctx_norm[:240])
        if ctx_key in v5_eval_passages or stable_bucket(f"viquad:{ctx_key}", 1000) < 50:
            skipped_eval_ctx += 1
            continue
        ans_obj = tbl["answers"][i].as_py()
        texts = ans_obj.get("text", []) if isinstance(ans_obj, dict) else []
        if texts and str(texts[0]).strip():
            a = normalize_text(str(texts[0])).strip()
            if vietnamese_ai_slop_hits(a) > 0:
                continue
        else:
            a = "Đoạn văn không đề cập đến thông tin này."
        by_ctx.setdefault(ctx, []).append((q, a))

    # Build one compact multi-question reading document per unique passage (never repeating passages)
    items = list(by_ctx.items())
    rng = random.Random(seed)
    rng.shuffle(items)

    docs_text: list[str] = []
    hashes: set[str] = set()
    for ctx, qa_list in items:
        qa_sub = qa_list[:4]
        parts = [f"{USER_TOKEN}Đọc đoạn văn sau và trả lời các câu hỏi ngắn gọn dựa đúng vào nội dung:\n{ctx}\n\nCâu hỏi: {qa_sub[0][0]}{END_TOKEN}{ASSISTANT_TOKEN}{qa_sub[0][1]}{END_TOKEN}"]
        for q, a in qa_sub[1:]:
            parts.append(f"{USER_TOKEN}{q}{END_TOKEN}{ASSISTANT_TOKEN}{a}{END_TOKEN}")
        full = "".join(parts)
        if screener.overlaps(full):
            skipped_eval_ctx += 1
            continue
        h = doc_sha1(full)
        if h not in hashes:
            docs_text.append(full)
            hashes.add(h)

    train_docs: list[array.array] = []
    tr_toks = 0
    for i in range(0, len(docs_text), 512):
        if tr_toks >= target_train_tokens:
            break
        encs = tok.encode_batch(docs_text[i : i + 512], add_special_tokens=False)
        for enc in encs:
            ids = array.array("H", ([tag_id] if tag_id is not None else []) + enc.ids + [eos_id])
            train_docs.append(ids)
            tr_toks += len(ids)
            if tr_toks >= target_train_tokens:
                break

    stats = {
        "qa_unique_passages": len(by_ctx),
        "qa_skipped_eval_or_overlap": skipped_eval_ctx,
        "qa_train_docs": len(train_docs),
        "qa_train_tokens": tr_toks,
    }
    print("[pack_midtrain] ViQuAD QA:", json.dumps(stats), flush=True)
    return train_docs, hashes, stats


def _worker_pack_unused_shard(job: tuple) -> dict:
    shard_path, target_tr, target_ev, min_quality, wiki_min_chars = job
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    tok = Tokenizer.from_file(str(TOKENIZER_32K))
    scorer = VietnameseQualityScorer.load(str(QUALITY_FILTER_PATH))
    screener = BenchmarkIndex(ASSETS / "benchmarks")
    eos_id = tok.token_to_id("<eos>") or 3

    train_docs: list[array.array] = []
    eval_docs: list[array.array] = []
    train_hashes: list[str] = []
    eval_hashes: list[str] = []
    seen_local: set[str] = set()
    tr_toks = ev_toks = low_q = menu_drop = leak_drop = tabloid_drop = publication_drop = 0
    mirror_dropped = 0
    pending = []

    def flush() -> None:
        nonlocal tr_toks, ev_toks, low_q, leak_drop
        if not pending:
            return
        scores = scorer.score_batch([r.text for r in pending])
        kept = []
        for r, sc in zip(pending, scores):
            if sc.final_score < min_quality:
                low_q += 1
                continue
            if screener.overlaps(r.text):
                leak_drop += 1
                continue
            kept.append(r)
        pending.clear()
        if not kept:
            return
        encs = tok.encode_batch([r.text for r in kept], add_special_tokens=False)
        for r, enc in zip(kept, encs):
            tag_id = tok.token_to_id(r.domain_tag)
            ids = array.array("H", ([tag_id] if tag_id is not None else []) + enc.ids + [eos_id])
            if r.split == "eval":
                if ev_toks < target_ev:
                    eval_docs.append(ids)
                    eval_hashes.append(r.doc_hash)
                    ev_toks += len(ids)
            else:
                if tr_toks < target_tr:
                    train_docs.append(ids)
                    train_hashes.append(r.doc_hash)
                    tr_toks += len(ids)

    pf = pq.ParquetFile(shard_path)
    for batch in pf.iter_batches(batch_size=4096, columns=["text", "domain"]):
        if tr_toks >= target_tr and ev_toks >= target_ev:
            break
        for t, d in zip(batch.column(0).to_pylist(), batch.column(1).to_pylist()):
            if not t or MENU_NOISE_RE.search(t[:400]):
                menu_drop += 1
                continue
            if clean_shard_title(normalize_text(t)) is None:
                tabloid_drop += 1
                continue
            # Preserve the raw-source hash split even when publisher text is removed.
            res = clean_document(t, d or "", drop_cn_webnovel=True)
            if not res.kept or res.doc_hash in seen_local:
                continue
            # The generic cleaner can expose a headline underneath a navigation line.
            cleaned = clean_shard_title(res.text)
            if cleaned is None:
                tabloid_drop += 1
                continue
            cleaned = clean_shard_publication(cleaned)
            if cleaned is None:
                publication_drop += 1
                continue
            title, newline, body = cleaned.partition("\n")
            mirror = WIKI_MIRROR_TITLE_RE.search(title)
            if mirror:
                title = title[:mirror.start()]
                body = body.strip()
                lead = body[:350].partition("\n")[0]
                if len(body) < wiki_min_chars or wiki_stub(title, lead) or WIKI_BROKEN_ALIAS_RE.search(lead):
                    mirror_dropped += 1
                    continue
                cleaned = title + newline + body
            if len(cleaned) < 250:
                continue
            res.text = cleaned
            seen_local.add(res.doc_hash)
            if res.split == "eval" and ev_toks >= target_ev:
                continue
            if res.split != "eval" and tr_toks >= target_tr:
                continue
            pending.append(res)
            if len(pending) >= 512:
                flush()
    flush()
    return {
        "shard": Path(shard_path).name,
        "train_docs": train_docs,
        "eval_docs": eval_docs,
        "train_hashes": train_hashes,
        "eval_hashes": eval_hashes,
        "tr_toks": tr_toks,
        "ev_toks": ev_toks,
        "low_q": low_q,
        "menu_drop": menu_drop,
        "tabloid_drop": tabloid_drop,
        "publication_drop": publication_drop,
        "mirror_drop": mirror_dropped,
        "leak_drop": leak_drop,
    }


def collect_unused_shard_docs(
    shard_paths: list[Path],
    target_train_tokens: int,
    target_eval_tokens: int,
    min_quality: float,
    existing_train_hashes: set[str],
    existing_eval_hashes: set[str],
    workers: int = 6,
    wiki_min_chars: int = 2000,
) -> tuple[list[array.array], list[array.array], set[str], set[str], dict]:
    n_shards = len(shard_paths)
    per_tr = int(target_train_tokens / n_shards * 1.08) + 200_000
    per_ev = int(target_eval_tokens / n_shards * 1.15) + 50_000 if target_eval_tokens else 0
    jobs = [(str(sp), per_tr, per_ev, min_quality, wiki_min_chars) for sp in shard_paths]

    train_docs: list[array.array] = []
    eval_docs: list[array.array] = []
    train_hashes: set[str] = set()
    eval_hashes: set[str] = set()
    tr_toks = ev_toks = low_q = menu_drop = leak_drop = tabloid_drop = publication_drop = 0

    mirror_dropped = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(_worker_pack_unused_shard, jobs):
            low_q += res["low_q"]
            menu_drop += res["menu_drop"]
            tabloid_drop += res["tabloid_drop"]
            publication_drop += res["publication_drop"]
            mirror_dropped += res["mirror_drop"]
            leak_drop += res["leak_drop"]
            for ids, h in zip(res["train_docs"], res["train_hashes"]):
                if h in train_hashes or h in existing_train_hashes or h in existing_eval_hashes or h in eval_hashes:
                    continue
                train_docs.append(ids)
                train_hashes.add(h)
                tr_toks += len(ids)
            for ids, h in zip(res["eval_docs"], res["eval_hashes"]):
                if ev_toks >= target_eval_tokens:
                    break
                if h in eval_hashes or h in existing_eval_hashes or h in existing_train_hashes or h in train_hashes:
                    continue
                eval_docs.append(ids)
                eval_hashes.add(h)
                ev_toks += len(ids)
            print(
                f"[pack_midtrain] worker done ({res['shard']}) | total tr={tr_toks/1e6:.2f}M/{target_train_tokens/1e6:.1f}M | ev={ev_toks/1e6:.2f}M",
                flush=True,
            )

    stats = {
        "shards_read": n_shards,
        "shard_train_docs": len(train_docs),
        "shard_train_tokens": tr_toks,
        "shard_eval_docs": len(eval_docs),
        "shard_eval_tokens": ev_toks,
        "shard_low_quality_dropped": low_q,
        "shard_menu_dropped": menu_drop,
        "shard_tabloid_dropped": tabloid_drop,
        "shard_publication_dropped": publication_drop,
        "shard_wiki_mirror_dropped": mirror_dropped,
        "shard_leak_dropped": leak_drop,
    }
    print("[pack_midtrain] Unused Shards:", json.dumps(stats), flush=True)
    return train_docs, eval_docs, train_hashes, eval_hashes, stats


def exclude_eval_content(tok, eval_docs, train_sources, target_tokens):
    """Reserve the final eval bodies and paragraphs before admitting whole train documents."""
    tag_ids = {tok.token_to_id(tag) for tag in TAGS}

    def body(ids):
        start = 1 if ids[0] in tag_ids else 0
        return tok.decode(ids[start:-1].tolist(), skip_special_tokens=False)

    eval_bodies = set()
    eval_paragraphs = set()
    for ids in eval_docs:
        text = body(ids)
        eval_bodies.add(doc_sha1(text))
        eval_paragraphs.update(normalized_paragraphs(text))

    kept = []
    total = 0
    for source, docs, stats in train_sources:
        count = tokens = dropped = 0
        for ids in docs:
            if total >= target_tokens:
                break
            text = body(ids)
            if doc_sha1(text) in eval_bodies or not eval_paragraphs.isdisjoint(normalized_paragraphs(text)):
                dropped += 1
                continue
            kept.append(ids)
            count += 1
            tokens += len(ids)
            total += len(ids)
        stats.update({f"{source}_train_docs": count, f"{source}_train_tokens": tokens,
                      f"{source}_eval_content_dropped": dropped})
    return kept


def write_uint16_bin(docs: list[array.array], out_path: Path, seed: int) -> int:
    rng = random.Random(seed)
    order = list(range(len(docs)))
    rng.shuffle(order)
    buf = array.array("H")
    total = 0
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        for idx in order:
            ids = docs[idx]
            buf.extend(ids)
            total += len(ids)
            if len(buf) >= 2_000_000:
                buf.tofile(f)
                buf = array.array("H")
        if buf:
            buf.tofile(f)
    return total


def main() -> None:
    parser = argparse.ArgumentParser(description="Pack Stage 3 Mid-Training Pilot uint16 binaries (35% Wiki / 60% unused shards / 5% QA).")
    parser.add_argument("--output-dir", default=r"D:\Meiiie\runs\midtrain_pilot_v1")
    parser.add_argument("--total-tokens", type=int, default=155_000_000, help="Total premixed train tokens (>=150,994,944 for 1,152 steps).")
    parser.add_argument("--eval-tokens", type=int, default=2_400_000, help="Fresh article-disjoint eval tokens.")
    parser.add_argument("--min-quality", type=float, default=0.75, help="Minimum vn_quality_v2 score for unused shard docs.")
    parser.add_argument("--wiki-min-chars", type=int, default=2000, help="Minimum normalized Wikipedia body length.")
    parser.add_argument("--seed", type=int, default=20261202)
    args = parser.parse_args()

    t0 = time.perf_counter()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tok = Tokenizer.from_file(str(TOKENIZER_32K))
    assert tok.get_vocab_size() == 32768
    screener = BenchmarkIndex(ASSETS / "benchmarks")
    v5_eval_passages = load_v5_eval_passage_hashes()
    unused_indices, unused_paths = load_unused_shard_paths()

    target_wiki = int(args.total_tokens * 0.35)
    target_qa = int(args.total_tokens * 0.05)

    # 1. Clean Vietnamese Wikipedia (35%)
    wiki_tr, wiki_ev, wiki_tr_h, wiki_ev_h, wiki_st = collect_wiki_docs(
        tok, WIKI_CACHE_DIR, target_wiki, args.eval_tokens, screener, seed=args.seed, wiki_min_chars=args.wiki_min_chars
    )
    target_eval_shard = max(args.eval_tokens - args.eval_tokens // 2, args.eval_tokens - wiki_st["wiki_eval_tokens"])

    # 2. Structured Reading QA (up to 5%, zero passage repeats -> shortfall shifts cleanly to unused shards)
    qa_tr, qa_tr_h, qa_st = collect_viquad_qa_docs(
        tok, VIQUAD_TRAIN_PARQUET, target_qa, screener, v5_eval_passages, seed=args.seed + 1
    )

    # 3. Strictly UNUSED Parquet shards (60% + any QA shortfall)
    all_tr_h = wiki_tr_h | qa_tr_h
    all_ev_h = wiki_ev_h.copy()
    random.Random(args.seed + 2).shuffle(unused_paths)
    sh_tr, sh_ev, sh_st = [], [], {}
    needed = args.total_tokens - wiki_st["wiki_train_tokens"] - qa_st["qa_train_tokens"]
    train_docs, eval_docs = [], []
    for start in range(0, len(unused_paths), 6):
        tr, ev, tr_h, ev_h, stats = collect_unused_shard_docs(
            unused_paths[start:start + 6], max(0, needed),
            max(0, target_eval_shard - sh_st.get("shard_eval_tokens", 0)),
            args.min_quality, all_tr_h, all_ev_h, wiki_min_chars=args.wiki_min_chars,
        )
        all_tr_h.update(tr_h)
        all_ev_h.update(ev_h)
        sh_tr.extend(tr)
        sh_ev.extend(ev)
        for key, value in stats.items():
            sh_st[key] = sh_st.get(key, 0) + value
        needed -= stats["shard_train_tokens"]
        if needed > 0 or sh_st["shard_eval_tokens"] + sum(map(len, wiki_ev)) < args.eval_tokens:
            continue

        eval_docs = list(sh_ev)
        ev_total = sh_st["shard_eval_tokens"]
        for ids in wiki_ev:
            if ev_total >= args.eval_tokens:
                break
            eval_docs.append(ids)
            ev_total += len(ids)
        train_docs = exclude_eval_content(tok, eval_docs, [
            ("wiki", wiki_tr, wiki_st), ("qa", qa_tr, qa_st), ("shard", sh_tr, sh_st)
        ], args.total_tokens)
        needed = args.total_tokens - sum(map(len, train_docs))
        if needed <= 0:
            break
    else:
        raise RuntimeError("Unused shard pool exhausted before the clean train/eval budgets were met")

    wiki_st.update(wiki_eval_tokens=ev_total - sh_st["shard_eval_tokens"], wiki_eval_docs=len(eval_docs) - len(sh_ev))
    overlap = len(all_tr_h & all_ev_h)
    assert overlap == 0, f"FATAL: train/eval exact hash overlap = {overlap}"

    tr_total = write_uint16_bin(train_docs, out_dir / "midtrain_train.bin", seed=args.seed + 3)
    ev_total = write_uint16_bin(eval_docs, out_dir / "midtrain_eval.bin", seed=args.seed + 4)

    manifest = {
        "version": "midtrain_pilot_v1.2",
        "dtype": "uint16",
        "vocab_size": 32768,
        "eos_token_id": tok.token_to_id("<eos>") or 3,
        "unused_shard_pool_count": len(unused_indices),
        "min_quality": args.min_quality,
        "wiki_min_chars": args.wiki_min_chars,
        "train_tokens": tr_total,
        "eval_tokens": ev_total,
        "mix_actual_pct": {
            "viet_wiki_clean": round(100.0 * wiki_st["wiki_train_tokens"] / max(tr_total, 1), 2),
            "unused_shards_hq": round(100.0 * sh_st["shard_train_tokens"] / max(tr_total, 1), 2),
            "viquad2_reading_qa": round(100.0 * qa_st["qa_train_tokens"] / max(tr_total, 1), 2),
        },
        "train_eval_exact_overlap": overlap,
        "frozen_benchmarks_checked": list(screener.coverage),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        **wiki_st,
        **qa_st,
        **sh_st,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("[pack_midtrain] DONE:", json.dumps(manifest, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
