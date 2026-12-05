"""CPU Stage 5 inventory and whole-document, domain-capped uint16 packer."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import tempfile
import time
import zipfile

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from meiiie import pack_midtrain as pilot
from meiiie.data_clean import clean_document, normalize_text
from meiiie.dedup_audit import BenchmarkIndex, TAGS, documents, file_sha256, normalized_paragraphs
from meiiie.quality_filter import VietnameseQualityScorer

ROOT = Path(__file__).resolve().parents[1]
CUTS = (.75, .78)
CASES = {"Megalodon", "Wetmorella nigropinnata", "(48538) 1993 RF15"}
META = re.compile(
    r"(?:(?:Đăng bởi|Posted by)\s*:?\s+[\w .@/-]{1,65}|"
    r"Chuyên mục\s*:\s*[\w ,&/-]{1,80}|Lượt xem\s*:\s*[\d., ]+|"
    r"Cập nhật lúc\s*:?\s*\d[\d\s/:.,+-]*(?:GMT[+-]\d+)?)", re.I)
POST = re.compile(r"^Posted on (?:January|February|March|April|May|June|July|August|September|"
                  r"October|November|December) \d{1,2}, \d{4} by [\w.-]+(?:\s+|$)", re.I)
ASTEROID = re.compile(r"^\(\d{3,6}\)|\btiểu hành tinh\b", re.I)
COMMUNE = re.compile(r"\b(?:(?:từng|nguyên|trước đây|vốn) là (?:một )?(?:xã|phường|thị trấn|thị xã)|"
                     r"(?:xã|phường|thị trấn|thị xã) (?:cũ|trước đây|đã (?:giải thể|sáp nhập))\b)", re.I)
SPECIES = re.compile(r"\blà (?:một )?loài\b", re.I)
QA_Q = re.compile(r"^\s*(?:hỏi|phóng viên|pv)\s*:", re.I | re.M)
QA_A = re.compile(r"^\s*(?:đáp|trả lời)\s*:", re.I | re.M)
INTERVIEW = re.compile(r"\b(?:phỏng vấn|phóng viên|cuộc trò chuyện|cuộc trao đổi)\b", re.I)
TURN = re.compile(r"^[ \t]*[-–—][ \t]+[^\n]{6,}", re.M)
SERIAL = re.compile(r"\b(?:truyện convert|bản convert|tangthuvien|wikidich|truyenfull|truyenyy)\b", re.I)
GENRE = re.compile(r"\b(?:ngôn tình|huyền huyễn|tiên hiệp|xuyên không|trọng sinh|tổng tài|sư huynh|đan điền)\b", re.I)
SPECIAL = re.compile(r"<(?:pad|unk|bos|eos|\|[^<>\n]{1,32}\|)>")
GROUP_TAG = {"Books": "<|vanhoc|>", "Culture": "<|tanvan|>", "Dialogue": "<|hoithoai|>"}
OTHER_TAG = "<|kienthuc|>"
ZIP_LIMIT = 400_000_000


def metadata_line(line):
    if not META.fullmatch(line):
        return False
    author = re.match(r"^(?:Đăng bởi|Posted by)\s*:?\s+(.+)$", line, re.I)
    if not author:
        return True
    name = author[1]
    return (len(name.split()) == 1 or name.casefold() == "ban biên tập"
            or all(w[:1].isupper() for w in name.split()))


def prose_edges(text):
    lines = []
    last = None
    for raw in text.splitlines():
        line = raw.strip()
        if line and line == last:
            continue
        if line or (lines and lines[-1]):
            lines.append(line)
        if line:
            last = line
    # A standalone headline can precede a byline, including a syndicated duplicate title.
    headings = 0
    for i, line in enumerate(lines):
        if not line:
            continue
        if metadata_line(line):
            lines[i] = ""
            continue
        trimmed = POST.sub("", line)
        if trimmed != line:
            lines[i] = trimmed
            if trimmed:
                break
            continue
        if headings == 2 or len(line) > 180 or line.endswith((".", "!", "?")):
            break
        headings += 1
    while lines and (not lines[-1] or metadata_line(lines[-1])):
        lines.pop()
    if len(lines) >= 2 and lines[1] and (lines[0].startswith(lines[1] + " | ")
            or (pilot.CHAPTER_RE.match(lines[1]) and lines[0].startswith(lines[1] + " - "))):
        lines.pop(0)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def wiki_reason(title, body, links=None):
    lead = body[:600].split("\n", 1)[0]
    if ASTEROID.search(title) or ASTEROID.search(lead) or COMMUNE.search(lead):
        return "wiki_stub"
    if len(body) < 3000 and SPECIES.search(lead):
        return "wiki_stub"
    if len(body) < 2000:
        return "wiki_short"
    if pilot.WIKI_BROKEN_ALIAS_RE.search(lead) or (links is not None and links < 5):
        return "wiki_metadata"
    if pilot.MENU_NOISE_RE.search(body[:300]):
        return "menu"
    return None


def group(domain, text):
    if domain == "Wiki":
        return "Wiki"
    if (QA_Q.search(text) and QA_A.search(text)) or (INTERVIEW.search(text) and
            len(turns := TURN.findall(text)) >= 2 and any("?" in t for t in turns)):
        return "Dialogue"
    if domain == "Books_and_Literature":
        return "Books"
    if domain in {"Science", "Jobs_and_Education"}:
        return "Science/Edu"
    if domain in {"Arts_and_Entertainment", "People_and_Society"}:
        return "Culture"
    return "News" if domain == "News" else "Other"


def prepare(row, wiki):
    """Return a first-failure reason or (clean body, original domain, pre-dedup split)."""
    raw = normalize_text(row["text"] or "")
    if wiki:
        title = normalize_text(row["title"] or "").strip()
        body = raw.strip()
        if reason := wiki_reason(title, body, row["n_links"] or 0):
            return reason
        split = "eval" if pilot.stable_bucket(f"wiki:{row['page_id']}:{title}") < 25 else "train"
        body = re.sub(r" \(\s*\)(?= (?:còn gọi là|là|hay còn gọi là)\b)", "", body)
        text = prose_edges(f"{title}\n\n{body}")
        domain = "Wiki"
    else:
        if pilot.MENU_NOISE_RE.search(raw[:400]):
            return "menu"
        if pilot.clean_shard_title(raw) is None:
            return "tabloid"
        domain = row["domain"] or "Unknown"
        res = clean_document(raw, domain, drop_noisy_domains=True)
        if not res.kept:
            return res.reason
        split = res.split
        text = pilot.clean_shard_title(res.text)
        if text is None:
            return "tabloid"
        text = pilot.clean_shard_publication(text)
        if text is None:
            return "publication"
        text = prose_edges(text)
        title, _, body = text.partition("\n")
        if match := pilot.WIKI_MIRROR_TITLE_RE.search(title):
            title, body = title[:match.start()], body.strip()
            if reason := wiki_reason(title, body):
                return reason
            text = f"{title}\n\n{body}"
        if SERIAL.search(text) or (pilot.CHAPTER_RE.search(text) and GENRE.search(text)):
            return "cn_webnovel"
        if len(text) < 250:
            return "too_short"
    if SPECIAL.search(text):
        return "reserved_token"
    return text, domain, split


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).digest()


def body_key(text):
    return digest(" ".join(normalize_text(text).casefold().split()))


def paragraph_keys(text):
    return b"".join(sorted({digest(p) for p in normalized_paragraphs(text)}))


def columns(wiki):
    return ["title", "page_id", "text", "n_links"] if wiki else ["text", "domain"]


def initialize():
    global TOK, SCORER, BENCH
    TOK = Tokenizer.from_file(str(pilot.TOKENIZER_32K))
    if TOK.token_to_id("<eos>") != 3 or TOK.get_vocab_size() > 65536:
        raise ValueError("Unexpected tokenizer framing")
    SCORER = VietnameseQualityScorer.load(pilot.QUALITY_FILTER_PATH)
    BENCH = BenchmarkIndex(pilot.ASSETS / "benchmarks")


def save_json(path, value):
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def scan(job):
    path, wiki, folder, limit, fingerprint = job
    stamp = folder / (path.stem + ".json")
    db = folder / (path.stem + ".sqlite")
    if stamp.exists() and db.exists():
        record = json.loads(stamp.read_text(encoding="utf-8"))
        if record["fingerprint"] == fingerprint:
            return record
    start = time.monotonic()
    drops = {str(c): Counter() for c in CUTS}
    cases, near = {}, []
    pf = pq.ParquetFile(path)
    seen = 0
    tmp = db.with_suffix(".partial")
    with closing(sqlite3.connect(tmp)) as con:
        con.execute("drop table if exists candidates")
        con.execute("create table candidates(rowid integer primary key, domain text, grp text, split text,"
                    "q real, n integer, key blob, packed blob, paras blob)")
        for batch in pf.iter_batches(batch_size=128, columns=columns(wiki), use_threads=False):
            rows = batch.slice(0, min(len(batch), limit-seen) if limit else len(batch)).to_pylist()
            pending = []
            for i, row in enumerate(rows, seen):
                result = prepare(row, wiki)
                case = row.get("title") if row.get("title") in CASES else None
                if case:
                    cases[case] = dict(row=i, chars=len(row["text"]), decision="candidate")
                if isinstance(result, str):
                    for counts in drops.values():
                        counts[result] += 1
                    if case:
                        cases[case]["decision"] = result
                else:
                    pending.append((i, *result, case))
            # Wiki is source-gated in the pilot. Here both thresholds score every source.
            scores = SCORER.score_batch([text for _, text, *_ in pending])
            accepted = []
            for (i, text, domain, split, case), score in zip(pending, scores):
                q = score.final_score
                reason = "quality" if q < CUTS[0] else ("benchmark_8gram" if BENCH.overlaps(text) else "")
                for c in CUTS:
                    why = "quality" if q < c else reason
                    if why:
                        drops[str(c)][why] += 1
                if case:
                    cases[case].update(score=q, decision=reason or "candidate")
                if reason:
                    if .74 <= q < .75:
                        rank = digest(f"{path.name}:{i}").hex()
                        near.append((rank, i, domain, q, text[:420]))
                        near = sorted(near)[:5]
                    continue
                accepted.append((i, text, domain, split, q))
            encs = TOK.encode_batch_fast([r[1] for r in accepted], add_special_tokens=False)
            records = []
            for (i, text, domain, split, q), enc in zip(accepted, encs):
                ids = enc.ids
                # ByteLevel + NFC is lossless for this vocabulary. Verify before indexing text.
                if TOK.decode(ids, skip_special_tokens=False) != text:
                    for c in CUTS:
                        if q >= c:
                            drops[str(c)]["tokenizer_roundtrip"] += 1
                    continue
                packed = hashlib.sha256(np.asarray(ids, dtype="<u2")).digest()
                records.append((i, domain, group(domain, text), split, q, len(ids)+2,
                                body_key(text), packed, paragraph_keys(text)))
            con.executemany("insert into candidates values (?,?,?,?,?,?,?,?,?)", records)
            seen += len(rows)
            if limit and seen >= limit:
                break
        candidate_count, = con.execute("select count(*) from candidates").fetchone()
        con.commit()
    if seen != min(limit or pf.metadata.num_rows, pf.metadata.num_rows):
        raise ValueError(f"Incomplete input {path}")
    if candidate_count + sum(drops["0.75"].values()) != seen:
        raise ValueError("Shards must reconcile at the lower threshold")
    tmp.replace(db)
    record = dict(file=path.name, wiki=wiki, fingerprint=fingerprint, rows=seen,
                  footer_rows=pf.metadata.num_rows, candidates=candidate_count,
                  drops=drops, cases=cases, borderline=near, seconds=round(time.monotonic()-start, 2))
    save_json(stamp, record)
    return record


def sources():
    _, raw = pilot.load_unused_shard_paths()
    wiki = sorted(pilot.WIKI_CACHE_DIR.glob("*.parquet"))
    if len(wiki) != 9:
        raise ValueError(f"Expected all 9 Wiki shards, found {len(wiki)}")
    return [(p, True) for p in wiki] + [(p, False) for p in raw]


def census(folder, workers, limit):
    import inspect
    import importlib.metadata
    fingerprint = hashlib.sha256(inspect.getsource(scan).encode())
    # Include all code used by the filters and pinned text assets in cache identity.
    fingerprint.update(Path(__file__).read_bytes().split(b"def census(folder", 1)[0])
    for name in ("pack_midtrain", "quality_filter", "dedup_audit", "data_clean", "eval_vn", "build_sft_data"):
        fingerprint.update((ROOT / "meiiie" / f"{name}.py").read_bytes())
    for path in (pilot.TOKENIZER_32K, pilot.QUALITY_FILTER_PATH, pilot.BASE_48_MANIFEST):
        fingerprint.update(path.read_bytes())
    index = BenchmarkIndex(pilot.ASSETS / "benchmarks")
    verify_frozen(index)
    fingerprint.update(json.dumps(index.coverage, sort_keys=True).encode())
    for lib in ("numpy", "tokenizers", "scikit-learn", "pyarrow"):
        fingerprint.update(importlib.metadata.version(lib).encode())
    folder.mkdir(parents=True, exist_ok=True)
    inputs = [(p, w, file_sha256(p)) for p, w in sources()]
    jobs = [(p, w, folder, limit, digest(f"{fingerprint.hexdigest()}:{sha}:{limit}").hex())
            for p, w, sha in inputs]
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS"):
        os.environ[name] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    pending = []
    for job in jobs:
        stem = job[0].stem
        stamp = folder / (stem + ".json")
        if stamp.exists() and (folder / (stem + ".sqlite")).exists():
            if json.loads(stamp.read_text(encoding="utf-8"))["fingerprint"] == job[-1]:
                continue
        pending.append(job)
    cached = len(jobs) - len(pending)
    if cached:
        print(f"Reused {cached}/{len(jobs)} verified-input shard checkpoints", flush=True)
    if pending:
        with ProcessPoolExecutor(max_workers=min(workers, len(pending)), initializer=initialize) as pool:
            futures = [pool.submit(scan, j) for j in pending]
            for n, f in enumerate(as_completed(futures), cached+1):
                r = f.result()
                print(f"[{n}/{len(jobs)}] {r['file']}: {r['rows']} rows", flush=True)
    return [dict(json.loads((folder / (p.stem + ".json")).read_text(encoding="utf-8")), sha256=sha)
            for p, _, sha in inputs]


# Maxima by packed tokens. Spare capacity allows a smaller domain to run out.
CAPS = {"Books": 24, "Culture": 37, "Science/Edu": 20, "Wiki": 24,
        "Dialogue": 4, "News": 6, "Other": 10}
WEIGHTS = {"Books": 21, "Culture": 30, "Science/Edu": 16, "Wiki": 19,
           "Dialogue": 2, "News": 5, "Other": 7}
REASONS = ("quality", "tabloid", "wiki_stub", "wiki_short", "cn_webnovel", "benchmark_8gram", "dedup")


def verify_frozen(index):
    archive = ROOT / "runs/midtrain_pilot_v1/dedup_audit.json"
    frozen = json.loads(archive.read_text(encoding="utf-8"))["benchmark_index"]
    if len(index.coverage) != 7 or index.coverage != frozen:
        raise ValueError("Benchmark checksums or indexed fields differ from the seven frozen suites")


CLASSIFIED = re.compile(r"(?:[-|:]\s*[^\n]{0,40}\brao vặt\s*$|danh sách rao vặt mới)", re.I)
GUARANTEE = re.compile(r"100\s*% học viên[^.!?\n]{0,120}(?:đều đạt|đạt kết quả như mong muốn)|"
                       r"học lại miễn phí (?:tới|đến) khi đạt")
CHINESE_ORDINAL = re.compile(r"đệ (?:nhất|nhị|tam|tứ|ngũ|lục|thất|bát|cửu|thập|bách)"
                             r"(?: (?:nhất|nhị|tam|tứ|ngũ|lục|thất|bát|cửu|thập|bách)){0,5} chương\b")
CULTIVATION = re.compile(r"\b(?:cường giả|lôi kiếp|túi trữ vật|trúc cơ|nguyên anh|tông môn|đan điền|"
                         r"sư huynh|linh lực|linh thạch|tu tiên|kim đan|bản tọa)\b")
NUMBERED = re.compile(r"(?<!văn )\b(?:chương|chap(?:ter)?|hồi)\s*(\d{1,4})(?!\d)")
SERIAL_HOST = re.compile(r"\b(?:sstruyen|247truyen|truyennew|truyenfull|truyenyy|tangthuvien|wikidich|"
                         r"truyện vnz|đọc truyện online)\b")
TABLE_HEADER = re.compile(r"(?im)^\s*\+?(?:năm(?:giải thưởng|tên phim|tựa phim|phim|tác phẩm|hạng mục)|"
                          r"mùa giảicâu lạc bộ|nămquốc gia)[^\n]{20,}")
BIBLIOGRAPHY = re.compile(r"(?im)^(?:danh mục (?:tác phẩm|công trình)|thư mục|ấn phẩm chọn lọc)\s*$")


def wiki_layout_veto(text):
    for table in TABLE_HEADER.finditer(text):
        if len(re.findall(r"(?<!\d)(?:19|20)\d{2}(?=[^\W\d_])", table[0])) >= 3:
            return "wiki_flat_table"
    section = BIBLIOGRAPHY.search(text)
    if section and section.end() < len(text) // 2:
        tail = text[section.end():]
        if len(re.findall(r'(?im)^\s*["“]|\bISBN\b|\bUniversity Press\b', tail)) >= 5:
            return "wiki_bibliography"
    return None


def serial_layout(text, title, domain):
    match = NUMBERED.search(title)
    if SERIAL_HOST.search(title) and (match or "truyện" in title):
        return True
    if not match:
        return False
    if pilot.SERIAL_CREDIT_RE.search(text[:1000]) or re.search(r"chương trước\s*[|»→\s-]*chương sau", text):
        return True
    if domain != "Books_and_Literature":
        return False
    if re.search(r"[-|:~–—]\s*$", title[:match.start()]) or title.startswith("truyện "):
        return True
    following = text.partition("\n")[2].lstrip().partition("\n")[0][:250]
    other = NUMBERED.search(following)
    return bool(other and other[1] == match[1] and title != following
                and not title.startswith(following + " - "))


def full_text_veto(raw, domain=""):
    """Reject documented publication formats using evidence anywhere in the source."""
    t = normalize_text(raw).casefold()
    title = t.split("\n", 1)[0][:250]
    if "sắc hiệp" in title or "truyện sex" in title or "truyện khiêu dâm" in title:
        return "adult_serial"
    if "dương vật" in t and any(marker in t for marker in ("huyệt mềm", "dâm thủy", "nhục bổng")):
        return "adult_serial"
    if "rao vặt" in t and (CLASSIFIED.search(title) or "danh sách rao vặt mới" in t):
        return "classified"
    if ("học viên" in t or "học lại miễn phí" in t) and GUARANTEE.search(t):
        return "course_promotion"
    if "gửi tin nhắn đến" in t and re.search(r"tài khoản:\s*\d+ xu\s*[-|]\s*id:", t):
        return "forum_template"
    if title.endswith(" - tài liệu") and "từ khóa:" in t and re.search(r"(?m)^\d+ \d+ \d+ \S", t):
        return "document_listing"
    if "manga" in t and "phát hành" in t and re.search(
            r"(?m)^khi nào [^\n]{1,120}(?:chap|chương) \d+ [^\n]{0,30}phát hành\?", t):
        return "release_listing"
    if "helino" in t[-200:] and re.search(r"(?m)^theo [^\n]{1,60}/helino\s*$", t[-200:]):
        return "tabloid"
    if "filed under:" in t[-1600:] and ("«" in t[-1600:] or "»" in t[-1600:]):
        return "publication_navigation"
    if "hé lộ" in title and re.search(r"hé lộ [^\n]{1,45}khó ngờ", title):
        return "tabloid"
    if "chương" in t and (CHINESE_ORDINAL.search(title) or
            (pilot.CHAPTER_RE.search(t) and CULTIVATION.search(t))):
        return "cn_webnovel"
    if serial_layout(t, title, domain):
        return "serial_layout"
    return None


def index_vetoes(db, cache, records):
    """Recheck candidate source text without repeating TF-IDF scoring or tokenization."""
    db.execute("create table veto(file integer,rownum integer,reason text,primary key(file,rownum)) without rowid")
    for f, ((path, wiki), record) in enumerate(zip(sources(), records, strict=True)):
        if path.name != record["file"]:
            raise ValueError("Source order differs from the census")
        ledger = cache / (path.stem + ".sqlite")
        with closing(sqlite3.connect(ledger)) as shard:
            ids = iter(r[0] for r in shard.execute("select rowid from candidates order by rowid"))
            row = next(ids, None)
            base = 0
            fields = ["text"] if wiki else ["text", "domain"]
            for batch in pq.ParquetFile(path).iter_batches(batch_size=512, columns=fields, use_threads=False):
                if row is None:
                    break
                positions = []
                while row is not None and row < base+len(batch):
                    positions.append(row-base)
                    row = next(ids, None)
                candidates = batch.take(positions).to_pylist() if positions else ()
                for pos, item in zip(positions, candidates):
                    if wiki:
                        why = wiki_layout_veto(item["text"])
                    else:
                        why = full_text_veto(item["text"], item["domain"])
                        if not why and pilot.WIKI_MIRROR_TITLE_RE.search(item["text"].partition("\n")[0]):
                            why = wiki_layout_veto(item["text"])
                    if why:
                        db.execute("insert into veto values (?,?,?)", (f, base+pos, why))
                base += len(batch)
            if row is not None:
                raise ValueError(f"Missing row {row} in {path.name}")
    db.commit()


def history(db, tok, checksums):
    """Index old packed bodies on disk. Reserve decoded historic eval paragraphs too."""
    for table in ("past", "old_doc", "old_para"):
        db.execute(f"create table {table}(key blob primary key) without rowid")
    tags = {tok.token_to_id(t) for t in TAGS}
    info = {}
    for path, sha in checksums.items():
        is_eval = "eval" in path.name
        is_pilot = path.name.startswith("midtrain")
        count = 0
        for _, ids in documents(path, tok.get_vocab_size()):
            if len(ids) and ids[0] in tags:
                ids = ids[1:]
            db.execute("insert or ignore into past values (?)", (hashlib.sha256(ids).digest(),))
            if is_eval or is_pilot:
                text = tok.decode(ids.tolist(), skip_special_tokens=False)
                for variant in {text, prose_edges(text)}:
                    db.execute("insert or ignore into old_doc values (?)", (body_key(variant),))
                if is_eval:
                    db.executemany("insert or ignore into old_para values (?)",
                                   ((digest(p),) for p in normalized_paragraphs(text)))
            count += 1
        info[str(path.relative_to(ROOT))] = dict(documents=count, bytes=path.stat().st_size,
                                                sha256=sha)
        db.commit()
    return info


def attach_history(db, tok, cache):
    """Share the immutable historical exclusion index between census and production packs."""
    import inspect
    files = [pilot.BASE_48_MANIFEST.parent / n for n in ("train.bin", "anneal.bin", "eval.bin")]
    files += [ROOT / "runs/midtrain_pilot_v1" / f"midtrain_{s}.bin" for s in ("train", "eval")]
    checksums = {p: file_sha256(p) for p in files}
    key = hashlib.sha256()
    for value in (*checksums.values(), file_sha256(pilot.TOKENIZER_32K), *TAGS, META.pattern, POST.pattern):
        key.update(value.encode())
    for fn in (history, documents, paragraph_keys, normalized_paragraphs, normalize_text,
               body_key, digest, prose_edges, metadata_line):
        key.update(inspect.getsource(fn).encode())
    target = cache / f"history-{key.hexdigest()}.sqlite3"
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=cache) as scratch:
            tmp = Path(scratch) / "history.sqlite3"
            with closing(sqlite3.connect(tmp)) as archive:
                archive.execute("pragma journal_mode=off")
                archive.execute("pragma synchronous=off")
                archive.execute("pragma cache_size=-65536")
                info = history(archive, tok, checksums)
                archive.execute("create table receipt(json text)")
                archive.execute("insert into receipt values (?)", (json.dumps(info),))
                archive.commit()
            tmp.rename(target)
    db.execute("attach database ? as archived", (str(target),))
    return json.loads(db.execute("select json from archived.receipt").fetchone()[0])


def overlaps_paras(db, blob):
    hashes = [blob[i:i+32] for i in range(0, len(blob), 32)]
    for start in range(0, len(hashes), 128):
        part = hashes[start:start+128]
        placeholders = ",".join("?" for _ in part)
        if db.execute(f"select 1 from reserved where key in ({placeholders}) limit 1", part).fetchone():
            return True
    return False


def inventory(db, cache, records, cut):
    """Eval first, independent dedup ledger per threshold. Count one terminal reason per row."""
    db.executescript("""
        drop table if exists eligible;
        drop table if exists reserved;
        create table eligible(key blob primary key, file integer, rownum integer, grp text,
            domain text, split text, n integer) without rowid;
        create table reserved(key blob primary key) without rowid;
        insert into reserved select key from old_para;
    """)
    drops = Counter(dict.fromkeys(REASONS, 0))
    details = Counter()
    named = {}
    for record in records:
        drops.update(record["drops"][str(cut)])
        named.update({name: dict(case, file=record["file"]) for name, case in record["cases"].items()})
    for split in ("eval", "train"):
        for f, record in enumerate(records):
            case_rows = {v["row"]: k for k, v in record["cases"].items()}
            source = cache / (Path(record["file"]).stem + ".sqlite")
            db.execute("attach database ? as shard", (str(source),))
            rows = db.execute("""
                select c.rowid,c.domain,c.grp,c.n,c.key,c.paras,v.reason,
                    (p.key is not null or d.key is not null) from shard.candidates c
                left join past p on p.key=c.packed left join old_doc d on d.key=c.key
                left join veto v on v.file=? and v.rownum=c.rowid
                where c.q>=? and c.split=? order by c.rowid
            """, (f, cut, split))
            for row, domain, grp, n, key, paras, veto_reason, prior in rows:
                if veto_reason:
                    drops[veto_reason] += 1
                    continue
                why = None
                if prior:
                    why = "history_doc"
                elif split == "train" and overlaps_paras(db, paras):
                    why = "eval_paragraph"
                else:
                    added = db.execute("insert or ignore into eligible values (?,?,?,?,?,?,?)",
                                       (key, f, row, grp, domain, split, n)).rowcount
                    if not added:
                        why = "duplicate_doc"
                if split == "eval":
                    # Reserve even an exact duplicate of earlier training material.
                    db.executemany("insert or ignore into reserved values (?)",
                                   ((paras[i:i+32],) for i in range(0, len(paras), 32)))
                if why:
                    drops["dedup"] += 1
                    details[why] += 1
                if row in case_rows:
                    named[case_rows[row]].update(decision=why or "kept", split=split, tokens=n)
            db.commit()
            db.execute("detach database shard")
    stats = {}
    for field in ("domain", "grp"):
        stats[field] = [dict(name=name, split=split, docs=count, tokens=n)
                        for name, split, count, n in db.execute(
                            f"select {field},split,count(*),sum(n) from eligible group by {field},split")]
    rows = sum(r["rows"] for r in records)
    if sum(drops.values()) + sum(r["docs"] for r in stats["domain"]) != rows:
        raise ValueError(f"Incomplete accounting at {cut}")
    for case in named.values():
        if case.get("score", 1) < cut:
            case["decision"] = "quality"
    return dict(**stats, drops=dict(drops), dedup_detail=dict(details), rows=rows, cases=named)


def allocate(total, available):
    """Integer weighted allocation, bounded by measured capacity and explicit ceilings."""
    caps = {g: min(available.get(g, 0), total * pct // 100) for g, pct in CAPS.items()}
    if sum(caps.values()) < total:
        raise ValueError(f"Recipe capacity {sum(caps.values()):,} below {total:,}: {caps}")
    result = dict.fromkeys(CAPS, 0)
    left = total
    while left:
        active = [g for g in caps if result[g] < caps[g]]
        weight = sum(WEIGHTS[g] for g in active)
        before = left
        for g in active:
            part = min(left, caps[g] - result[g], max(1, before * WEIGHTS[g] // weight))
            result[g] += part
            left -= part
    return result


def fit(rows, target):
    """Stream hash-ordered documents, then solve the last <=32k tokens exactly."""
    remaining = target
    reachable = 1
    steps = []
    for key, n in rows:
        if remaining == 0:
            return
        if n > remaining:
            continue
        if remaining > 32768:
            yield key
            remaining -= n
            continue
        expanded = reachable | ((reachable << n) & ((1 << (remaining+1))-1))
        if expanded == reachable:
            continue
        steps.append((key, n, reachable))
        reachable = expanded
        if (reachable >> remaining) & 1:
            for key, n, previous in reversed(steps):
                if not ((previous >> remaining) & 1):
                    yield key
                    remaining -= n
            return
    if remaining:
        raise ValueError(f"Cannot fill {target:,} tokens with whole documents ({remaining:,} outstanding)")


def train_rows(db, group_name):
    return db.execute("select key,n from eligible where split='train' and grp=? order by key", (group_name,))


def plan_eval(db, target):
    if not target:
        docs, tokens = db.execute("select count(*),coalesce(sum(n),0) from eligible where split='eval'").fetchone()
        return dict(docs=docs, tokens=tokens)
    with closing(db.execute("select key,n from eligible where split='eval' order by key")) as rows:
        try:
            return dict(docs=sum(1 for _ in fit(rows, target)), tokens=target)
        except ValueError as exc:
            return dict(shortfall=str(exc))


def plan_inventory(db):
    available = dict(db.execute("select grp,sum(n) from eligible where split='train' group by grp"))
    plans = {}
    for total in (1_200_000_000, 1_500_000_000, 1_600_000_000):
        try:
            quotas = allocate(total, available)
            counts = {g: sum(1 for _ in fit(train_rows(db, g), n)) for g, n in quotas.items()}
            plans[str(total)] = dict(tokens=quotas, docs=counts)
        except ValueError as exc:
            plans[str(total)] = dict(shortfall=str(exc))
    return plans


def visit_shard(db, tok, table, f, path, wiki, callback):
    """Replay selected row groups and revalidate the body, split and BPE framing."""
    cursor = iter(db.execute(f"select rownum,key,grp,n,split from {table} where file=? order by rownum", (f,)))
    wanted = next(cursor, None)
    base = 0
    pf = pq.ParquetFile(path)
    for rg in range(pf.num_row_groups):
        if wanted is None:
            break
        end = base + pf.metadata.row_group(rg).num_rows
        if wanted[0] < end:
            for batch in pf.iter_batches(batch_size=128, row_groups=[rg], columns=columns(wiki), use_threads=False):
                while wanted is not None and wanted[0] < base + len(batch):
                    row, key, grp, n, split = wanted
                    result = prepare(batch.slice(row-base, 1).to_pylist()[0], wiki)
                    if isinstance(result, str):
                        raise ValueError(f"Selection changed: {path.name}:{row}")
                    text = result[0]
                    ids = tok.encode(text, add_special_tokens=False).ids
                    tag = tok.token_to_id(GROUP_TAG.get(grp, OTHER_TAG))
                    framed = np.asarray([tag, *ids, 3], dtype="<u2")
                    if body_key(text) != key or len(framed) != n or split != result[2]:
                        raise ValueError(f"Selection changed: {path.name}:{row}")
                    callback(key, path.name, row, grp, split, framed, text)
                    wanted = next(cursor, None)
                base += len(batch)
                if wanted is None or wanted[0] >= end:
                    break
        base = end
    if wanted is not None:
        raise ValueError(f"Selected row missing in {path}")


def sample_passages(db, tok):
    db.execute("create temp table sample as select * from eligible limit 0")
    for g in ("Books", "Culture", "Science/Edu", "Dialogue", "Wiki"):
        db.execute("insert into sample select * from eligible where grp=? and split='train' order by key limit 3", (g,))
    samples = []
    def read(key, file, row, grp, split, framed, text):
        decoded = tok.decode(framed[1:-1].tolist(), skip_special_tokens=False)
        paras = [p for p in decoded.splitlines() if len(p) >= 100] or [decoded]
        excerpt = paras[int.from_bytes(key[:8], "big") % len(paras)][:420]
        samples.append(dict(group=grp, file=file, row=row, tokens=len(framed), excerpt=excerpt))
    for f, (path, wiki) in enumerate(sources()):
        visit_shard(db, tok, "sample", f, path, wiki, read)
    db.execute("drop table sample")
    return samples


def write_shard(db, tok, f, path, wiki, spool):
    with spool.open("xb") as out:
        def append(key, source_name, row, grp, split, framed, text):
            out.write(framed.tobytes())
        visit_shard(db, tok, "selected", f, path, wiki, append)
        return f, out.tell(), os.getpid()


def initialize_writer():
    global TOK
    TOK = Tokenizer.from_file(str(pilot.TOKENIZER_32K))


def worker_write_shard(job):
    ledger, f, path, wiki, spool = job
    with closing(sqlite3.connect(Path(ledger).as_uri() + "?mode=ro", uri=True)) as reader:
        return write_shard(reader, TOK, f, path, wiki, spool)


def pack(db, tok, directory, target, eval_target, workers=1):
    from contextlib import ExitStack

    available = dict(db.execute("select grp,sum(n) from eligible where split='train' group by grp"))
    quota = allocate(target, available)
    eval_count, eval_capacity = db.execute(
        "select count(*),coalesce(sum(n),0) from eligible where split='eval'").fetchone()
    if not eval_count or eval_target > eval_capacity:
        raise ValueError(f"Requested {eval_target:,} eval tokens; capacity is {eval_capacity:,} in {eval_count:,} docs")
    eval_target = eval_target or eval_capacity
    db.execute("create table selected as select * from eligible limit 0")
    db.execute("create unique index selected_key on selected(key)")
    for split, grp, count in [("train", g, n) for g, n in quota.items()] + [("eval", None, eval_target)]:
        rows = db.execute("select key,n from eligible where split=? and (? is null or grp=?) order by key",
                          (split, grp, grp))
        db.executemany("insert into selected select * from eligible where key=?", ((k,) for k in fit(rows, count)))
    db.execute("create index selected_source on selected(file,rownum)")
    db.commit()
    sizes = dict(db.execute("select file,2*sum(n) from selected group by file"))
    ledger = next(path for _, name, path in db.execute("pragma database_list") if name == "main")
    outputs = {}
    with tempfile.TemporaryDirectory(dir=directory) as scratch, ExitStack() as opened:
        jobs = [(ledger, f, path, wiki, Path(scratch)/f"{f}.u16") for f, (path, wiki) in enumerate(sources()) if f in sizes]
        if workers > 1:
            if not ledger:
                raise ValueError("Parallel encoding requires a file-backed selection ledger")
            with ProcessPoolExecutor(max_workers=min(workers,len(jobs)), initializer=initialize_writer) as pool:
                written = list(pool.map(worker_write_shard, jobs))
        else:
            written = [write_shard(db, tok, *job[1:]) for job in jobs]
        if {f: size for f, size, _ in written} != sizes:
            raise ValueError("A worker's encoded shard length differs from the inventory")
        streams = {f: opened.enter_context(spool.open("rb")) for _, f, _, _, spool in jobs}
        # All splits share each source spool. Compute offsets before filtering or ordering by split.
        db.execute("""create temp table layout as
            select key,file,split,n,2*(sum(n) over
              (partition by file order by rownum rows unbounded preceding)-n) as offset
            from selected""")
        db.execute("create index temp.layout_split_key on layout(split,key)")
        for split, expected in (("train", target), ("eval", eval_target)):
            path = directory / f"midtrain_{split}.bin"
            with path.open("xb") as out:
                for f, offset, n in db.execute("select file,offset,n from layout where split=? order by key", (split,)):
                    streams[f].seek(offset)
                    payload = streams[f].read(n*2)
                    if len(payload) != 2*n:
                        raise ValueError("Incomplete token spool")
                    out.write(payload)
            if path.stat().st_size != 2*expected:
                raise ValueError(f"Incorrect packed length: {path}")
            outputs[path.name] = dict(tokens=expected, sha256=file_sha256(path))
    return dict(train_recipe=quota, outputs=outputs, writer_processes=len({pid for _, _, pid in written}))


def split_zips(directory, limit=ZIP_LIMIT):
    """Independent ZIP_STORED parts; extract, then concatenate by the manifest order."""
    result = {}
    for path in sorted(directory.glob("midtrain_*.bin")):
        parts = []
        with path.open("rb") as src:
            while src.tell() < path.stat().st_size:
                member = f"{path.name}.part{len(parts)+1:04d}"
                overhead = 98 + 2*len(member.encode("ascii"))  # local, central and EOCD records
                room = (limit-overhead)//2*2
                if room <= 0:
                    raise ValueError("ZIP limit smaller than the header")
                size = min(room, path.stat().st_size-src.tell())
                archive = directory / (member + ".zip")
                with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_STORED) as z:
                    with z.open(member, "w") as out:
                        left = size
                        while left:
                            chunk = src.read(min(1 << 20, left))
                            if not chunk:
                                raise EOFError(path)
                            out.write(chunk)
                            left -= len(chunk)
                if archive.stat().st_size > limit:
                    raise ValueError(f"Oversized ZIP: {archive}")
                parts.append(dict(zip=archive.name, member=member, bytes=size, sha256=file_sha256(archive)))
        result[path.name] = parts
    return result


def safe_output(path):
    path = path.resolve()
    data = (ROOT / "data").resolve()
    if path == data or data in path.parents:
        raise ValueError(f"Read-only corpus: {path}")
    return path


def run(args):
    out = safe_output(args.out_dir)
    cache = safe_output(args.cache_dir)
    if out.exists() or out == cache or out in cache.parents:
        raise ValueError("Choose a new output directory separate from the census cache")
    if args.workers < 1 or args.rows_per_shard < 0 or args.train_tokens < 1 or args.eval_tokens < 0:
        raise ValueError("Invalid worker, row or token budget")
    cache.mkdir(parents=True, exist_ok=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    # SQLite releases the exclusive lock even if the OS terminates the owner.
    lock = sqlite3.connect(cache / "writer.lock.sqlite3", timeout=0)
    try:
        lock.execute("begin exclusive")
        records = census(cache, args.workers, args.rows_per_shard)
        with tempfile.TemporaryDirectory(dir=out.parent) as scratch:
            stage = Path(scratch) / "result"
            stage.mkdir()
            tok = Tokenizer.from_file(str(pilot.TOKENIZER_32K))
            with closing(sqlite3.connect(Path(scratch) / "selection.sqlite")) as db:
                # Private, rebuildable scratch; only the completed result directory is published.
                db.execute("pragma journal_mode=off")
                db.execute("pragma synchronous=off")
                db.execute("pragma temp_store=file")
                db.execute("pragma cache_size=-49152")
                index_vetoes(db, cache, records)
                previous = attach_history(db, tok, cache)
                report = dict(partial_input=bool(args.rows_per_shard), rows_per_shard=args.rows_per_shard,
                              shards=records, history=previous, thresholds={},
                              packer_sha256=file_sha256(Path(__file__)),
                              source_vetoes=dict(db.execute("select reason,count(*) from veto group by reason")),
                              benchmarks=BenchmarkIndex(pilot.ASSETS / "benchmarks").coverage,
                              tokenizer_sha256=file_sha256(pilot.TOKENIZER_32K), caps_pct=CAPS)
                for cut in sorted(CUTS, key=lambda c: c == args.min_quality):
                    measured = inventory(db, cache, records, cut)
                    report["thresholds"][str(cut)] = measured
                    if args.audit_only and not args.rows_per_shard:
                        measured["plans"] = plan_inventory(db)
                        measured["eval_plan"] = plan_eval(db, args.eval_tokens)
                        measured["samples"] = sample_passages(db, tok)
                report["samples"] = (measured["samples"] if "samples" in measured else sample_passages(db, tok))
                report["borderline"] = sorted((s[0], r["file"], *s[1:]) for r in records for s in r["borderline"])[:5]
                if args.pack:
                    report["pack"] = pack(db, tok, stage, args.train_tokens, args.eval_tokens, args.workers)
                    if args.split_kaggle_zips:
                        report["pack"]["zip_parts"] = split_zips(stage)
                report["selected_threshold"] = args.min_quality
                save_json(stage / "manifest.json", report)
            stage.rename(out)
            for sample in [*report["samples"], *report["borderline"]]:
                print(json.dumps(sample, ensure_ascii=False))
            print(out / "manifest.json")
    finally:
        lock.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--audit-only", action="store_true")
    mode.add_argument("--pack", action="store_true")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--min-quality", type=float, choices=CUTS, default=.75)
    p.add_argument("--train-tokens", "--total-tokens", type=int, default=1_200_000_000)
    p.add_argument("--eval-tokens", type=int, default=2_000_000, help="Exact eval tokens; use 0 for all eligible eval docs")
    p.add_argument("--out-dir", "--output-dir", type=Path, required=True)
    p.add_argument("--cache-dir", type=Path, default=ROOT / "runs/stage5_census")
    p.add_argument("--rows-per-shard", type=int, default=0, help="Smoke only: first N rows of every input")
    p.add_argument("--split-kaggle-zips", action="store_true")
    args = p.parse_args()
    if args.split_kaggle_zips and not args.pack:
        p.error("--split-kaggle-zips requires --pack")
    run(args)


if __name__ == "__main__":
    main()
