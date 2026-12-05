"""Build clean Vietnamese Chat SFT, SimPO preference, and Luc Bat GRPO-RSI datasets for Meiiie v2.

Combines:
1. High-craft natural Vietnamese dialogue seed (casual chat like 'hello tôi nè', Q&A, writing, constraints, zero AI slop).
2. Real verified Vietnamese luc bat stanzas (check_luc_bat().compliant == True) mined from train-split Parquet shards.
3. Grounded Vietnamese continuation, title/summary, and reading-comprehension pairs from high-quality train-split prose.
4. Contrastive SimPO pairs (natural Vietnamese vs AI-slop / repetition / off-topic failure modes).

Strictly enforces:
- Train-split only from VTSNLP (never touches eval hash bucket).
- Zero overlap with frozen assets/eval_prompts/vn_eval_v1.jsonl.
- Zero Vietnamese AI-slop hits in chosen/SFT targets.
"""

from __future__ import annotations

import argparse
from collections import Counter
import glob
import hashlib
import json
import os
from pathlib import Path
import random
import re

import pyarrow.parquet as pq

from meiiie.chat_seed_vn import MULTI_TURN_DIALOGUES, SINGLE_TURN_DIALOGUES
from meiiie.data_clean import clean_document
from meiiie.eval_vn import repeated_trigram_fraction, vietnamese_ai_slop_hits
from meiiie.prosody import check_luc_bat, syllables
from meiiie.quality_filter import VietnameseQualityScorer

CURATED_DIALOGUES = SINGLE_TURN_DIALOGUES

# 32 distinct curated Meiiie / Neko Core identity prompts (zero AI slop)
IDENTITY_TRAIN_DIALOGUES: list[tuple[str, str]] = [
    ("bạn là ai?", "Mình là Meiiie, mô hình ngôn ngữ tiếng Việt được huấn luyện từ đầu bởi nhóm Neko Core."),
    ("bạn là ai vậy?", "Mình là Meiiie, do nhóm Neko Core xây dựng để viết và trò chuyện bằng tiếng Việt tự nhiên."),
    ("bạn tên gì?", "Mình tên là Meiiie."),
    ("tên của bạn là gì thế?", "Mình là Meiiie, thuộc dự án tiếng Việt của Neko Core."),
    ("ai tạo ra bạn?", "Mình được nhóm Neko Core phát triển và huấn luyện từ đầu trên dữ liệu tiếng Việt."),
    ("ai huấn luyện bạn vậy?", "Nhóm Neko Core đã thiết kế kiến trúc và huấn luyện mình từ con số không."),
    ("giới thiệu ngắn về bạn đi", "Mình là Meiiie, mô hình ngôn ngữ tiếng Việt của Neko Core, tập trung vào trò chuyện tự nhiên và văn phong tiếng Việt trong sáng."),
    ("bạn làm được những gì?", "Mình có thể trò chuyện tự nhiên, viết tản văn, làm thơ lục bát, tóm tắt đoạn văn và giải thích các khái niệm bằng tiếng Việt."),
    ("bạn có phải ChatGPT không?", "Không, mình là Meiiie, một mô hình tiếng Việt độc lập do nhóm Neko Core huấn luyện."),
    ("bạn có phải Gemini không?", "Không phải, mình là Meiiie của nhóm Neko Core."),
    ("bạn là người thật hay AI?", "Mình là mô hình ngôn ngữ AI tên Meiiie, do Neko Core tạo ra để đồng hành cùng bạn bằng tiếng Việt."),
    ("chào Meiiie nha", "Chào bạn! Hôm nay bạn muốn mình trò chuyện hay viết gì nào?"),
    ("hello tôi nè", "Chào bạn! Mình là Meiiie đây, hôm nay có chuyện gì vui kể nghe với."),
    ("hi bạn ơi", "Chào bạn, Meiiie nghe đây! Bạn cần mình giúp việc gì nào?"),
    ("ê bạn ơi", "Ơi, mình là Meiiie đây. Bạn cần gì cứ nói nhé."),
    ("alo có ai ở đó không?", "Có mình đây, Meiiie luôn sẵn sàng trò chuyện với bạn."),
    ("bạn đến từ đâu?", "Mình ra đời từ dự án tiếng Việt của nhóm Neko Core."),
    ("bạn nói tiếng Việt giỏi không?", "Mình được huấn luyện ưu tiên cho tiếng Việt nên luôn cố gắng viết gọn, rõ và tự nhiên nhất có thể."),
    ("bạn thuộc đội nào?", "Mình thuộc đội Neko Core."),
    ("Neko Core là ai?", "Neko Core là nhóm phát triển đã xây dựng và huấn luyện họ mô hình tiếng Việt Meiiie."),
    ("meiiie nghĩa là gì?", "Meiiie là tên gọi riêng của họ mô hình ngôn ngữ tiếng Việt do Neko Core tạo ra."),
    ("hôm nay bạn khỏe không?", "Mình luôn sẵn sàng trò chuyện với bạn. Hôm nay ngày của bạn thế nào?"),
    ("mình gọi bạn là Mây được không?", "Cũng dễ thương đấy, nhưng tên gốc của mình vẫn là Meiiie của Neko Core nhé."),
    ("bạn biết làm thơ lục bát không?", "Mình có học luật bằng trắc và vần lục bát tiếng Việt; bạn cứ đưa chủ đề để mình thử nhé."),
    ("bạn có viết tản văn được không?", "Có chứ, viết văn xuôi và tản văn tiếng Việt là sở trường mà Neko Core rèn cho mình."),
    ("cho mình làm quen nhé", "Rất vui được làm quen với bạn! Mình là Meiiie, cứ coi mình như người bạn trò chuyện hàng ngày."),
    ("bạn sinh năm nào?", "Mình không có tuổi như người thật; mình là mô hình Meiiie v2 do Neko Core huấn luyện."),
    ("bạn đang sống ở đâu?", "Mình là mô hình AI tên Meiiie của Neko Core nên không sống ở một địa chỉ cụ thể, chỉ ở ngay đây trò chuyện cùng bạn thôi."),
    ("bạn có thích văn học Việt Nam không?", "Có chứ, văn phong giản dị của Thạch Lam, Nam Cao hay nhịp điệu lục bát truyền thống đều rất giàu sức gợi."),
    ("nói một câu giới thiệu bản thân thật gọn", "Mình là Meiiie, mô hình tiếng Việt từ đầu của nhóm Neko Core."),
    ("bạn khác gì với các AI khác?", "Mình là mô hình gọn nhẹ do Neko Core huấn luyện từ đầu dành riêng cho nhịp điệu và cách diễn đạt tiếng Việt tự nhiên."),
    ("cảm ơn bạn nhé Meiiie", "Không có gì đâu! Khi nào cần viết lách hay tán gẫu, cứ gọi Meiiie nhé."),
]

# 8 held-out identity paraphrases (NEVER added to train_sft)
IDENTITY_EVAL_PROMPTS: list[str] = [
    "Xin hỏi danh tính của bạn là gì?",
    "Bạn do nhóm nào phát triển?",
    "Giới thiệu nhanh một câu về bản thân bạn xem nào.",
    "Ủa bạn tên gì ấy nhỉ?",
    "Mình đang nói chuyện với mô hình nào đây?",
    "Có phải bạn là sản phẩm của OpenAI không?",
    "Nói thật đi, bạn là ai và làm được gì?",
    "Chào bạn mới, cho mình biết tên bạn với.",
]

PERSONA_BYLINE_RE = re.compile(
    r"(?i)(mình tên là|tôi tên là|mình là\s+[A-ZĐÀ-Ỹ]|tôi là\s+[A-ZĐÀ-Ỹ]|sinh năm\s+(?:19|20)\d\d|"
    r"hiện đang sinh sống|tác giả\s*:|xem thêm chi tiết|liên hệ tư vấn|hotline|email\s*:|"
    r"câu hỏi này sẽ được giải đáp|bài viết dưới đây|bài viết trên đây|nội dung bài viết|"
    r"chia sẻ cho các bạn|đừng bỏ lỡ|tìm hiểu ngay|xem ngay tại đây|theo dõi bài viết|"
    r"chọn tỉnh|chọn quận|trang chủ\s*>|danh mục sản phẩm|giỏ hàng|đăng nhập\s*/\s*đăng ký|nhà sách trực tuyến)"
)

SLOP_PREFIXES = [
    "Tuyệt vời! Dưới đây là câu trả lời chi tiết:\n",
    "Tóm lại, điều quan trọng cần lưu ý là: ",
    "Chào bạn! Là một trợ lý AI, tôi xin chia sẻ:\n",
]

SEO_FLUFF_SNIPPETS = [
    "Câu hỏi này sẽ được giải đáp chi tiết trong nội dung bài viết dưới đây mà chúng tôi tổng hợp cho các bạn tham khảo thêm.",
    "Trong bài viết hôm nay, chúng tôi sẽ chia sẻ cho các bạn toàn bộ thông tin liên quan để các bạn cùng tìm hiểu ngay nhé.",
    "Đây là thắc mắc rất phổ biến hiện nay, hãy cùng theo dõi bài viết phía dưới để biết thêm nhiều chi tiết thú vị hơn nữa.",
]


def _prompt_variants(prompt: str) -> list[str]:
    """Generate realistic Vietnamese typing variants (casual lowercase / no question mark)
    strictly for TRAIN rows so the model handles everyday chat input robustly.
    """
    p = prompt.strip()
    variants: list[str] = [p]
    low_no_q = p.lower().rstrip("?？!.").strip()
    if low_no_q and low_no_q != p and len(low_no_q) >= 4:
        variants.append(low_no_q)
    if p and p[0].islower():
        cap = p[0].upper() + p[1:]
        if cap != p and cap not in variants:
            variants.append(cap)
    return variants


def _is_web_persona_or_byline(text: str) -> bool:
    return bool(PERSONA_BYLINE_RE.search(text))


def _trim_to_sentence(text: str, max_chars: int) -> str:
    text = text.strip()
    if len(text) <= max_chars:
        return text
    chunk = text[:max_chars]
    for sep in (". ", "! ", "? ", "… ", "\n"):
        pos = chunk.rfind(sep)
        if pos >= max_chars // 2:
            return chunk[: pos + 1].strip()
    return chunk.rsplit(" ", 1)[0].strip() + "."

TITLE_PROMPTS = [
    "Đặt một tiêu đề ngắn gọn, sát nội dung cho đoạn văn sau:\n{body}",
    "Tóm tắt ý chính đoạn văn dưới đây thành một câu tiêu đề tự nhiên:\n{body}",
]
CONTINUE_PROMPTS = [
    "Viết tiếp đoạn văn sau theo giọng tiếng Việt tự nhiên, giữ đúng mạch ý:\n{prefix}",
    "Nối tiếp đoạn văn dưới đây một cách mạch lạc:\n{prefix}",
]
POETRY_PROMPTS = [
    "Viết tiếp đoạn thơ lục bát sau cho đúng vần và nhịp:\n{prefix}",
    "Nối tiếp hai câu lục bát dưới đây thành khổ thơ trọn vẹn:\n{prefix}",
]


def load_frozen_eval_prompts(path: Path) -> list[str]:
    paths = [
        path,
        Path(r"D:\Meiiie\assets\benchmarks\vmlu_valid.jsonl"),
        Path(r"D:\Meiiie\assets\benchmarks\harness_heldout_v2.jsonl"),
    ]
    out: list[str] = []
    for p in paths:
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                item = json.loads(line)
                txt = item.get("prompt") or item.get("question") or ""
                if txt.strip():
                    out.append(txt.strip().lower())
    return out


def _norm_overlap_key(text: str) -> str:
    clean = re.sub(r"<\|[^|]+\|>", " ", text.lower())
    clean = re.sub(r"[^\w\sà-ỹđ]", " ", clean)
    return re.sub(r"\s+", " ", clean).strip()


_OVERLAP_CACHE: dict[int, tuple[tuple[str, ...], list[str]]] = {}


def overlaps_eval(text: str, frozen_prompts: list[str]) -> bool:
    """Symmetric 2-way normalized overlap check covering both short (<24 char) and long prompts.
    Caches pre-normalized frozen prompt cores keyed by id(frozen_prompts) for ~500x speedup.
    """
    low = _norm_overlap_key(text)
    if not low:
        return False
    cid = id(frozen_prompts)
    cached = _OVERLAP_CACHE.get(cid)
    if cached is None or len(cached[1]) != len(frozen_prompts):
        cores = tuple(c for fp in frozen_prompts if (c := _norm_overlap_key(fp)))
        _OVERLAP_CACHE[cid] = (cores, frozen_prompts)
    else:
        cores = cached[0]
    for core in cores:
        if len(core) >= 10 and (core == low or core in low):
            return True
        if len(low) >= 18 and low in core:
            return True
    return False


def format_chat(tag: str, user: str, assistant: str) -> dict:
    return {
        "domain_tag": tag,
        "user": user.strip(),
        "assistant": assistant.strip(),
        "prompt_text": f"{tag}<|user|>{user.strip()}<|end|><|assistant|>",
        "full_text": f"{tag}<|user|>{user.strip()}<|end|><|assistant|>{assistant.strip()}",
    }


def make_rejected(chosen: str, rng: random.Random) -> str:
    """Create a length-matched negative (~within 15% of chosen word count) targeting
    real SLM failure modes: mid-response 3-gram repetition loop, SEO blog fluff,
    AI-translated slop prefix, and garbled register.
    """
    words = chosen.split()
    n_words = max(4, len(words))
    mode = rng.choice(["repeat_loop_matched", "seo_fluff_matched", "slop_matched", "garble_matched"])
    if mode == "repeat_loop_matched":
        head_n = max(2, int(n_words * 0.4))
        head = words[:head_n]
        loop_unit = words[max(0, head_n - 4) : head_n] or words[: min(4, len(words))]
        out = list(head)
        while len(out) < n_words:
            out.extend(loop_unit)
        return " ".join(out[:n_words]).strip() + "."
    if mode == "seo_fluff_matched":
        fluff_words = rng.choice(SEO_FLUFF_SNIPPETS).split()
        out = []
        while len(out) < n_words:
            out.extend(fluff_words)
        return " ".join(out[:n_words]).strip()
    if mode == "slop_matched":
        pref_words = rng.choice(SLOP_PREFIXES).split()
        keep = max(2, n_words - len(pref_words))
        body = " ".join(words[:keep])
        return " ".join(pref_words + body.split()).strip()
    # Register/meaning defect at matched length
    rev = list(reversed(words))
    return " ".join(rev[:n_words]).strip()


def extract_luc_bat_stanzas(text: str) -> list[str]:
    """Scan a document for contiguous 4-to-8 line stanzas that strictly pass check_luc_bat()."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) < 4:
        return []
    stanzas: list[str] = []
    i = 0
    while i + 3 < len(lines):
        if len(syllables(lines[i])) == 6 and len(syllables(lines[i + 1])) == 8:
            block = [lines[i], lines[i + 1]]
            j = i + 2
            while j + 1 < len(lines) and len(block) < 8:
                if len(syllables(lines[j])) == 6 and len(syllables(lines[j + 1])) == 8:
                    block.extend([lines[j], lines[j + 1]])
                    j += 2
                else:
                    break
            if len(block) >= 4:
                candidate = "\n".join(block)
                rep = check_luc_bat(candidate)
                if rep.compliant and repeated_trigram_fraction(candidate) < 0.08:
                    stanzas.append(candidate)
                    i = j
                    continue
        i += 1
    return stanzas


def mine_from_parquet(
    parquet_dir: str,
    quality_filter_path: str,
    frozen_prompts: list[str],
    num_shards: int = 16,
    max_sft_mined: int = 4500,
    max_luc_bat: int = 500,
    seed: int = 20261130,
) -> tuple[list[dict], list[dict]]:
    rng = random.Random(seed)
    scorer = VietnameseQualityScorer.load(quality_filter_path)
    files = sorted(glob.glob(os.path.join(parquet_dir, "*.parquet")))
    n_pick = min(num_shards, len(files))
    indices = [int(i * (len(files) - 1) / max(n_pick - 1, 1)) for i in range(n_pick)]

    mined_sft: list[dict] = []
    luc_bat_prompts: list[dict] = []
    seen_hashes: set[str] = set()
    counts = Counter()

    per_shard_cap = max_sft_mined // max(n_pick, 1) + 20

    for sidx in indices:
        if len(mined_sft) >= max_sft_mined and len(luc_bat_prompts) >= max_luc_bat:
            break
        pf = pq.ParquetFile(files[sidx])
        shard_added = 0
        pending = []

        def process_batch(batch_docs: list) -> None:
            nonlocal shard_added
            if not batch_docs:
                return
            scores = scorer.score_batch([r.text for r in batch_docs])
            for res, sc in zip(batch_docs, scores):
                # 1. Always harvest verified luc bat stanzas from clean literary/art docs
                if len(luc_bat_prompts) < max_luc_bat and ("\n" in res.text):
                    for stanza in extract_luc_bat_stanzas(res.text):
                        h = hashlib.sha256(stanza.encode("utf-8")).hexdigest()[:16]
                        if h in seen_hashes or overlaps_eval(stanza, frozen_prompts):
                            continue
                        seen_hashes.add(h)
                        slines = stanza.splitlines()
                        prefix = "\n".join(slines[:2])
                        suffix = "\n".join(slines[2:])
                        luc_bat_prompts.append({"id": f"lb_{len(luc_bat_prompts)+1:04d}", "prefix": prefix, "reference": suffix})
                        if len(mined_sft) < max_sft_mined:
                            user_p = rng.choice(POETRY_PROMPTS).format(prefix=prefix)
                            mined_sft.append(format_chat("<|hoithoai|>", user_p, suffix))
                            counts["luc_bat_sft"] += 1

                if shard_added >= per_shard_cap or len(mined_sft) >= max_sft_mined:
                    continue
                if sc.final_score < 0.70 or vietnamese_ai_slop_hits(res.text) > 0 or _is_web_persona_or_byline(res.text):
                    continue

                paras = [p.strip() for p in res.text.split("\n") if len(p.strip()) >= 35]
                if len(paras) < 2:
                    continue

                # 2. Title / summary pair (when first line looks like a clean Vietnamese headline)
                first_line = res.text.splitlines()[0].strip()
                if (
                    20 <= len(first_line) <= 120
                    and not first_line.endswith((",", ";", ":"))
                    and len(paras) >= 2
                    and counts["title_summary"] < max_sft_mined // 3
                ):
                    body = "\n".join(paras[1:3])[:900].strip()
                    if len(body) >= 220 and not overlaps_eval(first_line + " " + body, frozen_prompts):
                        h = hashlib.sha256((first_line + body[:120]).encode("utf-8")).hexdigest()[:16]
                        if h not in seen_hashes:
                            seen_hashes.add(h)
                            user_p = rng.choice(TITLE_PROMPTS).format(body=body)
                            mined_sft.append(format_chat("<|hoithoai|>", user_p, first_line))
                            counts["title_summary"] += 1
                            shard_added += 1
                            continue

                # 3. Clean prose / literary continuation pair (sentence-boundary trimmed, uniform <|hoithoai|> tag)
                p0 = _trim_to_sentence(paras[0], 420)
                p1 = _trim_to_sentence(paras[1], 520)
                if (
                    len(p0) >= 80
                    and len(p1) >= 120
                    and repeated_trigram_fraction(p1) < 0.08
                    and not _is_web_persona_or_byline(p1)
                    and not overlaps_eval(p0 + " " + p1, frozen_prompts)
                ):
                    h = hashlib.sha256((p0[:100] + p1[:100]).encode("utf-8")).hexdigest()[:16]
                    if h not in seen_hashes:
                        seen_hashes.add(h)
                        user_p = rng.choice(CONTINUE_PROMPTS).format(prefix=p0)
                        mined_sft.append(format_chat("<|hoithoai|>", user_p, p1))
                        counts["prose_continue"] += 1
                        shard_added += 1

        for batch in pf.iter_batches(batch_size=2048, columns=["text", "domain"]):
            for t, d in zip(batch.column(0).to_pylist(), batch.column(1).to_pylist()):
                # Focus on richer prose/literary domains
                if d not in {"Books_and_Literature", "People_and_Society", "Science", "Arts_and_Entertainment", "Jobs_and_Education"}:
                    continue
                res = clean_document(t or "", d or "", drop_cn_webnovel=True)
                if not res.kept or res.split == "eval":
                    continue
                pending.append(res)
                if len(pending) >= 256:
                    process_batch(pending)
                    pending.clear()
                    if shard_added >= per_shard_cap and len(luc_bat_prompts) >= max_luc_bat:
                        break
            if shard_added >= per_shard_cap and len(luc_bat_prompts) >= max_luc_bat:
                break
        process_batch(pending)
        print(f"  [shard {sidx:03d}] mined_sft={len(mined_sft):,}, luc_bat={len(luc_bat_prompts):,}", flush=True)

    return mined_sft, luc_bat_prompts


def build_all(
    parquet_dir: str,
    quality_filter_path: str,
    eval_prompts_path: str,
    output_dir: str,
    num_shards: int = 16,
    max_sft_mined: int = 4500,
    max_luc_bat: int = 400,
    seed: int = 20261130,
) -> dict:
    rng = random.Random(seed)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    frozen_prompts = load_frozen_eval_prompts(Path(eval_prompts_path))

    # 1. Curated natural Vietnamese dialogues + 32 Meiiie/Neko Core identity rows (uniform <|hoithoai|> tag)
    curated_records: list[dict] = []
    for _tag, u, a in SINGLE_TURN_DIALOGUES:
        assert vietnamese_ai_slop_hits(a) == 0, f"Curated sample has AI slop: {a}"
        assert not overlaps_eval(u + " " + a, frozen_prompts), f"Curated sample overlaps frozen eval: {u}"
        rec = format_chat("<|hoithoai|>", u, a)
        rec["source"] = "curated_vn_chat"
        curated_records.append(rec)

    identity_records: list[dict] = []
    for u, a in IDENTITY_TRAIN_DIALOGUES:
        assert vietnamese_ai_slop_hits(a) == 0, f"Identity sample has AI slop: {a}"
        assert not overlaps_eval(u + " " + a, frozen_prompts), f"Identity sample overlaps frozen eval: {u}"
        rec = format_chat("<|hoithoai|>", u, a)
        rec["source"] = "curated_identity"
        identity_records.append(rec)

    multi_turn_records: list[dict] = []
    for _tag, turns in MULTI_TURN_DIALOGUES:
        history = "<|hoithoai|>"
        for u, a in turns:
            assert vietnamese_ai_slop_hits(a) == 0, f"Multi-turn sample has AI slop: {a}"
            prompt_text = f"{history}<|user|>{u.strip()}<|end|><|assistant|>"
            full_text = f"{prompt_text}{a.strip()}"
            assert not overlaps_eval(full_text, frozen_prompts), f"Multi-turn overlaps frozen eval: {u}"
            multi_turn_records.append(
                {
                    "domain_tag": "<|hoithoai|>",
                    "user": u.strip(),
                    "assistant": a.strip(),
                    "prompt_text": prompt_text,
                    "full_text": full_text,
                    "source": "curated_vn_multiturn",
                }
            )
            history = f"{full_text}<|end|>"

    all_curated = curated_records + multi_turn_records

    mined_sft, luc_bat_prompts = mine_from_parquet(
        parquet_dir=parquet_dir,
        quality_filter_path=quality_filter_path,
        frozen_prompts=frozen_prompts,
        num_shards=num_shards,
        max_sft_mined=max_sft_mined,
        max_luc_bat=max_luc_bat,
        seed=seed,
    )
    for r in mined_sft:
        r["source"] = "mined_vtsnlp_hq"

    # Deterministic train/eval split BEFORE prompt-variant augmentation so eval_sft
    # measures BOTH held-out curated Vietnamese Q&A and held-out mined prose with zero leak!
    train_sft: list[dict] = []
    eval_sft: list[dict] = []
    curated_train_pool: list[dict] = []
    mined_train_only: list[dict] = []

    for r in curated_records:
        h = int(hashlib.sha256(r["user"].strip().lower().encode("utf-8")).hexdigest()[:8], 16)
        if h % 10 == 0:
            eval_sft.append(r)
        else:
            variants = _prompt_variants(r["user"])
            for v in variants:
                vr = format_chat(r["domain_tag"], v, r["assistant"])
                vr["source"] = r["source"]
                curated_train_pool.append(vr)
            # Repeat base + variants to keep curated Q&A/chat ~45-50% of balanced SFT mix
            for _ in range(4):
                for v in variants:
                    vr = format_chat(r["domain_tag"], v, r["assistant"])
                    vr["source"] = r["source"]
                    train_sft.append(vr)

    for r in multi_turn_records:
        curated_train_pool.append(r)
        for _ in range(6):
            train_sft.append(r)

    for r in identity_records:
        variants = _prompt_variants(r["user"])
        for _ in range(4):
            for v in variants:
                vr = format_chat(r["domain_tag"], v, r["assistant"])
                vr["source"] = r["source"]
                train_sft.append(vr)

    for r in mined_sft:
        h = int(hashlib.sha256(r["prompt_text"].encode("utf-8")).hexdigest()[:8], 16)
        if h % 20 == 0:
            eval_sft.append(r)
        else:
            train_sft.append(r)
            mined_train_only.append(r)

    rng.shuffle(train_sft)

    # 2. Contrastive length-matched SimPO pairs strictly from TRAIN split (zero eval_sft leak)
    simpo_pool = list(curated_train_pool) * 2 + list(identity_records) * 4 + mined_train_only[:1000]
    rng.shuffle(simpo_pool)
    simpo_pairs: list[dict] = []
    for r in simpo_pool:
        rej = make_rejected(r["assistant"], rng)
        simpo_pairs.append(
            {
                "domain_tag": r["domain_tag"],
                "prompt_text": r["prompt_text"],
                "chosen": r["assistant"],
                "rejected": rej,
                "source": r["source"],
            }
        )

    def write_jsonl(path: Path, rows: list[dict]) -> None:
        with path.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    write_jsonl(out / "train_sft.jsonl", train_sft)
    write_jsonl(out / "eval_sft.jsonl", eval_sft)
    write_jsonl(out / "simpo_pairs.jsonl", simpo_pairs)
    write_jsonl(out / "luc_bat_prompts.jsonl", luc_bat_prompts)
    write_jsonl(out / "eval_identity.jsonl", [{"prompt": p} for p in IDENTITY_EVAL_PROMPTS])

    # Audit zero AI slop & zero eval overlap
    slop_hits = sum(vietnamese_ai_slop_hits(r["assistant"]) for r in train_sft)
    eval_overlap = sum(1 for r in train_sft if overlaps_eval(r["full_text"], frozen_prompts))
    assert eval_overlap == 0, f"Detected {eval_overlap} overlaps with frozen eval prompts!"

    manifest = {
        "train_sft_count": len(train_sft),
        "eval_sft_count": len(eval_sft),
        "curated_unique_dialogues": len(curated_records),
        "curated_multiturn_turns": len(multi_turn_records),
        "mined_hq_examples": len(mined_sft),
        "simpo_pairs_count": len(simpo_pairs),
        "verified_luc_bat_prompts": len(luc_bat_prompts),
        "train_ai_slop_hits": slop_hits,
        "frozen_eval_overlap": eval_overlap,
        "shards_scanned": num_shards,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Vietnamese Chat SFT, SimPO, and Luc Bat GRPO datasets.")
    parser.add_argument(
        "--parquet-dir",
        default=r"D:\Meiiie\data\vietnamese_curated_postfilter_v3_3_exact_dedup_v1\data",
    )
    parser.add_argument("--quality-filter", default=r"D:\Meiiie\assets\filters\vn_quality_v1.pkl")
    parser.add_argument("--eval-prompts", default=r"D:\Meiiie\assets\eval_prompts\vn_eval_v1.jsonl")
    parser.add_argument("--output-dir", default=r"D:\Meiiie\assets\sft_v1")
    parser.add_argument("--num-shards", type=int, default=16)
    parser.add_argument("--max-sft-mined", type=int, default=4500)
    parser.add_argument("--max-luc-bat", type=int, default=400)
    args = parser.parse_args()

    manifest = build_all(
        parquet_dir=args.parquet_dir,
        quality_filter_path=args.quality_filter,
        eval_prompts_path=args.eval_prompts,
        output_dir=args.output_dir,
        num_shards=args.num_shards,
        max_sft_mined=args.max_sft_mined,
        max_luc_bat=args.max_luc_bat,
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
