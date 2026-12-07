"""G4 Blackwell 96GB Literary Gold-Panner + World Classics 'Thuần Việt & Hồn Việt' Transcreation Factory.

Uses the cached `Qwen/Qwen4-35B-A3B-FP8` model on G4 (zero reload between Phase 1 & Phase 2):
- Phase 1 (Literary Depth & Human Soul Classifier):
  Streams clean Vietnamese web/PDF docs pre-filtered by `vn_quality_clf_v2_qwen4.joblib >= 2.0`,
  grades `target_docs` (default 35,000) specifically on literary craft, psychological depth,
  and Vietnamese naturalness (0..5), saves every doc >= 4 into `vn_literary_gold_web_v1.jsonl.zst`,
  and trains pure-CPU `vn_literary_depth_clf_v1_qwen4.joblib` for future billion-token mining.
- Phase 2 (World Public-Domain Literature Transcreation Pilot):
  Fetches verified Public-Domain masterworks (>50 yrs post-mortem under Vietnam IP Law Art. 27)
  from Project Gutenberg (Chekhov, Maupassant, Dostoevsky, Natsume Soseki, O. Henry),
  runs 2-pass 'Thuần Việt & Hồn Việt' transcreation via Qwen4-35B-A3B-FP8, and gates EVERY
  passage through deterministic `audit_vietnamese_literary_purity()` (0 convert slang,
  0 English calque, 0 AI slop), retrying once if flagged and rejecting failures strictly.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from typing import Any

import numpy as np

from meiiie.build_vn_quality_classifier_g4 import (
    _upload_to_drive,
    compute_calibration_metrics,
    load_vn_quality_scorer,
    parse_grader_json,
    train_lightweight_cpu_classifier,
)
from meiiie.literary_transcreation import (
    audit_vietnamese_literary_purity,
    build_transcreation_system_prompt,
)
from meiiie.stream_pack_vn_corpus import clean_vietnamese_document

LITERARY_SYSTEM_PROMPT = """Bạn là biên tập viên văn chương tiếng Việt lão luyện (chuẩn Nam Cao, Thạch Lam, Vũ Trọng Phụng).
Chỉ CHẤM ĐIỂM chất văn và chiều sâu nhân sinh của văn bản tiếng Việt gốc, KHÔNG viết lại.

Thang điểm `score` (0 đến 5) theo 2 trục `edu` (chiều sâu tư tưởng/quan sát đời sống) và `voice` (nghệ thuật hành văn thuần Việt, tiết chế, giàu hình ảnh):
- 0: Rác SEO, quảng cáo, công văn hành chính, văn dịch máy/convert Hán-Việt ("hắn đem", "liền là", "cư nhiên"), AI slop ("không chỉ... mà còn...", giảng đạo lý sáo rỗng).
- 1: Tin tức báo mạng khô cứng, tường thuật vắn tắt, danh sách liệt kê không có hồn văn.
- 2: Văn bản thông tin/Wikipedia/hướng dẫn rõ ràng, sạch sẽ nhưng giọng trung tính, chưa có chất văn chương.
- 3: Bài viết có giọng điệu tự nhiên, quan sát đời sống tinh tế, lập luận hoặc kể chuyện có duyên.
- 4: Tản văn, phóng sự, phê bình văn học, tiểu luận hoặc truyện ngắn xuất sắc; ngôn ngữ giàu hình ảnh, nhịp câu tinh tế, biết tiết chế.
- 5: Tinh hoa văn chương hoặc tư tưởng nhân sinh cực sâu sắc, câu chữ sắc lạnh mà cảm động, thuần Việt tuyệt đối, 0 khuôn sáo.

CHỈ trả về đúng 1 dòng JSON hợp lệ:
{"edu": 4, "voice": 5, "score": 4, "cat": "literary"}"""

LITERARY_FEW_SHOT = [
    {
        "role": "user",
        "content": "Chấm chất văn đoạn sau:\nHắn vừa đi vừa chửi. Bao giờ cũng thế, cứ rượu xong là hắn chửi. Bắt đầu hắn chửi trời. Có hề gì? Trời có của riêng nhà nào? Rồi hắn chửi đời. Thế cũng chẳng sao: đời là tất cả nhưng chẳng là ai.",
    },
    {"role": "assistant", "content": '{"edu": 5, "voice": 5, "score": 5, "cat": "literary"}'},
    {
        "role": "user",
        "content": "Chấm chất văn đoạn sau:\nTại đây nhất khắc, hắn đem thanh kiếm giơ lên, khóe miệng hơi nhếch lên cười lạnh một tiếng. Một màn này khiến mọi người cư nhiên ngẩn ngơ không khỏi thầm nghĩ.",
    },
    {"role": "assistant", "content": '{"edu": 0, "voice": 0, "score": 0, "cat": "convert"}'},
    {
        "role": "user",
        "content": "Chấm chất văn đoạn sau:\nỦy ban nhân dân tỉnh ban hành kế hoạch triển khai thực hiện công tác cải cách hành chính năm 2024 trên địa bàn toàn tỉnh theo Nghị định hướng dẫn.",
    },
    {"role": "assistant", "content": '{"edu": 0, "voice": 0, "score": 0, "cat": "admin"}'},
]

LITERARY_FAST_SYSTEM_PROMPT = """Bạn là biên tập viên văn chương tiếng Việt lão luyện (chuẩn Nam Cao, Thạch Lam, Vũ Trọng Phụng).
Chấm điểm chất văn đoạn sau theo 3 số nguyên 0..5 cách nhau bởi dấu cách: `<edu> <voice> <score>`
(0=rác/SEO/convert/AI slop, 1=tin khô, 2=Wiki trung tính, 3=tự nhiên có duyên, 4=tản văn/truyện xuất sắc, 5=tinh hoa văn chương).
CHỈ in đúng 3 chữ số, ví dụ: 4 5 4"""

LITERARY_FAST_FEW_SHOT = [
    {"role": "user", "content": "Hắn vừa đi vừa chửi. Bao giờ cũng thế, cứ rượu xong là hắn chửi. Bắt đầu hắn chửi trời. Có hề gì? Trời có của riêng nhà nào?"},
    {"role": "assistant", "content": "5 5 5"},
    {"role": "user", "content": "Tại đây nhất khắc, hắn đem thanh kiếm giơ lên, cười lạnh một tiếng khiến mọi người cư nhiên ngẩn ngơ."},
    {"role": "assistant", "content": "0 0 0"},
    {"role": "user", "content": "Ủy ban nhân dân tỉnh ban hành kế hoạch cải cách hành chính năm 2024 theo Nghị định hướng dẫn."},
    {"role": "assistant", "content": "0 0 0"},
]


def parse_compact_grade(raw_text: str) -> dict[str, Any] | None:
    """Parse 3-token compact grade 'edu voice score' (or fallback JSON/single digit) for 3x faster Qwen4 grading."""
    s = (raw_text or "").strip()
    if not s:
        return None
    if "{" in s:
        return parse_grader_json(s)
    nums = [int(x) for x in re.findall(r"\b([0-5])\b", s)]
    if len(nums) >= 3:
        return {"edu": nums[0], "voice": nums[1], "score": nums[2], "cat": "fast"}
    if len(nums) == 2:
        return {"edu": nums[0], "voice": nums[1], "score": round((nums[0] + nums[1]) / 2), "cat": "fast"}
    if len(nums) == 1:
        return {"edu": nums[0], "voice": nums[0], "score": nums[0], "cat": "fast"}
    return None


# 12-doc anchor set spanning authentic VN classics (5) down to convert/SEO/slop (0)
LITERARY_CALIB_ANCHORS: list[dict[str, Any]] = [
    {"id": "lit_namcao_1", "gold_score": 5, "text": "Hắn vừa đi vừa chửi. Bao giờ cũng thế, cứ rượu xong là hắn chửi. Bắt đầu hắn chửi trời. Có hề gì? Trời có của riêng nhà nào? Rồi hắn chửi đời. Thế cũng chẳng sao: đời là tất cả nhưng chẳng là ai."},
    {"id": "lit_thachlam_1", "gold_score": 5, "text": "Nhưng mọi người biết bác Lê quí con lắm. Tuy bác hết sức công bằng, người ta cũng thấy bác yêu thằng Hy hơn cả. Nó là con thứ chín, ốm yếu, xanh xao nhất trong nhà. Rồi bác lại ôm con ngồi lặng yên một lát, như để nhớ lại chuyện gì đã lâu lắm."},
    {"id": "lit_namcao_2", "gold_score": 5, "text": "Chao ôi! Đối với những người ở quanh ta, nếu ta không cố tìm mà hiểu họ, thì ta chỉ thấy họ gàn dở, ngu ngốc, bần tiện, xấu xa, bỉ ổi... toàn những cớ để cho ta tàn nhẫn; không bao giờ ta thấy họ là những người đáng thương."},
    {"id": "lit_vtp_1", "gold_score": 5, "text": "Xuân Tóc Đỏ đứng trên bậc thềm nhìn xuống đám đông nhốn nháo, thấy thiên hạ đổ xô đi nghe một câu chuyện nhảm mà mình vừa bịa ra chỉ để cho qua bữa."},
    {"id": "lit_essay_4", "gold_score": 4, "text": "Buổi sáng mùa đông ở phố cũ thường bắt đầu bằng tiếng rao khàn đục vọng qua ngõ nhỏ. Người bán xôi không vội, khách mua cũng chẳng giục, hơi nóng từ chõ nếp bốc lên làm mờ cả mặt kính cửa hiệu bên đường."},
    {"id": "lit_good_3", "gold_score": 3, "text": "Người mới tập viết thường hay tham chữ đẹp, cứ sợ câu ngắn quá thì mỏng ý. Thật ra một chi tiết đúng chỗ có sức nặng hơn cả đoạn dài toàn tính từ kêu vang."},
    {"id": "lit_wiki_2", "gold_score": 2, "text": "Sông Hồng là con sông lớn chảy qua miền Bắc Việt Nam, bắt nguồn từ tỉnh Vân Nam của Trung Quốc và đổ ra vịnh Bắc Bộ qua nhiều cửa sông chính."},
    {"id": "lit_news_1", "gold_score": 1, "text": "Chiều nay giá vàng trong nước đồng loạt tăng nhẹ 200 nghìn đồng mỗi lượng so với phiên giao dịch sáng cùng ngày tại các hệ thống kinh doanh lớn."},
    {"id": "lit_slop_0", "gold_score": 0, "text": "Câu chuyện này không chỉ là hành trình vượt khó mà còn là minh chứng sâu sắc cho những giá trị nhân văn cao đẹp. Từ đó ta rút ra bài học quý giá cho cuộc sống hôm nay."},
    {"id": "lit_convert_0", "gold_score": 0, "text": "Hắn đem trường kiếm rút ra, trong mắt lóe lên một tia hàn quang, cười lạnh một tiếng rồi đạp không bay đi, khiến mọi người cư nhiên kinh hãi."},
    {"id": "lit_seo_0", "gold_score": 0, "text": "Dịch vụ sửa máy lạnh tại nhà giá rẻ uy tín hàng đầu. Gọi ngay hotline 0909xxxxxx để nhận ưu đãi giảm giá 40% trong tháng này!"},
    {"id": "lit_admin_0", "gold_score": 0, "text": "Căn cứ Luật Tổ chức chính quyền địa phương; Xét đề nghị của Giám đốc Sở Tài chính tại Tờ trình số 12; Quyết định ban hành định mức chi tiêu nội bộ."},
]

# Verified Public-Domain World Classics on Project Gutenberg (>50 yrs post-mortem under VN IP Law Art. 27)
GUTENBERG_WORKS: tuple[dict[str, Any], ...] = (
    {
        "id": "chekhov_lady_dog",
        "author": "Anton Chekhov",
        "source_lang": "Tiếng Anh (dịch từ tiếng Nga nguyên tác)",
        "title": "The Lady with the Dog and Other Stories",
        "url": "https://www.gutenberg.org/cache/epub/13415/pg13415.txt",
        "max_passages": 120,
    },
    {
        "id": "dostoevsky_underground",
        "author": "Fyodor Dostoevsky",
        "source_lang": "Tiếng Anh (dịch từ tiếng Nga nguyên tác)",
        "title": "Notes from the Underground",
        "url": "https://www.gutenberg.org/cache/epub/600/pg600.txt",
        "max_passages": 100,
    },
    {
        "id": "maupassant_stories",
        "author": "Guy de Maupassant",
        "source_lang": "Tiếng Anh (dịch từ tiếng Pháp nguyên tác)",
        "title": "Original Short Stories",
        "url": "https://www.gutenberg.org/cache/epub/3090/pg3090.txt",
        "max_passages": 120,
    },
    {
        "id": "soseki_botchan",
        "author": "Natsume Sōseki",
        "source_lang": "Tiếng Anh (dịch từ tiếng Nhật nguyên tác)",
        "title": "Botchan (Cậu ấm)",
        "url": "https://www.gutenberg.org/cache/epub/8868/pg8868.txt",
        "max_passages": 100,
    },
    {
        "id": "ohenry_four_million",
        "author": "O. Henry",
        "source_lang": "Tiếng Anh",
        "title": "The Four Million",
        "url": "https://www.gutenberg.org/cache/epub/2776/pg2776.txt",
        "max_passages": 80,
    },
)


def strip_gutenberg_boilerplate(raw_text: str) -> str:
    s = raw_text.replace("\r\n", "\n")
    m_start = re.search(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", s, re.I)
    if m_start:
        s = s[m_start.end() :]
    m_end = re.search(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK", s, re.I)
    if m_end:
        s = s[: m_end.start()]
    return s.strip()


def split_literary_passages(body: str, min_chars: int = 900, max_chars: int = 1800, limit: int = 100) -> list[str]:
    """Group paragraphs cleanly into self-contained narrative passages."""
    paras = [re.sub(r"\s+", " ", p.strip()) for p in re.split(r"\n\s*\n", body) if len(p.strip()) >= 60]
    # Skip front-matter / TOC / translator preface / Distributed Proofreaders credit lines
    paras = [
        p for p in paras
        if not re.match(r"^(?:CHAPTER|PART|CONTENTS|PREFACE|INTRODUCTION|TRANSLATOR|NOTE|PRODUCED BY|E-TEXT PREPARED)\b", p, re.I)
        and not re.search(r"pgdp\.net|distributed\s+proofreaders|internet\s+archive|project\s+gutenberg", p, re.I)
    ]
    passages: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for p in paras:
        if cur and cur_len + len(p) + 2 > max_chars:
            joined = "\n\n".join(cur)
            if len(joined) >= min_chars:
                passages.append(joined)
                if len(passages) >= limit:
                    break
            cur = [p]
            cur_len = len(p)
        else:
            cur.append(p)
            cur_len += len(p) + 2
    if cur and len(passages) < limit:
        joined = "\n\n".join(cur)
        if len(joined) >= min_chars:
            passages.append(joined)
    return passages


def run_factory(args: argparse.Namespace) -> None:
    from datasets import load_dataset
    from vllm import LLM, SamplingParams

    out_dir = pathlib.Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rclone_bin = shutil.which("rclone") or "rclone"

    print(f"[lit-g4] Loading Qwen4 model={args.model} (single load for Phase 1 + Phase 2, use_mtp={args.use_mtp})...", flush=True)
    from meiiie.build_qwen4_dual_gold_blackwell import build_turbo_vllm
    llm, active_profile = build_turbo_vllm(
        args.model,
        gpu_util=args.gpu_util,
        max_model_len=args.max_model_len,
        kv_cache_dtype=args.kv_cache_dtype,
        max_num_batched_tokens=32768,
        max_num_seqs=256,
        use_mtp=bool(args.use_mtp),
    )
    print(f"[lit-g4] Active vLLM profile={active_profile}", flush=True)
    tok = llm.get_tokenizer()

    def _chat(messages: list[dict[str, str]]) -> str:
        for kw in ({"enable_thinking": False}, {}):
            try:
                return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **kw)
            except TypeError:
                continue
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    # =========================================================================
    # PHASE 1: LITERARY DEPTH & HUMAN SOUL GRADER + CPU CLASSIFIER
    # =========================================================================
    if args.target_grade_docs > 0:
        fast_mode = bool(args.fast_grade)
        grade_sampling = SamplingParams(temperature=0.0, max_tokens=6 if fast_mode else 48)
        sys_p = LITERARY_FAST_SYSTEM_PROMPT if fast_mode else LITERARY_SYSTEM_PROMPT
        shots = LITERARY_FAST_FEW_SHOT if fast_mode else LITERARY_FEW_SHOT

        def _lit_prompt(text: str) -> str:
            return _chat(
                [
                    {"role": "system", "content": sys_p},
                    *shots,
                    {"role": "user", "content": text[:1200] if fast_mode else f"Chấm chất văn đoạn sau:\n{text[:1500]}"},
                ]
            )

        def _parse(raw: str) -> dict[str, Any] | None:
            return parse_compact_grade(raw) if fast_mode else parse_grader_json(raw)

        calib_outs = llm.generate([_lit_prompt(a["text"]) for a in LITERARY_CALIB_ANCHORS], grade_sampling, use_tqdm=False)
        cy, py = [], []
        for a, o in zip(LITERARY_CALIB_ANCHORS, calib_outs):
            parsed = _parse(o.outputs[0].text if o.outputs else "") or {"score": 0}
            cy.append(float(a["gold_score"]))
            py.append(float(parsed["score"]))
        calib_m = compute_calibration_metrics(cy, py, keep_threshold=3.0)
        print(f"[lit-g4] LITERARY ANCHOR CALIBRATION (fast={fast_mode}): {json.dumps(calib_m)}", flush=True)

        # Pre-filter stream with vn_quality_clf_v2_qwen4.joblib so Qwen4 spends 100% GPU on clean prose!
        pre_scorer = load_vn_quality_scorer(args.pre_clf) if args.pre_clf and pathlib.Path(args.pre_clf).exists() else None
        print(f"[lit-g4] Pre-filter scorer loaded: {pre_scorer is not None} ({args.pre_clf})", flush=True)

        fw2 = iter(load_dataset("HuggingFaceFW/fineweb-2", name="vie_Latn", split="train", streaming=True))
        fpdf = iter(load_dataset("HuggingFaceFW/finepdfs", name="vie_Latn", split="train", streaming=True))
        for _ in range(args.skip_fw2):
            next(fw2, None)
        for _ in range(args.skip_fpdf):
            next(fpdf, None)

        def _next_clean_batch(batch_size: int) -> list[tuple[str, str]]:
            raw_candidates: list[tuple[str, str]] = []
            while len(raw_candidates) < batch_size * 3:
                src = "finepdfs" if (len(raw_candidates) % 2 == 0) else "fineweb2"
                row = next(fpdf if src == "finepdfs" else fw2, None)
                if row is None:
                    break
                txt = row.get("text") or ""
                cleaned = clean_vietnamese_document(txt)
                if cleaned and len(cleaned) >= 500:
                    raw_candidates.append((src, cleaned))
            if not raw_candidates:
                return []
            if pre_scorer is not None:
                sc, _ = pre_scorer([t for _, t in raw_candidates])
                kept = [pair for pair, s in zip(raw_candidates, sc) if float(s) >= args.pre_min_score]
                if len(kept) >= batch_size:
                    return kept[:batch_size]
                return kept
            return raw_candidates[:batch_size]

        # Background Producer Thread keeps GPU saturated with zero CPU/network stalls between batches!
        batch_q: queue.Queue[list[tuple[str, str]] | None] = queue.Queue(maxsize=3)
        stop_prod = threading.Event()

        def _producer() -> None:
            produced = 0
            try:
                while not stop_prod.is_set() and produced < args.target_grade_docs + args.grade_batch_size:
                    b = _next_clean_batch(args.grade_batch_size)
                    if not b:
                        break
                    produced += len(b)
                    batch_q.put(b)
            finally:
                batch_q.put(None)

        prod_thread = threading.Thread(target=_producer, daemon=True)
        prod_thread.start()

        graded_texts: list[str] = []
        graded_scores: list[float] = []
        hist = {i: 0 for i in range(6)}
        gold_web_path = out_dir / "vn_literary_gold_web_v1.jsonl"
        labels_path = out_dir / "vn_literary_labels_v1.jsonl"
        gold_kept = 0
        t0 = time.perf_counter()

        with gold_web_path.open("w", encoding="utf-8") as fg, labels_path.open("w", encoding="utf-8") as fl:
            while len(graded_texts) < args.target_grade_docs:
                batch = batch_q.get()
                if batch is None:
                    break
                prompts = [_lit_prompt(t) for _, t in batch]
                outs = llm.generate(prompts, grade_sampling, use_tqdm=False)
                for (src, txt), o in zip(batch, outs):
                    parsed = _parse(o.outputs[0].text if o.outputs else "")
                    if parsed is None:
                        continue
                    sc = int(parsed["score"])
                    hist[sc] += 1
                    graded_texts.append(txt[:1600])
                    graded_scores.append(float(sc))
                    fl.write(json.dumps({"source": src, "score": sc, "edu": parsed["edu"], "voice": parsed["voice"], "cat": parsed["cat"], "text": txt[:2000]}, ensure_ascii=False) + "\n")
                    if sc >= 4:
                        gold_kept += 1
                        fg.write(json.dumps({"source": src, "score": sc, "edu": parsed["edu"], "voice": parsed["voice"], "text": txt}, ensure_ascii=False) + "\n")
                if len(graded_texts) % 1000 < args.grade_batch_size or len(graded_texts) <= args.grade_batch_size:
                    dt = max(time.perf_counter() - t0, 1.0)
                    print(
                        f"[lit-g4] graded={len(graded_texts)}/{args.target_grade_docs} | "
                        f"{len(graded_texts)/dt:.1f} docs/s | gold>=4={gold_kept} | hist={hist}",
                        flush=True,
                    )
        stop_prod.set()

        clf_path = out_dir / "vn_literary_depth_clf_v1_qwen4.joblib"
        clf_report = train_lightweight_cpu_classifier(
            texts=graded_texts,
            scores=graded_scores,
            gold_docs=LITERARY_CALIB_ANCHORS,
            out_model_path=clf_path,
            keep_threshold=3.0,
        )
        clf_report["literary_gold_docs_ge4"] = gold_kept
        clf_report["grade_hist"] = hist
        clf_report["qwen4_anchor_calib"] = calib_m
        report_path = out_dir / "literary_clf_report_v1.json"
        report_path.write_text(json.dumps(clf_report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[lit-g4] PHASE 1 COMPLETE: {json.dumps(clf_report)}", flush=True)

        if args.drive_remote_dir:
            _upload_to_drive(clf_path, args.drive_remote_dir, rclone_bin, args.rclone_conf, compress=False)
            _upload_to_drive(report_path, args.drive_remote_dir, rclone_bin, args.rclone_conf, compress=False)
            _upload_to_drive(gold_web_path, args.drive_remote_dir, rclone_bin, args.rclone_conf, compress=True)
            _upload_to_drive(labels_path, args.drive_remote_dir, rclone_bin, args.rclone_conf, compress=True)

    # =========================================================================
    # PHASE 2: WORLD PUBLIC-DOMAIN LITERATURE TRANSCREATION ('THUẦN VIỆT & HỒN VIỆT')
    # =========================================================================
    if args.run_transcreation:
        trans_sampling = SamplingParams(temperature=0.35, top_p=0.9, max_tokens=1100)
        trans_out = out_dir / "world_classics_transcreated_v1.jsonl"
        audit_out = out_dir / "world_classics_purity_audit_v1.json"
        stats = {"attempted": 0, "passed_pass1": 0, "passed_retry": 0, "rejected": 0, "by_author": {}}

        with trans_out.open("w", encoding="utf-8") as fout:
            for work in GUTENBERG_WORKS:
                print(f"[lit-g4] Fetching PD classic: {work['author']} - {work['title']}...", flush=True)
                try:
                    req = urllib.request.Request(work["url"], headers={"User-Agent": "MeiiieLiteraryResearch/1.0"})
                    raw = urllib.request.urlopen(req, timeout=30).read().decode("utf-8", errors="replace")
                except Exception as exc:
                    print(f"[lit-g4] WARN failed to fetch {work['id']}: {exc}", flush=True)
                    continue
                body = strip_gutenberg_boilerplate(raw)
                passages = split_literary_passages(body, limit=min(work["max_passages"], args.max_passages_per_work))
                print(f"[lit-g4] {work['id']}: extracted {len(passages)} narrative passages", flush=True)
                if not passages:
                    continue

                sys_prompt = build_transcreation_system_prompt(work["source_lang"], work["author"])
                kept_for_author = 0
                # Feed full book passages into continuous batching (avoids 32-passage pipeline drains!)
                trans_bs = max(32, int(args.trans_batch_size))
                for start in range(0, len(passages), trans_bs):
                    chunk = passages[start : start + trans_bs]
                    prompts = [
                        _chat([
                            {"role": "system", "content": sys_prompt},
                            {"role": "user", "content": f"Chuyển ngữ đoạn văn sau sang tiếng Việt thuần chất và giàu hồn Việt:\n\n{p}"},
                        ])
                        for p in chunk
                    ]
                    outs = llm.generate(prompts, trans_sampling, use_tqdm=False)

                    retry_indices: list[int] = []
                    retry_prompts: list[str] = []
                    drafts: list[str] = []

                    for i, (src_p, o) in enumerate(zip(chunk, outs)):
                        stats["attempted"] += 1
                        vi = (o.outputs[0].text if o.outputs else "").strip()
                        drafts.append(vi)
                        rep = audit_vietnamese_literary_purity(vi)
                        if rep.passed and len(vi) >= 250:
                            stats["passed_pass1"] += 1
                            kept_for_author += 1
                            fout.write(json.dumps({
                                "work_id": work["id"],
                                "author": work["author"],
                                "title": work["title"],
                                "pass": 1,
                                "purity_score": rep.score,
                                "text": vi,
                            }, ensure_ascii=False) + "\n")
                        else:
                            bad_flags = list(rep.cn_convert_hits) + list(rep.en_calque_hits) + list(rep.ai_slop_hits) + list(rep.reasons)
                            retry_indices.append(i)
                            retry_prompts.append(
                                _chat([
                                    {"role": "system", "content": sys_prompt},
                                    {
                                        "role": "user",
                                        "content": (
                                            f"Bản dịch nháp dưới đây bị dính lỗi văn dịch/khuôn AI ({', '.join(bad_flags)}). "
                                            "Hãy biên tập lại toàn bộ sang tiếng Việt thuần chất, gãy gọn, tự nhiên như văn xuôi Việt Nam kinh điển, "
                                            "xóa sạch mọi từ convert, 'một cách + tính từ', 'không chỉ... mà còn...' và gạch ngang dài:\n\n"
                                            f"{vi[:2200]}"
                                        ),
                                    },
                                ])
                            )

                    if retry_prompts:
                        r_outs = llm.generate(retry_prompts, trans_sampling, use_tqdm=False)
                        for o2 in r_outs:
                            vi2 = (o2.outputs[0].text if o2.outputs else "").strip()
                            rep2 = audit_vietnamese_literary_purity(vi2)
                            if rep2.passed and len(vi2) >= 250:
                                stats["passed_retry"] += 1
                                kept_for_author += 1
                                fout.write(json.dumps({
                                    "work_id": work["id"],
                                    "author": work["author"],
                                    "title": work["title"],
                                    "pass": 2,
                                    "purity_score": rep2.score,
                                    "text": vi2,
                                }, ensure_ascii=False) + "\n")
                            else:
                                stats["rejected"] += 1

                stats["by_author"][work["author"]] = kept_for_author
                print(f"[lit-g4] {work['author']} DONE -> kept={kept_for_author}/{len(passages)} pure-VN passages", flush=True)

        audit_out.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[lit-g4] PHASE 2 COMPLETE: {json.dumps(stats, ensure_ascii=False)}", flush=True)
        if args.drive_remote_dir:
            _upload_to_drive(trans_out, args.drive_remote_dir, rclone_bin, args.rclone_conf, compress=True)
            _upload_to_drive(audit_out, args.drive_remote_dir, rclone_bin, args.rclone_conf, compress=False)


def main() -> None:
    ap = argparse.ArgumentParser(description="G4 Qwen4 Literary Gold-Panner + World Classics Transcreation Factory")
    ap.add_argument("--model", default="Qwen/Qwen4-35B-A3B-FP8")
    ap.add_argument("--output-dir", default="/content/meiiie_g4_factory/literary_gold_v1")
    ap.add_argument("--pre-clf", default="/content/meiiie_g4_factory/vn_quality_clf_v2/vn_quality_clf_v2_qwen4.joblib")
    ap.add_argument("--pre-min-score", type=float, default=1.8)
    ap.add_argument("--target-grade-docs", type=int, default=35000)
    ap.add_argument("--grade-batch-size", type=int, default=512)
    ap.add_argument("--fast-grade", action="store_true", help="Use compact 3-token 'edu voice score' output (~3x faster)")
    ap.add_argument("--kv-cache-dtype", default="nvfp4", help="Set 'nvfp4' or 'fp8' on Blackwell sm_120")
    ap.add_argument("--use-mtp", action="store_true", help="Enable Qwen4 native 3-token MTP speculative decoding for fast transcreation")
    ap.add_argument("--trans-batch-size", type=int, default=128)
    ap.add_argument("--skip-fw2", type=int, default=450000)
    ap.add_argument("--skip-fpdf", type=int, default=60000)
    ap.add_argument("--run-transcreation", action="store_true")
    ap.add_argument("--max-passages-per-work", type=int, default=100)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--gpu-util", type=float, default=0.90)
    ap.add_argument("--drive-remote-dir", default="meiiie_gdrive:Meiiie_Data_Vault/literary_gold/vn_literary_gold_v1")
    ap.add_argument("--rclone-conf", default="/root/.config/rclone/rclone.conf")
    args = ap.parse_args()
    run_factory(args)


if __name__ == "__main__":
    main()
