"""3-Tier Vietnamese Quality Grader & Lightweight CPU Classifier (FineWeb-Edu / DCLM style, 0% AI text in Meiiie!).

Architecture:
- Tier 1 (Gold Calibration): Antigravity + Project Owner hand-graded real Vietnamese docs
  (`assets/vn_gold_quality_calib_v1.jsonl`, 60 real docs across FineWeb-2, FinePDFs, Wikipedia-vi).
- Tier 2 (Bulk Grading on G4 96GB): `vLLM + Qwen2.5-14B-Instruct` BF16 runs in prefill-heavy JSON-score-only
  mode (`max_tokens=32`, temperature=0.0). It NEVER writes a single word into Meiiie's training corpus!
  First verifies Spearman correlation + MAE + hard-trash leak rate against Tier 1 Gold Calibration;
  only if calibrated, grades 100,000 real Vietnamese web/PDF docs (~10-15 min on G4) and pushes chunks
  to 30TB Google Drive (`Meiiie_Data_Vault/quality_classifier/vn_edu_wit_v1/`).
- Tier 3 (0-GPU CPU Classifier): Trains a fast `word(1,2) + char_wb(3,5)` TF-IDF + Ridge/Logistic classifier
  (`vn_quality_clf_v1.joblib`) on the 100k graded real Vietnamese docs, verifies it directly against the
  held-out Tier 1 Gold Calibration set, benchmarks CPU docs/sec, and pushes model + report to 30TB Drive.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import re
import shutil
import subprocess
import sys
import time
from typing import Any

import numpy as np

from meiiie.stream_pack_vn_corpus import clean_vietnamese_document

SCORE_RE = re.compile(r'"score"\s*:\s*([0-5])')
EDU_RE = re.compile(r'"edu"\s*:\s*([0-5])')
VOICE_RE = re.compile(r'"voice"\s*:\s*([0-5])')
CAT_RE = re.compile(r'"cat"\s*:\s*"([a-z_]+)"')

SYSTEM_GRADER_PROMPT = """Bạn là giám khảo lọc dữ liệu huấn luyện mô hình ngôn ngữ tiếng Việt chất lượng cao (chuẩn FineWeb-Edu).
Chỉ đánh giá văn bản nguồn do con người viết, KHÔNG viết lại nội dung.

Tiêu chí chấm 2 trục (0 đến 5) và điểm tổng hợp `score` (0 đến 5):
- `edu` (0..5): Chiều sâu tri thức, giải thích nguyên nhân - cơ chế rõ ràng, lập luận mạch lạc, giá trị học hỏi thật.
- `voice` (0..5): Tiếng Việt tự nhiên, đời thường, trong sáng, sắc sảo hoặc có duyên ngầm (tránh văn dịch máy, truyện convert Hán-Việt, văn công văn khô cứng).

Quy tắc loại cứng (`score = 0`):
- Bài SEO quảng cáo sản phẩm/dịch vụ (thay pin, thẩm mỹ viện, khách sạn, bán hàng, MOD APK, "liên hệ ngay").
- Cờ bạc, cá độ, sàn BO/crypto lừa đảo, nội dung khiêu dâm 18+.
- Dịch máy lủng củng hoặc truyện convert Hán-Việt ("Edit:", "Vương gia", "dân nữ", câu vô nghĩa).
- Lỗi bảng mã VNI/mojibake (ví dụ: "Ñöùc Chuùa", "THÖÔNG") hoặc trang khóa bản quyền/footer rỗng.
- Văn bản hành chính toàn biểu mẫu, thông báo nghỉ lễ, quyết định toàn "Căn cứ Luật / Nghị định...".

Thang điểm `score`:
- 0: Rác loại cứng (các mục trên).
- 1: Rất kém (tin showbiz nhảm, hướng dẫn đăng ký mã PIN, thư cảm ơn xã giao, đề OCR vỡ công thức/dính chữ nặng).
- 2: Trung bình thấp (tin thời sự ngắn khô, đoạn tin ghép rời rạc không liền mạch, danh sách liệt kê sự kiện).
- 3: Hữu ích (hướng dẫn kỹ thuật rõ ràng, bài phân tích thông tin tốt, hoặc bài diễn đàn tiếng Việt tự nhiên có duyên đời thường).
- 4: Chất lượng cao (giải thích nhân quả, khoa học, y khoa, lịch sử, ngữ văn giàu hình ảnh, lập luận rõ).
- 5: Xuất sắc / Kim cương (tri thức sâu chuẩn mực có dẫn chứng hoặc văn hóa/văn học/ngôn ngữ Việt Nam tinh tế, tự nhiên, có duyên).

CHỈ trả về đúng 1 dòng JSON hợp lệ theo mẫu (không giải thích thêm):
{"edu": 4, "voice": 4, "score": 4, "cat": "good"}"""

FEW_SHOT_MESSAGES = [
    {
        "role": "user",
        "content": "Đánh giá văn bản sau:\nThay màn hình điện thoại giá rẻ lấy ngay tại cửa hàng ABC. Liên hệ hotline 0909xxx để nhận ưu đãi giảm 30% hôm nay!",
    },
    {"role": "assistant", "content": '{"edu": 0, "voice": 1, "score": 0, "cat": "ad_seo"}'},
    {
        "role": "user",
        "content": "Đánh giá văn bản sau:\nỦY BAN NHÂN DÂN TỈNH X. QUYẾT ĐỊNH. Căn cứ Luật Tổ chức chính quyền địa phương ngày 19/6/2015; Căn cứ Nghị định số 163/2016/NĐ-CP; Điều 1. Ban hành kèm theo Quyết định này mức thu phí...",
    },
    {"role": "assistant", "content": '{"edu": 0, "voice": 0, "score": 0, "cat": "admin"}'},
    {
        "role": "user",
        "content": "Đánh giá văn bản sau:\nVì sao bầu trời có màu xanh vào ban ngày nhưng lại chuyển đỏ lúc hoàng hôn? Hiện tượng tán xạ Rayleigh khiến ánh sáng bước sóng ngắn (xanh lam) bị các phân tử khí quyển tán xạ mạnh hơn nhiều so với ánh sáng đỏ. Khi mặt trời lặn, tia sáng đi qua lớp khí quyển dày hơn nên phần lớn tia xanh đã tán xạ hết trước khi tới mắt ta, chỉ còn lại sắc cam và đỏ.",
    },
    {"role": "assistant", "content": '{"edu": 5, "voice": 4, "score": 5, "cat": "good"}'},
]


def parse_grader_json(raw_text: str) -> dict[str, Any] | None:
    """Strictly parse grader JSON output with regex fallback for minor formatting glitches."""
    s = (raw_text or "").strip()
    start = s.find("{")
    end = s.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(s[start : end + 1])
            sc = int(obj.get("score"))
            edu = int(obj.get("edu", sc))
            voice = int(obj.get("voice", sc))
            cat = str(obj.get("cat", "other")).strip().lower()[:24]
            if 0 <= sc <= 5 and 0 <= edu <= 5 and 0 <= voice <= 5:
                return {"edu": edu, "voice": voice, "score": sc, "cat": cat}
        except Exception:
            pass
    m_sc = SCORE_RE.search(s)
    if not m_sc:
        return None
    sc = int(m_sc.group(1))
    m_ed = EDU_RE.search(s)
    m_vo = VOICE_RE.search(s)
    m_ca = CAT_RE.search(s)
    return {
        "edu": int(m_ed.group(1)) if m_ed else sc,
        "voice": int(m_vo.group(1)) if m_vo else sc,
        "score": sc,
        "cat": m_ca.group(1) if m_ca else "other",
    }


def _average_ranks(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    sorted_x = x[order]
    n = len(x)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sorted_x[j + 1] == sorted_x[i]:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_r
        i = j + 1
    return ranks


def compute_calibration_metrics(gold_scores: list[float], pred_scores: list[float], keep_threshold: float = 2.5) -> dict[str, float]:
    """Compute Spearman rank correlation, MAE, binary keep F1, and hard-trash (gold==0) leak rate."""
    g = np.asarray(gold_scores, dtype=np.float64)
    p = np.asarray(pred_scores, dtype=np.float64)
    if len(g) < 3:
        return {"n": float(len(g)), "spearman": 0.0, "mae": 9.9, "keep_precision": 0.0, "keep_recall": 0.0, "keep_f1": 0.0, "trash_leak_rate": 1.0}

    rg = _average_ranks(g)
    rp = _average_ranks(p)
    rg -= rg.mean()
    rp -= rp.mean()
    denom = float(np.sqrt((rg * rg).sum() * (rp * rp).sum()))
    spearman = float((rg * rp).sum() / denom) if denom > 1e-12 else 0.0
    mae = float(np.mean(np.abs(g - p)))

    g_keep = g >= 3.0
    p_keep = p >= keep_threshold
    tp = int(np.sum(g_keep & p_keep))
    fp = int(np.sum((~g_keep) & p_keep))
    fn = int(np.sum(g_keep & (~p_keep)))
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    trash_mask = g <= 0.0
    trash_total = int(np.sum(trash_mask))
    trash_leaked = int(np.sum(trash_mask & p_keep))
    trash_leak_rate = trash_leaked / max(trash_total, 1)

    return {
        "n": float(len(g)),
        "spearman": round(spearman, 4),
        "mae": round(mae, 4),
        "keep_precision": round(prec, 4),
        "keep_recall": round(rec, 4),
        "keep_f1": round(f1, 4),
        "trash_leak_rate": round(trash_leak_rate, 4),
        "trash_leaked": float(trash_leaked),
        "trash_total": float(trash_total),
    }


def _upload_to_drive(local_file: pathlib.Path, remote_dir: str, rclone_bin: str, rclone_conf: str, compress: bool = True) -> None:
    if not remote_dir:
        return
    to_push = local_file
    if compress and local_file.suffix == ".jsonl" and shutil.which("zstd"):
        zst = local_file.with_suffix(".jsonl.zst")
        res = subprocess.run(["zstd", "-q", "-f", "-3", str(local_file), "-o", str(zst)], capture_output=True)
        if res.returncode == 0 and zst.exists():
            to_push = zst
    cmd = [rclone_bin, "--config", rclone_conf, "copy", "--drive-chunk-size", "64M", str(to_push), remote_dir]
    # Non-blocking background upload so Google Drive rate-limit backoff NEVER stalls the 96GB GPU!
    subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    print(f"[vn-clf-rclone] Queued async upload {to_push.name} ({to_push.stat().st_size/1e6:.2f} MB) -> {remote_dir}", flush=True)


def train_lightweight_cpu_classifier(
    texts: list[str],
    scores: list[float],
    gold_docs: list[dict[str, Any]],
    out_model_path: pathlib.Path,
    keep_threshold: float = 2.5,
) -> dict[str, Any]:
    """Train a fast pure-CPU TF-IDF (word + char_wb) + Ridge/Logistic quality scorer and evaluate on Gold Calibration."""
    try:
        import joblib
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression, Ridge
        from sklearn.pipeline import FeatureUnion
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "scikit-learn", "joblib"], check=True)
        import joblib
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression, Ridge
        from sklearn.pipeline import FeatureUnion

    t0 = time.perf_counter()
    vec = FeatureUnion(
        [
            ("word", TfidfVectorizer(ngram_range=(1, 2), max_features=80_000, sublinear_tf=True, min_df=2, dtype=np.float32)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=80_000, sublinear_tf=True, min_df=3, dtype=np.float32)),
        ]
    )
    X = vec.fit_transform(texts)
    y = np.asarray(scores, dtype=np.float32)
    y_bin = (y >= float(keep_threshold)).astype(np.int32)

    reg = Ridge(alpha=3.0)
    reg.fit(X, y)

    clf = LogisticRegression(C=1.5, max_iter=300, class_weight="balanced")
    clf.fit(X, y_bin)

    bundle = {
        "format": "meiiie_vn_quality_clf_v2",
        "vectorizer": vec,
        "regressor": reg,
        "classifier": clf,
        "keep_threshold": float(keep_threshold),
        "train_docs": len(texts),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    out_model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out_model_path, compress=3)
    train_sec = time.perf_counter() - t0

    # Evaluate on held-out Antigravity Gold Calibration Set + benchmark real CPU speed!
    gold_texts = [d["text"][:1600] for d in gold_docs]
    gold_y = [float(d["gold_score"]) for d in gold_docs]
    t_inf0 = time.perf_counter()
    Xg = vec.transform(gold_texts)
    pred_reg = np.clip(reg.predict(Xg), 0.0, 5.0)
    pred_prob = clf.predict_proba(Xg)[:, 1]
    t_inf = max(time.perf_counter() - t_inf0, 1e-6)

    # Benchmark throughput on 1,000 docs (repeating sample cleanly to measure vectorized speed)
    bench_texts = (texts[:1000] if len(texts) >= 1000 else (texts * (1000 // max(len(texts), 1) + 1))[:1000])
    tb0 = time.perf_counter()
    Xb = vec.transform(bench_texts)
    _ = reg.predict(Xb)
    tb = max(time.perf_counter() - tb0, 1e-6)
    cpu_docs_per_sec = len(bench_texts) / tb

    metrics_reg = compute_calibration_metrics(gold_y, pred_reg.tolist(), keep_threshold=max(1.5, float(keep_threshold) - 0.25))
    metrics_prob = compute_calibration_metrics(gold_y, (pred_prob * 5.0).tolist(), keep_threshold=2.5)
    return {
        "model_path": str(out_model_path),
        "model_size_mb": round(out_model_path.stat().st_size / 1e6, 2),
        "train_docs": len(texts),
        "train_sec": round(train_sec, 2),
        "cpu_docs_per_sec": round(cpu_docs_per_sec, 1),
        "gold_eval_ridge": metrics_reg,
        "gold_eval_logreg": metrics_prob,
        "gold_sample_sec": round(t_inf, 4),
    }


def load_vn_quality_scorer(model_path: str | pathlib.Path):
    """Load trained pure-CPU VN quality scorer returning batch (scores_0_5, keep_probs_0_1)."""
    import joblib

    bundle = joblib.load(str(model_path))
    vec = bundle["vectorizer"]
    reg = bundle["regressor"]
    clf = bundle["classifier"]

    def score_batch(texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        X = vec.transform([t[:1600] for t in texts])
        sc = np.clip(reg.predict(X), 0.0, 5.0)
        pr = clf.predict_proba(X)[:, 1]
        return sc, pr

    return score_batch


def run_g4_3tier_pipeline(args: argparse.Namespace) -> None:
    from datasets import load_dataset

    try:
        from vllm import LLM, SamplingParams
    except ImportError:
        print("[vn-clf-g4] vllm not found; installing vllm via pip...", flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm"], check=True)
        from vllm import LLM, SamplingParams

    out_dir = pathlib.Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gold_path = pathlib.Path(args.gold_calib)
    if not gold_path.exists():
        raise FileNotFoundError(f"Missing Antigravity Gold Calibration file: {gold_path}")
    gold_docs = [json.loads(line) for line in gold_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    print(f"[vn-clf-g4] Loaded {len(gold_docs)} Antigravity hand-graded Gold Calibration docs.", flush=True)

    print(f"[vn-clf-g4] Loading vLLM model={args.model} (util={args.gpu_util}, trust_remote={args.trust_remote_code})...", flush=True)
    llm_kwargs: dict[str, Any] = {
        "model": args.model,
        "gpu_memory_utilization": args.gpu_util,
        "max_model_len": args.max_model_len,
        "enable_prefix_caching": True,
        "trust_remote_code": args.trust_remote_code,
    }
    if "fp8" not in args.model.lower():
        llm_kwargs["dtype"] = "bfloat16"
    if "qwen4" in args.model.lower() or "qwen3.8" in args.model.lower() or "qwen3.5" in args.model.lower():
        llm_kwargs["limit_mm_per_prompt"] = {"image": 0, "video": 0}
    llm = LLM(**llm_kwargs)
    tok = llm.get_tokenizer()
    sampling = SamplingParams(temperature=0.0, max_tokens=48)

    def _build_prompt(doc_text: str) -> str:
        messages = [
            {"role": "system", "content": SYSTEM_GRADER_PROMPT},
            *FEW_SHOT_MESSAGES,
            {"role": "user", "content": f"Đánh giá văn bản sau:\n{doc_text[:1500]}"},
        ]
        for kw in ({"enable_thinking": False}, {}):
            try:
                return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **kw)
            except TypeError:
                continue
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    # ── TIER 1 <-> TIER 2 CALIBRATION CHECK ON ANTIGRAVITY GOLD SET ──
    print(f"[vn-clf-g4] Running Tier-2 Qwen2.5 calibration check against {len(gold_docs)} Gold docs...", flush=True)
    gold_prompts = [_build_prompt(d["text"]) for d in gold_docs]
    gold_outs = llm.generate(gold_prompts, sampling, use_tqdm=False)
    gold_y: list[float] = []
    qwen_y: list[float] = []
    calib_rows: list[dict[str, Any]] = []
    parse_fail = 0
    for d, out_obj in zip(gold_docs, gold_outs):
        raw = out_obj.outputs[0].text.strip() if out_obj.outputs else ""
        parsed = parse_grader_json(raw)
        if parsed is None:
            parse_fail += 1
            parsed = {"edu": 0, "voice": 0, "score": 0, "cat": "parse_fail"}
        gold_y.append(float(d["gold_score"]))
        qwen_y.append(float(parsed["score"]))
        calib_rows.append(
            {
                "id": d["id"],
                "source": d["source"],
                "gold_score": d["gold_score"],
                "qwen_score": parsed["score"],
                "qwen_edu": parsed["edu"],
                "qwen_voice": parsed["voice"],
                "gold_cat": d["gold_cat"],
                "qwen_cat": parsed["cat"],
                "diff": parsed["score"] - d["gold_score"],
                "preview": d["text"][:180],
            }
        )

    calib_metrics = compute_calibration_metrics(gold_y, qwen_y, keep_threshold=args.keep_threshold)
    calib_report = {
        "model": args.model,
        "gold_calib_file": str(gold_path.name),
        "parse_fail": parse_fail,
        "metrics": calib_metrics,
        "per_doc": calib_rows,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    calib_report_path = out_dir / "gold_calibration_report.json"
    calib_report_path.write_text(json.dumps(calib_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[vn-clf-g4] GOLD CALIBRATION METRICS: {json.dumps(calib_metrics)}", flush=True)
    _upload_to_drive(calib_report_path, args.drive_remote_dir, args.rclone_bin, args.rclone_conf, compress=False)

    if calib_metrics["spearman"] < args.min_spearman:
        raise RuntimeError(
            f"Qwen2.5 failed Gold Calibration gate! spearman={calib_metrics['spearman']} < {args.min_spearman}. "
            f"Check {calib_report_path} before burning GPU on 100k docs."
        )

    # ── TIER 2: BULK GRADE 100,000 REAL VIETNAMESE DOCS (0 AI TEXT WRITTEN!) ──
    print(f"[vn-clf-g4] Calibration PASSED (spearman={calib_metrics['spearman']})! Grading {args.target_docs} real VN docs...", flush=True)
    streams = {
        "fineweb2": iter(load_dataset("HuggingFaceFW/fineweb-2", name="vie_Latn", split="train", streaming=True)),
        "finepdfs": iter(load_dataset("HuggingFaceFW/finepdfs", name="vie_Latn", split="train", streaming=True)),
        "wikipedia_vi": iter(load_dataset("wikimedia/wikipedia", "20231101.vi", split="train", streaming=True)),
    }
    # Skip calibration & prior-run offsets cleanly (0 overlap with Gold Calibration or v1!)
    for k, skip_n in [("fineweb2", args.skip_fw2), ("finepdfs", args.skip_fpdf), ("wikipedia_vi", args.skip_wiki)]:
        for _ in range(skip_n):
            try:
                next(streams[k])
            except StopIteration:
                break

    schedule = ["fineweb2"] * 14 + ["finepdfs"] * 5 + ["wikipedia_vi"] * 1  # 70% FW2, 25% FinePDFs, 5% Wiki
    t0 = time.perf_counter()
    graded_total = 0
    parse_fail_bulk = 0
    score_hist: dict[int, int] = {i: 0 for i in range(6)}
    audit_by_score: dict[int, list[dict[str, Any]]] = {i: [] for i in range(6)}
    train_texts: list[str] = []
    train_scores: list[float] = []

    chunk_rows: list[dict[str, Any]] = []
    chunk_idx = 0
    batch_prompts: list[str] = []
    batch_meta: list[tuple[str, str]] = []  # (source, clean_excerpt)

    def _flush_batch() -> None:
        nonlocal graded_total, parse_fail_bulk, chunk_idx
        if not batch_prompts:
            return
        outs = llm.generate(batch_prompts, sampling, use_tqdm=False)
        for (src_k, txt), out_obj in zip(batch_meta, outs):
            raw = out_obj.outputs[0].text.strip() if out_obj.outputs else ""
            parsed = parse_grader_json(raw)
            if parsed is None:
                parse_fail_bulk += 1
                continue
            sc = int(parsed["score"])
            score_hist[sc] += 1
            graded_total += 1
            train_texts.append(txt[:1600])
            train_scores.append(float(sc))
            rec = {
                "source": src_k,
                "score": sc,
                "edu": int(parsed["edu"]),
                "voice": int(parsed["voice"]),
                "cat": parsed["cat"],
                "text": txt[:1600],
            }
            chunk_rows.append(rec)
            if len(audit_by_score[sc]) < 10:
                audit_by_score[sc].append({**rec, "text": txt[:320]})
        batch_prompts.clear()
        batch_meta.clear()

        if len(chunk_rows) >= args.chunk_size:
            chunk_idx += 1
            cf = out_dir / f"vn_graded_labels_chunk_{chunk_idx:04d}.jsonl"
            cf.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in chunk_rows) + "\n", encoding="utf-8")
            chunk_rows.clear()
            elapsed_m = (time.perf_counter() - t0) / 60.0
            rate_s = graded_total / max(time.perf_counter() - t0, 1e-3)
            print(
                f"[vn-clf-g4] chunk={chunk_idx} | graded={graded_total}/{args.target_docs} | {rate_s:.1f} docs/s | elapsed={elapsed_m:.1f}m | hist={score_hist}",
                flush=True,
            )
            _upload_to_drive(cf, args.drive_remote_dir, args.rclone_bin, args.rclone_conf, compress=True)
            if chunk_idx == 1:
                audit_p = out_dir / "sample_audit_qwen_grades.jsonl"
                flat = [r for sc_k in range(6) for r in audit_by_score[sc_k]]
                audit_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in flat) + "\n", encoding="utf-8")
                _upload_to_drive(audit_p, args.drive_remote_dir, args.rclone_bin, args.rclone_conf, compress=False)

    slot = 0
    exhausted: set[str] = set()
    while graded_total < args.target_docs and len(exhausted) < len(streams):
        src_k = schedule[slot % len(schedule)]
        slot += 1
        if src_k in exhausted:
            continue
        try:
            row = next(streams[src_k])
        except StopIteration:
            exhausted.add(src_k)
            continue
        raw_txt = str(row.get("text") or "").strip()
        if len(raw_txt) < 220:
            continue
        # Keep raw text minimally normalized (do NOT strip mojibake/spam so classifier learns to reject them!)
        clean_excerpt = clean_vietnamese_document(raw_txt)[:1600] if src_k == "wikipedia_vi" else raw_txt[:1600]
        batch_prompts.append(_build_prompt(clean_excerpt))
        batch_meta.append((src_k, clean_excerpt))
        if len(batch_prompts) >= args.batch_size:
            _flush_batch()

    _flush_batch()
    if chunk_rows:
        chunk_idx += 1
        cf = out_dir / f"vn_graded_labels_chunk_{chunk_idx:04d}.jsonl"
        cf.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in chunk_rows) + "\n", encoding="utf-8")
        _upload_to_drive(cf, args.drive_remote_dir, args.rclone_bin, args.rclone_conf, compress=True)

    # Free vLLM GPU memory cleanly before CPU classifier training
    del llm

    # ── TIER 3: TRAIN LIGHTWEIGHT 0-GPU CPU QUALITY CLASSIFIER ──
    print(f"[vn-clf-g4] Training Tier-3 CPU Quality Classifier on {len(train_texts)} graded real VN docs...", flush=True)
    clf_path = out_dir / args.model_out_name
    clf_report = train_lightweight_cpu_classifier(
        train_texts, train_scores, gold_docs, clf_path, keep_threshold=args.keep_threshold
    )
    full_report = {
        "graded_docs": graded_total,
        "parse_fail_bulk": parse_fail_bulk,
        "score_histogram": score_hist,
        "tier2_gold_calibration": calib_metrics,
        "tier3_cpu_classifier": clf_report,
        "elapsed_min": round((time.perf_counter() - t0) / 60.0, 2),
        "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    rep_path = out_dir / "classifier_eval_report.json"
    rep_path.write_text(json.dumps(full_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[vn-clf-g4] TIER-3 COMPLETE: {json.dumps(clf_report)}", flush=True)
    _upload_to_drive(clf_path, args.drive_remote_dir, args.rclone_bin, args.rclone_conf, compress=False)
    _upload_to_drive(rep_path, args.drive_remote_dir, args.rclone_bin, args.rclone_conf, compress=False)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Meiiie 3-Tier VN Quality Grader & Pure-CPU Classifier (G4 96GB)")
    p.add_argument("--model", default="Qwen/Qwen2.5-14B-Instruct")
    p.add_argument("--gold-calib", default="/content/meiiie_g4_factory/code/assets/vn_gold_quality_calib_v1.jsonl")
    p.add_argument("--output-dir", default="/content/meiiie_g4_factory/vn_quality_clf_v1")
    p.add_argument("--target-docs", type=int, default=100_000)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--chunk-size", type=int, default=10_000)
    p.add_argument("--max-model-len", type=int, default=3072)
    p.add_argument("--gpu-util", type=float, default=0.82)
    p.add_argument("--min-spearman", type=float, default=0.60)
    p.add_argument("--keep-threshold", type=float, default=2.0)
    p.add_argument("--trust-remote-code", action="store_true")
    p.add_argument("--model-out-name", default="vn_quality_clf_v2_qwen4.joblib")
    p.add_argument("--skip-fw2", type=int, default=200_000)
    p.add_argument("--skip-fpdf", type=int, default=30_000)
    p.add_argument("--skip-wiki", type=int, default=2_000)
    p.add_argument("--drive-remote-dir", default="meiiie_gdrive:Meiiie_Data_Vault/quality_classifier/vn_edu_wit_qwen4_v2")
    p.add_argument("--rclone-bin", default="rclone")
    p.add_argument("--rclone-conf", default="/root/.config/rclone/rclone.conf")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    run_g4_3tier_pipeline(parse_args(argv))


if __name__ == "__main__":
    main()
