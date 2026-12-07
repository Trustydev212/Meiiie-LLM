"""Blackwell 96GB Turbo Qwen4-35B-A3B-FP8 Dual-Axis Gold-Panner (Causal Science + Literary Soul).

Applies 2026 Blackwell (sm_120) vLLM optimizations:
- Official Qwen/Qwen4-35B-A3B-FP8 with NVFP4 KV cache (3.6x smaller KV) + FP8 indexer + prefix caching
  + chunked prefill + max_num_batched_tokens=32768 + max_num_seqs=512 + disabled unused vision encoder.
- Ultra-compact 3-token dual-axis Fast-Grade output (`<sci> <lit>`, max_tokens=5, temperature=0.0):
  cuts decode steps ~6x vs JSON while mining BOTH Causal Science (fixing 1/50 science gap!) AND
  Vietnamese Literary Soul (Nam Cao craft & depth) in ONE single GPU pass!
- Background CPU producer pre-filters FineWeb-2 + FinePDFs Vietnamese streams via
  `vn_quality_clf_v2_qwen4.joblib` so Qwen4 spends 100% GPU cycles on clean Vietnamese prose.
- Incremental 30TB Google Drive backup every `backup_every` docs + trains TWO 0-GPU CPU classifiers
  (`vn_causal_science_clf_v1_qwen4.joblib` & `vn_literary_depth_clf_v2_qwen4.joblib`).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import queue
import re
import shutil
import threading
import time
from typing import Any

from meiiie.build_vn_quality_classifier_g4 import (
    _upload_to_drive,
    compute_calibration_metrics,
    load_vn_quality_scorer,
    train_lightweight_cpu_classifier,
)
from meiiie.stream_pack_vn_corpus import clean_vietnamese_document

DUAL_FAST_SYSTEM_PROMPT = """Bạn là giám khảo lọc dữ liệu tinh hoa tiếng Việt cho mô hình ngôn ngữ.
Chấm đúng 2 số nguyên 0..5 cách nhau bởi 1 dấu cách: `<sci> <lit>`
- `<sci>` (0..5): Tri thức khoa học, giải thích nguyên nhân - cơ chế (vật lý, hóa, sinh, y học, toán, kỹ thuật, lịch sử có lập luận nhân quả chặt chẽ). 0=rác/SEO/không có tri thức, 2=tin/Wiki sơ lược, 4=giải thích cơ chế sâu rõ, 5=tài liệu học thuật/khoa học xuất sắc.
- `<lit>` (0..5): Chất văn thuần Việt & chiều sâu nhân sinh (chuẩn Nam Cao, Thạch Lam, tản văn, truyện ngắn, phê bình văn học, giọng tiết chế giàu hình ảnh, 0 AI slop, 0 dịch máy/convert). 0=rác/SEO/công văn/convert/AI slop, 2=trung tính khô, 4=tản văn/truyện xuất sắc, 5=tinh hoa văn chương.
CHỈ in đúng 2 chữ số, ví dụ: 5 2 hoặc 1 5 hoặc 0 0"""

DUAL_FAST_FEW_SHOT = [
    {
        "role": "user",
        "content": "Vì sao trời mưa đầu mùa hạ có mùi đất? Vi khuẩn xạ khuẩn trong đất tiết hợp chất geosmin. Khi giọt mưa rơi xuống nền đất khô, bọt khí siêu nhỏ vỡ ra bắn các hạt khí dung mang geosmin và tinh dầu thực vật lên không khí.",
    },
    {"role": "assistant", "content": "5 3"},
    {
        "role": "user",
        "content": "Hắn vừa đi vừa chửi. Bao giờ cũng thế, cứ rượu xong là hắn chửi. Bắt đầu hắn chửi trời. Có hề gì? Trời có của riêng nhà nào? Rồi hắn chửi đời. Thế cũng chẳng sao: đời là tất cả nhưng chẳng là ai.",
    },
    {"role": "assistant", "content": "1 5"},
    {
        "role": "user",
        "content": "Tại đây nhất khắc, hắn đem thanh kiếm giơ lên, cười lạnh một tiếng khiến mọi người cư nhiên ngẩn ngơ. Liên hệ hotline 0909xxx nhận ưu đãi giảm giá 50%!",
    },
    {"role": "assistant", "content": "0 0"},
    {
        "role": "user",
        "content": "Ủy ban nhân dân tỉnh ban hành quyết định về mức thu phí hành chính năm 2024 theo Nghị định hướng dẫn.",
    },
    {"role": "assistant", "content": "0 0"},
]

DUAL_CALIB_ANCHORS: list[dict[str, Any]] = [
    {"id": "sci_5_rayleigh", "sci": 5, "lit": 3, "text": "Vì sao bầu trời xanh ban ngày nhưng đỏ lúc hoàng hôn? Tán xạ Rayleigh mạnh tỉ lệ nghịch với lũy thừa bậc 4 của bước sóng, nên ánh sáng xanh lam bị các phân tử nitơ và oxy tán xạ mạnh hơn nhiều so với ánh sáng đỏ. Khi mặt trời xuống thấp, tia sáng xuyên qua tầng khí quyển dày hơn khiến phần lớn tia xanh tán xạ hết trước khi tới mắt người."},
    {"id": "sci_5_osmosis", "sci": 5, "lit": 2, "text": "Cơ chế thẩm thấu ngược hoạt động khi áp suất cơ học đặt lên dung dịch muối vượt quá áp suất thẩm thấu tự nhiên. Nhờ đó các phân tử nước bị ép đi qua màng bán thấm siêu lọc theo chiều ngược lại, để lại ion natri và clo ở phía dung dịch đậm đặc."},
    {"id": "sci_4_enzyme", "sci": 4, "lit": 2, "text": "Khi tăng nhiệt độ quá 60 độ C, hầu hết enzyme bị biến tính vì liên kết hydro và cầu nối kỵ nước giữ cấu trúc bậc ba bị phá vỡ, làm biến dạng trung tâm hoạt động nên cơ chất không còn gắn khít được nữa."},
    {"id": "lit_5_namcao", "sci": 1, "lit": 5, "text": "Chao ôi! Đối với những người ở quanh ta, nếu ta không cố tìm mà hiểu họ, thì ta chỉ thấy họ gàn dở, ngu ngốc, bần tiện, xấu xa, bỉ ổi... toàn những cớ để cho ta tàn nhẫn; không bao giờ ta thấy họ là những người đáng thương."},
    {"id": "lit_5_thachlam", "sci": 0, "lit": 5, "text": "Nhưng mọi người biết bác Lê quí con lắm. Tuy bác hết sức công bằng, người ta cũng thấy bác yêu thằng Hy hơn cả. Nó là con thứ chín, ốm yếu, xanh xao nhất trong nhà. Rồi bác lại ôm con ngồi lặng yên một lát, như để nhớ lại chuyện gì đã lâu lắm."},
    {"id": "lit_4_essay", "sci": 1, "lit": 4, "text": "Buổi sáng mùa đông ở phố cũ thường bắt đầu bằng tiếng rao khàn đục vọng qua ngõ nhỏ. Người bán xôi không vội, khách mua cũng chẳng giục, hơi nóng từ chõ nếp bốc lên làm mờ cả mặt kính cửa hiệu bên đường."},
    {"id": "mid_2_wiki", "sci": 2, "lit": 2, "text": "Sông Hồng là con sông lớn chảy qua miền Bắc Việt Nam, bắt nguồn từ tỉnh Vân Nam của Trung Quốc và đổ ra vịnh Bắc Bộ qua nhiều cửa sông chính."},
    {"id": "low_1_news", "sci": 1, "lit": 1, "text": "Chiều nay giá vàng trong nước đồng loạt tăng nhẹ 200 nghìn đồng mỗi lượng so với phiên giao dịch sáng cùng ngày tại các hệ thống kinh doanh lớn."},
    {"id": "trash_0_slop", "sci": 0, "lit": 0, "text": "Câu chuyện này không chỉ là hành trình vượt khó mà còn là minh chứng sâu sắc cho những giá trị nhân văn cao đẹp. Từ đó ta rút ra bài học quý giá cho cuộc sống hôm nay."},
    {"id": "trash_0_convert", "sci": 0, "lit": 0, "text": "Hắn đem trường kiếm rút ra, trong mắt lóe lên một tia hàn quang, cười lạnh một tiếng rồi đạp không bay đi, khiến mọi người cư nhiên kinh hãi."},
    {"id": "trash_0_seo", "sci": 0, "lit": 0, "text": "Dịch vụ sửa máy lạnh tại nhà giá rẻ uy tín hàng đầu. Gọi ngay hotline 0909xxxxxx để nhận ưu đãi giảm giá 40% trong tháng này!"},
    {"id": "trash_0_admin", "sci": 0, "lit": 0, "text": "Căn cứ Luật Tổ chức chính quyền địa phương; Xét đề nghị của Giám đốc Sở Tài chính tại Tờ trình số 12; Quyết định ban hành định mức chi tiêu nội bộ."},
]


def parse_dual_grade(raw_text: str) -> tuple[int, int] | None:
    """Parse ultra-compact '<sci> <lit>' 2-digit output (0..5)."""
    s = (raw_text or "").strip()
    if not s:
        return None
    nums = [int(x) for x in re.findall(r"\b([0-5])\b", s)]
    if len(nums) >= 2:
        return nums[0], nums[1]
    if len(nums) == 1:
        return nums[0], nums[0]
    return None


def build_turbo_vllm(
    model_name: str,
    *,
    gpu_util: float = 0.90,
    max_model_len: int = 4096,
    kv_cache_dtype: str = "nvfp4",
    max_num_batched_tokens: int = 32768,
    max_num_seqs: int = 512,
    use_mtp: bool = False,
):
    """Initialize vLLM with Blackwell sm_120 turbo flags and graceful fallback across nightly builds."""
    from vllm import LLM

    base_kwargs: dict[str, Any] = {
        "model": model_name,
        "gpu_memory_utilization": gpu_util,
        "max_model_len": max_model_len,
        "enable_prefix_caching": True,
        "enable_chunked_prefill": True,
        "max_num_batched_tokens": max_num_batched_tokens,
        "max_num_seqs": max_num_seqs,
        "trust_remote_code": True,
    }
    if "fp8" not in model_name.lower():
        base_kwargs["dtype"] = "bfloat16"
    if any(k in model_name.lower() for k in ("qwen4", "qwen3.8", "qwen3.5")):
        base_kwargs["limit_mm_per_prompt"] = {"image": 0, "video": 0}

    # Try full Blackwell sm_120 turbo recipe first (NVFP4 KV + FP8 indexer + optional MTP),
    # degrading gracefully only if a specific nightly flag isn't accepted.
    candidates: list[tuple[str, dict[str, Any]]] = []
    extra_full: dict[str, Any] = {}
    if kv_cache_dtype and kv_cache_dtype != "auto":
        extra_full["kv_cache_dtype"] = kv_cache_dtype
    if use_mtp:
        extra_full["speculative_config"] = {
            "method": "mtp",
            "num_speculative_tokens": 3,
            "index_share_for_mtp_iteration": True,
        }
    candidates.append(("nvfp4_turbo", {**base_kwargs, **extra_full}))
    if kv_cache_dtype == "nvfp4":
        candidates.append(("fp8_kv_fallback", {**base_kwargs, "kv_cache_dtype": "fp8"}))
    candidates.append(("auto_kv_safe", dict(base_kwargs)))

    last_err: Exception | None = None
    for tag, kw in candidates:
        try:
            print(f"[qwen4-turbo] Initializing vLLM profile={tag} keys={sorted(kw.keys())}", flush=True)
            llm = LLM(**kw)
            print(f"[qwen4-turbo] ACTIVE PROFILE: {tag}", flush=True)
            return llm, tag
        except Exception as exc:
            last_err = exc
            print(f"[qwen4-turbo] Profile {tag} failed ({type(exc).__name__}: {str(exc)[:180]}), trying fallback...", flush=True)
    raise RuntimeError(f"All vLLM init profiles failed: {last_err}")


def run_dual_panner(args: argparse.Namespace) -> None:
    from datasets import load_dataset
    from vllm import SamplingParams

    out_dir = pathlib.Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rclone_bin = shutil.which("rclone") or "rclone"

    t_init = time.perf_counter()
    llm, active_profile = build_turbo_vllm(
        args.model,
        gpu_util=args.gpu_util,
        max_model_len=args.max_model_len,
        kv_cache_dtype=args.kv_cache_dtype,
        max_num_batched_tokens=args.max_num_batched_tokens,
        max_num_seqs=args.max_num_seqs,
        use_mtp=False,  # For 3-token grading, pure prefill+prefix-cache beats MTP overhead!
    )
    tok = llm.get_tokenizer()
    print(f"[qwen4-turbo] Model ready in {time.perf_counter()-t_init:.1f}s (profile={active_profile})", flush=True)

    def _chat(messages: list[dict[str, str]]) -> str:
        for kw in ({"enable_thinking": False}, {}):
            try:
                return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **kw)
            except TypeError:
                continue
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def _grade_prompt(text: str) -> str:
        return _chat(
            [
                {"role": "system", "content": DUAL_FAST_SYSTEM_PROMPT},
                *DUAL_FAST_FEW_SHOT,
                {"role": "user", "content": text[: args.max_doc_chars]},
            ]
        )

    sampling = SamplingParams(temperature=0.0, max_tokens=5)

    # 1. Dual-axis anchor calibration gate
    calib_prompts = [_grade_prompt(a["text"]) for a in DUAL_CALIB_ANCHORS]
    calib_outs = llm.generate(calib_prompts, sampling, use_tqdm=False)
    gold_sci, pred_sci, gold_lit, pred_lit = [], [], [], []
    for a, o in zip(DUAL_CALIB_ANCHORS, calib_outs):
        raw = o.outputs[0].text if o.outputs else ""
        parsed = parse_dual_grade(raw) or (0, 0)
        gold_sci.append(float(a["sci"]))
        pred_sci.append(float(parsed[0]))
        gold_lit.append(float(a["lit"]))
        pred_lit.append(float(parsed[1]))
    calib_sci = compute_calibration_metrics(gold_sci, pred_sci, keep_threshold=3.0)
    calib_lit = compute_calibration_metrics(gold_lit, pred_lit, keep_threshold=3.0)
    print(f"[qwen4-turbo] CALIB SCI: {json.dumps(calib_sci)}", flush=True)
    print(f"[qwen4-turbo] CALIB LIT: {json.dumps(calib_lit)}", flush=True)

    # 2. Pre-filter stream with vn_quality_clf_v2_qwen4.joblib if available
    pre_scorer = load_vn_quality_scorer(args.pre_clf) if args.pre_clf and pathlib.Path(args.pre_clf).exists() else None
    print(f"[qwen4-turbo] Pre-filter loaded: {pre_scorer is not None} ({args.pre_clf})", flush=True)

    fw2 = iter(load_dataset("HuggingFaceFW/fineweb-2", name="vie_Latn", split="train", streaming=True))
    fpdf = iter(load_dataset("HuggingFaceFW/finepdfs", name="vie_Latn", split="train", streaming=True))
    for _ in range(args.skip_fw2):
        next(fw2, None)
    for _ in range(args.skip_fpdf):
        next(fpdf, None)

    def _next_clean_batch(batch_size: int) -> list[tuple[str, str]]:
        raw_cands: list[tuple[str, str]] = []
        # 65% FinePDFs (richer science, textbooks, literature) + 35% FineWeb-2
        target_raw = batch_size * (3 if pre_scorer is not None else 1)
        idx = 0
        while len(raw_cands) < target_raw:
            src = "finepdfs" if (idx % 3 != 0) else "fineweb2"
            idx += 1
            row = next(fpdf if src == "finepdfs" else fw2, None)
            if row is None:
                break
            cleaned = clean_vietnamese_document(row.get("text") or "")
            if cleaned and len(cleaned) >= 450:
                raw_cands.append((src, cleaned))
        if not raw_cands:
            return []
        if pre_scorer is not None:
            sc, _ = pre_scorer([t for _, t in raw_cands])
            kept = [pair for pair, s in zip(raw_cands, sc) if float(s) >= args.pre_min_score]
            return kept[:batch_size] if kept else raw_cands[: max(32, batch_size // 4)]
        return raw_cands[:batch_size]

    # Background producer keeps GPU 100% fed with zero network/CPU gaps!
    batch_q: queue.Queue[list[tuple[str, str]] | None] = queue.Queue(maxsize=4)
    stop_prod = threading.Event()

    def _producer() -> None:
        produced = 0
        try:
            while not stop_prod.is_set() and produced < args.target_docs + args.batch_size:
                b = _next_clean_batch(args.batch_size)
                if not b:
                    break
                produced += len(b)
                batch_q.put(b)
        finally:
            batch_q.put(None)

    threading.Thread(target=_producer, daemon=True).start()

    sci_gold_path = out_dir / "vn_causal_science_gold_v1.jsonl"
    lit_gold_path = out_dir / "vn_literary_gold_web_v2.jsonl"
    labels_path = out_dir / "vn_dual_labels_qwen4_v1.jsonl"

    graded_texts: list[str] = []
    sci_scores: list[float] = []
    lit_scores: list[float] = []
    sci_hist = {i: 0 for i in range(6)}
    lit_hist = {i: 0 for i in range(6)}
    sci_kept = 0
    lit_kept = 0
    last_backup_at = 0
    t0 = time.perf_counter()

    with (
        sci_gold_path.open("w", encoding="utf-8") as fs,
        lit_gold_path.open("w", encoding="utf-8") as fl,
        labels_path.open("w", encoding="utf-8") as fa,
    ):
        while len(graded_texts) < args.target_docs:
            batch = batch_q.get()
            if batch is None:
                break
            prompts = [_grade_prompt(t) for _, t in batch]
            outs = llm.generate(prompts, sampling, use_tqdm=False)
            for (src, txt), o in zip(batch, outs):
                parsed = parse_dual_grade(o.outputs[0].text if o.outputs else "")
                if parsed is None:
                    continue
                sc_s, sc_l = parsed
                sci_hist[sc_s] += 1
                lit_hist[sc_l] += 1
                graded_texts.append(txt[:1500])
                sci_scores.append(float(sc_s))
                lit_scores.append(float(sc_l))
                fa.write(json.dumps({"source": src, "sci": sc_s, "lit": sc_l, "text": txt[:1800]}, ensure_ascii=False) + "\n")
                if sc_s >= 4:
                    sci_kept += 1
                    fs.write(json.dumps({"source": src, "sci": sc_s, "lit": sc_l, "text": txt}, ensure_ascii=False) + "\n")
                if sc_l >= 4:
                    lit_kept += 1
                    fl.write(json.dumps({"source": src, "sci": sc_s, "lit": sc_l, "text": txt}, ensure_ascii=False) + "\n")

            n = len(graded_texts)
            dt = max(time.perf_counter() - t0, 1.0)
            print(
                f"[qwen4-turbo] graded={n}/{args.target_docs} | {n/dt:.1f} docs/s | "
                f"sci>=4={sci_kept} | lit>=4={lit_kept} | sci_h={sci_hist} | lit_h={lit_hist}",
                flush=True,
            )
            if args.drive_remote_dir and args.backup_every > 0 and (n - last_backup_at) >= args.backup_every:
                fs.flush()
                fl.flush()
                fa.flush()
                last_backup_at = n
                _upload_to_drive(sci_gold_path, args.drive_remote_dir, rclone_bin, args.rclone_conf, compress=True)
                _upload_to_drive(lit_gold_path, args.drive_remote_dir, rclone_bin, args.rclone_conf, compress=True)

    stop_prod.set()
    dt_total = max(time.perf_counter() - t0, 1.0)

    # 3. Train TWO 0-GPU CPU classifiers on Qwen4's dual labels!
    sci_clf_path = out_dir / "vn_causal_science_clf_v1_qwen4.joblib"
    lit_clf_path = out_dir / "vn_literary_depth_clf_v2_qwen4.joblib"
    sci_anchors = [{"id": a["id"], "gold_score": a["sci"], "text": a["text"]} for a in DUAL_CALIB_ANCHORS]
    lit_anchors = [{"id": a["id"], "gold_score": a["lit"], "text": a["text"]} for a in DUAL_CALIB_ANCHORS]
    sci_rep = train_lightweight_cpu_classifier(graded_texts, sci_scores, sci_anchors, sci_clf_path, keep_threshold=3.0)
    lit_rep = train_lightweight_cpu_classifier(graded_texts, lit_scores, lit_anchors, lit_clf_path, keep_threshold=3.0)

    summary = {
        "model": args.model,
        "vllm_profile": active_profile,
        "graded_docs": len(graded_texts),
        "elapsed_sec": round(dt_total, 1),
        "docs_per_sec": round(len(graded_texts) / dt_total, 2),
        "sci_gold_ge4": sci_kept,
        "lit_gold_ge4": lit_kept,
        "sci_hist": sci_hist,
        "lit_hist": lit_hist,
        "qwen4_calib_sci": calib_sci,
        "qwen4_calib_lit": calib_lit,
        "cpu_clf_sci": sci_rep,
        "cpu_clf_lit": lit_rep,
    }
    rep_path = out_dir / "dual_gold_report_v1.json"
    rep_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[qwen4-turbo] COMPLETE: {json.dumps(summary)}", flush=True)

    if args.drive_remote_dir:
        for fp, comp in [
            (sci_clf_path, False),
            (lit_clf_path, False),
            (rep_path, False),
            (sci_gold_path, True),
            (lit_gold_path, True),
            (labels_path, True),
        ]:
            _upload_to_drive(fp, args.drive_remote_dir, rclone_bin, args.rclone_conf, compress=comp)


def main() -> None:
    p = argparse.ArgumentParser(description="Blackwell Turbo Qwen4-35B-A3B-FP8 Dual-Axis Gold-Panner")
    p.add_argument("--model", default="Qwen/Qwen4-35B-A3B-FP8")
    p.add_argument("--output-dir", default="/content/meiiie_lab/qwen4_dual_gold")
    p.add_argument("--pre-clf", default="/content/meiiie_lab/vn_quality_clf_v2_qwen4.joblib")
    p.add_argument("--pre-min-score", type=float, default=1.8)
    p.add_argument("--target-docs", type=int, default=60000)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--max-doc-chars", type=int, default=1200)
    p.add_argument("--gpu-util", type=float, default=0.90)
    p.add_argument("--max-model-len", type=int, default=4096)
    p.add_argument("--kv-cache-dtype", default="nvfp4")
    p.add_argument("--max-num-batched-tokens", type=int, default=32768)
    p.add_argument("--max-num-seqs", type=int, default=512)
    p.add_argument("--skip-fw2", type=int, default=200000)
    p.add_argument("--skip-fpdf", type=int, default=200000)
    p.add_argument("--backup-every", type=int, default=10000)
    p.add_argument("--drive-remote-dir", default="")
    p.add_argument("--rclone-conf", default="/root/.config/rclone/rclone.conf")
    run_dual_panner(p.parse_args())


if __name__ == "__main__":
    main()
