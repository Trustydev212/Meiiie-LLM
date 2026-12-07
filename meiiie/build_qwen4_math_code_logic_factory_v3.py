"""Phase 3 Blackwell Qwen4-MTP Factory: Verified High-School Math + AST-Verified Python Code + Vietnamese Cultural Wit.

Closes the #1 remaining intelligence gap between `Meiiie-1B v4` and `Qwen3.5-4B` while sharpening
Meiiie's unmistakable Vietnamese cultural voice (Nam Cao / Vu Trong Phung understated wit):
  1. Stage 1 — High-School & Competition Math `<nghi>` (`meta-math/MetaMathQA`, MIT/open):
     Synthesizes crisp Vietnamese `<nghi>...</nghi>` reasoning traces and deterministically verifies
     exact numerical answer equality (`0%` math hallucination!).
  2. Stage 2 — Python Code & Algorithms Explained in Pure Vietnamese (`iamtarun/python_code_instructions_18k_alpaca`):
     Translates task + writes concise Vietnamese algorithmic intuition + clean Python solution,
     deterministically verified via Python `ast.parse()` (100% valid syntax!) + Vietnamese anti-slop linter.
  3. Stage 3 — Vietnamese Cultural Wit, Proverbs & Everyday Irony Dialogues:
     Generates sharp, understated, non-moralizing Vietnamese everyday wisdom & irony conversations
     anchored in authentic Vietnamese proverbs/idioms and life paradoxes, strictly gated by
     `audit_vietnamese_satire_and_stem(..., mode="satire")` (0% AI slop, 0% convert, 0% em-dash).
"""

from __future__ import annotations

import argparse
import ast
import json
import pathlib
import re
import shutil
import time
from typing import Any

from meiiie.build_satire_and_stem_transcreate_v2 import audit_vietnamese_satire_and_stem
from meiiie.build_vn_quality_classifier_g4 import _upload_to_drive
from meiiie.build_vn_stem_and_wit_megafactory import (
    _write_zst_jsonl,
    normalize_numeric_str,
    verify_gsm8k_vietnamese_trace,
)

_METAMATH_ANS_RE = re.compile(r"(?:The answer is:|####)\s*\$?([-+]?\d[\d,]*(?:\.\d+)?)\$?", re.IGNORECASE)
_CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n([\s\S]*?)```", re.IGNORECASE)
_TAG_DE_RE = re.compile(r"<de_bai>([\s\S]*?)</de_bai>", re.IGNORECASE)
_TAG_NGHI_RE = re.compile(r"<nghi>([\s\S]*?)</nghi>", re.IGNORECASE)
_TAG_TL_RE = re.compile(r"<tra_loi>([\s\S]*?)</tra_loi>", re.IGNORECASE)


def extract_metamath_numeric_gold(response_field: str) -> str | None:
    """Extract clean deterministic numeric ground truth from MetaMathQA response."""
    s = (response_field or "").strip()
    m = _METAMATH_ANS_RE.search(s)
    if not m:
        return None
    return normalize_numeric_str(m.group(1))


def verify_vietnamese_code_solution(raw_output: str) -> dict[str, Any] | None:
    """Deterministically verify Python AST syntax + clean Vietnamese explanation (0% slop, 0% syntax errors)."""
    text = (raw_output or "").strip()
    if not text or "\u2014" in text:
        return None
    m_q = _TAG_DE_RE.search(text)
    m_nghi = _TAG_NGHI_RE.search(text)
    m_tl = _TAG_TL_RE.search(text)
    if not (m_q and m_nghi and m_tl):
        return None
    q_vi = m_q.group(1).strip()
    nghi_vi = m_nghi.group(1).strip()
    tl_vi = m_tl.group(1).strip()
    if len(q_vi) < 25 or len(nghi_vi) < 35:
        return None
    m_code = _CODE_BLOCK_RE.search(tl_vi)
    if not m_code:
        return None
    code_src = m_code.group(1).strip()
    if len(code_src) < 15:
        return None
    # Deterministic Python 3 AST syntax verification (0% broken code!)
    try:
        ast.parse(code_src)
    except SyntaxError:
        return None
    # Strip code block before auditing Vietnamese prose purity
    prose_only = f"{q_vi}\n{nghi_vi}\n{_CODE_BLOCK_RE.sub(' ', tl_vi)}"
    lint = audit_vietnamese_satire_and_stem(prose_only, mode="stem")
    if not lint.passed:
        return None
    return {
        "question_vi": q_vi,
        "nghi_vi": nghi_vi,
        "answer_vi": tl_vi,
        "code_python": code_src,
        "lint_score": lint.score,
    }


def _math_system_prompt() -> str:
    return (
        "Bạn là giáo sư toán học người Việt giảng bài sắc sảo, ngắn gọn, lập luận chặt chẽ từng bước.\n"
        "Hãy dịch đề toán sang tiếng Việt tự nhiên, trình bày suy luận ngắn gọn rõ ràng trong `<nghi>...</nghi>`, "
        "viết kết luận gọn 1-2 câu trong `<tra_loi>...</tra_loi>` và CHỈ ghi con số đáp án trong `<dap_an>...</dap_an>`.\n\n"
        "QUY TẮC BẮT BUỘC:\n"
        "1. Đúng 4 thẻ: `<de_bai>...</de_bai>`, `<nghi>...</nghi>`, `<tra_loi>...</tra_loi>`, `<dap_an>số</dap_an>`.\n"
        "2. Giữ nguyên ký hiệu toán học/LaTeX. CẤM gạch ngang dài '—', CẤM AI slop ('không chỉ... mà còn...'), CẤM để sót tiếng Anh."
    )


def _code_system_prompt() -> str:
    return (
        "Bạn là kỹ sư phần mềm cao cấp người Việt giải thích thuật toán Python cực sáng rõ, thực dụng, không rườm rà.\n"
        "Hãy chuyển đề bài sang tiếng Việt tự nhiên trong `<de_bai>...</de_bai>`, phân tích ý tưởng thuật toán và độ phức tạp "
        "trong `<nghi>...</nghi>`, và viết lời giải kèm khối mã ```python ... ``` chạy đúng 100% trong `<tra_loi>...</tra_loi>`.\n\n"
        "QUY TẮC BẮT BUỘC:\n"
        "1. Đúng 3 thẻ `<de_bai>`, `<nghi>`, `<tra_loi>` (bên trong `<tra_loi>` bắt buộc có khối ```python ... ``` hợp lệ cú pháp Python 3).\n"
        "2. CẤM gạch ngang dài '—', CẤM văn sáo rỗng AI ('không chỉ... mà còn...', 'trong thế giới lập trình hiện đại')."
    )


# Curated Vietnamese everyday irony & cultural proverb seeds for dry-wit reasoning (Nam Cao / Vu Trong Phung spirit)
VN_CULTURAL_IRONY_SEEDS: tuple[str, ...] = (
    "Tục ngữ 'Lắm thầy nhiều ma' trong môi trường họp hành công sở hiện đại",
    "Tục ngữ 'Đứng núi này trông núi nọ' và tâm lý nhảy việc hay mua sắm của người trẻ",
    "Tục ngữ 'Tốt gỗ hơn tốt nước sơn' giữa thời đại ai cũng chụp ảnh chỉnh màu lên mạng",
    "Tục ngữ 'Điếc không sợ súng' khi người mới vào nghề hay phán như chuyên gia",
    "Tục ngữ 'Thùng rỗng kêu to' trong những buổi hội thảo đầy thuật ngữ tiếng Anh",
    "Tục ngữ 'Cái khó ló cái khôn' và ranh giới mong manh giữa thông minh với lươn lẹo",
    "Tục ngữ 'Ăn cây nào rào cây ấy' đặt cạnh bài toán trung thực trong công việc",
    "Tục ngữ 'Chưa đỗ ông nghè đã đe hàng tổng' trong đời sống mạng xã hội ngày nay",
    "Tục ngữ 'Mất bò mới lo làm chuồng' trong chuyện sao lưu dữ liệu và giữ sức khỏe",
    "Tục ngữ 'Há miệng chờ sung' giữa cơn sốt làm giàu nhanh và khóa học đổi đời",
    "Tục ngữ 'Nước đến chân mới nhảy' và nghệ thuật chạy deadline của sinh viên lẫn dân văn phòng",
    "Tục ngữ 'Khôn nhà dại chợ' trong cách người ta cư xử với người thân và người lạ",
    "Tục ngữ 'Chó chê mèo lắm lông' trong các cuộc tranh cãi đạo đức trên mạng",
    "Tục ngữ 'Có mới nới cũ' và nỗi buồn rất nhẹ của những món đồ bền bị bỏ xó",
    "Tục ngữ 'Đẽo cày giữa đường' khi làm sản phẩm mà ai góp ý cũng sửa theo",
    "Tục ngữ 'Vỏ quýt dày có móng tay nhọn' trong những màn đối đáp đời thường sắc sảo",
    "Tục ngữ 'Càng già càng cay' vs định kiến người trẻ không biết gì",
    "Tục ngữ 'Học ăn, học nói, học gói, học mở' nhìn từ góc độ giao tiếp tinh tế, không thảo mai",
    "Tục ngữ 'Trâu buộc ghét trâu ăn' và căn bệnh so bì lương bổng chốn công sở",
    "Tục ngữ 'Cơm áo không đùa với khách thơ' (tinh thần Nam Cao) trong đời sống người làm sáng tạo",
    "Nghịch lý 'bận rộn cả ngày nhưng tối về không nhớ mình làm được việc gì ra hồn'",
    "Nghịch lý người thích đi khuyên người khác sống tối giản nhưng tủ đồ chật cứng",
    "Nghịch lý đọc mười quyển sách dạy tập trung rồi vẫn mở điện thoại kiểm tra tin nhắn mỗi hai phút",
    "Nghịch lý quán phở ngon thường bà chủ hay cáu còn quán trang trí sang lại nhạt nước dùng",
    "Nghịch lý họp hai tiếng đồng hồ chỉ để chốt lịch cho cuộc họp tuần sau",
    "Nghịch lý người hay nói 'tôi nói thẳng đừng giận' thường chỉ thích nói chứ không chịu nghe thẳng",
    "Nghịch lý mua thẻ tập gym cả năm chỉ để đóng tiền mua sự yên tâm về mặt tinh thần",
    "Nghịch lý ở nhà thì chán, ra quán cà phê ngồi gọi ly nước đắt tiền xong lại cắm mặt vào màn hình",
    "Nghịch lý ai cũng kêu thích người thật thà nhưng nghe lời thật lại hay chạnh lòng",
    "Nghịch lý đi du lịch để nghỉ ngơi nhưng lịch trình dày đặc hơn cả đi làm, về tới nhà mệt lả",
)


def run_factory_v3(args: argparse.Namespace) -> None:
    from datasets import load_dataset
    from vllm import SamplingParams

    from meiiie.build_qwen4_dual_gold_blackwell import build_turbo_vllm
    from meiiie.build_qwen4_science_wit_factory_v2 import verify_satire_qa

    out_dir = pathlib.Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rclone_bin = shutil.which("rclone") or "rclone"

    print(f"[phase3-qwen4] Loading {args.model} (kv={args.kv_cache_dtype}, mtp=True, max_len={args.max_model_len})...", flush=True)
    llm, profile = build_turbo_vllm(
        args.model,
        gpu_util=args.gpu_util,
        max_model_len=args.max_model_len,
        kv_cache_dtype=args.kv_cache_dtype,
        max_num_batched_tokens=32768,
        max_num_seqs=256,
        use_mtp=True,
    )
    tok = llm.get_tokenizer()
    max_p_toks = max(1024, args.max_model_len - 1300)

    def _chat(messages: list[dict[str, str]]) -> str:
        for kw in ({"enable_thinking": False}, {}):
            try:
                return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **kw)
            except TypeError:
                continue
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    summary: dict[str, Any] = {"profile": profile, "stages": {}}

    # =========================================================================
    # STAGE 1: MetaMathQA Verified Vietnamese High-School Math `<nghi>` (rolling 4,000/shard)
    # =========================================================================
    if args.math_total > 0:
        t0 = time.perf_counter()
        ds_m = load_dataset("meta-math/MetaMathQA", split="train", streaming=True)
        sys_m = _math_system_prompt()
        buf_items: list[dict[str, Any]] = []
        buf_prompts: list[str] = []
        shard_idx = 0
        tot_req = 0
        tot_ver = 0
        seen_q: set[str] = set()

        def _flush_math(items_b: list[dict[str, Any]], ps_b: list[str], s_i: int) -> int:
            outs = llm.generate(ps_b, SamplingParams(temperature=0.1, top_p=0.90, max_tokens=896), use_tqdm=False)
            ver = []
            for it, o in zip(items_b, outs):
                res = verify_gsm8k_vietnamese_trace(o.outputs[0].text if o.outputs else "", it["gold_number"])
                if res is not None:
                    ver.append({"id": it["id"], "type": it["type"], "license": "MIT (MetaMathQA)", **res})
            sf = out_dir / f"vn_metamath_verified_nghi_shard_{s_i:04d}.jsonl.zst"
            _write_zst_jsonl(ver, sf)
            print(f"[phase3-qwen4][Math shard {s_i:04d}] verified={len(ver)}/{len(items_b)} ({len(ver)/max(len(items_b),1)*100:.1f}%)", flush=True)
            if args.drive_root:
                _upload_to_drive(sf, f"{args.drive_root}/rlvr_math_vi_v1", rclone_bin, args.rclone_conf, compress=False)
            return len(ver)

        for idx, row in enumerate(ds_m):
            q_en = (row.get("query") or "").strip()
            if not q_en or len(q_en) > 900 or q_en[:120] in seen_q:
                continue
            gold = extract_metamath_numeric_gold(row.get("response", ""))
            if gold is None:
                continue
            seen_q.add(q_en[:120])
            p_str = _chat([{"role": "system", "content": sys_m}, {"role": "user", "content": f"Bài toán:\n{q_en}"}])
            if len(tok.encode(p_str)) > max_p_toks:
                continue
            buf_items.append({"id": f"metamath_{idx:06d}", "type": str(row.get("type", "math")), "gold_number": gold})
            buf_prompts.append(p_str)
            tot_req += 1
            if len(buf_items) >= 4000:
                shard_idx += 1
                tot_ver += _flush_math(buf_items, buf_prompts, shard_idx)
                buf_items, buf_prompts = [], []
            if tot_req >= args.math_total:
                break
        if buf_items:
            shard_idx += 1
            tot_ver += _flush_math(buf_items, buf_prompts, shard_idx)
        summary["stages"]["metamath_verified_nghi"] = {
            "requested": tot_req,
            "verified": tot_ver,
            "verify_rate": round(tot_ver / max(tot_req, 1), 4),
            "elapsed_sec": round(time.perf_counter() - t0, 1),
        }

    # =========================================================================
    # STAGE 2: AST-Verified Python Code & Algorithms Explained in Vietnamese
    # =========================================================================
    if args.code_total > 0:
        t0 = time.perf_counter()
        ds_c = load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train")
        sys_c = _code_system_prompt()
        buf_c: list[dict[str, Any]] = []
        buf_cp: list[str] = []
        shard_idx = 0
        tot_req_c = 0
        tot_ver_c = 0

        def _flush_code(items_b: list[dict[str, Any]], ps_b: list[str], s_i: int) -> int:
            outs = llm.generate(ps_b, SamplingParams(temperature=0.15, top_p=0.90, max_tokens=1024), use_tqdm=False)
            ver = []
            for it, o in zip(items_b, outs):
                res = verify_vietnamese_code_solution(o.outputs[0].text if o.outputs else "")
                if res is not None:
                    ver.append({"id": it["id"], "license": "Apache-2.0 (PythonCode18k)", **res})
            sf = out_dir / f"vn_python_code_ast_verified_shard_{s_i:04d}.jsonl.zst"
            _write_zst_jsonl(ver, sf)
            print(f"[phase3-qwen4][Code shard {s_i:04d}] ast_verified={len(ver)}/{len(items_b)} ({len(ver)/max(len(items_b),1)*100:.1f}%)", flush=True)
            if args.drive_root:
                _upload_to_drive(sf, f"{args.drive_root}/rlvr_code_vi_v1", rclone_bin, args.rclone_conf, compress=False)
            return len(ver)

        for idx, row in enumerate(ds_c):
            if tot_req_c >= args.code_total:
                break
            inst = (row.get("instruction") or "").strip()
            inp = (row.get("input") or "").strip()
            ref_out = (row.get("output") or "").strip()
            if len(inst) < 25 or len(inst) > 700 or len(ref_out) < 25:
                continue
            u_msg = f"Yêu cầu lập trình:\n{inst}"
            if inp:
                u_msg += f"\nĐầu vào mẫu: {inp[:300]}"
            u_msg += f"\n\nTham khảo ý tưởng (tự viết lại sạch và chuẩn Python 3):\n{ref_out[:700]}"
            p_str = _chat([{"role": "system", "content": sys_c}, {"role": "user", "content": u_msg}])
            if len(tok.encode(p_str)) > max_p_toks:
                continue
            buf_c.append({"id": f"pycode_{idx:05d}"})
            buf_cp.append(p_str)
            tot_req_c += 1
            if len(buf_c) >= 4000:
                shard_idx += 1
                tot_ver_c += _flush_code(buf_c, buf_cp, shard_idx)
                buf_c, buf_cp = [], []
        if buf_c:
            shard_idx += 1
            tot_ver_c += _flush_code(buf_c, buf_cp, shard_idx)
        summary["stages"]["python_code_ast_verified"] = {
            "requested": tot_req_c,
            "verified": tot_ver_c,
            "verify_rate": round(tot_ver_c / max(tot_req_c, 1), 4),
            "elapsed_sec": round(time.perf_counter() - t0, 1),
        }

    # =========================================================================
    # STAGE 3: Vietnamese Cultural Dry-Wit & Satirical Everyday Dialogues (Anti-Slop!)
    # =========================================================================
    if args.wit_per_seed > 0:
        t0 = time.perf_counter()
        sys_wit = (
            "Bạn là người kể chuyện kiêm người đối thoại tiếng Việt cực kỳ thông minh, dí dỏm, "
            "châm biếm nhẹ nhàng mà sắc lạnh kiểu Nam Cao và Vũ Trọng Phụng.\n"
            "Hãy tạo 1 cặp hội thoại đời thường tiếng Việt theo chủ đề được giao:\n"
            "<hoi>Câu hỏi hoặc lời than thở rất đời của người Việt (1-2 câu tự nhiên)</hoi>\n"
            "<dap>Câu đáp lại thông minh, hóm hỉnh duyên ngầm, nhìn thấu nghịch lý con người trong 2-5 câu, "
            "biết dừng đúng lúc, tuyệt đối không lên lớp giảng đạo lý</dap>\n\n"
            "KỶ LUẬT CỨNG:\n"
            "1. CẤM gạch ngang dài '—', CẤM danh sách gạch đầu dòng, CẤM văn dịch Anh ('một cách + tính từ'), CẤM từ convert.\n"
            "2. CẤM AI slop ('không chỉ... mà còn...', 'rút ra bài học', 'giá trị nhân văn', 'trong thế giới hiện đại ngày nay')."
        )
        angles = [
            "góc nhìn dân công sở đi làm lâu năm tỉnh queo",
            "góc nhìn bạn thân ngồi quán trà đá vỉa hè châm chọc nhẹ mà thương",
            "góc nhìn người từng trải kiệm lời, một câu trúng tim đen",
            "góc nhìn tự trào hài hước không cay nghiệt",
            "góc nhìn đối chiếu tinh tế với chuyện đời xưa và nay",
            "góc nhìn thẳng thắn pha chút mỉa mai nhẹ kiểu Nam Cao",
            "góc nhìn thực dụng, bóc trần sự màu mè bằng ví dụ đời thường",
            "góc nhìn trầm lắng nhưng kết bằng một câu châm biếm cực duyên",
        ]
        prompts_w = []
        meta_w = []
        for seed in VN_CULTURAL_IRONY_SEEDS:
            for k in range(args.wit_per_seed):
                ang = angles[k % len(angles)]
                p_str = _chat([
                    {"role": "system", "content": sys_wit},
                    {"role": "user", "content": f"Chủ đề: {seed}.\nGóc tiếp cận #{k+1}: {ang}. Viết tình huống mới lạ, không lặp khuôn."},
                ])
                prompts_w.append(p_str)
                meta_w.append({"seed": seed, "angle": ang})
        outs_w = llm.generate(prompts_w, SamplingParams(temperature=0.75, top_p=0.92, max_tokens=420), use_tqdm=False)
        wit_rows = []
        for m_info, o in zip(meta_w, outs_w):
            parsed = verify_satire_qa(o.outputs[0].text if o.outputs else "")
            if parsed is not None:
                wit_rows.append({**m_info, **parsed})
        f_wit = out_dir / "vn_cultural_dry_wit_dialogues_v1.jsonl.zst"
        _write_zst_jsonl(wit_rows, f_wit)
        if args.drive_root:
            _upload_to_drive(f_wit, f"{args.drive_root}/sft_and_rlvr", rclone_bin, args.rclone_conf, compress=False)
        summary["stages"]["vn_cultural_dry_wit"] = {
            "total": len(prompts_w),
            "passed": len(wit_rows),
            "pass_rate": round(len(wit_rows) / max(len(prompts_w), 1), 4),
            "elapsed_sec": round(time.perf_counter() - t0, 1),
        }

    rep = out_dir / "phase3_math_code_wit_report.json"
    rep.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.drive_root:
        _upload_to_drive(rep, f"{args.drive_root}/rlvr_code_vi_v1", rclone_bin, args.rclone_conf, compress=False)
    print(f"[phase3-qwen4] ALL 3 STAGES COMPLETE: {json.dumps(summary, ensure_ascii=False)}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Phase 3 Qwen4-MTP Factory: Verified High-School Math + AST Python Code + VN Dry Wit")
    p.add_argument("--model", default="Qwen/Qwen4-35B-A3B-FP8")
    p.add_argument("--output-dir", default="/content/meiiie_lab/phase3_math_code_wit")
    p.add_argument("--gpu-util", type=float, default=0.90)
    p.add_argument("--max-model-len", type=int, default=6144)
    p.add_argument("--kv-cache-dtype", default="nvfp4")
    p.add_argument("--math-total", type=int, default=20000)
    p.add_argument("--code-total", type=int, default=16000)
    p.add_argument("--wit-per-seed", type=int, default=40)
    p.add_argument("--drive-root", default="meiiie_gdrive:Meiiie_Data_Vault")
    p.add_argument("--rclone-conf", default="/root/.config/rclone/rclone.conf")
    run_factory_v3(p.parse_args())


if __name__ == "__main__":
    main()
