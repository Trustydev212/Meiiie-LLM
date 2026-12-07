"""Phase 7 Blackwell Qwen4-MTP Factory: Vietnamese Logic Traps, Commonsense <nghi>, & Anti-Slop Deep Dialogue.

Targets the exact remaining gap needed for Meiiie-1B v4 to surpass Qwen3.5-4B in real Vietnamese intelligence
while saturating idle Blackwell 96 GB VRAM alongside HPLT 2.0 mining:
  1. Stage 1 — Verified Vietnamese Commonsense & OpenBook Logic (`tau/commonsense_qa` + `allenai/openbookqa`):
     ~14,700 multi-choice everyday & science reasoning problems with mandatory A/B/C/D(/E) option preservation,
     exact answer-letter verification, 0 em-dashes, 0 CJK, and 0 AI slop.
  2. Stage 2 — Anti-Slop Deep Vietnamese Dialogue (`teknium/OpenHermes-2.5` curated non-math/non-code reasoning,
     explainers, psychology, history, economics, and writing):
     15,000 crisp, understated Vietnamese conversations (Nam Cao restraint, zero translationese, zero AI slop).
  3. Stage 3 — Vietnamese Dry-Wit, Wordplay Traps & Everyday Soul Expansion:
     3,000 sharp everyday dialogues with subtle humor, trap-question immunity, and authentic Vietnamese voice.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import shutil
import time
from typing import Any

from meiiie.build_satire_and_stem_transcreate_v2 import audit_vietnamese_satire_and_stem
from meiiie.build_vn_quality_classifier_g4 import _upload_to_drive
from meiiie.build_vn_stem_and_wit_megafactory import _write_zst_jsonl

_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")
_TAG_DE_RE = re.compile(r"<de_bai>(.*?)</de_bai>", re.S | re.I)
_TAG_NGHI_RE = re.compile(r"<nghi>(.*?)</nghi>", re.S | re.I)
_TAG_TRA_RE = re.compile(r"<tra_loi>(.*?)</tra_loi>", re.S | re.I)
_TAG_HOI_RE = re.compile(r"<hoi>(.*?)</hoi>", re.S | re.I)
_TAG_DAP_RE = re.compile(r"<dap>(.*?)</dap>", re.S | re.I)
_ANS_LETTER_RE = re.compile(r"(?:đáp án|chọn|kết luận)\s*(?:đúng\s*)?(?:là|:)?\s*[\(\[]?([A-E])[\)\]\.]?\b", re.I)

_HARD_SLOP_PHRASES = (
    "chắc chắn rồi",
    "tuyệt vời! dưới đây là",
    "hy vọng thông tin này hữu ích",
    "đây là một câu hỏi rất hay",
    "một cách toàn diện",
    "hành trình khám phá",
    "không chỉ là",
    "tóm lại,",
    "kết luận lại,",
    "như một mô hình ngôn ngữ",
    "tôi là một trợ lý ai",
)

_DRY_WIT_SCENARIOS = [
    ("Bẫy logic đời thường", "Một người hỏi câu mẹo dễ nhầm lẫn về thời gian, tuổi tác, gia phả, hoặc phép tính chữ đánh lừa."),
    ("Tâm sự mệt mỏi cuối ngày", "Người dùng than áp lực công việc, học hành hay cô đơn; đáp lại ấm áp, tiết chế, không lên lớp đạo lý sáo rỗng."),
    ("Tranh luận duyên ngầm", "Người dùng nêu một quan điểm phiến diện hoặc trào lưu mạng; phản biện nhẹ nhàng, sâu cay mà lịch sự."),
    ("Cà phê vỉa hè & chuyện đời", "Trò chuyện tự nhiên về thói quen người Việt, mưa nắng, kẹt xe, lương tháng, chuyện nhà quê lên phố."),
    ("Giải thích khoa học bình dân", "Giải thích hiện tượng đời thường (sấm sét, mùi mưa, cà phê tỉnh ngủ, lạm phát) bằng ví dụ gần gũi, dễ hiểu."),
    ("Phê bình văn học & chữ nghĩa", "Bàn ngắn gọn, sắc sảo về một câu ca dao, thành ngữ, hoặc lối viết văn tự nhiên kiểu Nam Cao, Vũ Trọng Phụng."),
    ("Kiểm tra bịa đặt", "Người dùng hỏi về một sự kiện, nhân vật, hay quy luật bịa đặt sai sự thật; bình tĩnh chỉ rõ chỗ vô lý thay vì hùa theo."),
    ("Mẹo ứng xử khéo léo", "Tình huống khó xử nơi công sở, họ hàng ngày Tết, bạn bè vay tiền; gợi ý cách đáp vừa giữ tình vừa rõ ranh giới."),
]


def has_hard_ai_slop(text: str) -> bool:
    low = (text or "").lower()
    if "\u2014" in text or _CJK_RE.search(text):
        return True
    return any(p in low for p in _HARD_SLOP_PHRASES)


def verify_vietnamese_mcq_logic(raw: str, expected_letter: str, num_choices: int = 4) -> dict[str, Any] | None:
    """Strictly verify Vietnamese MCQ reasoning trace: all options A..D/E present + exact answer letter + 0 slop."""
    txt = (raw or "").strip()
    if not txt or has_hard_ai_slop(txt):
        return None
    m_de = _TAG_DE_RE.search(txt)
    m_nghi = _TAG_NGHI_RE.search(txt)
    m_tra = _TAG_TRA_RE.search(txt)
    if not (m_de and m_nghi and m_tra):
        return None
    de = m_de.group(1).strip()
    nghi = m_nghi.group(1).strip()
    tra = m_tra.group(1).strip()
    if len(de) < 25 or len(nghi) < 40 or len(tra) < 12:
        return None
    # Verify all required option markers exist inside <de_bai>
    letters = "ABCDE"[: max(2, min(5, num_choices))]
    for ch in letters:
        if not re.search(rf"(?:^|\n|\s){ch}[\.\)\:]\s*\S", de):
            return None
    exp = expected_letter.strip().upper()[:1]
    m_ans = _ANS_LETTER_RE.search(tra)
    if not m_ans:
        # Fallback: standalone letter at start or end of <tra_loi>
        m_fb = re.search(r"\b([A-E])\b", tra)
        got = m_fb.group(1).upper() if m_fb else ""
    else:
        got = m_ans.group(1).upper()
    if got != exp:
        return None
    return {
        "question": de,
        "reasoning": nghi,
        "answer": tra,
        "answer_letter": exp,
        "text": f"Người dùng: {de}\nTrợ lý: <nghi>\n{nghi}\n</nghi>\n{tra}",
    }


def verify_vietnamese_dialogue_pair(raw: str, min_user: int = 12, min_asst: int = 50) -> dict[str, Any] | None:
    """Strictly verify anti-slop pure-Vietnamese dialogue pair."""
    txt = (raw or "").strip()
    if not txt or has_hard_ai_slop(txt):
        return None
    m_h = _TAG_HOI_RE.search(txt)
    m_d = _TAG_DAP_RE.search(txt)
    if not (m_h and m_d):
        return None
    hoi = m_h.group(1).strip()
    dap = m_d.group(1).strip()
    if len(hoi) < min_user or len(dap) < min_asst or len(dap) > 2600:
        return None
    # Reject raw markdown headings / AI bullet spam when too noisy
    if dap.count("###") >= 2 or dap.count("**") >= 10:
        return None
    lint = audit_vietnamese_satire_and_stem(dap, source_text="", mode="satire")
    if not lint.passed:
        return None
    return {
        "user": hoi,
        "assistant": dap,
        "lint_score": lint.score,
        "text": f"Người dùng: {hoi}\nTrợ lý: {dap}",
    }


def _mcq_system_prompt() -> str:
    return (
        "Bạn là chuyên gia tư duy logic và ngôn ngữ tiếng Việt sắc sảo.\n"
        "Hãy chuyển câu hỏi trắc nghiệm tiếng Anh sang tiếng Việt tự nhiên, giữ ĐẦY ĐỦ tất cả phương án A, B, C, D (và E nếu có), "
        "rồi suy luận loại trừ chặt chẽ để chọn đúng đáp án được chỉ định.\n\n"
        "ĐỊNH DẠNG BẮT BUỘC:\n"
        "<de_bai>\n(Câu hỏi tiếng Việt rõ ràng kèm đầy đủ các dòng A. ... B. ... C. ... D. ...)\n</de_bai>\n"
        "<nghi>\n(Phân tích loại trừ từng phương án ngắn gọn, logic, đúng thực tế)\n</nghi>\n"
        "<tra_loi>\nĐáp án đúng là X. (1 câu giải thích súc tích)\n</tra_loi>\n\n"
        "QUY TẮC CỨNG: CẤM gạch ngang dài '—', CẤM chữ Hán/Trung, CẤM văn mẫu AI."
    )


def _dialogue_system_prompt() -> str:
    return (
        "Bạn là người biên soạn hội thoại tiếng Việt tự nhiên, thông minh, tiết chế và sâu sắc (tinh thần văn chương Nam Cao, không sáo rỗng).\n"
        "Từ cặp hỏi đáp tiếng Anh dưới đây, hãy viết lại thành một cuộc hỏi đáp thuần Việt hoàn chỉnh, tự nhiên như người Việt thật nói chuyện.\n\n"
        "ĐỊNH DẠNG BẮT BUỘC:\n"
        "<hoi>\n(Câu hỏi hoặc yêu cầu tiếng Việt tự nhiên)\n</hoi>\n"
        "<dap>\n(Câu trả lời sắc sảo, chính xác, mạch lạc, không dài dòng, không dùng ký hiệu ### hay dấu gạch ngang dài '—')\n</dap>\n\n"
        "QUY TẮC CỨNG:\n"
        "1. CẤM mở đầu kiểu 'Chắc chắn rồi!', 'Đây là một câu hỏi rất hay!', 'Tuyệt vời!'.\n"
        "2. CẤM kết thúc kiểu 'Tóm lại...', 'Hy vọng thông tin này hữu ích'.\n"
        "3. CẤM gạch ngang dài '—', CẤM chữ Hán/Trung, CẤM lối dịch cứng word-by-word."
    )


def _dry_wit_system_prompt() -> str:
    return (
        "Bạn là nhà văn hiện thực Việt Nam sắc sảo, có duyên ngầm đời thường và tư duy tỉnh táo.\n"
        "Hãy sáng tác 1 cặp hỏi đáp tiếng Việt độc đáo theo chủ đề cho sẵn.\n\n"
        "ĐỊNH DẠNG BẮT BUỘC:\n"
        "<hoi>\n(Một câu hỏi, lời than, câu đố mẹo hoặc tình huống đời thường tự nhiên của người Việt)\n</hoi>\n"
        "<dap>\n(Câu trả lời thông minh, thật thà, có duyên ngầm hoặc phân tích sắc gọn, 2 đến 6 câu)\n</dap>\n\n"
        "QUY TẮC CỨNG: CẤM gạch ngang dài '—', CẤM chữ Hán/Trung, CẤM dạy đời sáo rỗng, CẤM AI slop."
    )


def run_factory_v5(args: argparse.Namespace) -> None:
    from datasets import load_dataset
    from vllm import SamplingParams

    from meiiie.build_qwen4_dual_gold_blackwell import build_turbo_vllm

    out_dir = pathlib.Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rclone_bin = shutil.which("rclone") or "rclone"

    print(
        f"[phase7-qwen4] Loading {args.model} (gpu_util={args.gpu_util}, kv={args.kv_cache_dtype}, mtp=True, max_len={args.max_model_len})...",
        flush=True,
    )
    llm, profile = build_turbo_vllm(
        args.model,
        gpu_util=args.gpu_util,
        max_model_len=args.max_model_len,
        kv_cache_dtype=args.kv_cache_dtype,
        max_num_batched_tokens=24576,
        max_num_seqs=192,
        use_mtp=True,
    )
    tok = llm.get_tokenizer()
    max_prompt_tok = args.max_model_len - 1200

    def _chat(messages: list[dict[str, str]]) -> str:
        for kw in ({"enable_thinking": False}, {}):
            try:
                return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **kw)
            except TypeError:
                continue
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    summary: dict[str, Any] = {"profile": profile, "stages": {}}

    # ------------------------------------------------------------------
    # STAGE 1: CommonsenseQA + OpenBookQA (Verified Vietnamese Logic <nghi>)
    # ------------------------------------------------------------------
    if args.mcq_total > 0:
        t0 = time.perf_counter()
        items: list[dict[str, Any]] = []
        for ds_name, cfg, split, src_tag in (
            ("tau/commonsense_qa", None, "train", "commonsense_qa"),
            ("allenai/openbookqa", "main", "train", "openbookqa"),
        ):
            try:
                ds = load_dataset(ds_name, cfg, split=split) if cfg else load_dataset(ds_name, split=split)
            except Exception as exc:
                print(f"[phase7-qwen4] Skip {ds_name}: {exc}", flush=True)
                continue
            for ex in ds:
                if len(items) >= args.mcq_total:
                    break
                q = (ex.get("question") or ex.get("question_stem") or "").strip()
                choices = ex.get("choices") or {}
                labels = choices.get("label") or []
                texts = choices.get("text") or []
                ans_key = (ex.get("answerKey") or "").strip().upper()
                if not q or len(labels) < 4 or ans_key not in labels:
                    continue
                opt_lines = "\n".join(f"{lb}. {tx}" for lb, tx in zip(labels, texts))
                items.append({
                    "source": src_tag,
                    "prompt_text": f"Câu hỏi: {q}\nCác phương án:\n{opt_lines}\nĐáp án đúng cần giữ nguyên: {ans_key}",
                    "answer_letter": ans_key,
                    "num_choices": len(labels),
                })

        sys_p = _mcq_system_prompt()
        sp = SamplingParams(temperature=0.35, top_p=0.9, max_tokens=720)
        passed_total = 0
        shard_idx = 0
        for s in range(0, len(items), args.chunk_size):
            batch = items[s : s + args.chunk_size]
            prompts = [
                _chat([{"role": "system", "content": sys_p}, {"role": "user", "content": it["prompt_text"]}])
                for it in batch
            ]
            outs = llm.generate(prompts, sp, use_tqdm=False)
            rows: list[dict[str, Any]] = []
            for it, out in zip(batch, outs):
                raw = out.outputs[0].text if out.outputs else ""
                v = verify_vietnamese_mcq_logic(raw, it["answer_letter"], num_choices=it["num_choices"])
                if v is not None:
                    v["source"] = it["source"]
                    rows.append(v)
            passed_total += len(rows)
            shard_idx += 1
            out_path = out_dir / f"phase7_logic_mcq_vi_shard_{shard_idx:04d}.jsonl.zst"
            _write_zst_jsonl(rows, out_path)
            print(
                f"[phase7-qwen4][LogicMCQ shard {shard_idx:04d}] verified={len(rows)}/{len(batch)} ({100*len(rows)/max(1,len(batch)):.1f}%)",
                flush=True,
            )
            if args.drive_logic_dir and rows:
                _upload_to_drive(out_path, args.drive_logic_dir, rclone_bin, args.rclone_conf, compress=False)
        summary["stages"]["vietnamese_logic_mcq_nghi"] = {
            "requested": len(items),
            "verified": passed_total,
            "verify_rate": round(passed_total / max(1, len(items)), 4),
            "elapsed_sec": round(time.perf_counter() - t0, 1),
        }

    # ------------------------------------------------------------------
    # STAGE 2: Anti-Slop Deep Vietnamese Dialogue (OpenHermes-2.5 Curated)
    # ------------------------------------------------------------------
    if args.dialogue_total > 0:
        t0 = time.perf_counter()
        ds = load_dataset("teknium/OpenHermes-2.5", split="train", streaming=True)
        items_d: list[dict[str, str]] = []
        skip_cats = {"coding", "code", "math", "gsm8k", "orca_math"}
        for ex in ds:
            if len(items_d) >= args.dialogue_total:
                break
            src = str(ex.get("source") or ex.get("category") or "").lower()
            if any(k in src for k in skip_cats):
                continue
            convs = ex.get("conversations") or []
            if len(convs) < 2:
                continue
            u = ""
            a = ""
            for c in convs:
                frm = str(c.get("from") or "").lower()
                val = str(c.get("value") or "").strip()
                if frm in ("human", "user") and not u:
                    u = val
                elif frm in ("gpt", "assistant") and u and not a:
                    a = val
                    break
            if len(u) < 25 or len(u) > 900 or len(a) < 80 or len(a) > 2200:
                continue
            if "```" in u or "```" in a or "def " in a or "SELECT " in a:
                continue
            items_d.append({"source": src or "openhermes", "u": u, "a": a})

        sys_p = _dialogue_system_prompt()
        sp = SamplingParams(temperature=0.55, top_p=0.92, max_tokens=900)
        passed_total = 0
        shard_idx = 0
        for s in range(0, len(items_d), args.chunk_size):
            batch = items_d[s : s + args.chunk_size]
            prompts: list[str] = []
            kept_batch: list[dict[str, str]] = []
            for it in batch:
                p = _chat([
                    {"role": "system", "content": sys_p},
                    {"role": "user", "content": f"User (EN): {it['u']}\n\nAssistant (EN): {it['a']}"},
                ])
                if len(tok.encode(p)) <= max_prompt_tok:
                    prompts.append(p)
                    kept_batch.append(it)
            if not prompts:
                continue
            outs = llm.generate(prompts, sp, use_tqdm=False)
            rows: list[dict[str, Any]] = []
            for it, out in zip(kept_batch, outs):
                raw = out.outputs[0].text if out.outputs else ""
                v = verify_vietnamese_dialogue_pair(raw)
                if v is not None:
                    v["source"] = f"openhermes_vi:{it['source']}"
                    rows.append(v)
            passed_total += len(rows)
            shard_idx += 1
            out_path = out_dir / f"phase7_antislop_dialogue_vi_shard_{shard_idx:04d}.jsonl.zst"
            _write_zst_jsonl(rows, out_path)
            print(
                f"[phase7-qwen4][AntiSlopDialogue shard {shard_idx:04d}] passed={len(rows)}/{len(kept_batch)} ({100*len(rows)/max(1,len(kept_batch)):.1f}%)",
                flush=True,
            )
            if args.drive_dialogue_dir and rows:
                _upload_to_drive(out_path, args.drive_dialogue_dir, rclone_bin, args.rclone_conf, compress=False)
        summary["stages"]["antislop_deep_dialogue_vi"] = {
            "requested": len(items_d),
            "passed": passed_total,
            "pass_rate": round(passed_total / max(1, len(items_d)), 4),
            "elapsed_sec": round(time.perf_counter() - t0, 1),
        }

    # ------------------------------------------------------------------
    # STAGE 3: Vietnamese Dry-Wit, Trap Questions & Cultural Soul
    # ------------------------------------------------------------------
    if args.wit_total > 0:
        t0 = time.perf_counter()
        sys_p = _dry_wit_system_prompt()
        sp = SamplingParams(temperature=0.85, top_p=0.94, max_tokens=512)
        seen_hashes: set[str] = set()
        passed_total = 0
        shard_idx = 0
        for s in range(0, args.wit_total, args.chunk_size):
            n_now = min(args.chunk_size, args.wit_total - s)
            prompts = []
            metas = []
            for i in range(n_now):
                idx = s + i
                cat, desc = _DRY_WIT_SCENARIOS[idx % len(_DRY_WIT_SCENARIOS)]
                seed_tag = f"Tình huống #{idx + 1} (góc nhìn hoàn toàn mới, không trùng mẫu cũ)"
                p = _chat([
                    {"role": "system", "content": sys_p},
                    {"role": "user", "content": f"Chủ đề: {cat}\nGợi ý: {desc}\n{seed_tag}"},
                ])
                prompts.append(p)
                metas.append(cat)
            outs = llm.generate(prompts, sp, use_tqdm=False)
            rows: list[dict[str, Any]] = []
            for cat, out in zip(metas, outs):
                raw = out.outputs[0].text if out.outputs else ""
                v = verify_vietnamese_dialogue_pair(raw, min_user=10, min_asst=35)
                if v is None:
                    continue
                h = hashlib.blake2b(v["user"].lower().encode("utf-8"), digest_size=8).hexdigest()
                if h in seen_hashes:
                    continue
                seen_hashes.add(h)
                v["source"] = f"vn_dry_wit_v5:{cat}"
                rows.append(v)
            passed_total += len(rows)
            shard_idx += 1
            out_path = out_dir / f"phase7_vn_dry_wit_soul_shard_{shard_idx:04d}.jsonl.zst"
            _write_zst_jsonl(rows, out_path)
            print(
                f"[phase7-qwen4][DryWitSoul shard {shard_idx:04d}] passed={len(rows)}/{n_now} ({100*len(rows)/max(1,n_now):.1f}%)",
                flush=True,
            )
            if args.drive_wit_dir and rows:
                _upload_to_drive(out_path, args.drive_wit_dir, rclone_bin, args.rclone_conf, compress=False)
        summary["stages"]["vn_dry_wit_soul_v5"] = {
            "requested": args.wit_total,
            "passed": passed_total,
            "pass_rate": round(passed_total / max(1, args.wit_total), 4),
            "elapsed_sec": round(time.perf_counter() - t0, 1),
        }

    rep_path = out_dir / "phase7_vn_soul_logic_report.json"
    rep_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.drive_dialogue_dir:
        _upload_to_drive(rep_path, args.drive_dialogue_dir, rclone_bin, args.rclone_conf, compress=False)
    print(f"[phase7-qwen4] ALL 3 STAGES COMPLETE: {json.dumps(summary, ensure_ascii=False)}", flush=True)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Phase 7 Qwen4-MTP Vietnamese Logic & Anti-Slop Dialogue Factory v5")
    ap.add_argument("--model", default="Qwen/Qwen4-35B-A3B-FP8")
    ap.add_argument("--gpu-util", type=float, default=0.66)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--kv-cache-dtype", default="nvfp4")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--mcq-total", type=int, default=14700)
    ap.add_argument("--dialogue-total", type=int, default=15000)
    ap.add_argument("--wit-total", type=int, default=3000)
    ap.add_argument("--chunk-size", type=int, default=2500)
    ap.add_argument("--drive-logic-dir", default="meiiie_gdrive:Meiiie_Data_Vault/diamond_clean_v1")
    ap.add_argument("--drive-dialogue-dir", default="meiiie_gdrive:Meiiie_Data_Vault/sft_and_rlvr")
    ap.add_argument("--drive-wit-dir", default="meiiie_gdrive:Meiiie_Data_Vault/literary_and_stem_gold_v2")
    ap.add_argument("--rclone-conf", default="/root/.config/rclone/rclone.conf")
    return ap.parse_args()


if __name__ == "__main__":
    run_factory_v5(parse_args())
