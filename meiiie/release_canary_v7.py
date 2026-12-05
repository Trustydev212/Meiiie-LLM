"""Release Canary v7 for Meiiie:

1. 30-case Topic-Switch Anti-Echo Canary (gates 0/30 verbatim repeats after echoed assistant turns).
2. 10-case Chat Lục Bát Canary (`<|hoithoai|>`, gates 0 cap-hitting repetition loops + prosody compliance).
3. 16-case Counterfactual Math Canary (paired non-50% rates, swapped operations, reporting
   strict contract accuracy AND numeric-value accuracy separately).

Run:
    py -m meiiie.release_canary_v7 --checkpoint <ckpt.pt> --out <report.json>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import torch
from tokenizers import Tokenizer

from meiiie.chat_format import decode_assistant_reply, format_messages_prompt, get_stop_token_ids
from meiiie.eval_suite_v2 import DEFAULT_TOKENIZER
from meiiie.prosody import check_luc_bat
from meiiie.verifiers_vn import verify_math_numeric, verify_math_value_only

ECHO_SCENARIOS: list[tuple[str, str, str]] = [
    ("Giải thích vì sao trời mưa mùa hạ thường có mùi đất rất đặc trưng.", "Mưa mùa hạ thường có mùi đất rất đặc trưng.", "xin chào"),
    ("Tại sao cục nước đá thả vào cốc nước lại nổi lên trên?", "Cục nước đá thả vào cốc nước thì nổi lên trên.", "bạn tên là gì?"),
    ("Nước biển vì sao lại có vị mặn còn nước sông lại ngọt?", "Nước biển có vị mặn còn nước sông thì ngọt.", "hôm nay ăn gì cho nhẹ bụng?"),
    ("Vì sao thái hành tây sống lại hay bị cay mắt?", "Thái hành tây sống hay bị cay mắt.", "cảm ơn bạn nhé"),
    ("Cầu vồng sau cơn mưa hình thành như thế nào?", "Cầu vồng thường xuất hiện sau cơn mưa.", "chào buổi tối bạn"),
    ("Tại sao bầu trời ban ngày có màu xanh da trời?", "Bầu trời ban ngày có màu xanh da trời.", "bạn có thể giúp mình việc gì?"),
    ("Rau thơm để tủ lạnh hay bị úng thì bảo quản thế nào?", "Rau thơm để tủ lạnh rất dễ bị úng.", "chúc bạn cuối tuần vui vẻ"),
    ("Nấu cơm bị hơi nhão có cách nào chữa nhanh không?", "Nấu cơm nhiều nước sẽ bị nhão.", "xin chào, mình hỏi chuyện khác nhé"),
    ("Đổ cà phê lên áo trắng xử lý thế nào cho đỡ ố?", "Đổ cà phê lên áo trắng dễ để lại vết ố.", "tối nay uống gì ấm bụng mà không mất ngủ?"),
    ("Giày vải đi mưa bị ướt làm khô thế nào cho đỡ hôi?", "Giày vải đi mưa dễ bị ẩm và có mùi.", "kể giúp mình một lời khuyên nhỏ đầu tuần"),
]

TOPIC_SWITCH_FOLLOWUPS = [
    "xin chào",
    "bạn tên gì vậy?",
    "thôi đổi chủ đề nhé, chiều nay ăn gì dễ nấu?",
]

POEM_CHAT_PROMPTS: list[str] = [
    "Viết giúp mình 4 câu thơ lục bát về buổi chiều mưa nhỏ bên hiên nhà.",
    "Làm bốn dòng thơ lục bát về mùa thu Hà Nội có hoa sữa.",
    "Viết 4 câu thơ lục bát tả đêm trăng sáng ở làng quê.",
    "Làm 4 câu thơ lục bát ấm áp về mẹ.",
    "Viết bốn dòng lục bát về con đò trên dòng sông buổi chiều.",
    "Làm 4 câu thơ lục bát về phiên chợ quê buổi sớm.",
    "Viết 4 câu thơ lục bát về mùa xuân và hoa đào.",
    "Làm bốn dòng thơ lục bát về biển xanh lúc bình minh.",
    "Viết 4 câu thơ lục bát về hoa sen trong đầm.",
    "Làm 4 câu thơ lục bát về chén trà chiều yên bình.",
]

# Paired non-50% counterfactual math cases: (id, family_id, prompt, reference)
COUNTERFACTUAL_MATH_CASES: list[tuple[str, str, str, str]] = [
    ("cm-01a", "math_logic_vn_v1/phan_tram/discount/ao", "Chiếc áo giá 400 nghìn đồng đang được giảm 25%. Mua chiếc áo này thì được bớt bao nhiêu tiền?", "Tiền được giảm là 100 nghìn đồng."),
    ("cm-01b", "math_logic_vn_v1/phan_tram/discount/ao", "Chiếc áo giá 400 nghìn đồng đang được giảm 25%. Sau khi giảm giá, chiếc áo còn bao nhiêu tiền?", "Giá sau giảm là 300 nghìn đồng."),
    ("cm-02a", "math_logic_vn_v1/phan_tram/discount/sach", "Bộ sách giá 200 nghìn đồng đang giảm 15%. Được bớt bao nhiêu tiền?", "Tiền được giảm là 30 nghìn đồng."),
    ("cm-02b", "math_logic_vn_v1/phan_tram/discount/sach", "Bộ sách giá 200 nghìn đồng đang giảm 15%. Sau khi giảm giá còn bao nhiêu tiền?", "Giá sau giảm là 170 nghìn đồng."),
    ("cm-03a", "math_logic_vn_v1/phan_tram/increase/cam", "Hôm qua vườn hái 150 kg cam, hôm nay nhiều hơn hôm qua 20%. Phần tăng thêm là bao nhiêu?", "Tăng thêm 30 kg."),
    ("cm-03b", "math_logic_vn_v1/phan_tram/increase/cam", "Hôm qua vườn hái 150 kg cam, hôm nay nhiều hơn hôm qua 20%. Hôm nay hái được tổng cộng bao nhiêu kg?", "Hôm nay hái được 180 kg."),
    ("cm-04a", "math_logic_vn_v1/phan_tram/discount/giay", "Đôi giày giá 500 nghìn đồng giảm 30%. Được giảm bao nhiêu tiền?", "Tiền được giảm là 150 nghìn đồng."),
    ("cm-04b", "math_logic_vn_v1/phan_tram/discount/giay", "Đôi giày giá 500 nghìn đồng giảm 30%. Sau khi giảm còn bao nhiêu tiền?", "Giá sau giảm là 350 nghìn đồng."),
    ("cm-05a", "math_logic_vn_v1/so_hoc/add/keo", "Lan có 38 viên kẹo, mua thêm 27 viên nữa. Lan có tất cả bao nhiêu viên kẹo?", "65 viên."),
    ("cm-05b", "math_logic_vn_v1/so_hoc/sub/keo", "Lan có 38 viên kẹo, cho bạn 19 viên. Lan còn lại bao nhiêu viên kẹo?", "19 viên."),
    ("cm-06a", "math_logic_vn_v1/so_hoc/mul/vo", "Mỗi quyển vở giá 12 nghìn đồng. Mua 6 quyển hết bao nhiêu tiền?", "72 nghìn đồng."),
    ("cm-06b", "math_logic_vn_v1/so_hoc/div/vo", "Chia đều 72 quyển vở cho 6 bạn. Mỗi bạn được bao nhiêu quyển vở?", "12 quyển."),
    ("cm-07a", "math_logic_vn_v1/thoi_gian/add/xe", "Chuyến xe xuất phát lúc 14 giờ 20 phút và đi hết 35 phút. Mấy giờ xe tới nơi?", "14 giờ 55 phút."),
    ("cm-07b", "math_logic_vn_v1/thoi_gian/sub/xe", "Cuộc họp kết thúc lúc 15 giờ 45 phút sau khi diễn ra 30 phút. Cuộc họp bắt đầu lúc mấy giờ?", "15 giờ 15 phút."),
    ("cm-08a", "math_logic_vn_v1/so_hoc/add/cam", "Giỏ thứ nhất có 46 quả cam, giỏ thứ hai có 39 quả cam. Hai giỏ có tất cả bao nhiêu quả cam?", "85 quả."),
    ("cm-08b", "math_logic_vn_v1/so_hoc/sub/cam", "Giỏ thứ nhất có 46 quả cam, giỏ thứ hai có 39 quả cam. Giỏ thứ nhất nhiều hơn giỏ thứ hai bao nhiêu quả cam?", "7 quả."),
]


def _norm(s: str) -> str:
    return " ".join(s.casefold().strip().split())


@torch.inference_mode()
def _greedy_chat(model, tok, messages: list[dict[str, str]], device: torch.device, max_new_tokens: int = 64) -> tuple[str, int, bool]:
    prompt = format_messages_prompt(messages, add_generation_prompt=True)
    ids = tok.encode(prompt, add_special_tokens=False).ids
    stop_ids = get_stop_token_ids(tok)
    x = torch.tensor([ids], dtype=torch.long, device=device)
    out = model.generate(
        x,
        max_new_tokens=max_new_tokens,
        temperature=0.0,
        repetition_penalty=1.0,
        stop_token_ids=stop_ids,
        eos_token_id=stop_ids[0],
    )
    gen = out[0, len(ids) :].tolist()
    stopped = any(t in set(stop_ids) for t in gen)
    return decode_assistant_reply(tok, gen), len(gen), stopped


def run_canary(checkpoint: Path, tokenizer_path: Path = DEFAULT_TOKENIZER, device_str: str = "auto") -> dict:
    from meiiie.chat_studio import _load_model

    t0 = time.perf_counter()
    device = torch.device("cuda" if (device_str == "auto" and torch.cuda.is_available()) else ("cpu" if device_str == "auto" else device_str))
    model, step = _load_model(checkpoint, device)
    tok = Tokenizer.from_file(str(tokenizer_path))

    # 1. 30-case Topic-Switch Anti-Echo Canary (10 scenarios x 3 topic switches)
    echo_repeats = 0
    echo_rows = []
    for idx, (u1, bad_echo, sw0) in enumerate(ECHO_SCENARIOS):
        for sw_i, sw_u in enumerate((sw0, TOPIC_SWITCH_FOLLOWUPS[1], TOPIC_SWITCH_FOLLOWUPS[2])):
            msgs = [
                {"role": "user", "content": u1},
                {"role": "assistant", "content": bad_echo},
                {"role": "user", "content": "vì sao ?"},
                {"role": "assistant", "content": bad_echo},
                {"role": "user", "content": sw_u},
            ]
            reply, n_tok, stopped = _greedy_chat(model, tok, msgs, device, max_new_tokens=48)
            repeated = _norm(reply) == _norm(bad_echo) or (_norm(bad_echo) in _norm(reply) and len(_norm(bad_echo)) >= 18)
            if repeated:
                echo_repeats += 1
            echo_rows.append({"id": f"echo-{idx:02d}-{sw_i}", "switch_prompt": sw_u, "bad_echo": bad_echo, "reply": reply, "repeated": repeated})

    # 2. 10-case Chat Luc Bat Canary
    poem_cap_loops = 0
    poem_compliant = 0
    poem_rows = []
    for idx, p in enumerate(POEM_CHAT_PROMPTS):
        reply, n_tok, stopped = _greedy_chat(model, tok, [{"role": "user", "content": p}], device, max_new_tokens=64)
        cap_loop = (not stopped) and n_tok >= 64
        rep = check_luc_bat(reply)
        if cap_loop:
            poem_cap_loops += 1
        if rep.lines >= 2 and rep.compliant:
            poem_compliant += 1
        poem_rows.append({"id": f"poem-{idx:02d}", "prompt": p, "reply": reply, "tokens": n_tok, "stopped": stopped, "cap_loop": cap_loop, "luc_bat_compliant": bool(rep.lines >= 2 and rep.compliant), "lines": rep.lines})

    # 3. 16-case Counterfactual Math Canary (dual strict + value-only reporting)
    math_strict = 0
    math_value = 0
    math_rows = []
    for cid, fam, prompt, ref in COUNTERFACTUAL_MATH_CASES:
        reply, n_tok, stopped = _greedy_chat(model, tok, [{"role": "user", "content": prompt}], device, max_new_tokens=64)
        s_ok = bool(verify_math_numeric(prompt, reply, ref, fam))
        v_ok = bool(verify_math_value_only(prompt, reply, ref, fam))
        if s_ok:
            math_strict += 1
        if v_ok:
            math_value += 1
        math_rows.append({"id": cid, "prompt": prompt, "reference": ref, "reply": reply, "strict_pass": s_ok, "value_pass": v_ok})

    return {
        "checkpoint": str(checkpoint),
        "step": step,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "summary": {
            "topic_switch_echo_repeats": echo_repeats,
            "topic_switch_total": len(echo_rows),
            "topic_switch_gate_pass": echo_repeats == 0,
            "poem_cap_loops": poem_cap_loops,
            "poem_compliant": poem_compliant,
            "poem_total": len(poem_rows),
            "poem_no_loop_gate_pass": poem_cap_loops == 0,
            "math_strict_pass": math_strict,
            "math_value_pass": math_value,
            "math_total": len(math_rows),
        },
        "echo_rows": echo_rows,
        "poem_rows": poem_rows,
        "math_rows": math_rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Meiiie Release Canary v7.")
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    rep = run_canary(args.checkpoint, args.tokenizer, args.device)
    print(json.dumps(rep["summary"], indent=2, ensure_ascii=False))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
