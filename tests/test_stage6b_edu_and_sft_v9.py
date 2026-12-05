from __future__ import annotations

import json
from pathlib import Path

from meiiie.post_train import rlvr_passed
from meiiie.stream_pack_vn_corpus import build_frozen_leak_filter, score_vietnamese_edu
from meiiie.verifiers_vn import dispatch_rlvr_reward


def test_vn_edu_scorer_accepts_causal_science_and_rejects_tabloid_spam() -> None:
    edu_doc = (
        "Quá trình quang hợp ở thực vật diễn ra chủ yếu tại lục lạp chứa sắc tố diệp lục. "
        "Cơ chế hoạt động gồm hai pha chính là pha sáng và pha tối. Nguyên nhân lá cây hấp thụ "
        "ánh sáng mặt trời là nhờ cấu trúc phân tử diệp lục chuyển hóa quang năng thành hóa năng, "
        "từ đó tổng hợp chất hữu cơ glucose từ khí carbon dioxide và nước, đồng thời giải phóng oxy "
        "vào khí quyển giúp duy trì hệ sinh thái tự nhiên."
    )
    ok_edu, score_edu, reason_edu = score_vietnamese_edu(edu_doc, "fineweb2")
    assert ok_edu is True, f"Expected educational doc to pass, got {score_edu} ({reason_edu})"
    assert score_edu >= 4

    sports_tabloid = (
        "Tối qua tại vòng 28 Ngoại hạng Anh, câu lạc bộ chủ nhà thắng đậm 3-0 nhờ cú đúp bàn thắng "
        "của tiền đạo ở phút 78. Huấn luyện viên khen ngợi thủ môn đã cứu thua xuất sắc trên chấm phạt đền."
    )
    ok_sp, _, reason_sp = score_vietnamese_edu(sports_tabloid, "fineweb2")
    assert ok_sp is False
    assert reason_sp == "non_edu_news_gossip"

    real_estate_spam = (
        "Chính chủ cần bán gấp căn hộ chung cư diện tích 85m2, sổ đỏ trao tay, giá chỉ 2,8 tỷ, "
        "liên hệ ngay số điện thoại để xem nhà và nhận ưu đãi chiết khấu trong tuần này."
    )
    ok_re, _, reason_re = score_vietnamese_edu(real_estate_spam, "fineweb2")
    assert ok_re is False
    assert reason_re in {"non_edu_news_gossip", "low_edu_density"}

    wiki_doc = "Vịnh Hạ Long là một vịnh nhỏ thuộc phần bờ tây vịnh Bắc Bộ tại khu vực biển Đông Bắc Việt Nam."
    ok_wiki, _, reason_wiki = score_vietnamese_edu(wiki_doc, "wikipedia_vi")
    assert ok_wiki is True and reason_wiki == "ok"


def test_frozen_leak_filter_blocks_benchmark_v3_items() -> None:
    from meiiie.benchmark_v3 import CAUSAL_SCIENCE_50, STRICT_LUC_BAT_20

    exact_set, anchor_re = build_frozen_leak_filter()
    assert anchor_re is not None
    q1 = CAUSAL_SCIENCE_50[0][1].casefold()
    q2 = STRICT_LUC_BAT_20[-1]["prompt"].casefold()
    q3 = "Giải thích cơ chế hình thành đá trầm tích trong địa chất học hiện đại.".casefold()
    assert q1 in exact_set or bool(anchor_re.search(q1))
    assert q2 in exact_set or bool(anchor_re.search(q2))
    assert q3 not in exact_set and not bool(anchor_re.search(q3))


def test_chat_luc_bat_rlvr_reward_and_pass_gate() -> None:
    row = {
        "task_type": "chat_luc_bat",
        "prompt": "Viết giúp mình đúng 4 câu thơ lục bát về quê hương.",
        "spec": {"min_lines": 4, "exact_lines": 4},
    }
    valid_poem = (
        "Trăm năm trong cõi người ta\n"
        "Chữ tài chữ mệnh khéo là ghét nhau\n"
        "Trải qua một cuộc bể dâu\n"
        "Những điều trông thấy mà đau đớn lòng"
    )
    rw_good = dispatch_rlvr_reward(valid_poem, row)
    assert rw_good > 0.7, f"Expected high reward for classical Kiều luc bat, got {rw_good}"
    assert rlvr_passed(row, valid_poem, rw_good) is True

    prose_reply = "Đây là một chủ đề rất hay về quê hương. Để viết thơ hay bạn cần chú ý đến vần điệu."
    rw_bad = dispatch_rlvr_reward(prose_reply, row)
    assert rw_bad < 0.0
    assert rlvr_passed(row, prose_reply, rw_bad) is False

    two_line_only = "Trăm năm trong cõi người ta\nChữ tài chữ mệnh khéo là ghét nhau"
    rw_short = dispatch_rlvr_reward(two_line_only, row)
    assert rlvr_passed(row, two_line_only, rw_short) is False


def test_sft_v9_manifest_and_zero_leak_integrity() -> None:
    manifest_path = Path("assets/sft_v9/manifest_sft_v9.json")
    assert manifest_path.exists(), "assets/sft_v9/manifest_sft_v9.json must be built"
    m = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert m["train_eval_overlap"] == 0
    assert m["train_rows"] >= 10_000
    assert m["eval_rows"] >= 1_000
    sources_map = dict(m["sources_train_top"])
    assert sources_map["vn_topic_switch_antibleed_v9"] >= 500
    assert m["added_train"] >= 700
    assert m["trimmed_writing_craft"]["vn_creative_craft_v3"] >= 200
