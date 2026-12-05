"""Unit tests for Vietnamese quality classifier and SFT / SimPO / GRPO-RSI post-training."""

import torch

from meiiie.config import get_preset
from meiiie.model import MeiiieV2
from meiiie.optim import build_optimizer
from meiiie.post_train import grpo_loss, luc_bat_verifiable_reward, sequence_avg_logp, sft_loss, simpo_loss
from meiiie.quality_filter import VietnameseQualityScorer, build_pipeline


def test_quality_classifier_separates_literature_from_tabloid() -> None:
    pos = [
        "Văn học Việt Nam hiện đại giai đoạn 1930-1945 đánh dấu bước ngoặt lớn về nghệ thuật tự sự và nhịp điệu câu văn của Thạch Lam và Nam Cao.",
        "Tiểu thuyết và truyện ngắn thời kỳ này khai thác sâu sắc tâm lý nhân vật, ngôn ngữ đời sống và truyền thống văn hóa dân tộc.",
        "Nghiên cứu lịch sử thi ca cho thấy thể thơ lục bát giữ được sức sống bền bỉ nhờ thanh điệu uyển chuyển và cấu trúc vần điệu tự nhiên.",
        "Tản văn về mùa thu Hà Nội gợi lại ánh nắng nhạt qua hàng cây sấu già, mùi cốm mới và nhịp sống chậm rãi bên hồ Gươm.",
        "Phân tích tác phẩm của Nguyễn Tuân cho thấy kho từ vựng giàu hình ảnh, cách co duỗi nhịp câu linh hoạt và tư tưởng nghệ thuật độc đáo.",
        "Khoa học ngôn ngữ nghiên cứu cấu trúc âm tiết, thanh điệu và từ láy trong tiếng Việt qua nhiều thế kỷ phát triển.",
    ] * 4
    neg = [
        "Gây sốt cộng đồng mạng: hot girl khoe vòng một nóng bỏng, đại gia và scandal khiến dân mạng xôn xao bình luận.",
        "Khuyến mãi giảm giá sốc, mua ngay căn hộ cao cấp, bán đất mặt tiền, liên hệ tư vấn lãi suất vay ưu đãi cực lớn.",
        "Cơ quan điều tra công an bắt giữ đối tượng siêu trộm đột nhập khách sạn, tại cơ quan công an đối tượng khai nhận.",
        "Soi cầu xổ số hôm nay, kèo nhà cái chuẩn xác, ưu đãi cực sốc cho người đăng ký mới và dự án căn hộ giá rẻ.",
        "Chân dài nổi tiếng gây sốt mạng xã hội khi đăng ảnh nóng bỏng, cộng đồng mạng tranh cãi kịch liệt về scandal mới.",
        "Cho thuê căn hộ trung tâm giá bán ưu đãi, khuyến mãi giảm giá sốc, liên hệ tư vấn ngay hôm nay để nhận quà.",
    ] * 4

    pipe = build_pipeline()
    pipe.fit(pos + neg, [1] * len(pos) + [0] * len(neg))
    scorer = VietnameseQualityScorer(pipe)

    test_lit = (
        "Đọc lại tản văn của Thạch Lam vào một buổi chiều mưa, người đọc dễ nhận ra nhịp câu chậm rãi và vẻ đẹp giản dị của tiếng Việt. "
        "Không cần cốt truyện ly kỳ, từng chi tiết nhỏ về ánh đèn dầu và mùi đất ẩm vẫn đủ làm sống dậy cả một không gian phố huyện xưa."
    )
    test_spam = "Hot girl gây sốt cộng đồng mạng khoe ảnh nóng bỏng, mua ngay khuyến mãi giảm giá sốc, liên hệ tư vấn dự án căn hộ."
    scores = scorer.score_batch([test_lit, test_spam])
    assert scores[0].final_score > 0.65
    assert scores[1].final_score < 0.30
    assert (scores[0].final_score - scores[1].final_score) > 0.40

    # Also verify the real bootstrapped production filter artifact if present
    from pathlib import Path
    prod_path = Path(r"D:\Meiiie\assets\filters\vn_quality_v1.pkl")
    if prod_path.exists():
        prod = VietnameseQualityScorer.load(prod_path)
        ps = prod.score_batch([test_lit, test_spam])
        assert ps[0].final_score >= 0.65
        assert ps[1].final_score < 0.25
        assert (ps[0].final_score - ps[1].final_score) > 0.45


def test_sft_loss_ignores_prompt_tokens() -> None:
    torch.manual_seed(0)
    cfg = get_preset("meiiie-micro", vocab_size=64, max_seq_len=32, n_layers=2)
    model = MeiiieV2(cfg).eval()

    x = torch.tensor([[5, 6, 7, 8, 9, 10, 11, 12]])
    y1 = torch.tensor([[6, 7, 8, 9, 10, 11, 12, 13]])
    y2 = torch.tensor([[50, 51, 52, 53, 10, 11, 12, 13]])  # prompt targets altered
    mask = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1]])

    l1 = sft_loss(model, x, y1, mask)
    l2 = sft_loss(model, x, y2, mask)
    assert torch.allclose(l1, l2, atol=1e-6)


def test_simpo_increases_chosen_over_rejected_margin() -> None:
    torch.manual_seed(1)
    cfg = get_preset("meiiie-micro", vocab_size=64, max_seq_len=32, n_layers=2)
    model = MeiiieV2(cfg)
    opt = build_optimizer(model, use_normuon=True, muon_lr=0.02, adam_lr=3e-3)

    chosen_in = torch.tensor([[10, 11, 12, 20, 21, 22, 23, 24]])
    chosen_tgt = torch.tensor([[11, 12, 20, 21, 22, 23, 24, 3]])
    rejected_in = torch.tensor([[10, 11, 12, 40, 40, 40, 40, 40]])
    rejected_tgt = torch.tensor([[11, 12, 40, 40, 40, 40, 40, 3]])
    mask = torch.tensor([[0, 0, 0, 1, 1, 1, 1, 1]])

    _, m0 = simpo_loss(model, chosen_in, chosen_tgt, mask, rejected_in, rejected_tgt, mask)
    for _ in range(12):
        opt.zero_grad()
        loss, _ = simpo_loss(model, chosen_in, chosen_tgt, mask, rejected_in, rejected_tgt, mask)
        loss.backward()
        opt.step()
    _, m1 = simpo_loss(model, chosen_in, chosen_tgt, mask, rejected_in, rejected_tgt, mask)
    assert m1["mean_margin"] > m0["mean_margin"] + 0.5


def test_grpo_prosody_rlvr_reward_and_update() -> None:
    kieu = (
        "Trăm năm trong cõi người ta,\n"
        "Chữ tài chữ mệnh khéo là ghét nhau.\n"
        "Trải qua một cuộc bể dâu,\n"
        "Những điều trông thấy mà đau đớn lòng.\n"
    )
    broken = "một hai ba một hai ba một hai ba\nmột hai ba một hai ba một hai ba\nmột hai ba\nmột hai ba"
    r_good = luc_bat_verifiable_reward(kieu)
    r_bad = luc_bat_verifiable_reward(broken)
    assert r_good > 0.90, f"Expected high reward for Truyen Kieu, got {r_good}"
    assert r_bad < 0.15, f"Expected low reward for broken repetitive verse, got {r_bad}"

    # Verify prefix_lines=2 blocks the malformed-suffix exploit ("mây\ngió" used to score 0.825!)
    exploit = (
        "Trăm năm trong cõi người ta,\n"
        "Chữ tài chữ mệnh khéo là ghét nhau.\n"
        "mây\n"
        "gió\n"
    )
    copy_exploit = (
        "Trăm năm trong cõi người ta,\n"
        "Chữ tài chữ mệnh khéo là ghét nhau.\n"
        "Trăm năm trong cõi người ta,\n"
        "Chữ tài chữ mệnh khéo là ghét nhau.\n"
    )
    assert luc_bat_verifiable_reward(exploit, min_lines=4, prefix_lines=2) < 0.10
    assert luc_bat_verifiable_reward(copy_exploit, min_lines=4, prefix_lines=2) < 0.30
    assert luc_bat_verifiable_reward(kieu, min_lines=4, prefix_lines=2) > 0.90

    torch.manual_seed(2)
    cfg = get_preset("meiiie-micro", vocab_size=64, max_seq_len=32, n_layers=2)
    model = MeiiieV2(cfg)
    opt = build_optimizer(model, use_normuon=True, muon_lr=0.02, adam_lr=3e-3)

    group_in = torch.tensor([[10, 11, 20, 21, 22, 23], [10, 11, 40, 40, 40, 40]])
    group_tgt = torch.tensor([[11, 20, 21, 22, 23, 3], [11, 40, 40, 40, 40, 3]])
    mask = torch.tensor([[0, 1, 1, 1, 1, 1], [0, 1, 1, 1, 1, 1]])
    rewards = torch.tensor([r_good, r_bad])

    with torch.no_grad():
        old_lp = sequence_avg_logp(model, group_in, group_tgt, mask)
    opt.zero_grad()
    loss, stats = grpo_loss(model, group_in, group_tgt, mask, rewards, old_avg_logp=old_lp)
    assert torch.isfinite(loss)
    loss.backward()
    opt.step()
    with torch.no_grad():
        new_lp = sequence_avg_logp(model, group_in, group_tgt, mask)
    # Higher-reward sample's relative log-prob must improve vs lower-reward sample
    assert (new_lp[0] - new_lp[1]) > (old_lp[0] - old_lp[1])


def test_build_sft_curated_clean_and_luc_bat_extractor() -> None:
    from pathlib import Path
    from meiiie.build_sft_data import (
        CURATED_DIALOGUES,
        extract_luc_bat_stanzas,
        load_frozen_eval_prompts,
        overlaps_eval,
    )
    from meiiie.eval_vn import vietnamese_ai_slop_hits

    frozen = load_frozen_eval_prompts(Path(r"D:\Meiiie\assets\eval_prompts\vn_eval_v1.jsonl"))
    assert len(CURATED_DIALOGUES) >= 30
    for tag, u, a in CURATED_DIALOGUES:
        assert vietnamese_ai_slop_hits(a) == 0, f"Curated dialogue contains AI slop: {a}"
        assert not overlaps_eval(u + " " + a, frozen), f"Curated dialogue overlaps frozen eval: {u}"

    sample_doc = (
        "Đoạn văn mở đầu bình thường không phải thơ.\n"
        "Trăm năm trong cõi người ta,\n"
        "Chữ tài chữ mệnh khéo là ghét nhau.\n"
        "Trải qua một cuộc bể dâu,\n"
        "Những điều trông thấy mà đau đớn lòng.\n"
        "Đoạn kết văn xuôi."
    )
    stanzas = extract_luc_bat_stanzas(sample_doc)
    assert len(stanzas) == 1
    assert len(stanzas[0].splitlines()) == 4


def test_post_train_run_sft_and_simpo_stages() -> None:
    from pathlib import Path
    from tokenizers import Tokenizer
    from meiiie.build_sft_data import format_chat
    from meiiie.post_train import run_simpo_stage, run_sft_stage

    tok_path = Path(r"D:\Meiiie\assets\tokenizers\vn-bpe-16384-v2\tokenizer.json")
    if not tok_path.exists():
        return
    tok = Tokenizer.from_file(str(tok_path))
    torch.manual_seed(9)
    cfg = get_preset("meiiie-micro", vocab_size=tok.get_vocab_size(), max_seq_len=128)
    model = MeiiieV2(cfg)
    dev = torch.device("cpu")

    sft_rows = [
        format_chat("<|hoithoai|>", "hello tôi nè", "Chào bạn! Hôm nay bạn thế nào?"),
        format_chat("<|hoithoai|>", "bạn là ai?", "Mình là Meiiie, mô hình tiếng Việt của Neko Core."),
    ]
    r_sft = run_sft_stage(model, tok, sft_rows, sft_rows, dev, steps=4, batch_size=2, lr=2e-3, max_len=64)
    assert r_sft["last_loss"] < r_sft["first_loss"]

    simpo_rows = [
        {
            "prompt_text": sft_rows[0]["prompt_text"],
            "chosen": sft_rows[0]["assistant"],
            "rejected": "Tuyệt vời! Dưới đây là câu trả lời chi tiết. Hy vọng điều này hữu ích cho bạn!",
        }
    ]
    r_simpo = run_simpo_stage(model, tok, simpo_rows, dev, steps=3, batch_size=1, lr=5e-4, max_len=64)
    assert r_simpo["win_rate"] >= 0.0


def test_vn_quality_v2_fixes_plain_literary_bias() -> None:
    from pathlib import Path
    from meiiie.quality_filter import VietnameseQualityScorer

    p1 = Path(r"D:\Meiiie\assets\filters\vn_quality_v1.pkl")
    p2 = Path(r"D:\Meiiie\assets\filters\vn_quality_v2.pkl")
    if not (p1.exists() and p2.exists()):
        return
    v1 = VietnameseQualityScorer.load(p1)
    v2 = VietnameseQualityScorer.load(p2)
    plain_story = (
        "Lão ngồi lặng bên bậc thềm gỗ đã mòn vẹt, mắt nhìn ra khoảng sân ướt nước mưa. "
        "Đôi bàn tay gầy guộc lần mở gói thuốc lào ẩm, lão thở dài một tiếng thật khẽ. "
        "Ngoài bờ tre, tiếng gió xào xạc nghe buồn đến nao lòng."
    )
    spam = "Bán đất nền dự án biệt thự cao cấp ven sông giá rẻ ưu đãi cực sốc, lãi suất vay 0%, liên hệ tư vấn mua ngay hôm nay!"
    s1 = v1.score_batch([plain_story])[0].final_score
    s2 = v2.score_batch([plain_story])[0].final_score
    sp2 = v2.score_batch([spam])[0].final_score
    assert s2 > s1 + 0.15, f"Expected v2 to fix plain-literary bias vs v1: v1={s1:.3f}, v2={s2:.3f}"
    assert sp2 < 0.10, f"Expected v2 to reject real-estate spam cleanly, got {sp2:.3f}"


def test_sft_v3_neftune_cleanup_and_prompt_variants() -> None:
    import random
    from pathlib import Path
    from tokenizers import Tokenizer
    from meiiie.build_sft_data import _is_web_persona_or_byline, _prompt_variants, format_chat, make_rejected
    from meiiie.post_train import run_sft_stage

    variants = _prompt_variants("Truyện Kiều là của ai?")
    assert "Truyện Kiều là của ai?" in variants
    assert "truyện kiều là của ai" in variants
    assert _is_web_persona_or_byline("câu hỏi này sẽ được giải đáp trong nội dung bài viết dưới đây")

    rng = random.Random(7)
    chosen = "Truyện Kiều là kiệt tác thơ Nôm của đại thi hào Nguyễn Du, gồm 3.254 câu thơ lục bát."
    for _ in range(12):
        rej = make_rejected(chosen, rng)
        ratio = len(rej.split()) / max(len(chosen.split()), 1)
        assert 0.65 <= ratio <= 1.35, f"Unbalanced negative length ratio={ratio:.2f}: {rej}"

    tok_path = Path(r"D:\Meiiie\assets\tokenizers\vn-bpe-16384-v2\tokenizer.json")
    if not tok_path.exists():
        return
    tok = Tokenizer.from_file(str(tok_path))
    torch.manual_seed(11)
    cfg = get_preset("meiiie-micro", vocab_size=tok.get_vocab_size(), max_seq_len=128)
    model = MeiiieV2(cfg)
    sft_rows = [
        format_chat("<|hoithoai|>", "truyện kiều là của ai", "Truyện Kiều là kiệt tác của Nguyễn Du."),
        format_chat("<|hoithoai|>", "bạn là ai?", "Mình là Meiiie của Neko Core."),
    ]
    rep = run_sft_stage(model, tok, sft_rows, sft_rows, torch.device("cpu"), steps=20, batch_size=2, lr=2e-3, max_len=64, neftune_alpha=5.0)
    assert len(model.embed._forward_hooks) == 0, "NEFTune forward hook leaked after run_sft_stage!"
    assert rep["best_eval_loss"] is not None
    assert rep["last_loss"] < rep["first_loss"]


def test_bench_vn_vmlu_and_harness_smoke() -> None:
    from pathlib import Path
    from tokenizers import Tokenizer
    from meiiie.bench_vn import eval_vmlu

    tok_path = Path(r"D:\Meiiie\assets\tokenizers\vn-bpe-16384-v2\tokenizer.json")
    if not tok_path.exists():
        return
    tok = Tokenizer.from_file(str(tok_path))
    torch.manual_seed(13)
    cfg = get_preset("meiiie-micro", vocab_size=tok.get_vocab_size(), max_seq_len=128)
    model = MeiiieV2(cfg)
    sample_vmlu = [
        {"id": "01-0001", "question": "Thủ đô Việt Nam là gì?", "choices": ["A. Hà Nội", "B. Đà Nẵng", "C. Huế", "D. Cần Thơ"], "answer": "A"},
        {"id": "01-0002", "question": "Truyện Kiều của ai?", "choices": ["A. Nam Cao", "B. Nguyễn Du", "C. Tô Hoài", "D. Kim Lân"], "answer": "B"},
    ]
    res = eval_vmlu(model, tok, sample_vmlu, torch.device("cpu"), batch_size=2)
    assert res["n_questions"] == 2
    assert 0.0 <= res["vmlu_letter_acc"] <= 100.0
    assert 0.0 <= res["vmlu_cloze_norm_acc"] <= 100.0


def test_multiturn_chat_format_and_v5_sft_and_rep_penalty() -> None:
    from pathlib import Path
    from tokenizers import Tokenizer
    from meiiie.build_sft_data import _is_web_persona_or_byline, overlaps_eval
    from meiiie.chat_format import (
        decode_assistant_reply,
        encode_multiturn_sft,
        format_messages_prompt,
        get_stop_token_ids,
        trim_messages_for_budget,
    )
    from meiiie.post_train import run_sft_stage

    # 1. Symmetric short-prompt overlap & web menu filter
    assert overlaps_eval("truyện kiều là của ai", ["Truyện Kiều là của ai?"])
    assert _is_web_persona_or_byline("Trang chủ > Nhà sách trực tuyến > Chọn tỉnh")

    tok_path = Path(r"D:\Meiiie\assets\tokenizers\vn-bpe-32768-v2\tokenizer.json")
    if not tok_path.exists():
        return
    tok = Tokenizer.from_file(str(tok_path))
    end_id = tok.token_to_id("<|end|>")
    eos_id = tok.token_to_id("<eos>")

    msgs = [
        {"role": "user", "content": "Gọi mình là Huy nhé."},
        {"role": "assistant", "content": "Chào Huy!"},
        {"role": "user", "content": "Đổi sang Khánh đi."},
        {"role": "assistant", "content": "Được rồi, mình gọi bạn là Khánh."},
    ]
    enc = encode_multiturn_sft(tok, msgs, max_len=128)
    assert enc is not None
    ids, mask = enc
    assert len(ids) - 1 == len(mask)
    assert sum(mask) > 0
    # Verify final stop tokens are supervised
    assert ids[-1] == eos_id
    if end_id is not None:
        assert ids[-2] == end_id

    # Verify history trimming preserves the newest correction turn
    trimmed = trim_messages_for_budget(msgs + [{"role": "user", "content": "Tên mình là gì?"}], tok, max_prompt_tokens=24)
    assert trimmed[-1]["content"] == "Tên mình là gì?"
    assert len(trimmed) < len(msgs) + 1

    # Verify decode_assistant_reply truncates cleanly on <|end|>
    raw_ids = tok.encode("Chào Khánh!", add_special_tokens=False).ids + [end_id, eos_id] + tok.encode("rác", add_special_tokens=False).ids
    assert decode_assistant_reply(tok, raw_ids) == "Chào Khánh!"

    # Verify run_sft_stage supports messages[] multi-turn + token-weighted eval + supervised_tokens
    torch.manual_seed(17)
    cfg = get_preset("meiiie-micro", vocab_size=tok.get_vocab_size(), max_seq_len=128)
    model = MeiiieV2(cfg)
    rows = [{"messages": msgs, "domain_tag": "<|hoithoai|>"}] * 2
    rep = run_sft_stage(model, tok, rows, rows, torch.device("cpu"), steps=6, batch_size=2, lr=2e-3, max_len=128)
    assert rep["supervised_tokens"] > 0
    assert rep["dropped_train"] == 0
    assert rep["last_loss"] < rep["first_loss"]

    # Verify generate() supports stop_token_ids cleanly
    p = format_messages_prompt(msgs[:-1], add_generation_prompt=True)
    p_ids = tok.encode(p, add_special_tokens=False).ids
    out = model.generate(
        torch.tensor([p_ids], dtype=torch.long),
        max_new_tokens=8,
        temperature=0.0,
        repetition_penalty=1.15,
        stop_token_ids=get_stop_token_ids(tok),
    )
    assert out.size(1) > len(p_ids)


def test_stage3_unused_shards_and_stage4_multiturn_simpo_and_grpo_kl() -> None:
    import json
    from pathlib import Path
    from tokenizers import Tokenizer
    from meiiie.pack_midtrain import BASE_48_MANIFEST, load_unused_shard_paths
    from meiiie.post_train import luc_bat_verifiable_reward, run_grpo_luc_bat_stage, run_simpo_stage

    # 1. Unused shard pool must be exact 84 shards disjoint from base 48
    if BASE_48_MANIFEST.exists():
        used = set(json.loads(BASE_48_MANIFEST.read_text(encoding="utf-8"))["shard_indices"])
        unused_idx, unused_paths = load_unused_shard_paths()
        assert len(unused_idx) == 84 and len(unused_paths) == 84
        assert len(set(unused_idx) & used) == 0, "Mid-training unused shards overlapped base 48!"

    # 2. Hard -1.0 anti-copying gate on normalized Luc Bat prompt echo
    prefix = "Xuân về hoa nở đầy sân,\nÉn bay ríu rít trong ngần nắng mai."
    echo_poem = f"{prefix}\n{prefix}"
    assert luc_bat_verifiable_reward(echo_poem, min_lines=4, prefix_lines=2) == -1.0

    # 3. Multi-turn SimPO + KL-anchored Dr.GRPO smoke test
    tok_path = Path(r"D:\Meiiie\assets\tokenizers\vn-bpe-32768-v2\tokenizer.json")
    if not tok_path.exists():
        return
    tok = Tokenizer.from_file(str(tok_path))
    torch.manual_seed(17)
    cfg = get_preset("meiiie-micro", vocab_size=tok.get_vocab_size(), max_seq_len=128)
    model = MeiiieV2(cfg)
    mt_pairs = [
        {
            "domain_tag": "<|hoithoai|>",
            "messages": [
                {"role": "user", "content": "Gọi mình là Khang nhé."},
                {"role": "assistant", "content": "Chào Khang."},
                {"role": "user", "content": "Đổi giúp sang Khánh nhé."},
                {"role": "assistant", "content": "Đã đổi sang Khánh."},
                {"role": "user", "content": "Tên mình là gì?"},
            ],
            "chosen": "Tên của bạn là Khánh.",
            "rejected": "Mình là Meiiie.",
        }
    ]
    simpo_rep = run_simpo_stage(model, tok, mt_pairs, torch.device("cpu"), steps=6, batch_size=1, lr=5e-4, max_len=128, beta=2.0, gamma=0.5)
    assert simpo_rep["kept_pairs"] == 1
    assert simpo_rep["mean_margin"] > -5.0

    grpo_rep = run_grpo_luc_bat_stage(
        model,
        tok,
        [{"prefix": prefix}],
        torch.device("cpu"),
        steps=2,
        group_size=2,
        max_new_tokens=12,
        lr=1e-4,
        kl_coef=0.02,
    )
    assert grpo_rep["steps"] == 2
