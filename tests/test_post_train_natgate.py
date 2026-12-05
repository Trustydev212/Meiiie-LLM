"""Verify NIGHT-1 VN naturalness gate integration inside Dr.GRPO-RSI post-training."""
from __future__ import annotations

import torch
from tokenizers import Tokenizer

from meiiie.config import MeiiieConfig
from meiiie.model import MeiiieV2
from meiiie.post_train import run_grpo
from meiiie.vn_naturalness_gate import naturalness_reward_modifier


def test_naturalness_modifier_bounds_and_loop_detection():
    clean = "Mình xếp khăn tắm lót dưới đáy thùng rồi kẹp giữa từng chiếc bát để khi khuân vác không va vào nhau."
    loop = "Không, không, không, không, không, không, không, không, không, không."
    echo_prompt = "Mai mình dọn trọ. Còn một thùng rỗng, mấy cái bát và hai cái khăn tắm. Xếp sao cho bát đỡ vỡ?"
    mod_clean = naturalness_reward_modifier(clean, echo_prompt)
    mod_loop = naturalness_reward_modifier(loop, echo_prompt)
    mod_echo = naturalness_reward_modifier(echo_prompt, echo_prompt)
    assert -0.35 <= mod_clean <= 0.10
    assert mod_loop == -0.35
    assert mod_echo == -0.35
    assert mod_clean > mod_loop


def test_run_grpo_with_naturalness_gate_cpu_smoke():
    tok = Tokenizer.from_file("assets/tokenizers/vn-bpe-32768-v2/tokenizer.json")
    cfg = MeiiieConfig(
        vocab_size=tok.get_vocab_size(),
        d_model=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        ffn_hidden=128,
        max_seq_len=128,
        engram_buckets=256,
        engram_dim=16,
        attnres_block_size=1,
    )
    torch.manual_seed(42)
    model = MeiiieV2(cfg)
    rows = [
        {
            "task_type": "format",
            "prompt": "Viết đúng 2 câu ngắn về buổi sáng ở Hà Nội.",
            "spec": {"exact_sentences": 2},
            "domain_tag": "<|hoithoai|>",
        },
        {
            "task_type": "math",
            "prompt": "Có 6 hộp bút, mỗi hộp 4 cây. Hỏi có tất cả bao nhiêu cây bút? Chỉ ghi số.",
            "spec": {"answer": 24, "tol": 1e-6},
            "domain_tag": "<|hoithoai|>",
        },
    ]
    rep = run_grpo(
        model,
        tok,
        rows,
        device=torch.device("cpu"),
        steps=2,
        group_size=2,
        max_new_tokens=16,
        lr=1e-4,
        kl_coef=0.01,
        seed=20261204,
        use_kv_cache=True,
        use_naturalness_gate=True,
    )
    assert rep["use_naturalness_gate"] is True
    assert rep["steps"] == 2
    assert isinstance(rep["nat_loop_penalties"], int)
    for p in model.parameters():
        assert torch.isfinite(p).all()
