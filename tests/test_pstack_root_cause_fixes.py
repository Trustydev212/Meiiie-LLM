"""Regression tests for pstack root-cause audit fixes across MuLoCo, eval suite, and post_train."""

from __future__ import annotations

import pathlib
import subprocess
import sys

import torch

from meiiie.config import MeiiieConfig
from meiiie.eval_meiiie_vs_qwen35_suite import CODE_ITEMS, MATH_ITEMS, grade_code_item, grade_math_item
from meiiie.model import MeiiieV2
from meiiie.post_train import _make_adamw
from meiiie.run_muloco_worker import _hub_download_cmd, load_outer_momentum_state, save_outer_momentum_state


def test_math_grader_prefers_explicit_final_answer_over_early_restatement() -> None:
    m7 = next(x for x in MATH_ITEMS if x.item_id == "math_07")
    ans = (
        "Tổng số tuổi hiện nay của hai bố con là 52 tuổi. "
        "Bốn năm nữa tổng là 60, chia 4 phần thì tuổi con lúc đó là 15. "
        "Vậy hiện nay con 11 tuổi. Đáp án: 11."
    )
    res = grade_math_item(m7, ans)
    assert res["passed"] is True, f"Expected 11.0 to pass, got {res}"

    m4 = next(x for x in MATH_ITEMS if x.item_id == "math_04")
    ans4 = "Tổng giá ban đầu là 800 nghìn đồng. Giảm 20% còn 640, giảm thêm 10% khách phải trả 576 nghìn đồng."
    res4 = grade_math_item(m4, ans4)
    assert res4["passed"] is True, f"Expected 576.0 to pass, got {res4}"


def test_code_grader_blocks_dynamic_import_and_file_open() -> None:
    c0 = CODE_ITEMS[0]
    sneaky = f"def {c0.func_name}(*a, **kw):\n    __import__('os').system('echo hi')\n    return 0\n"
    res = grade_code_item(c0, sneaky)
    assert res["passed"] is False
    assert res["error"] == "disallowed_call"


def test_eval_suite_cli_accepts_native_meiiie_ckpt_flag() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "meiiie.eval_meiiie_vs_qwen35_suite", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "--meiiie-ckpt" in proc.stdout
    assert "--tokenizer" in proc.stdout


def test_post_train_adamw_excludes_1d_norms_and_embeddings_from_weight_decay() -> None:
    cfg = MeiiieConfig(
        vocab_size=128,
        d_model=32,
        n_layers=1,
        n_heads=4,
        n_kv_heads=2,
        ffn_hidden=64,
        max_seq_len=16,
        use_engram=False,
    )
    m = MeiiieV2(cfg)
    opt = _make_adamw(m, lr=1e-4, weight_decay=0.01)
    assert len(opt.param_groups) == 2
    decayed = {id(p) for g in opt.param_groups if g["weight_decay"] > 0 for p in g["params"]}
    no_decay = {id(p) for g in opt.param_groups if g["weight_decay"] == 0 for p in g["params"]}
    assert id(m.embed.weight) in no_decay
    assert id(m.final_norm.weight) in no_decay
    assert id(m.layers[0].attn.o_proj.weight) in decayed


def test_muloco_outer_momentum_atomic_and_round_idempotent(tmp_path: pathlib.Path) -> None:
    p = tmp_path / "outer_momentum.pt"
    buf_r2 = {"w": torch.tensor([[1.0, 2.0]])}
    save_outer_momentum_state(p, round_idx=2, buf=buf_r2)
    assert not p.with_name(p.name + ".tmp").exists()

    # Loading for round 3 returns round-2 momentum cleanly
    loaded_r3 = load_outer_momentum_state(p, current_round=3)
    assert loaded_r3 is not None and torch.equal(loaded_r3["w"], buf_r2["w"])

    # Crash-retry idempotency: re-running round 2 must NOT double-apply round-2 momentum
    loaded_retry_r2 = load_outer_momentum_state(p, current_round=2)
    assert loaded_retry_r2 is None


def test_muloco_curl_download_enforces_stall_timeouts(tmp_path: pathlib.Path) -> None:
    cmd = _hub_download_cmd("https://example.workers.dev", "tok", "round_0005_global.pt", tmp_path / "out.dl")
    assert "--connect-timeout" in cmd
    assert "--speed-time" in cmd
    assert "--speed-limit" in cmd
