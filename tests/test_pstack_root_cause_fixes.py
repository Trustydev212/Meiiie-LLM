"""Regression tests for pstack root-cause audit fixes across MuLoCo, eval suite, and post_train."""

from __future__ import annotations

import pathlib
import subprocess
import sys

import torch

from meiiie.config import MeiiieConfig
from meiiie.eval_meiiie_vs_qwen35_suite import CODE_ITEMS, MATH_ITEMS, grade_code_item, grade_math_item
from meiiie.model import MeiiieV2
from meiiie.muloco_drive_sync import pack_int8_delta, unpack_delta, validate_delta_finite
from meiiie.post_train import _make_adamw
from meiiie.run_muloco_worker import (
    _hub_download_cmd,
    align_interleaved_cursor,
    compute_disjoint_cursor,
    compute_elastic_quorum,
    load_outer_momentum_state,
    resolve_secret_token,
    save_outer_momentum_state,
    update_ema_state_fp32,
)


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


def test_int8_pseudo_gradient_pack_unpack_accuracy_and_legacy_compat() -> None:
    torch.manual_seed(42)
    raw_delta = {
        "layers.0.attn.o_proj.weight": torch.randn(128, 256) * 0.01,
        "layers.0.attn_norm.weight": torch.randn(256) * 0.005,
    }
    packed = pack_int8_delta(raw_delta)
    assert isinstance(packed["layers.0.attn.o_proj.weight"], dict)
    assert packed["layers.0.attn.o_proj.weight"]["q"].dtype == torch.int8
    # 1D RMSNorm must remain exact FP32
    assert isinstance(packed["layers.0.attn_norm.weight"], torch.Tensor)
    assert packed["layers.0.attn_norm.weight"].dtype == torch.float32

    restored = unpack_delta({"delta_format": "int8_rowwise", "delta": packed})
    assert torch.equal(restored["layers.0.attn_norm.weight"], raw_delta["layers.0.attn_norm.weight"])
    rel_err = (restored["layers.0.attn.o_proj.weight"] - raw_delta["layers.0.attn.o_proj.weight"]).norm() / raw_delta[
        "layers.0.attn.o_proj.weight"
    ].norm()
    assert float(rel_err) < 0.015, f"INT8 relative error too high: {rel_err}"

    # Legacy BF16 payload unpacks transparently
    legacy = unpack_delta({"delta": {"w": torch.ones(4, 4, dtype=torch.bfloat16)}})
    assert legacy["w"].dtype == torch.bfloat16


def test_validate_delta_finite_quarantines_nan_inf_and_missing_keys() -> None:
    good = {"w": torch.ones(4, 4), "b": torch.zeros(4)}
    ok, _ = validate_delta_finite(good, {"w", "b"})
    assert ok is True

    bad_nan = {"w": torch.tensor([[1.0, float("nan")]]), "b": torch.zeros(4)}
    ok_nan, reason_nan = validate_delta_finite(bad_nan, {"w", "b"})
    assert ok_nan is False and "non-finite" in reason_nan

    ok_missing, reason_missing = validate_delta_finite({"w": torch.ones(4, 4)}, {"w", "b"})
    assert ok_missing is False and "missing" in reason_missing


def test_elastic_quorum_scales_1_to_5_and_auto_evicts_stale_gpu() -> None:
    now = 1_000_000.0
    # 5 GPUs join Round 10 dynamically (w1..w5)
    hbs = [
        {"worker_id": f"w{i}", "round": 10, "status": "training", "ts": now - 20.0}
        for i in range(1, 6)
    ]
    target, roster = compute_elastic_quorum(hbs, current_round=10, found_worker_ids={"w1"}, now_ts=now, stale_sec=240.0, min_workers=1)
    assert target == 5
    assert roster == ["w1", "w2", "w3", "w4", "w5"]

    # w2 exhausts CU and stops heartbeating (>240s stale); w5 already exited gracefully -> shrinks cleanly to 3
    hbs[1]["ts"] = now - 300.0
    hbs[4]["status"] = "exited"
    target2, roster2 = compute_elastic_quorum(hbs, current_round=10, found_worker_ids={"w1"}, now_ts=now, stale_sec=240.0, min_workers=1)
    assert target2 == 3
    assert roster2 == ["w1", "w3", "w4"]


def test_interleaved_8_slot_sharding_has_zero_collision_across_epoch() -> None:
    seen: set[int] = set()
    for rank in range(8):
        cur = compute_disjoint_cursor(
            base_cursor=104000,
            worker_rank=rank,
            round_idx=6,
            local_steps=500,
            grad_accum=16,
            data_shards=8,
        )
        assert cur % 8 == rank
        assert align_interleaved_cursor(cur + 3, rank, 8) % 8 == rank
        for _ in range(2000):
            assert cur not in seen, f"Data collision at micro-batch {cur} for rank={rank}"
            seen.add(cur)
            cur += 8


def test_secret_token_resolution_prefers_file_and_env(tmp_path: pathlib.Path, monkeypatch) -> None:
    tok_file = tmp_path / ".tok"
    tok_file.write_text("file_secret_123\n", encoding="utf-8")
    monkeypatch.setenv("MEIIIE_TEST_TOK", "env_secret_456")
    assert resolve_secret_token("cli_tok", str(tok_file), "MEIIIE_TEST_TOK") == "file_secret_123"
    assert resolve_secret_token("cli_tok", "", "MEIIIE_TEST_TOK") == "env_secret_456"
    monkeypatch.delenv("MEIIIE_TEST_TOK")
    assert resolve_secret_token("cli_tok", "", "MEIIIE_TEST_TOK") == "cli_tok"


def test_outer_ema_update_tracks_merged_fp32_weights() -> None:
    sd1 = {"w": torch.full((4, 4), 10.0)}
    sd2 = {"w": torch.full((4, 4), 20.0)}
    ema = update_ema_state_fp32(None, sd1, decay=0.8)
    assert torch.allclose(ema["w"], sd1["w"])
    ema = update_ema_state_fp32(ema, sd2, decay=0.8)
    assert torch.allclose(ema["w"], torch.full((4, 4), 12.0))
