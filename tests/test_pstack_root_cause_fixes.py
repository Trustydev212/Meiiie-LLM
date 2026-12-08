"""Regression tests for pstack root-cause audit fixes across MuLoCo, eval suite, and post_train."""

from __future__ import annotations

import hashlib
import pathlib
import re
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch
import torch.nn.functional as F

from meiiie.config import MeiiieConfig
from meiiie.eval_meiiie_vs_qwen35_suite import CODE_ITEMS, MATH_ITEMS, grade_code_item, grade_math_item
from meiiie.eval_vn import cadence_byte_and_slop_audit, evaluate_cross_lab_bpb_texts
from meiiie.model import BlockAttnRes, MeiiieV2
from meiiie.muloco_drive_sync import pack_int8_delta, unpack_delta, validate_delta_finite
from meiiie.post_train import _make_adamw, grpo_loss, per_token_logp
from meiiie.run_muloco_worker import (
    _hub_download_cmd,
    align_interleaved_cursor,
    compute_disjoint_cursor,
    compute_elastic_quorum,
    load_outer_momentum_state,
    r2_download_parallel,
    resolve_active_workers_estimate,
    resolve_secret_token,
    save_outer_momentum_state,
    sync_metrics_history_from_r2,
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


def test_muloco_coordinator_failover_preserves_k_est_and_metrics_history(tmp_path: pathlib.Path) -> None:
    # 1. Start-of-round Coordinator K_est must NOT drop to 1 when remote heartbeats lag behind round r+1
    assert (
        resolve_active_workers_estimate(
            {"last_workers_merged": 5, "muloco_workers": ["w1", "w2", "w3", "w4", "w5"]},
            last_merged_k=0,
            elastic_k=1,
            expected_workers=1,
        )
        == 5
    )
    assert (
        resolve_active_workers_estimate(
            {"muloco_workers": ["round_0016_delta_w1", "round_0016_delta_w2", "round_0016_delta_w3"]},
            last_merged_k=0,
            elastic_k=1,
            expected_workers=1,
        )
        == 3
    )

    # 2. Local Range-capable R2 mock server verifies parallel Range-GET + failover metrics restore
    payload_bin = bytes((i * 31) % 256 for i in range(9 * 1024 * 1024 + 137))
    metrics_bytes = b'{"round": 15, "eval_ce": 2.1895}\n{"round": 16, "eval_ce": 2.1859}\n'
    blobs = {"round_0017_global.pt": payload_bin, "muloco_metrics.jsonl": metrics_bytes}
    range_hits = 0

    class _MockR2(BaseHTTPRequestHandler):
        def log_message(self, fmt, *a):
            return

        def do_HEAD(self):
            key = self.path[len("/file/") :]
            data = blobs.get(key)
            if data is None:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Accept-Ranges", "bytes")
            self.end_headers()

        def do_GET(self):
            nonlocal range_hits
            key = self.path[len("/file/") :]
            data = blobs.get(key)
            if data is None:
                self.send_response(404)
                self.end_headers()
                return
            rh = self.headers.get("Range")
            if rh:
                m = re.fullmatch(r"bytes=(\d+)-(\d*)", rh.strip())
                assert m is not None
                start = int(m.group(1))
                end = int(m.group(2)) if m.group(2) else len(data) - 1
                chunk = data[start : end + 1]
                range_hits += 1
                self.send_response(206)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
                self.send_header("Content-Length", str(len(chunk)))
                self.end_headers()
                self.wfile.write(chunk)
                return
            self.send_response(200)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockR2)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        base_url = f"http://127.0.0.1:{srv.server_port}"
        dl_path = tmp_path / "round_0017_global.pt"
        r2_download_parallel(base_url, "tok", "round_0017_global.pt", dl_path, chunk_mb=4, workers=3)
        assert range_hits == 3, f"Expected 3 HTTP 206 range chunks, got {range_hits}"
        assert hashlib.sha256(dl_path.read_bytes()).hexdigest() == hashlib.sha256(payload_bin).hexdigest()

        metrics_path = tmp_path / "muloco_metrics.jsonl"
        assert sync_metrics_history_from_r2(base_url, "tok", metrics_path) is True
        assert metrics_path.read_bytes() == metrics_bytes
    finally:
        srv.shutdown()


def test_zero_split_block_attnres_matches_stacked_reference() -> None:
    torch.manual_seed(7)
    mod = BlockAttnRes(d_model=64)
    with torch.no_grad():
        mod.query.normal_(std=0.2)
        mod.norm.weight.uniform_(0.7, 1.3)

    sources_a = [torch.randn(2, 11, 64, requires_grad=True) for _ in range(4)]
    sources_b = [s.detach().clone().requires_grad_(True) for s in sources_a]

    out_fast = mod(sources_a[:3], sources_a[3])
    out_fast.sum().backward()

    # Exact stacked reference
    stacked = torch.stack(sources_b, dim=0)
    normed = mod.norm(stacked)
    logits = torch.einsum("s b t d, d -> s b t", normed.float(), mod.query.float())
    weights = F.softmax(logits, dim=0).to(stacked.dtype)
    out_ref = (stacked * weights.unsqueeze(-1)).sum(dim=0)
    grad_b = torch.autograd.grad(out_ref.sum(), sources_b)

    assert torch.allclose(out_fast, out_ref, atol=1e-5, rtol=1e-5)
    for sa, gb in zip(sources_a, grad_b, strict=True):
        assert sa.grad is not None and torch.allclose(sa.grad, gb, atol=1e-5, rtol=1e-5)


def test_rollout_kv_cache_and_train_per_token_logp_exact_parity() -> None:
    """MiniMax Forge V2.0 invariant: cached rollout token logprobs must match training per_token_logp."""
    torch.manual_seed(123)
    cfg = MeiiieConfig(
        vocab_size=128,
        d_model=64,
        n_layers=4,
        n_heads=4,
        n_kv_heads=2,
        ffn_hidden=128,
        max_seq_len=32,
        engram_buckets=256,
        engram_dim=32,
        attnres_block_size=2,
        fused_projections=True,
    )
    model = MeiiieV2(cfg).eval()
    prompt = torch.randint(4, 120, (1, 7), dtype=torch.long)

    # Autoregressive cached rollout collecting per-step logprobs
    rollout_tokens: list[int] = []
    rollout_lps: list[float] = []
    with torch.no_grad():
        logits, kv = model.forward_step(prompt, None, respect_doc_boundaries=False, last_token_only=True)
        for _ in range(8):
            lp_vec = F.log_softmax(logits[:, -1, :].float(), dim=-1)
            tok_id = int(torch.argmax(lp_vec, dim=-1).item())
            rollout_tokens.append(tok_id)
            rollout_lps.append(float(lp_vec[0, tok_id].item()))
            next_t = torch.tensor([[tok_id]], dtype=torch.long)
            logits, kv = model.forward_step(next_t, kv, respect_doc_boundaries=False, last_token_only=True)

        full_seq = torch.cat([prompt, torch.tensor([rollout_tokens], dtype=torch.long)], dim=1)
        train_lps = per_token_logp(model, full_seq[:, :-1], full_seq[:, 1:], respect_doc_boundaries=False)
        gen_train_lps = train_lps[0, prompt.size(1) - 1 :]

    rollout_t = torch.tensor(rollout_lps, dtype=torch.float32)
    max_diff = float((gen_train_lps - rollout_t).abs().max().item())
    assert max_diff < 1e-4, f"Rollout-train logprob divergence too high: {max_diff}"


def test_cispo_preserves_bounded_gradient_when_ppo_clips_to_zero() -> None:
    """MiniMax CISPO must keep non-zero bounded gradient on clipped-ratio tokens where PPO/GRPO zeros it out."""
    dummy_ids = torch.zeros((2, 4), dtype=torch.long)
    mask = torch.ones((2, 4), dtype=torch.long)
    rewards = torch.tensor([1.0, 0.0], dtype=torch.float32)  # adv = [+0.5, -0.5]
    # Ratio = exp(+1.2) ~= 3.32 >> 1.28 (clips upper bound on row 0 where adv > 0)
    old_lp = torch.full((2, 4), -2.0, dtype=torch.float32)

    cur_ppo = torch.tensor([[-0.8, -0.8, -0.8, -0.8], [-2.0, -2.0, -2.0, -2.0]], requires_grad=True)
    loss_ppo, _ = grpo_loss(
        torch.nn.Identity(),
        dummy_ids,
        dummy_ids,
        mask,
        rewards,
        old_token_logp=old_lp,
        clip_eps=0.2,
        clip_eps_high=0.28,
        use_dr_grpo=True,
        use_cispo=False,
        max_tokens_norm=4.0,
        current_token_logp=cur_ppo,
    )
    loss_ppo.backward()
    assert cur_ppo.grad is not None
    # Standard PPO/GRPO completely kills gradient on clipped positive-advantage tokens!
    assert torch.allclose(cur_ppo.grad[0], torch.zeros(4))

    cur_cispo = torch.tensor([[-0.8, -0.8, -0.8, -0.8], [-2.0, -2.0, -2.0, -2.0]], requires_grad=True)
    loss_cispo, metrics = grpo_loss(
        torch.nn.Identity(),
        dummy_ids,
        dummy_ids,
        mask,
        rewards,
        old_token_logp=old_lp,
        clip_eps=0.2,
        clip_eps_high=0.28,
        use_dr_grpo=True,
        use_cispo=True,
        max_tokens_norm=4.0,
        current_token_logp=cur_cispo,
    )
    loss_cispo.backward()
    assert cur_cispo.grad is not None
    assert metrics["cispo"] == 1.0
    # CISPO keeps exact bounded gradient: -(1.28 * 0.5) / (2 * 4) = -0.08
    expected_row0 = torch.full((4,), -(1.28 * 0.5) / 8.0)
    assert torch.allclose(cur_cispo.grad[0], expected_row0, atol=1e-6)


def test_cadence_byte_and_slop_audit_catches_invisible_chars_and_ai_tells() -> None:
    clean_vn = "Trời chiều đổ mưa lất phất. Lão đứng tựa cột hiên, ngó ra khoảng sân ướt mà im lặng."
    ok_res = cadence_byte_and_slop_audit(clean_vn)
    assert ok_res["passed"] is True
    assert ok_res["issues"] == []

    poisoned = (
        "### Tổng quan\n**Kết luận:** Trong bối cảnh hiện nay\u200b, điều này không chỉ quan trọng, "
        "mà còn đóng vai trò then chốt trong việc tạo nên bức tranh toàn cảnh \u2014 rất sâu sắc."
    )
    bad_res = cadence_byte_and_slop_audit(poisoned)
    assert bad_res["passed"] is False
    assert bad_res["invisible_count"] == 1
    assert bad_res["em_dash_count"] == 1
    assert bad_res["ai_slop_hits"] >= 3
    assert bad_res["markdown_hits"] == 2
    assert "\u200b" not in bad_res["sanitized"]


def test_cross_lab_bpb_evaluator_works_for_meiiie_and_hf_style_models() -> None:
    torch.manual_seed(99)
    cfg = MeiiieConfig(
        vocab_size=260,
        d_model=32,
        n_layers=1,
        n_heads=4,
        n_kv_heads=2,
        ffn_hidden=64,
        max_seq_len=32,
        use_engram=False,
    )
    model = MeiiieV2(cfg).eval()
    texts = ["Hôm nay trời nhẹ lên cao, tôi buồn không hiểu vì sao tôi buồn."]

    def byte_encode(s: str) -> list[int]:
        return [b + 4 for b in s.encode("utf-8")]

    res_meiiie = evaluate_cross_lab_bpb_texts(model, byte_encode, texts, torch.device("cpu"), max_seq_len=16)
    assert res_meiiie["bpb"] > 0.0
    assert res_meiiie["total_bytes"] == len(texts[0].encode("utf-8"))
    assert res_meiiie["total_tokens"] == len(texts[0].encode("utf-8")) - 1

    # Verify HuggingFace-style `.logits` object output matches identically
    class _HFWrap(torch.nn.Module):
        def __init__(self, inner: torch.nn.Module) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, x: torch.Tensor):
            class _Out:
                logits = self.inner(x)["logits"]

            return _Out()

    res_hf = evaluate_cross_lab_bpb_texts(_HFWrap(model), byte_encode, texts, torch.device("cpu"), max_seq_len=16)
    assert abs(res_hf["bpb"] - res_meiiie["bpb"]) < 1e-6
