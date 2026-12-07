"""Empirical Blackwell sm_120 A/B Speed & Numerical Parity Benchmark for Meiiie-1B v4.

Tests candidate kernel/compiler/quantization/batch configs side-by-side on the exact
Meiiie-1B v4 (991.05M) architecture with fixed deterministic inputs, reporting:
  - exact forward+backward+NorMuon step tok/s (after warmup)
  - peak VRAM (GiB)
  - numerical CE parity vs baseline (and Triton Canon4 max abs error vs PyTorch reference)
"""

from __future__ import annotations

import gc
import json
import time
from typing import Any

import torch

from meiiie.config import get_preset
from meiiie.model import MeiiieV2
from meiiie.optim import build_optimizer, safe_step
from meiiie.run_muloco_worker import _apply_quant_training
from meiiie.triton_ops import canon4_reference, triton_canon4


def verify_triton_canon4_cuda(device: torch.device) -> dict[str, Any]:
    torch.manual_seed(123)
    x = torch.randn(4, 256, 2048, device=device, dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(2048, 4, device=device, dtype=torch.float32, requires_grad=True)
    b = torch.randn(2048, device=device, dtype=torch.float32, requires_grad=True)
    grad_out = torch.randn_like(x)

    y_ref = canon4_reference(x, w, b)
    y_ref.backward(grad_out)

    x2 = x.detach().clone().requires_grad_(True)
    w2 = w.detach().clone().requires_grad_(True)
    b2 = b.detach().clone().requires_grad_(True)
    y_tri = triton_canon4(x2, w2, b2)
    y_tri.backward(grad_out)

    return {
        "fwd_max_err": round(float((y_ref - y_tri).abs().max().item()), 6),
        "dx_max_err": round(float((x.grad - x2.grad).abs().max().item()), 6),
        "dw_max_err": round(float((w.grad - w2.grad).abs().max().item()), 5),
        "db_max_err": round(float((b.grad - b2.grad).abs().max().item()), 5),
    }


def bench_one(
    name: str,
    *,
    fp8: str,
    compile_mode: str,
    fused_ce: str,
    triton_canon: bool,
    mb: int,
    ga: int,
    ckpt_blocks: bool = False,
    ckpt_every: int = 1,
    warmup_steps: int = 2,
    meas_steps: int = 3,
) -> dict[str, Any]:
    device = torch.device("cuda")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    torch.manual_seed(2026)

    try:
        cfg = get_preset("meiiie-1b-v4", max_seq_len=2048)
        raw_model = MeiiieV2(cfg).to(device)
        raw_model.use_liger_ce = fused_ce == "liger"
        raw_model.use_triton_canon = triton_canon
        raw_model.checkpoint_blocks = ckpt_blocks
        raw_model.checkpoint_every = ckpt_every

        applied_q = _apply_quant_training(raw_model, fp8) if fp8 != "none" else "none"
        opt = build_optimizer(raw_model, use_normuon=True, muon_lr=0.008, adam_lr=3e-4)
        model = torch.compile(raw_model, mode=compile_mode, dynamic=False)

        x = torch.randint(0, cfg.vocab_size, (mb, 2048), device=device, dtype=torch.long)
        y = torch.randint(0, cfg.vocab_size, (mb, 2048), device=device, dtype=torch.long)
        amp_ctx = torch.autocast("cuda", dtype=torch.bfloat16)

        def _one_step() -> float:
            opt.zero_grad(set_to_none=True)
            acc = torch.zeros((), device=device, dtype=torch.float32)
            for _ in range(ga):
                with amp_ctx:
                    out = model(x, y, respect_doc_boundaries=False, ignore_index_present=False, return_logits=False, chunk_tokens=16384)
                    loss = out["loss"] / ga
                loss.backward()
                acc = acc + out["ce_loss"].detach().float() / ga
            safe_step(opt, raw_model, max_grad_norm=1.0, loss_tensor=acc)
            return float(acc.item())

        t_w0 = time.perf_counter()
        first_ce = 0.0
        for i in range(warmup_steps):
            c = _one_step()
            if i == 0:
                first_ce = c
        torch.cuda.synchronize(device)
        warmup_sec = time.perf_counter() - t_w0

        t0 = time.perf_counter()
        for _ in range(meas_steps):
            _one_step()
        torch.cuda.synchronize(device)
        dt = time.perf_counter() - t0
        toks = meas_steps * mb * ga * 2048
        tps = toks / dt
        vram_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
        res = {
            "name": name,
            "ok": True,
            "quant": applied_q,
            "tok_s": round(tps, 1),
            "sec_per_step": round(dt / meas_steps, 2),
            "vram_gib": round(vram_gb, 2),
            "warmup_s": round(warmup_sec, 1),
            "step0_ce": round(first_ce, 4),
        }
    except Exception as exc:
        res = {"name": name, "ok": False, "error": f"{type(exc).__name__}: {str(exc)[:180]}"}
    finally:
        for obj_name in ("model", "raw_model", "opt", "x", "y"):
            if obj_name in locals():
                del locals()[obj_name]
        gc.collect()
        torch.cuda.empty_cache()
    return res


def main() -> None:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    print("GPU:", torch.cuda.get_device_name(device), "cap:", torch.cuda.get_device_capability(device), flush=True)
    print("Triton Canon4 CUDA parity:", json.dumps(verify_triton_canon4_cuda(device)), flush=True)

    # Full 262,144 tok/step (mb*ga=128) or near-exact equivalent for apples-to-apples step timing
    configs = [
        ("baseline_fp8_tensorwise_mb8", dict(fp8="tensorwise", compile_mode="default", fused_ce="chunked", triton_canon=False, mb=8, ga=16)),
        ("plus_triton_canon_mb8", dict(fp8="tensorwise", compile_mode="default", fused_ce="chunked", triton_canon=True, mb=8, ga=16)),
        ("plus_liger_ce_mb8", dict(fp8="tensorwise", compile_mode="default", fused_ce="liger", triton_canon=True, mb=8, ga=16)),
        ("liger_ce_mb10_ga13", dict(fp8="tensorwise", compile_mode="default", fused_ce="liger", triton_canon=True, mb=10, ga=13)),
        ("mxfp8_cublas_mb8", dict(fp8="mxfp8_cublas", compile_mode="default", fused_ce="chunked", triton_canon=True, mb=8, ga=16)),
        ("fp8_rowwise_mb8", dict(fp8="rowwise", compile_mode="default", fused_ce="chunked", triton_canon=True, mb=8, ga=16)),
        ("max_autotune_nocg_mb8", dict(fp8="tensorwise", compile_mode="max-autotune-no-cudagraphs", fused_ce="chunked", triton_canon=True, mb=8, ga=16)),
        ("selckpt4_liger_mb16_ga8", dict(fp8="tensorwise", compile_mode="default", fused_ce="liger", triton_canon=True, mb=16, ga=8, ckpt_blocks=True, ckpt_every=4)),
    ]
    results = []
    for name, kw in configs:
        r = bench_one(name, **kw)
        results.append(r)
        print("BENCH:", json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
