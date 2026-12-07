"""Empirical Blackwell sm_120 Throughput & VRAM Micro-Benchmark for Meiiie-1B v4.

Measures exact tokens/sec, peak VRAM (GiB), and finite CE loss across combinations of:
  - Precision: BF16 vs TorchAO FP8 tensorwise vs TorchAO FP8 rowwise
  - LM-head CE: PyTorch chunked CE vs Liger-Kernel Triton FusedLinearCrossEntropyLoss
  - Micro-batch size: 8 vs 16 (seq_len=2048)
  - torch.compile mode: default vs max-autotune-no-cudagraphs

Run on RTX PRO 6000 Blackwell 96 GB (~2-3 minutes total) so we choose the empirically fastest
training recipe with zero guesswork before resuming Meiiie-1B v4!
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from typing import Any

import torch

from meiiie.config import get_preset
from meiiie.model import MeiiieV2
from meiiie.optim import build_optimizer


def bench_one_config(
    *,
    preset: str,
    fp8: str,
    fused_ce: str,
    micro_batch: int,
    seq_len: int,
    compile_mode: str,
    warmup_iters: int = 3,
    measure_iters: int = 8,
) -> dict[str, Any]:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    device = torch.device("cuda")

    cfg = get_preset(preset, max_seq_len=seq_len)
    raw = MeiiieV2(cfg).to(device)
    raw.use_liger_ce = fused_ce == "liger"

    if fp8 != "none":
        from torchao.float8 import Float8LinearConfig, convert_to_float8_training

        fp8_cfg = Float8LinearConfig.from_recipe_name(fp8)

        def _f(mod: torch.nn.Module, fqn: str) -> bool:
            if not isinstance(mod, torch.nn.Linear):
                return False
            if fqn.startswith(("embed", "lm_head", "engram")):
                return False
            return (mod.in_features % 16 == 0) and (mod.out_features % 16 == 0)

        convert_to_float8_training(raw, config=fp8_cfg, module_filter_fn=_f)

    opt = build_optimizer(raw, use_normuon=True, muon_lr=0.008, adam_lr=3e-4)
    mod = torch.compile(raw, mode=compile_mode, dynamic=False) if compile_mode != "eager" else raw

    x = torch.randint(0, cfg.vocab_size, (micro_batch, seq_len), device=device, dtype=torch.long)
    y = torch.randint(0, cfg.vocab_size, (micro_batch, seq_len), device=device, dtype=torch.long)
    chunk_tok = micro_batch * seq_len

    def _step() -> float:
        opt.zero_grad()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = mod(x, y, respect_doc_boundaries=False, ignore_index_present=False, return_logits=False, chunk_tokens=chunk_tok)
            loss = out["loss"]
        loss.backward()
        opt.step()
        return float(out["ce_loss"].detach().item())

    try:
        ce_val = 0.0
        for _ in range(warmup_iters):
            ce_val = _step()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(measure_iters):
            ce_val = _step()
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        toks = measure_iters * micro_batch * seq_len
        peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
        return {
            "label": f"fp8={fp8}|ce={fused_ce}|mb={micro_batch}|compile={compile_mode}",
            "ok": True,
            "tok_s": round(toks / max(dt, 1e-6), 1),
            "peak_vram_gb": round(peak_gb, 2),
            "ce_loss": round(ce_val, 4),
        }
    except Exception as exc:
        return {
            "label": f"fp8={fp8}|ce={fused_ce}|mb={micro_batch}|compile={compile_mode}",
            "ok": False,
            "error": str(exc)[:220],
        }
    finally:
        del mod, raw, opt, x, y
        gc.collect()
        torch.cuda.empty_cache()


def main() -> None:
    p = argparse.ArgumentParser(description="Empirical Blackwell sm_120 Benchmark for Meiiie-1B v4")
    p.add_argument("--preset", default="meiiie-1b-v4")
    p.add_argument("--seq-len", type=int, default=2048)
    args = p.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
    torch.set_float32_matmul_precision("high")

    configs = [
        ("tensorwise", "chunked", 8, "default"),
        ("tensorwise", "liger", 8, "default"),
        ("tensorwise", "liger", 16, "default"),
        ("rowwise", "liger", 16, "default"),
        ("none", "liger", 16, "default"),
        ("tensorwise", "liger", 16, "max-autotune-no-cudagraphs"),
    ]
    results = []
    for fp8, ce, mb, cm in configs:
        res = bench_one_config(
            preset=args.preset,
            fp8=fp8,
            fused_ce=ce,
            micro_batch=mb,
            seq_len=args.seq_len,
            compile_mode=cm,
        )
        results.append(res)
        print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
