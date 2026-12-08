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
    grad_accum: int,
    seq_len: int,
    compile_mode: str,
    triton_canon: bool = True,
    ce_chunk_tokens: int = 16384,
    warmup_iters: int = 2,
    measure_iters: int = 4,
) -> dict[str, Any]:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    device = torch.device("cuda")

    cfg = get_preset(preset, max_seq_len=seq_len)
    raw = MeiiieV2(cfg).to(device)
    raw.use_liger_ce = fused_ce == "liger"
    raw.use_triton_canon = bool(triton_canon)

    if fp8 != "none":
        from torchao.float8 import Float8LinearConfig, convert_to_float8_training

        fp8_cfg = Float8LinearConfig.from_recipe_name(fp8)

        def _f(mod: torch.nn.Module, fqn: str) -> bool:
            if not isinstance(mod, torch.nn.Linear):
                return False
            if fqn.startswith(("embed", "lm_head", "engram")):
                return False
            return (mod.in_features % 32 == 0) and (mod.out_features % 32 == 0)

        convert_to_float8_training(raw, config=fp8_cfg, module_filter_fn=_f)

    opt = build_optimizer(raw, use_normuon=True, muon_lr=0.008, adam_lr=3e-4)
    if compile_mode in {"max-autotune", "max-autotune-no-cudagraphs"}:
        try:
            import torch._inductor.config as inductor_cfg

            inductor_cfg.epilogue_fusion = True
            inductor_cfg.aggressive_fusion = True
        except Exception:
            pass
    mod = torch.compile(raw, mode=compile_mode, dynamic=False) if compile_mode != "eager" else raw

    x = torch.randint(0, cfg.vocab_size, (micro_batch, seq_len), device=device, dtype=torch.long)
    y = torch.randint(0, cfg.vocab_size, (micro_batch, seq_len), device=device, dtype=torch.long)
    chunk_tok = int(ce_chunk_tokens)

    def _step(
        m: torch.nn.Module,
        r: torch.nn.Module,
        o: Any,
        bx: torch.Tensor,
        by: torch.Tensor,
    ) -> float:
        o.zero_grad(set_to_none=True)
        last_ce = None
        for _ in range(grad_accum):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = m(
                    bx,
                    by,
                    respect_doc_boundaries=False,
                    ignore_index_present=False,
                    return_logits=False,
                    chunk_tokens=chunk_tok,
                )
                loss = out["loss"] / grad_accum
            loss.backward()
            last_ce = out["ce_loss"].detach()
        torch.nn.utils.clip_grad_norm_(r.parameters(), 1.0)
        o.step()
        return float(last_ce.item()) if last_ce is not None else 0.0

    label = (
        f"fp8={fp8}|ce={fused_ce}(ch={chunk_tok})|mb={micro_batch},ga={grad_accum}"
        f"|canon={int(triton_canon)}|compile={compile_mode}"
    )
    try:
        ce_val = 0.0
        t_warm = time.perf_counter()
        for _ in range(warmup_iters):
            ce_val = _step(mod, raw, opt, x, y)
        torch.cuda.synchronize()
        warm_sec = time.perf_counter() - t_warm
        t0 = time.perf_counter()
        for _ in range(measure_iters):
            ce_val = _step(mod, raw, opt, x, y)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        toks = measure_iters * micro_batch * grad_accum * seq_len
        peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
        return {
            "label": label,
            "ok": True,
            "tok_s": round(toks / max(dt, 1e-6), 1),
            "sec_per_step": round(dt / max(measure_iters, 1), 3),
            "warmup_sec": round(warm_sec, 1),
            "peak_vram_gb": round(peak_gb, 2),
            "ce_loss": round(ce_val, 4),
        }
    except Exception as exc:
        return {
            "label": label,
            "ok": False,
            "error": str(exc)[:260],
        }
    finally:
        del mod, raw, opt, x, y
        gc.collect()
        torch.cuda.empty_cache()


def main() -> None:
    p = argparse.ArgumentParser(description="Empirical Blackwell sm_120 Benchmark for Meiiie-1B v4 (exact 262,144 tok/step)")
    p.add_argument("--preset", default="meiiie-1b-v4")
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--include-autotune", action="store_true", default=True)
    p.add_argument("--no-autotune", dest="include_autotune", action="store_false")
    args = p.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = True
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")

    configs: list[tuple[str, str, int, int, str, int]] = [
        ("tensorwise", "chunked", 8, 16, "default", 16384),
        ("tensorwise", "liger", 8, 16, "default", 16384),
        ("tensorwise", "liger", 16, 8, "default", 16384),
        ("tensorwise", "chunked", 16, 8, "default", 4096),
    ]
    if args.include_autotune:
        configs.append(("tensorwise", "liger", 16, 8, "max-autotune-no-cudagraphs", 16384))
    results = []
    for fp8, ce, mb, ga, cm, ch in configs:
        res = bench_one_config(
            preset=args.preset,
            fp8=fp8,
            fused_ce=ce,
            micro_batch=mb,
            grad_accum=ga,
            seq_len=args.seq_len,
            compile_mode=cm,
            triton_canon=True,
            ce_chunk_tokens=ch,
        )
        results.append(res)
        print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
