"""Clean, resumable training loop for Meiiie v2 + built-in Vietnamese CPU A/B verifier."""

from __future__ import annotations

import argparse
import contextlib
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch

from meiiie.config import MeiiieConfig, get_preset
from meiiie.data_clean import iter_clean_parquet
from meiiie.eval_vn import evaluate_bpc
from meiiie.model import MeiiieV2
from meiiie.optim import build_optimizer, safe_fp16_step, safe_step, wsd_lr_multiplier
from meiiie.tokenizer_v2 import ByteFallbackCodec


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_batches(token_ids: list[int], seq_len: int, batch_size: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
    usable = ((len(token_ids) - 1) // (seq_len * batch_size)) * (seq_len * batch_size)
    arr = torch.tensor(token_ids[: usable + 1], dtype=torch.long)
    batches: list[tuple[torch.Tensor, torch.Tensor]] = []
    stride = seq_len * batch_size
    for start in range(0, usable, stride):
        chunk = arr[start : start + stride + 1]
        x = chunk[:-1].view(batch_size, seq_len)
        y = chunk[1:].view(batch_size, seq_len)
        batches.append((x, y))
    return batches


class MemmapPackedDataset:
    """Memory-mapped uint16/uint32 packed token stream for GPU pretraining."""

    def __init__(self, path: str | Path, seq_len: int, dtype: str = "uint16", shuffle_blocks: bool = True) -> None:
        np_dtype = np.uint16 if dtype == "uint16" else np.uint32
        self.tokens = np.memmap(path, mode="r", dtype=np_dtype)
        self.seq_len = seq_len
        self.num_blocks = (len(self.tokens) - 1) // seq_len
        self.windows = np.lib.stride_tricks.sliding_window_view(self.tokens, seq_len + 1)[::seq_len]
        self.stride = 1
        self._pin_bufs: list[torch.Tensor] = []
        self._pin_batch_size = 0
        self._pin_slot = 0
        if shuffle_blocks and self.num_blocks > 3:
            # Deterministic coprime stride mixes all shards uniformly with zero block repetition per epoch
            cand = max(1, (self.num_blocks * 618033) // 1_000_000) | 1
            while math.gcd(cand, self.num_blocks) != 1:
                cand += 2
            self.stride = cand

    def _get_pinned_buffer(self, batch_size: int, sample_dtype: np.dtype) -> torch.Tensor:
        if batch_size != self._pin_batch_size or not self._pin_bufs:
            torch_dtype = torch.from_numpy(np.empty(0, dtype=sample_dtype)).dtype
            self._pin_bufs = [
                torch.empty((batch_size, self.seq_len + 1), dtype=torch_dtype, pin_memory=True)
                for _ in range(2)
            ]
            self._pin_batch_size = batch_size
            self._pin_slot = 0
        buf = self._pin_bufs[self._pin_slot]
        self._pin_slot ^= 1
        return buf

    def sample_batch(self, step: int, batch_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        first = (step * batch_size * self.stride) % self.num_blocks
        blocks = (first + np.arange(batch_size, dtype=np.int64) * self.stride) % self.num_blocks
        packed = self.windows[blocks]
        if device.type == "cuda":
            # Reuse double-buffered pinned host tensor to avoid per-microbatch cudaHostAlloc/Free syncs.
            buf = self._get_pinned_buffer(batch_size, packed.dtype)
            buf.numpy()[:] = packed
            t = buf.to(device, non_blocking=True).long()
        else:
            t = torch.from_numpy(packed.astype(np.int64)).to(device)
        return t[:, :-1], t[:, 1:]


def run_ab_vietnamese_smoke(
    parquet_dir: str = r"D:\Meiiie\data\vietnamese_curated_postfilter_v3_3_exact_dedup_v1\data",
    steps: int = 80,
    seed: int = 20261127,
) -> dict:
    """Matched-seed, matched-data CPU A/B on real Vietnamese prose:
    Vanilla Llama-style + AdamW vs MeiiieV2 (Canon + EngramLite + Block AttnRes + ValueRes + QK-Norm) + NorMuon.
    """
    codec = ByteFallbackCodec()
    train_docs: list[str] = []
    eval_docs: list[str] = []
    for res in iter_clean_parquet(parquet_dir, max_rows=350):
        if not res.kept:
            continue
        if len(eval_docs) < 12 and len(res.text) >= 500:
            eval_docs.append(res.text[:1500])
        elif len(train_docs) < 80:
            train_docs.append(res.text[:2000])
        if len(train_docs) >= 80 and len(eval_docs) >= 12:
            break

    train_ids: list[int] = []
    for d in train_docs:
        train_ids.extend(codec.encode(d, add_eos=True))
    eval_ids: list[int] = []
    for d in eval_docs:
        eval_ids.extend(codec.encode(d, add_eos=True))

    seq_len = 128
    batch_size = 4
    train_batches = make_batches(train_ids, seq_len=seq_len, batch_size=batch_size)
    eval_batches = make_batches(eval_ids, seq_len=seq_len, batch_size=batch_size)[:8]
    # Exact character and byte counts for the evaluated target tokens
    eval_tok_list = [int(t) for _, y in eval_batches for t in y.flatten().tolist()]
    eval_text_decoded = codec.decode(eval_tok_list)
    eval_chars = len(eval_text_decoded)
    eval_bytes = len(eval_text_decoded.encode("utf-8"))

    device = torch.device("cpu")
    arms = {
        "vanilla_llama_adamw": (
            get_preset(
                "meiiie-micro",
                vocab_size=codec.vocab_size,
                max_seq_len=seq_len,
                use_smear_gate=False,
                use_canon=False,
                use_engram=False,
                use_attnres=False,
                use_value_residual=False,
                use_qk_norm=False,
                z_loss_weight=0.0,
            ),
            False,
        ),
        "meiiie_v2_normuon": (
            get_preset(
                "meiiie-micro",
                vocab_size=codec.vocab_size,
                max_seq_len=seq_len,
                use_smear_gate=True,
                use_canon=True,
                use_engram=True,
                use_attnres=True,
                use_value_residual=True,
                use_qk_norm=True,
                z_loss_weight=1e-4,
            ),
            True,
        ),
    }

    summary = {"steps": steps, "seq_len": seq_len, "batch_size": batch_size, "eval_chars": eval_chars, "arms": {}}
    for arm_name, (cfg, use_normuon) in arms.items():
        seed_all(seed)
        model = MeiiieV2(cfg).to(device)
        opt = build_optimizer(model, use_normuon=use_normuon, muon_lr=0.02, adam_lr=1.5e-3, weight_decay=0.02)
        t0 = time.perf_counter()
        first_loss = None
        last_loss = None
        for step in range(steps):
            mult = wsd_lr_multiplier(step, total_steps=steps, warmup_steps=8, decay_steps=16, min_lr_ratio=0.1)
            opt.set_lr_multiplier(mult)
            x, y = train_batches[step % len(train_batches)]
            out = model(x, y)
            loss = out["loss"]
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss in {arm_name} at step {step}")
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ce_val = float(out["ce_loss"].item())
            if first_loss is None:
                first_loss = ce_val
            last_loss = ce_val
        elapsed = time.perf_counter() - t0
        ev = evaluate_bpc(model, eval_batches, eval_chars, eval_bytes, device)
        summary["arms"][arm_name] = {
            "params": model.count_parameters(),
            "first_ce": round(first_loss or 0.0, 4),
            "last_ce": round(last_loss or 0.0, 4),
            "eval_bpc": round(ev["bpc"], 4),
            "eval_bpb": round(ev["bpb"], 4),
            "elapsed_sec": round(elapsed, 2),
            "tok_per_sec": round((steps * batch_size * seq_len) / max(elapsed, 1e-6), 1),
        }
    return summary


def run_ab_loop_vietnamese(
    tokenizer_path: str = r"D:\Meiiie\assets\tokenizers\vn-bpe-16384-v2\tokenizer.json",
    parquet_dir: str = r"D:\Meiiie\data\vietnamese_curated_postfilter_v3_3_exact_dedup_v1\data",
    steps: int = 50,
    seed: int = 20261128,
) -> dict:
    """Matched-depth-FLOPs CPU A/B on real Vietnamese text using vn-bpe-16384-v2:
    Dense 6-layer (num_loops=1) vs Looped 4-layer (1 prelude + 2 middle x 2 loops + 1 coda = 6 active layer passes).
    """
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(tokenizer_path)
    eos_id = tok.token_to_id("<eos>")
    vocab_size = tok.get_vocab_size()

    train_docs: list[str] = []
    eval_docs: list[str] = []
    for res in iter_clean_parquet(parquet_dir, max_rows=400):
        if not res.kept:
            continue
        if len(eval_docs) < 16 and len(res.text) >= 500:
            eval_docs.append(res.text[:1500])
        elif len(train_docs) < 100:
            train_docs.append(res.text[:2000])
        if len(train_docs) >= 100 and len(eval_docs) >= 16:
            break

    train_ids: list[int] = []
    for d in train_docs:
        train_ids.extend(tok.encode(d, add_special_tokens=False).ids + [eos_id])
    eval_ids: list[int] = []
    for d in eval_docs:
        eval_ids.extend(tok.encode(d, add_special_tokens=False).ids + [eos_id])

    seq_len = 128
    batch_size = 4
    train_batches = make_batches(train_ids, seq_len=seq_len, batch_size=batch_size)
    eval_batches = make_batches(eval_ids, seq_len=seq_len, batch_size=batch_size)[:8]
    eval_tok_list = [int(t) for _, y in eval_batches for t in y.flatten().tolist() if int(t) != eos_id]
    eval_text = tok.decode(eval_tok_list)
    eval_chars = len(eval_text)
    eval_bytes = len(eval_text.encode("utf-8"))

    device = torch.device("cpu")
    arms = {
        "dense_6L_1loop": get_preset(
            "meiiie-micro",
            vocab_size=vocab_size,
            d_model=192,
            n_layers=6,
            n_heads=6,
            n_kv_heads=2,
            ffn_hidden=512,
            max_seq_len=seq_len,
            engram_buckets=2048,
            engram_dim=64,
            attnres_block_size=2,
            num_loops=1,
        ),
        "loop_4L_2loops_same_depth": get_preset(
            "meiiie-micro",
            vocab_size=vocab_size,
            d_model=192,
            n_layers=4,
            n_heads=6,
            n_kv_heads=2,
            ffn_hidden=512,
            max_seq_len=seq_len,
            engram_buckets=2048,
            engram_dim=64,
            attnres_block_size=2,
            num_loops=2,
        ),
    }

    summary = {"steps": steps, "seq_len": seq_len, "batch_size": batch_size, "vocab_size": vocab_size, "eval_chars": eval_chars, "arms": {}}
    for arm_name, cfg in arms.items():
        seed_all(seed)
        model = MeiiieV2(cfg).to(device)
        opt = build_optimizer(model, use_normuon=True, muon_lr=0.02, adam_lr=1.5e-3, weight_decay=0.02)
        t0 = time.perf_counter()
        first_ce = None
        last_ce = None
        for step in range(steps):
            mult = wsd_lr_multiplier(step, total_steps=steps, warmup_steps=5, decay_steps=10, min_lr_ratio=0.1)
            opt.set_lr_multiplier(mult)
            x, y = train_batches[step % len(train_batches)]
            out = model(x, y)
            opt.zero_grad()
            out["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ce = float(out["ce_loss"].item())
            if first_ce is None:
                first_ce = ce
            last_ce = ce
        elapsed = time.perf_counter() - t0
        ev = evaluate_bpc(model, eval_batches, eval_chars, eval_bytes, device)
        summary["arms"][arm_name] = {
            "params": model.count_parameters(),
            "first_ce": round(first_ce or 0.0, 4),
            "last_ce": round(last_ce or 0.0, 4),
            "eval_bpc": round(ev["bpc"], 4),
            "eval_bpb": round(ev["bpb"], 4),
            "elapsed_sec": round(elapsed, 2),
        }
    return summary


def train_memmap(args: argparse.Namespace) -> None:
    seed_all(args.seed)
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    cfg = get_preset(args.preset, max_seq_len=args.seq_len, num_loops=args.num_loops)
    model = MeiiieV2(cfg).to(device)
    opt = build_optimizer(model, use_normuon=not args.adamw_only, muon_lr=args.muon_lr, adam_lr=args.adam_lr)

    start_step = 0
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["optimizer"])
        start_step = int(ckpt["step"])

    ds = MemmapPackedDataset(args.train_bin, seq_len=args.seq_len, dtype=args.dtype)
    use_bf16 = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8 and torch.cuda.is_bf16_supported()
    use_fp16 = device.type == "cuda" and not use_bf16
    scaler = torch.amp.GradScaler("cuda", init_scale=4096.0, enabled=use_fp16)
    amp_ctx = (
        torch.autocast("cuda", dtype=torch.bfloat16 if use_bf16 else torch.float16)
        if device.type == "cuda"
        else contextlib.nullcontext()
    )

    cfg.save(out_dir / "config.json")
    t0 = time.perf_counter()
    for step in range(start_step, args.max_steps):
        mult = wsd_lr_multiplier(step, args.max_steps, args.warmup_steps, args.decay_steps, min_lr_ratio=0.0)
        opt.set_lr_multiplier(mult)
        opt.zero_grad()
        acc_ce_t = torch.zeros((), device=device, dtype=torch.float32)
        acc_loss_t = torch.zeros((), device=device, dtype=torch.float32)
        for micro in range(args.grad_accum):
            x, y = ds.sample_batch(step * args.grad_accum + micro, args.micro_batch, device)
            with amp_ctx:
                out = model(x, y, return_logits=False, ignore_index_present=False)
                loss = out["loss"] / args.grad_accum
            if use_fp16:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            acc_ce_t = acc_ce_t + out["ce_loss"].detach().float() / args.grad_accum
            acc_loss_t = acc_loss_t + out["loss"].detach().float() / args.grad_accum
        if use_fp16:
            safe_fp16_step(opt, model, scaler, max_grad_norm=1.0)
        else:
            safe_step(opt, model, max_grad_norm=1.0, loss_tensor=acc_loss_t)

        if (step + 1) % args.log_interval == 0 or step == start_step:
            dt = time.perf_counter() - t0
            toks = (step - start_step + 1) * args.micro_batch * args.grad_accum * args.seq_len
            print(f"step {step+1}/{args.max_steps} | ce={acc_ce_t.item():.4f} | lr_mult={mult:.4f} | {toks/max(dt,1e-6):.0f} tok/s")

        if (step + 1) % args.save_interval == 0 or (step + 1) == args.max_steps:
            torch.save(
                {"step": step + 1, "model": model.state_dict(), "optimizer": opt.state_dict(), "config": cfg.to_dict()},
                out_dir / f"ckpt_step_{step+1}.pt",
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Meiiie v2 pretraining runner.")
    parser.add_argument("--smoke-cpu", action="store_true", help="Run real-Vietnamese CPU A/B verification.")
    parser.add_argument("--ab-loop", action="store_true", help="Run dense vs Loop Transformer CPU A/B with vn-bpe-16384-v2.")
    parser.add_argument("--smoke-steps", type=int, default=80)
    parser.add_argument("--preset", default="meiiie-60m")
    parser.add_argument("--train-bin", default=None)
    parser.add_argument("--output-dir", default="runs/v2_run")
    parser.add_argument("--resume", default=None)
    parser.add_argument("--dtype", default="uint16", choices=["uint16", "uint32"])
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--micro-batch", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--warmup-steps", type=int, default=50)
    parser.add_argument("--decay-steps", type=int, default=150)
    parser.add_argument("--muon-lr", type=float, default=0.015)
    parser.add_argument("--adam-lr", type=float, default=6e-4)
    parser.add_argument("--num-loops", type=int, default=1)
    parser.add_argument("--adamw-only", action="store_true")
    parser.add_argument("--seed", type=int, default=20261127)
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--save-interval", type=int, default=500)
    args = parser.parse_args()

    if args.smoke_cpu:
        report = run_ab_vietnamese_smoke(steps=args.smoke_steps, seed=args.seed)
        print(json.dumps(report, indent=2))
        return

    if args.ab_loop:
        report = run_ab_loop_vietnamese(steps=args.smoke_steps, seed=args.seed)
        print(json.dumps(report, indent=2))
        return

    if not args.train_bin:
        raise SystemExit("Pass --smoke-cpu for local verification or --train-bin for memmap training.")
    train_memmap(args)


if __name__ == "__main__":
    main()
