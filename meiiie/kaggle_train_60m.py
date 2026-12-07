"""Ready-to-run resumable GPU trainer for Meiiie v2 (Kaggle 2xT4 or Colab/Cloud 1xA100/H100).

Supports:
- Single GPU or DDP via `torchrun --nproc_per_node=2 -m meiiie.kaggle_train_60m ...`
- WSD schedule + NorMuon (Cautious WD, BF16 NS) / Fused AdamW + BF16/FP16 autocast
- Atomic pre-step nonfinite guards (`safe_step` / `safe_fp16_step`) before any optimizer/EMA write
- Atomic crash-safe checkpoints with full resume state (EMA, stream cursors, RNG) and raw-vs-EMA selection
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from meiiie.config import MeiiieConfig, get_preset
from meiiie.eval_vn import evaluate_generation_surface
from meiiie.model import MeiiieV2, expand_engram_state_dict
from meiiie.optim import build_optimizer, safe_fp16_step, safe_step, wsd_lr_multiplier
from meiiie.train import MemmapPackedDataset, seed_all

PROBE_PROMPTS = [
    "<|tanvan|>Chiều cuối thu, cơn mưa rào vừa tạnh để lại mùi đất ẩm nồng dọc con ngõ nhỏ lát gạch nghiêng.",
    "<|tho|>Trăng lên gác mái hiên nhà,\nGió thu khe khẽ qua tà áo nâu.\n",
    "<|hoithoai|><|user|>Giải thích ngắn gọn sự khác nhau giữa từ láy và từ ghép trong tiếng Việt.<|end|><|assistant|>",
]


def setup_distributed() -> tuple[int, int, int, torch.device]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        dist.init_process_group(backend="nccl" if torch.cuda.is_available() else "gloo")
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device(f"cuda:{local_rank}")
        else:
            device = torch.device("cpu")
        return rank, world_size, local_rank, device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return 0, 1, 0, device


def _atomic_torch_save(payload: dict, target_path: Path) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(target_path.name + ".tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, target_path)


def _atomic_write_json(data: dict, target_path: Path) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(target_path.name + ".tmp")
    tmp_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp_path, target_path)


@torch.no_grad()
def evaluate_ce_only(
    raw_model: MeiiieV2,
    eval_ds: MemmapPackedDataset,
    device: torch.device,
    eval_batches: int = 32,
) -> float:
    raw_model.eval()
    eval_ctx = (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if (device.type == "cuda" and torch.cuda.is_bf16_supported())
        else contextlib.nullcontext()
    )
    losses = []
    for i in range(eval_batches):
        x, y = eval_ds.sample_batch(i, batch_size=4, device=device)
        with eval_ctx:
            out = raw_model(x, y, respect_doc_boundaries=False, ignore_index_present=False, return_logits=False)
        losses.append(out["ce_loss"])
    raw_model.train()
    return round(torch.stack(losses).mean().item(), 4) if losses else 0.0


@torch.no_grad()
def run_eval_and_probes(
    raw_model: MeiiieV2,
    eval_ds: MemmapPackedDataset | None,
    tokenizer_path: str | None,
    device: torch.device,
    eval_batches: int = 32,
) -> dict:
    raw_model.eval()
    report: dict = {}
    eval_ctx = (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if (device.type == "cuda" and torch.cuda.is_bf16_supported())
        else contextlib.nullcontext()
    )

    if eval_ds is not None:
        report["eval_ce"] = evaluate_ce_only(raw_model, eval_ds, device, eval_batches=eval_batches)

    if tokenizer_path and Path(tokenizer_path).exists():
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(tokenizer_path)
        eos_id = tok.token_to_id("<eos>")
        samples = []
        raw_model.eval()
        for p in PROBE_PROMPTS:
            ids = tok.encode(p, add_special_tokens=False).ids
            x = torch.tensor([ids], dtype=torch.long, device=device)
            with eval_ctx:
                out_ids = raw_model.generate(
                    x, max_new_tokens=64, temperature=0.7, top_p=0.9, repetition_penalty=1.1, eos_token_id=eos_id
                )
            gen = tok.decode(out_ids[0, len(ids) :].tolist())
            samples.append({"prompt": p[:60], "gen": gen})
        surf = evaluate_generation_surface([s["gen"] for s in samples])
        report["surface"] = surf
        report["samples"] = samples
    raw_model.train()
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Resumable GPU trainer for Meiiie v2.")
    parser.add_argument("--preset", default="meiiie-60m")
    parser.add_argument("--num-loops", type=int, default=1)
    parser.add_argument("--train-bin", required=True)
    parser.add_argument("--anneal-bin", default=None, help="Optional high-quality literary/prose bin used during WSD decay phase.")
    parser.add_argument("--eval-bin", default=None)
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--output-dir", default="runs/meiiie_60m_v2")
    parser.add_argument("--resume", default=None)
    parser.add_argument("--override-weights", default="", help="Optional global checkpoint path whose model weights override --resume weights (for MuLoCo outer sync).")
    parser.add_argument("--force-train-cursor", type=int, default=-1, help="Optional explicit train_cursor override (>=0) for disjoint MuLoCo worker data sharding.")
    parser.add_argument("--stop-after-steps", type=int, default=0, help="Optional local step budget (>0) to save checkpoint cleanly and exit (for MuLoCo inner rounds).")
    parser.add_argument("--init-from-weights", default=None, help="Initialize model weights only (fresh optimizer/schedule/cursors) for continued pretraining / mid-training.")
    parser.add_argument("--expand-engram-buckets", type=int, default=0,
                        help="Tile the input Engram table to this multiple of its bucket count (weights-only initialization).")
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--micro-batch", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-steps", type=int, default=45000)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--decay-steps", type=int, default=6750)
    parser.add_argument("--muon-lr", type=float, default=0.02)
    parser.add_argument("--adam-lr", type=float, default=6e-4)
    parser.add_argument("--eval-interval", type=int, default=500)
    parser.add_argument("--save-interval", type=int, default=1000)
    parser.add_argument("--log-interval", type=int, default=20)
    parser.add_argument("--max-wall-hours", type=float, default=10.5, help="Graceful stop & checkpoint save before wall-clock timeout.")
    parser.add_argument("--doc-boundary-mask", action="store_true", default=False, help="Force explicit O(T^2) per-document bool attention mask.")
    parser.add_argument("--mask-eos-targets", action="store_true", help="Exclude next-token targets after EOS from training loss.")
    parser.add_argument("--compile", action="store_true", default=False, help="Compile model forward/backward with dynamic=False.")
    parser.add_argument("--compile-mode", default="default", choices=["default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs"], help="torch.compile optimization mode.")
    parser.add_argument("--compile-scope", default="full", choices=["full", "regional"], help="Compile full model graph or per-layer regions (TorchTitan style for deep 48L models).")
    parser.add_argument("--ce-chunk-tokens", type=int, default=4096, help="LM-head cross-entropy chunk size in tokens (set >= micro_batch*seq_len on 80-96GB GPUs to avoid recompute).")
    parser.add_argument("--fused-ce", default="chunked", choices=["chunked", "liger"], help="LM-head CE backend: chunked PyTorch or Liger-Kernel Triton FusedLinearCrossEntropy (saves ~8-10GB VRAM on 1B+).")
    parser.add_argument("--save-interval-minutes", type=float, default=0.0, help="Optional wall-clock checkpoint backup interval in minutes (e.g. 30.0 for Colab 24h preemption safety).")
    parser.add_argument("--fp8", default="none", choices=["none", "tensorwise", "rowwise"], help="Optional TorchAO FP8 linear training recipe on Hopper/Blackwell.")
    parser.add_argument("--checkpoint-blocks", action="store_true", help="Recompute groups of transformer blocks during backward.")
    parser.add_argument("--checkpoint-every", type=int, default=1, help="Selective activation checkpointing stride (1=all blocks, 2=50%%, 3=33%% recompute).")
    parser.add_argument("--ema-decay", type=float, default=0.0, help="Optional cooldown EMA decay (e.g. 0.995) activated during WSD decay phase.")
    parser.add_argument("--drive-ckpt-dir", default="", help="Optional rclone remote dir (e.g. meiiie_gdrive:Meiiie_Data_Vault/checkpoints/meiiie_1b_v4) for zero-loss checkpoint auto-backup.")
    parser.add_argument("--rclone-conf", default="/root/.config/rclone/rclone.conf", help="Path to rclone.conf when --drive-ckpt-dir is set.")
    parser.add_argument("--seed", type=int, default=20261128)
    args = parser.parse_args()
    if args.expand_engram_buckets and not args.init_from_weights:
        parser.error("--expand-engram-buckets requires --init-from-weights")

    rank, world_size, local_rank, device = setup_distributed()
    is_master = rank == 0
    seed_all(args.seed + rank)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = True
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")

    cfg_kwargs: dict = {"max_seq_len": args.seq_len, "num_loops": args.num_loops}
    if args.tokenizer and Path(args.tokenizer).exists():
        from tokenizers import Tokenizer

        _tok = Tokenizer.from_file(args.tokenizer)
        cfg_kwargs["vocab_size"] = _tok.get_vocab_size()
        eos_id = _tok.token_to_id("<eos>")
        if eos_id is not None:
            cfg_kwargs["eos_token_id"] = eos_id
    if args.resume and args.init_from_weights:
        raise ValueError("Cannot pass both --resume and --init-from-weights; pick one.")
    out_dir = Path(args.output_dir)
    rclone_bin = shutil.which("rclone") or "rclone"
    if args.resume == "auto":
        local_latest = out_dir / "latest.pt"
        if not local_latest.exists() and args.drive_ckpt_dir and is_master:
            out_dir.mkdir(parents=True, exist_ok=True)
            remote_latest = f"{args.drive_ckpt_dir.rstrip('/')}/latest.pt"
            rc = subprocess.run(
                [rclone_bin, "--config", args.rclone_conf, "copyto", remote_latest, str(local_latest)],
                capture_output=True, text=True, check=False,
            )
            if rc.returncode == 0 and local_latest.exists():
                print(f"[drive-resume] Pulled {remote_latest} -> {local_latest} ({local_latest.stat().st_size/1e6:.1f} MB)", flush=True)
            else:
                local_latest.unlink(missing_ok=True)
        if world_size > 1:
            dist.barrier()
        args.resume = str(local_latest) if local_latest.exists() else None
    checkpoint_path = args.init_from_weights or args.resume
    ckpt = (torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            if checkpoint_path else None)
    if ckpt is not None and isinstance(ckpt.get("config"), dict):
        overrides = cfg_kwargs if args.resume else {"max_seq_len": args.seq_len}
        cfg = MeiiieConfig(**(ckpt["config"] | overrides))
    else:
        cfg = get_preset(args.preset, **cfg_kwargs)
    if args.init_from_weights:
        sd = ckpt.get("model") or ckpt.get("model_state") or ckpt.get("state_dict")
        if args.expand_engram_buckets:
            sd = expand_engram_state_dict(sd, cfg.engram_buckets, args.expand_engram_buckets)
            cfg.engram_buckets = args.expand_engram_buckets
    raw_model = MeiiieV2(cfg).to(device)
    raw_model.checkpoint_blocks = args.checkpoint_blocks
    raw_model.checkpoint_every = max(1, int(args.checkpoint_every))
    if args.fused_ce == "liger" and device.type == "cuda":
        raw_model.use_liger_ce = True
        if is_master:
            print("Enabled LigerFusedLinearCrossEntropyLoss (Triton fused LM-head + softcap + z-loss).", flush=True)

    start_step = 0
    train_cursor = 0
    anneal_cursor = 0
    ema_state: dict[str, torch.Tensor] | None = None
    ema_updates = 0
    if is_master:
        out_dir.mkdir(parents=True, exist_ok=True)
        cfg.save(out_dir / "config.json")

    resume_opt_sd = None
    if args.resume:
        raw_model.load_state_dict(ckpt["model"])
        resume_opt_sd = ckpt.get("optimizer")
        start_step = int(ckpt["step"])
        train_cursor = int(ckpt.get("train_cursor", start_step * args.grad_accum))
        anneal_cursor = int(ckpt.get("anneal_cursor", 0))
        ema_updates = int(ckpt.get("ema_updates", 0))
        if ckpt.get("ema_state") is not None and is_master:
            ema_state = {k: v.to(device=device, dtype=torch.float32) if v.is_floating_point() else v.to(device=device) for k, v in ckpt["ema_state"].items()}
        if is_master:
            print(
                f"Resumed cleanly from step {start_step} (train_cursor={train_cursor}, anneal_cursor={anneal_cursor}, ema_updates={ema_updates})",
                flush=True,
            )
        del ckpt
    elif args.init_from_weights:
        raw_model.load_state_dict(sd)
        src_step = ckpt.get("step", "?")
        del sd, ckpt
        if is_master:
            print(
                f"Initialized weights-only from {args.init_from_weights} (src_step={src_step}) with fresh optimizer, WSD schedule, and data cursors.",
                flush=True,
            )

    if args.override_weights:
        ov_ckpt = torch.load(args.override_weights, map_location="cpu", weights_only=False)
        ov_sd = ov_ckpt["model"] if isinstance(ov_ckpt, dict) and "model" in ov_ckpt else ov_ckpt
        raw_model.load_state_dict(ov_sd)
        if is_master:
            print(f"[muloco] Overrode model weights from {args.override_weights}", flush=True)
        del ov_ckpt, ov_sd

    if args.force_train_cursor >= 0:
        train_cursor = int(args.force_train_cursor)
        if is_master:
            print(f"[muloco] Forced disjoint train_cursor={train_cursor:,}", flush=True)

    if args.fp8 != "none" and device.type == "cuda":
        from torchao.float8 import Float8LinearConfig, convert_to_float8_training

        fp8_cfg = Float8LinearConfig.from_recipe_name(args.fp8)

        def _fp8_filter(mod: torch.nn.Module, fqn: str) -> bool:
            if not isinstance(mod, torch.nn.Linear):
                return False
            if fqn.startswith(("embed", "lm_head", "engram")):
                return False
            return (mod.in_features % 16 == 0) and (mod.out_features % 16 == 0)

        convert_to_float8_training(raw_model, config=fp8_cfg, module_filter_fn=_fp8_filter)
        if is_master:
            print(f"Enabled TorchAO FP8 training recipe={args.fp8} on hidden Linear layers.", flush=True)

    opt = build_optimizer(raw_model, use_normuon=True, muon_lr=args.muon_lr, adam_lr=args.adam_lr)
    if resume_opt_sd is not None:
        opt.load_state_dict(resume_opt_sd)
        del resume_opt_sd

    run_module: torch.nn.Module = raw_model
    if args.compile and device.type == "cuda":
        if args.compile_scope == "regional":
            if is_master:
                print(f"Enabling TorchTitan regional compile (mode={args.compile_mode!r}, dynamic=False) across {len(raw_model.layers)} layers...", flush=True)
            raw_model.compile_regions(mode=args.compile_mode, dynamic=False)
        else:
            if is_master:
                print(f"Enabling torch.compile(mode={args.compile_mode!r}, dynamic=False) for fixed-shape pretraining...", flush=True)
            run_module = torch.compile(raw_model, mode=args.compile_mode, dynamic=False)
    if world_size > 1:
        model: torch.nn.Module = DDP(run_module, device_ids=[local_rank] if device.type == "cuda" else None)
    else:
        model = run_module

    train_ds = MemmapPackedDataset(args.train_bin, seq_len=args.seq_len, dtype="uint16")
    anneal_ds = MemmapPackedDataset(args.anneal_bin, seq_len=args.seq_len, dtype="uint16") if args.anneal_bin else None
    eval_ds = MemmapPackedDataset(args.eval_bin, seq_len=args.seq_len, dtype="uint16") if args.eval_bin else None

    # Only use bf16 on Ampere+ (sm_80+); PyTorch 2.11 reports emulated bf16 on Turing T4 (sm_75) which disables Tensor Cores & Inductor!
    use_bf16 = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8 and torch.cuda.is_bf16_supported()
    use_fp16 = device.type == "cuda" and not use_bf16
    if is_master and device.type == "cuda":
        cap = torch.cuda.get_device_capability(device)
        print(f"CUDA capability sm_{cap[0]}{cap[1]} -> amp={'bf16' if use_bf16 else 'fp16+GradScaler'}", flush=True)
    scaler = torch.amp.GradScaler("cuda", init_scale=4096.0, enabled=use_fp16)
    amp_ctx = (
        torch.autocast("cuda", dtype=torch.bfloat16 if use_bf16 else torch.float16)
        if device.type == "cuda"
        else contextlib.nullcontext()
    )

    tokens_per_step = args.micro_batch * args.grad_accum * args.seq_len * world_size
    if is_master:
        print(
            f"Launching {args.preset} (N={raw_model.count_parameters()['total']/1e6:.2f}M, loops={args.num_loops}) "
            f"on {world_size}x {device} | {tokens_per_step:,} tok/step | total={(args.max_steps * tokens_per_step)/1e9:.2f}B tok | muon_lr={args.muon_lr} adam_lr={args.adam_lr}",
            flush=True,
        )

    decay_start = max(args.warmup_steps, args.max_steps - args.decay_steps)
    max_wall_sec = args.max_wall_hours * 3600.0 if args.max_wall_hours and args.max_wall_hours > 0 else float("inf")
    metrics_path = out_dir / "train_metrics.jsonl"
    t0 = time.perf_counter()
    last_save_t = t0
    last_completed_step = start_step
    nan_streak = 0
    skipped_steps = 0

    drive_upload_proc: subprocess.Popen | None = None

    def _sync_files_to_drive(files: list[tuple[Path, str]], *, blocking: bool = False) -> None:
        nonlocal drive_upload_proc
        if not (is_master and args.drive_ckpt_dir):
            return
        if drive_upload_proc is not None and drive_upload_proc.poll() is None:
            drive_upload_proc.wait()
        remote_base = args.drive_ckpt_dir.rstrip("/")
        cmds = []
        for local_p, remote_name in files:
            if not local_p.exists():
                continue
            stage_p = out_dir / f".upload_stage_{remote_name}"
            stage_p.unlink(missing_ok=True)
            try:
                os.link(local_p, stage_p)
            except OSError:
                shutil.copy2(local_p, stage_p)
            cmds.append(
                f'"{rclone_bin}" --config "{args.rclone_conf}" copyto "{stage_p}" "{remote_base}/{remote_name}" && rm -f "{stage_p}"'
            )
        if not cmds:
            return
        shell_cmd = " ; ".join(cmds)
        if blocking:
            subprocess.run(["/bin/sh", "-c", shell_cmd], check=False)
            print(f"[drive-ckpt] Synced {[n for _, n in files]} -> {remote_base} (blocking)", flush=True)
        else:
            drive_upload_proc = subprocess.Popen(["/bin/sh", "-c", shell_cmd], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            print(f"[drive-ckpt] Queued async backup {[n for _, n in files]} -> {remote_base}", flush=True)

    def _save_full_checkpoint(step_num: int, completed: bool, *, blocking_sync: bool = False) -> None:
        payload = {
            "step": step_num,
            "completed": completed,
            "model": raw_model.state_dict(),
            "optimizer": opt.state_dict(),
            "config": cfg.to_dict(),
            "train_cursor": train_cursor,
            "anneal_cursor": anneal_cursor,
            "ema_updates": ema_updates,
            "ema_state": {k: v.to(raw_model.state_dict()[k].dtype) for k, v in ema_state.items()} if ema_state is not None else None,
        }
        _atomic_torch_save(payload, out_dir / "latest.pt")
        sync_list: list[tuple[Path, str]] = [
            (out_dir / "latest.pt", "latest.pt"),
            (out_dir / "config.json", "config.json"),
            (metrics_path, "train_metrics.jsonl"),
        ]
        if ema_state is not None:
            _atomic_torch_save(
                {"step": step_num, "completed": completed, "model": payload["ema_state"], "config": cfg.to_dict()},
                out_dir / "latest_ema.pt",
            )
            sync_list.append((out_dir / "latest_ema.pt", "latest_ema.pt"))
        print(f"[ckpt] atomically saved latest.pt at step {step_num} (completed={completed}, ema_updates={ema_updates})", flush=True)
        _sync_files_to_drive(sync_list, blocking=blocking_sync or completed)

    prefetch_stream = torch.cuda.Stream(device=device) if device.type == "cuda" else None

    def _fetch_micro_batch(step_idx: int, micro_idx: int, use_anneal: bool) -> tuple[torch.Tensor, torch.Tensor]:
        nonlocal train_cursor, anneal_cursor
        decay_micro = (step_idx - decay_start) * args.grad_accum + micro_idx
        if use_anneal and (decay_micro % 4 != 0):
            idx = anneal_cursor * world_size + rank
            anneal_cursor += 1
            active_ds = anneal_ds
        else:
            idx = train_cursor * world_size + rank
            train_cursor += 1
            active_ds = train_ds
        x_b, y_b = active_ds.sample_batch(idx, args.micro_batch, device)
        if args.mask_eos_targets:
            y_b = y_b.masked_fill(x_b == cfg.eos_token_id, -100)  # x and y share packed storage
        return x_b, y_b

    for step in range(start_step, args.max_steps):
        mult = wsd_lr_multiplier(step, args.max_steps, args.warmup_steps, args.decay_steps, min_lr_ratio=0.0)
        opt.set_lr_multiplier(mult)
        opt.zero_grad()
        acc_ce_t = torch.zeros((), device=device, dtype=torch.float32)
        acc_loss_t = torch.zeros((), device=device, dtype=torch.float32)
        in_decay = step >= decay_start
        in_anneal = (anneal_ds is not None) and in_decay

        if prefetch_stream is not None:
            with torch.cuda.stream(prefetch_stream):
                next_batch = _fetch_micro_batch(step, 0, in_anneal)
        else:
            next_batch = _fetch_micro_batch(step, 0, in_anneal)

        for micro in range(args.grad_accum):
            if prefetch_stream is not None:
                torch.cuda.current_stream(device).wait_stream(prefetch_stream)
            x, y = next_batch
            if prefetch_stream is not None:
                x.record_stream(torch.cuda.current_stream(device))
                y.record_stream(torch.cuda.current_stream(device))
            if micro + 1 < args.grad_accum:
                if prefetch_stream is not None:
                    with torch.cuda.stream(prefetch_stream):
                        next_batch = _fetch_micro_batch(step, micro + 1, in_anneal)
                else:
                    next_batch = _fetch_micro_batch(step, micro + 1, in_anneal)
            sync_ctx = model.no_sync() if (world_size > 1 and micro < args.grad_accum - 1) else contextlib.nullcontext()
            with sync_ctx:
                with amp_ctx:
                    out = model(
                        x,
                        y,
                        respect_doc_boundaries=bool(args.doc_boundary_mask),
                        ignore_index_present=args.mask_eos_targets,
                        return_logits=False,
                        chunk_tokens=args.ce_chunk_tokens,
                    )
                    loss = out["loss"] / args.grad_accum
                if use_fp16:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
            acc_ce_t = acc_ce_t + out["ce_loss"].detach().float() / args.grad_accum
            acc_loss_t = acc_loss_t + out["loss"].detach().float() / args.grad_accum

        # Atomic pre-step nonfinite guard BEFORE mutating weights, AdamW moments, or EMA
        if use_fp16:
            stepped = safe_fp16_step(opt, raw_model, scaler, max_grad_norm=1.0)
        else:
            stepped = safe_step(opt, raw_model, max_grad_norm=1.0, loss_tensor=acc_loss_t)

        if not stepped:
            skipped_steps += 1
            nan_streak += 1
            if nan_streak >= 3:
                raise RuntimeError(f"Aborting: {nan_streak} consecutive non-finite steps at step {step+1}")
            continue
        nan_streak = 0

        # Cooldown EMA weight averaging (fused _foreach update on verified finite applied updates)
        if is_master and args.ema_decay > 0.0 and in_decay:
            with torch.no_grad():
                sd_now = raw_model.state_dict()
                if ema_state is None:
                    ema_state = {k: v.detach().float().clone() for k, v in sd_now.items()}
                else:
                    d_ema = args.ema_decay
                    ema_floats = []
                    src_floats = []
                    for k, v in sd_now.items():
                        if v.is_floating_point():
                            ema_floats.append(ema_state[k])
                            src_floats.append(v.detach().float())
                        else:
                            ema_state[k].copy_(v.detach())
                    if ema_floats:
                        torch._foreach_mul_(ema_floats, d_ema)
                        torch._foreach_add_(ema_floats, src_floats, alpha=1.0 - d_ema)
                ema_updates += 1

        last_completed_step = step + 1
        dt = time.perf_counter() - t0
        if is_master and (last_completed_step % args.log_interval == 0 or step == start_step):
            ce_val = float(acc_ce_t.item())
            toks_done = (last_completed_step - start_step) * tokens_per_step
            tps = toks_done / max(dt, 1e-6)
            print(
                f"step {last_completed_step}/{args.max_steps} | ce={ce_val:.4f} | lr_mult={mult:.4f} | anneal={int(in_anneal)} | skip={skipped_steps} | {tps:,.0f} tok/s | elapsed={dt/60:.1f}m",
                flush=True,
            )
            with metrics_path.open("a", encoding="utf-8") as mf:
                mf.write(
                    json.dumps(
                        {
                            "step": last_completed_step,
                            "ce": round(ce_val, 4),
                            "lr_mult": round(mult, 5),
                            "anneal": int(in_anneal),
                            "skip": skipped_steps,
                            "tok_s": round(tps, 1),
                            "elapsed_sec": round(dt, 1),
                        }
                    )
                    + "\n"
                )

        # Single-GPU: pure Python wall check (zero CUDA sync). DDP: synchronized rank-0 decision.
        if world_size > 1:
            stop_flag = torch.tensor([1 if (is_master and dt >= max_wall_sec) else 0], device=device, dtype=torch.int32)
            dist.broadcast(stop_flag, src=0)
            hit_wall = bool(stop_flag.item())
        else:
            hit_wall = dt >= max_wall_sec

        reached_end = last_completed_step == args.max_steps
        hit_local_budget = bool(args.stop_after_steps > 0 and (last_completed_step - start_step) >= args.stop_after_steps)
        should_stop_early = hit_wall or hit_local_budget

        # On wall limit, local MuLoCo budget, step interval, or time interval, SAVE FIRST so eval cannot jeopardize checkpoint persistence
        time_due = bool(
            args.save_interval_minutes > 0.0
            and (time.perf_counter() - last_save_t) >= (args.save_interval_minutes * 60.0)
        )
        if is_master and (last_completed_step % args.save_interval == 0 or time_due or reached_end or should_stop_early):
            _save_full_checkpoint(last_completed_step, completed=reached_end, blocking_sync=bool(reached_end or should_stop_early))
            last_save_t = time.perf_counter()

        if is_master and (last_completed_step % args.eval_interval == 0 or reached_end or hit_wall):
            ev = run_eval_and_probes(raw_model, eval_ds, args.tokenizer, device, eval_batches=64 if reached_end else 32)
            _atomic_write_json(ev, out_dir / f"eval_step_{last_completed_step}.json")
            print(f"[eval step {last_completed_step}] raw_eval_ce={ev.get('eval_ce')} surface={ev.get('surface')}", flush=True)

            if reached_end:
                selected = "raw"
                raw_ce = ev.get("eval_ce")
                ema_ce = None
                best_state = raw_model.state_dict()
                if ema_state is not None and eval_ds is not None:
                    # Compare raw vs EMA on identical held-out batches before selecting best_base.pt
                    raw_backup = {k: v.detach().clone() for k, v in raw_model.state_dict().items()}
                    ema_cast = {k: v.to(raw_backup[k].dtype) for k, v in ema_state.items()}
                    raw_model.load_state_dict(ema_cast)
                    ema_ce = evaluate_ce_only(raw_model, eval_ds, device, eval_batches=64)
                    print(f"[final selection] raw_eval_ce={raw_ce} vs ema_eval_ce={ema_ce}", flush=True)
                    if raw_ce is None or ema_ce <= raw_ce:
                        selected = "ema"
                        best_state = ema_cast
                    else:
                        raw_model.load_state_dict(raw_backup)
                        best_state = raw_backup
                _atomic_torch_save(
                    {"step": last_completed_step, "completed": True, "selected": selected, "model": best_state, "config": cfg.to_dict()},
                    out_dir / "best_base.pt",
                )
                _atomic_write_json(
                    {
                        "completed": True,
                        "step": last_completed_step,
                        "max_steps": args.max_steps,
                        "selected": selected,
                        "raw_eval_ce": raw_ce,
                        "ema_eval_ce": ema_ce,
                        "best_ckpt": "best_base.pt",
                    },
                    out_dir / "base_done.json",
                )
                _sync_files_to_drive(
                    [
                        (out_dir / "best_base.pt", "best_base.pt"),
                        (out_dir / "base_done.json", "base_done.json"),
                        (out_dir / f"eval_step_{last_completed_step}.json", f"eval_step_{last_completed_step}.json"),
                    ],
                    blocking=True,
                )
            elif hit_wall:
                _atomic_write_json(
                    {
                        "completed": False,
                        "step": last_completed_step,
                        "max_steps": args.max_steps,
                        "reason": "max_wall_hours",
                    },
                    out_dir / "base_done.json",
                )

        if should_stop_early:
            if is_master:
                reason = f"stop_after_steps={args.stop_after_steps}" if hit_local_budget else f"{args.max_wall_hours}h safety limit"
                print(
                    f"[stop-clean] Reached {reason} at step {last_completed_step}/{args.max_steps}. Exiting cleanly.",
                    flush=True,
                )
            break

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
