"""Persistent In-Process Fault-Tolerant Multi-Colab MuLoCo Worker & Coordinator.

Links 2 to 4+ independent Google Colab Blackwell G4 GPUs (across 1 or multiple accounts) via Google Drive:
  - Initializes MeiiieV2, TorchAO FP8/MXFP8, torch.compile(), and NorMuon optimizer ONCE per process
    (ZERO subprocess respawn, ZERO per-round torch.compile re-warmup, ZERO 8.5 GB round-trip disk I/O).
  - Each round r:
      1. Pulls compact ~2.0 GB BF16 `round_{r:04d}_global.pt` from Drive and copies weights IN-PLACE
         into the live compiled model (preserving compiled graphs and inner NorMuon momentum buffers).
      2. Trains H local inner NorMuon steps on this worker's disjoint data slice (`--worker-rank`)
         using the true global step for WSD LR schedule & Diamond Anneal synchronization.
      3. Computes compact BF16 pseudo-gradient delta directly in memory (`~1.98 GB`) and pushes to Drive.
      4. Coordinator waits up to `--quorum-wait-sec` for `--expected-workers` deltas (fault-tolerant:
         proceeds with >= 1 surviving delta if another Colab hits 24h cutoff), merges via Outer SGD
         with Nesterov momentum in-process, loads merged weights in-place to run fast held-out `eval_ce`
         (zero extra VRAM allocation), uploads `round_{r+1:04d}_global.pt`, and asynchronously mirrors
         `latest.pt` + `muloco_metrics.jsonl` to `checkpoints/` while Round r+1 begins immediately.
"""

from __future__ import annotations

import argparse
import contextlib
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import pathlib
import re
import shutil
import subprocess
import threading
import time
from typing import Any
import urllib.request

import torch

from meiiie.config import MeiiieConfig, get_preset
from meiiie.kaggle_train_60m import _atomic_torch_save, evaluate_ce_only
from meiiie.model import MeiiieV2
from meiiie.muloco_drive_sync import (
    _extract_model_sd,
    apply_outer_nesterov_step,
    compute_weight_delta,
)
from meiiie.optim import build_optimizer, safe_fp16_step, safe_step, wsd_lr_multiplier
from meiiie.train import MemmapPackedDataset, seed_all


def _run(cmd: list[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, text=True, capture_output=True, check=check)


def _rclone_upload_cmd(rclone_bin: str, rclone_conf: str, src: str, dst: str) -> list[str]:
    return [
        rclone_bin,
        "--config",
        rclone_conf,
        "copyto",
        "--drive-chunk-size",
        "32M",
        "--buffer-size",
        "32M",
        src,
        dst,
    ]


def _rclone_ls(rclone_bin: str, rclone_conf: str, remote_dir: str) -> list[str]:
    proc = _run([rclone_bin, "--config", rclone_conf, "lsf", remote_dir], check=False)
    if proc.returncode != 0:
        return []
    return [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]


_SAFE_FILE_RE = re.compile(r"^[A-Za-z0-9_.-]+\.(?:pt|jsonl)$")


def start_muloco_http_hub(
    work_dir: pathlib.Path,
    delta_dir: pathlib.Path,
    port: int,
    token: str,
) -> ThreadingHTTPServer:
    """Start authenticated streaming HTTP file hub on coordinator (eliminates Drive 403 rate limits)."""
    auth_header = f"Bearer {token}" if token else ""

    class _HubHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *a: Any) -> None:
            return

        def _check_auth(self) -> bool:
            if not auth_header:
                return True
            if self.headers.get("Authorization", "") != auth_header:
                self.send_response(403)
                self.send_header("Content-Length", "9")
                self.end_headers()
                self.wfile.write(b"Forbidden")
                return False
            return True

        def do_GET(self) -> None:
            if not self._check_auth():
                return
            if self.path == "/list":
                names = sorted(
                    {p.name for p in work_dir.glob("round_*_global.pt")}
                    | {p.name for p in delta_dir.glob("round_*_delta_*.pt")}
                )
                body = json.dumps({"files": names}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path.startswith("/file/"):
                fname = self.path[len("/file/") :]
                if not _SAFE_FILE_RE.fullmatch(fname):
                    self.send_response(400)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                target = work_dir / fname
                if not target.exists():
                    target = delta_dir / fname
                if not target.exists():
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                size = target.stat().st_size
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(size))
                self.end_headers()
                with target.open("rb") as f:
                    while True:
                        chunk = f.read(4 * 1024 * 1024)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                return
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_PUT(self) -> None:
            if not self._check_auth():
                return
            if not self.path.startswith("/delta/"):
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            fname = self.path[len("/delta/") :]
            if not _SAFE_FILE_RE.fullmatch(fname):
                self.send_response(400)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            length = int(self.headers.get("Content-Length", "0"))
            tmp_p = delta_dir / f".{fname}.tmp.{threading.get_ident()}"
            dst_p = delta_dir / fname
            rem = length
            with tmp_p.open("wb") as f:
                while rem > 0:
                    chunk = self.rfile.read(min(4 * 1024 * 1024, rem))
                    if not chunk:
                        break
                    f.write(chunk)
                    rem -= len(chunk)
            if rem != 0:
                tmp_p.unlink(missing_ok=True)
                self.send_response(400)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            os.replace(tmp_p, dst_p)
            body = b"OK"
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", port), _HubHandler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return srv


def _hub_list(hub_url: str, token: str) -> list[str]:
    cmd = ["curl", "-fsS", "--max-time", "20"]
    if token:
        cmd += ["-H", f"Authorization: Bearer {token}"]
    cmd.append(f"{hub_url.rstrip('/')}/list")
    proc = _run(cmd, check=False)
    if proc.returncode != 0:
        return []
    try:
        return list(json.loads(proc.stdout).get("files", []))
    except Exception:
        return []


def _hub_download(hub_url: str, token: str, fname: str, dst: pathlib.Path) -> None:
    tmp = dst.with_name(f".{dst.name}.dl")
    cmd = ["curl", "-fsSL", "--retry", "5", "--retry-delay", "3", "-o", str(tmp)]
    if token:
        cmd += ["-H", f"Authorization: Bearer {token}"]
    cmd.append(f"{hub_url.rstrip('/')}/file/{fname}")
    _run(cmd, check=True)
    os.replace(tmp, dst)


def _hub_upload_delta(hub_url: str, token: str, src: pathlib.Path, fname: str) -> None:
    cmd = ["curl", "-fsS", "--retry", "5", "--retry-delay", "3", "-T", str(src)]
    if token:
        cmd += ["-H", f"Authorization: Bearer {token}"]
    cmd.append(f"{hub_url.rstrip('/')}/delta/{fname}")
    _run(cmd, check=True)


def _r2_req_json(method: str, url: str, token: str, body: bytes | None = None) -> dict[str, Any]:
    hdr = {"Authorization": f"Bearer {token}", "User-Agent": "Meiiie-MuLoCo/1.0"}
    if body is not None:
        hdr["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=body, headers=hdr, method=method)
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def r2_upload_multipart(
    r2_url: str,
    token: str,
    src: pathlib.Path,
    key: str,
    *,
    part_mb: int = 50,
    workers: int = 4,
) -> None:
    """Fast parallel multipart upload to Cloudflare R2 Worker (50 MB parts, ~100-200 MB/s, 0 rate limits)."""
    base = r2_url.rstrip("/")
    size = src.stat().st_size
    if size <= 20 * 1024 * 1024:
        cmd = ["curl", "-fsS", "--retry", "5", "--retry-delay", "2", "-X", "PUT", "-H", f"Authorization: Bearer {token}", "--data-binary", f"@{src}", f"{base}/file/{key}"]
        _run(cmd, check=True)
        return
    init = _r2_req_json("POST", f"{base}/mpu/{key}", token)
    upload_id = init["uploadId"]
    part_bytes = part_mb * 1024 * 1024
    num_parts = (size + part_bytes - 1) // part_bytes

    def _upload_one(part_num: int) -> dict[str, Any]:
        offset = (part_num - 1) * part_bytes
        length = min(part_bytes, size - offset)
        for attempt in range(5):
            try:
                with src.open("rb") as f:
                    f.seek(offset)
                    chunk = f.read(length)
                req = urllib.request.Request(
                    f"{base}/mpu/{key}/{upload_id}/{part_num}",
                    data=chunk,
                    headers={
                        "Authorization": f"Bearer {token}",
                        "Content-Type": "application/octet-stream",
                        "User-Agent": "Meiiie-MuLoCo/1.0",
                    },
                    method="PUT",
                )
                with urllib.request.urlopen(req, timeout=120) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(2 * (attempt + 1))
        raise RuntimeError("unreachable")

    with ThreadPoolExecutor(max_workers=workers) as ex:
        parts = list(ex.map(_upload_one, range(1, num_parts + 1)))
    parts.sort(key=lambda p: int(p["partNumber"]))
    _r2_req_json("POST", f"{base}/mpu/{key}/{upload_id}/complete", token, json.dumps({"parts": parts}).encode("utf-8"))


def r2_delete_key(r2_url: str, token: str, key: str) -> None:
    try:
        req = urllib.request.Request(
            f"{r2_url.rstrip('/')}/file/{key}",
            headers={"Authorization": f"Bearer {token}", "User-Agent": "Meiiie-MuLoCo/1.0"},
            method="DELETE",
        )
        with urllib.request.urlopen(req, timeout=30):
            pass
    except Exception:
        pass


def find_latest_global_round(files: list[str]) -> int | None:
    best: int | None = None
    for name in files:
        m = re.fullmatch(r"round_(\d{4})_global\.pt", name)
        if m:
            r = int(m.group(1))
            if best is None or r > best:
                best = r
    return best


def compute_disjoint_cursor(
    base_cursor: int,
    worker_rank: int,
    round_idx: int,
    local_steps: int,
    grad_accum: int,
    stride: int = 1_100_000,
) -> int:
    return int(base_cursor + worker_rank * stride + round_idx * local_steps * grad_accum)


def load_weights_inplace(raw_model: torch.nn.Module, state_dict: dict[str, torch.Tensor]) -> int:
    """Copy weights into live model parameters/buffers in-place without invalidating torch.compile graphs."""
    copied = 0
    with torch.no_grad():
        named_params = dict(raw_model.named_parameters())
        named_bufs = dict(raw_model.named_buffers())
        for name, src in state_dict.items():
            if name in named_params:
                dst = named_params[name]
                dst.data.copy_(src.to(device=dst.device, dtype=dst.dtype, non_blocking=True))
                copied += 1
            elif name in named_bufs:
                dst = named_bufs[name]
                dst.data.copy_(src.to(device=dst.device, dtype=dst.dtype, non_blocking=True))
                copied += 1
    return copied


def _apply_quant_training(raw_model: torch.nn.Module, recipe: str) -> str:
    """Apply TorchAO FP8 or MXFP8 linear training recipe on hidden Linear layers."""
    if recipe == "none":
        return "none"

    def _linear_filter(mod: torch.nn.Module, fqn: str) -> bool:
        if not isinstance(mod, torch.nn.Linear):
            return False
        if fqn.startswith(("embed", "lm_head", "engram")):
            return False
        return (mod.in_features % 32 == 0) and (mod.out_features % 32 == 0)

    if recipe.startswith("mxfp8"):
        from torchao.prototype.mx_formats import MXLinearConfig
        from torchao.quantization import quantize_

        cfg_name = recipe if recipe != "mxfp8" else "mxfp8_cublas"
        mx_cfg = MXLinearConfig.from_recipe_name(cfg_name)
        quantize_(raw_model, config=mx_cfg, filter_fn=_linear_filter)
        return cfg_name

    from torchao.float8 import Float8LinearConfig, convert_to_float8_training

    fp8_cfg = Float8LinearConfig.from_recipe_name(recipe)
    convert_to_float8_training(raw_model, config=fp8_cfg, module_filter_fn=_linear_filter)
    return recipe


def _build_persistent_runtime(
    args: argparse.Namespace,
    init_ckpt_path: pathlib.Path,
    local_latest: pathlib.Path,
    device: torch.device,
) -> dict[str, Any]:
    """Initialize model, FP8/MXFP8, NorMuon optimizer, compiled graph, and datasets ONCE."""
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = True
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")

    cfg_kwargs: dict[str, Any] = {"max_seq_len": args.seq_len, "num_loops": 1}
    if args.tokenizer and pathlib.Path(args.tokenizer).exists():
        from tokenizers import Tokenizer

        _tok = Tokenizer.from_file(args.tokenizer)
        cfg_kwargs["vocab_size"] = _tok.get_vocab_size()
        eos_id = _tok.token_to_id("<eos>")
        if eos_id is not None:
            cfg_kwargs["eos_token_id"] = eos_id

    init_obj = torch.load(init_ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(init_obj, dict) and isinstance(init_obj.get("config"), dict):
        cfg = MeiiieConfig(**(init_obj["config"] | cfg_kwargs))
    else:
        cfg = get_preset(args.preset, **cfg_kwargs)

    raw_model = MeiiieV2(cfg).to(device)
    raw_model.checkpoint_blocks = bool(args.checkpoint_blocks)
    raw_model.checkpoint_every = max(1, int(args.checkpoint_every))
    if args.fused_ce == "liger" and device.type == "cuda":
        raw_model.use_liger_ce = True
    if args.triton_canon and device.type == "cuda":
        raw_model.use_triton_canon = True

    raw_model.load_state_dict(_extract_model_sd(init_obj))
    del init_obj

    applied_quant = "none"
    if args.fp8 != "none" and device.type == "cuda":
        applied_quant = _apply_quant_training(raw_model, args.fp8)

    opt = build_optimizer(raw_model, use_normuon=True, muon_lr=args.muon_lr, adam_lr=args.adam_lr)
    if local_latest.exists():
        try:
            prev_local = torch.load(local_latest, map_location="cpu", weights_only=False)
            if isinstance(prev_local, dict) and prev_local.get("optimizer") is not None:
                opt.load_state_dict(prev_local["optimizer"])
                print(
                    f"[muloco-{args.worker_id}] Warm-started inner NorMuon optimizer state from {local_latest.name}",
                    flush=True,
                )
            del prev_local
        except Exception as exc:
            print(f"[muloco-{args.worker_id}] Starting fresh inner NorMuon state ({exc})", flush=True)

    run_module: torch.nn.Module = raw_model
    if args.compile and device.type == "cuda":
        print(
            f"[muloco-{args.worker_id}] Compiling persistent graph ONCE (mode={args.compile_mode!r}, fp8={applied_quant}, ce={args.fused_ce}, triton_canon={args.triton_canon})...",
            flush=True,
        )
        run_module = torch.compile(raw_model, mode=args.compile_mode, dynamic=False)

    use_bf16 = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8 and torch.cuda.is_bf16_supported()
    use_fp16 = device.type == "cuda" and not use_bf16
    scaler = torch.amp.GradScaler("cuda", init_scale=4096.0, enabled=use_fp16)
    amp_ctx = (
        torch.autocast("cuda", dtype=torch.bfloat16 if use_bf16 else torch.float16)
        if device.type == "cuda"
        else contextlib.nullcontext()
    )

    train_ds = MemmapPackedDataset(args.train_bin, seq_len=args.seq_len, dtype="uint16")
    anneal_ds = MemmapPackedDataset(args.anneal_bin, seq_len=args.seq_len, dtype="uint16") if args.anneal_bin else None
    eval_ds = MemmapPackedDataset(args.eval_bin, seq_len=args.seq_len, dtype="uint16") if args.eval_bin else None
    prefetch_stream = torch.cuda.Stream(device=device) if device.type == "cuda" else None

    tokens_per_step = args.micro_batch * args.grad_accum * args.seq_len
    print(
        f"[muloco-{args.worker_id}] Persistent runtime ready | {args.preset} ({raw_model.count_parameters()['total']/1e6:.2f}M) "
        f"| mb={args.micro_batch} ga={args.grad_accum} ({tokens_per_step:,} tok/step) | fp8={applied_quant} | ce={args.fused_ce}",
        flush=True,
    )
    return {
        "cfg": cfg,
        "raw_model": raw_model,
        "model": run_module,
        "opt": opt,
        "use_fp16": use_fp16,
        "scaler": scaler,
        "amp_ctx": amp_ctx,
        "train_ds": train_ds,
        "anneal_ds": anneal_ds,
        "eval_ds": eval_ds,
        "prefetch_stream": prefetch_stream,
        "tokens_per_step": tokens_per_step,
    }


def _train_inner_round(
    rt: dict[str, Any],
    args: argparse.Namespace,
    device: torch.device,
    *,
    global_step: int,
    train_cursor: int,
    anneal_cursor: int,
    local_steps: int,
) -> tuple[int, int, float, int]:
    """Run H inner NorMuon steps in-process on the live compiled model."""
    raw_model: MeiiieV2 = rt["raw_model"]
    model: torch.nn.Module = rt["model"]
    opt = rt["opt"]
    use_fp16: bool = rt["use_fp16"]
    scaler = rt["scaler"]
    amp_ctx = rt["amp_ctx"]
    train_ds: MemmapPackedDataset = rt["train_ds"]
    anneal_ds: MemmapPackedDataset | None = rt["anneal_ds"]
    prefetch_stream = rt["prefetch_stream"]
    tokens_per_step: int = rt["tokens_per_step"]

    raw_model.train()
    decay_start = max(args.warmup_steps, args.max_steps - args.decay_steps)
    early_mix_start = int(args.early_anneal_start_step) if args.early_anneal_start_step > 0 else args.max_steps
    skipped_steps = 0
    nan_streak = 0
    t0 = time.perf_counter()
    last_log_t = t0
    last_log_i = 0
    last_ce = 0.0

    def _fetch(step_idx: int, micro_idx: int, in_decay: bool) -> tuple[torch.Tensor, torch.Tensor]:
        nonlocal train_cursor, anneal_cursor
        use_anneal_batch = False
        if anneal_ds is not None:
            if in_decay:
                # 75% Diamond Anneal + 25% Stage 2 Main during final WSD cooldown
                decay_micro = (step_idx - decay_start) * args.grad_accum + micro_idx
                use_anneal_batch = (decay_micro % 4) != 0
            elif step_idx >= early_mix_start:
                # Optional 25% early Diamond mix before cooldown
                mix_micro = (step_idx - early_mix_start) * args.grad_accum + micro_idx
                use_anneal_batch = (mix_micro % 4) == 0
        if use_anneal_batch and anneal_ds is not None:
            idx = anneal_cursor
            anneal_cursor += 1
            active_ds = anneal_ds
        else:
            idx = train_cursor
            train_cursor += 1
            active_ds = train_ds
        return active_ds.sample_batch(idx, args.micro_batch, device)

    for local_i in range(local_steps):
        step = min(global_step + local_i, args.max_steps - 1)
        mult = wsd_lr_multiplier(step, args.max_steps, args.warmup_steps, args.decay_steps, min_lr_ratio=0.0)
        opt.set_lr_multiplier(mult)
        opt.zero_grad(set_to_none=True)
        acc_ce_t = torch.zeros((), device=device, dtype=torch.float32)
        acc_loss_t = torch.zeros((), device=device, dtype=torch.float32)
        in_decay = step >= decay_start

        if prefetch_stream is not None:
            with torch.cuda.stream(prefetch_stream):
                next_batch = _fetch(step, 0, in_decay)
        else:
            next_batch = _fetch(step, 0, in_decay)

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
                        next_batch = _fetch(step, micro + 1, in_decay)
                else:
                    next_batch = _fetch(step, micro + 1, in_decay)

            with amp_ctx:
                out = model(
                    x,
                    y,
                    respect_doc_boundaries=False,
                    ignore_index_present=False,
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

        if use_fp16:
            stepped = safe_fp16_step(opt, raw_model, scaler, max_grad_norm=1.0)
        else:
            stepped = safe_step(opt, raw_model, max_grad_norm=1.0, loss_tensor=acc_loss_t)

        if not stepped:
            skipped_steps += 1
            nan_streak += 1
            if nan_streak >= 3:
                raise RuntimeError(f"Aborting: {nan_streak} consecutive non-finite steps at local_i={local_i}")
            continue
        nan_streak = 0

        done = local_i + 1
        if done == 1 or done % args.log_interval == 0 or done == local_steps:
            now = time.perf_counter()
            last_ce = float(acc_ce_t.item())
            avg_tps = (done * tokens_per_step) / max(now - t0, 1e-6)
            win_steps = done - last_log_i
            inst_tps = (win_steps * tokens_per_step) / max(now - last_log_t, 1e-6) if win_steps > 0 else avg_tps
            last_log_t = now
            last_log_i = done
            print(
                f"[muloco-{args.worker_id}] inner {done}/{local_steps} (gstep~{global_step + done}/{args.max_steps}) "
                f"| ce={last_ce:.4f} | lr_mult={mult:.4f} | anneal={int(in_decay)} | skip={skipped_steps} "
                f"| inst={inst_tps:,.0f} tok/s | avg={avg_tps:,.0f} tok/s | elapsed={(now - t0)/60:.1f}m",
                flush=True,
            )

    return train_cursor, anneal_cursor, last_ce, skipped_steps


def run_muloco_loop(args: argparse.Namespace) -> None:
    work_dir = pathlib.Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    delta_dir = work_dir / "deltas"
    delta_dir.mkdir(parents=True, exist_ok=True)
    local_run_dir = work_dir / f"worker_{args.worker_id}"
    local_run_dir.mkdir(parents=True, exist_ok=True)
    local_latest = local_run_dir / "latest.pt"
    rclone_bin = shutil.which("rclone") or "rclone"
    remote_muloco = args.muloco_drive_dir.rstrip("/")
    remote_ckpt = args.ckpt_drive_dir.rstrip("/")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed_all(args.seed + args.worker_rank * 997)

    t_start = time.perf_counter()
    max_wall_sec = args.max_wall_hours * 3600.0 if args.max_wall_hours > 0 else float("inf")
    use_r2 = bool(args.r2_url)
    use_coord_hub = bool((not use_r2) and args.is_coordinator and args.hub_port > 0)
    use_peer_hub = bool((not use_r2) and (not args.is_coordinator) and args.hub_url)
    hub_server: ThreadingHTTPServer | None = None
    if use_coord_hub:
        hub_server = start_muloco_http_hub(work_dir, delta_dir, args.hub_port, args.hub_token)
        print(f"[muloco-coord] Embedded HTTP MuLoCo Hub listening on 127.0.0.1:{args.hub_port}", flush=True)
    elif use_r2:
        print(f"[muloco-{args.worker_id}] Using Cloudflare R2 Edge Transport ({args.r2_url})", flush=True)

    if args.is_coordinator and args.seed_ckpt:
        existing = (
            _hub_list(args.r2_url, args.r2_token)
            if use_r2
            else (
                [p.name for p in work_dir.glob("round_*_global.pt")]
                if use_coord_hub
                else _rclone_ls(rclone_bin, args.rclone_conf, remote_muloco)
            )
        )
        if find_latest_global_round(existing) is None:
            seed_p = pathlib.Path(args.seed_ckpt)
            r0_local = work_dir / "round_0000_global.pt"
            if seed_p != r0_local:
                shutil.copy2(seed_p, r0_local)
            if use_r2:
                print(f"[muloco-{args.worker_id}] Seeding round_0000_global.pt -> R2", flush=True)
                r2_upload_multipart(args.r2_url, args.r2_token, r0_local, "round_0000_global.pt")
            elif not use_coord_hub:
                print(f"[muloco-{args.worker_id}] Seeding round_0000_global.pt -> {remote_muloco}", flush=True)
                _run(_rclone_upload_cmd(rclone_bin, args.rclone_conf, str(r0_local), f"{remote_muloco}/round_0000_global.pt"))

    rt: dict[str, Any] | None = None
    async_mirror_proc: subprocess.Popen | None = None
    rounds_done = 0
    cur_round = args.start_round

    while True:
        if args.max_rounds > 0 and rounds_done >= args.max_rounds:
            print(f"[muloco-{args.worker_id}] Completed requested max_rounds={args.max_rounds}. Exiting cleanly.", flush=True)
            break
        if (time.perf_counter() - t_start) >= max_wall_sec:
            print(f"[muloco-{args.worker_id}] Reached max_wall_hours={args.max_wall_hours}h. Exiting cleanly.", flush=True)
            break

        # 1. Discover / pull compact ~2.0 GB BF16 global checkpoint for this round
        wait_start = time.perf_counter()
        while True:
            if use_r2:
                files = _hub_list(args.r2_url, args.r2_token)
            elif use_coord_hub:
                files = [p.name for p in work_dir.glob("round_*_global.pt")]
            elif use_peer_hub:
                files = _hub_list(args.hub_url, args.hub_token)
            else:
                files = _rclone_ls(rclone_bin, args.rclone_conf, remote_muloco)
            latest_r = find_latest_global_round(files)
            if cur_round < 0:
                if latest_r is not None:
                    cur_round = latest_r
                    break
            elif latest_r is not None and latest_r >= cur_round:
                if latest_r > cur_round:
                    print(f"[muloco-{args.worker_id}] Fast-forwarding from round {cur_round} -> {latest_r}", flush=True)
                    cur_round = latest_r
                break
            if (time.perf_counter() - wait_start) > 3600:
                raise TimeoutError(f"Timed out waiting for round_{cur_round:04d}_global.pt")
            time.sleep(5 if (use_r2 or use_coord_hub or use_peer_hub) else 10)

        global_name = f"round_{cur_round:04d}_global.pt"
        global_local = work_dir / global_name
        if not global_local.exists():
            t_dl = time.perf_counter()
            if use_r2:
                print(f"[muloco-{args.worker_id}] Pulling {global_name} from Cloudflare R2...", flush=True)
                _hub_download(args.r2_url, args.r2_token, global_name, global_local)
            elif use_peer_hub:
                print(f"[muloco-{args.worker_id}] Pulling {global_name} from Coordinator HTTP Hub...", flush=True)
                _hub_download(args.hub_url, args.hub_token, global_name, global_local)
            else:
                print(f"[muloco-{args.worker_id}] Pulling {global_name} from Drive...", flush=True)
                _run([rclone_bin, "--config", args.rclone_conf, "copyto", f"{remote_muloco}/{global_name}", str(global_local)])
            print(
                f"[muloco-{args.worker_id}] Pulled {global_name} ({global_local.stat().st_size/1e6:.1f} MB) in {time.perf_counter()-t_dl:.1f}s",
                flush=True,
            )

        # 2. Initialize compiled runtime ONCE on first round; thereafter copy global weights IN-PLACE (0 recompile!)
        if rt is None:
            rt = _build_persistent_runtime(args, global_local, local_latest, device)

        base_obj = torch.load(global_local, map_location="cpu", weights_only=False)
        base_sd = _extract_model_sd(base_obj)
        global_step = int(base_obj.get("step", 0))
        copied = load_weights_inplace(rt["raw_model"], base_sd)
        if device.type == "cuda":
            torch.cuda.synchronize(device)

        disjoint_cursor = compute_disjoint_cursor(
            args.base_cursor, args.worker_rank, cur_round, args.local_steps, args.grad_accum
        )
        anneal_cursor = compute_disjoint_cursor(
            0, args.worker_rank, cur_round, args.local_steps, args.grad_accum, stride=250_000
        )
        print(
            f"[muloco-{args.worker_id}] Round {cur_round} START (persistent, 0 recompile after R0) | global_step={global_step:,} "
            f"| H={args.local_steps} | cursor={disjoint_cursor:,} | weights_synced={copied}",
            flush=True,
        )

        # 3. Train H inner NorMuon steps directly in-process
        t_r = time.perf_counter()
        final_train_cursor, final_anneal_cursor, _last_ce, _skips = _train_inner_round(
            rt,
            args,
            device,
            global_step=global_step,
            train_cursor=disjoint_cursor,
            anneal_cursor=anneal_cursor,
            local_steps=args.local_steps,
        )
        print(
            f"[muloco-{args.worker_id}] Round {cur_round} INNER DONE in {(time.perf_counter()-t_r)/60:.1f}m",
            flush=True,
        )

        # 4. Compute compact BF16 delta IN MEMORY (~1.98 GB) and push via HTTP Hub or Drive
        t_sync = time.perf_counter()
        worker_sd_cpu = {k: v.detach().cpu() for k, v in rt["raw_model"].state_dict().items()}
        my_delta = compute_weight_delta(base_sd, worker_sd_cpu)
        del worker_sd_cpu
        round_tag = f"round_{cur_round:04d}"
        my_delta_path = delta_dir / f"{round_tag}_delta_{args.worker_id}.pt"
        torch.save({"round": cur_round, "worker_id": args.worker_id, "delta": my_delta}, my_delta_path)
        print(
            f"[muloco-{args.worker_id}] Saved BF16 delta {my_delta_path.name} ({my_delta_path.stat().st_size/1e6:.1f} MB)",
            flush=True,
        )
        if use_r2:
            if not args.is_coordinator:
                r2_upload_multipart(args.r2_url, args.r2_token, my_delta_path, my_delta_path.name)
                print(
                    f"[muloco-{args.worker_id}] Pushed {my_delta_path.name} to Cloudflare R2 in {time.perf_counter()-t_sync:.1f}s",
                    flush=True,
                )
        elif use_peer_hub:
            _hub_upload_delta(args.hub_url, args.hub_token, my_delta_path, my_delta_path.name)
            print(
                f"[muloco-{args.worker_id}] Pushed {my_delta_path.name} to HTTP Hub in {time.perf_counter()-t_sync:.1f}s",
                flush=True,
            )
        elif not use_coord_hub:
            _run(_rclone_upload_cmd(rclone_bin, args.rclone_conf, str(my_delta_path), f"{remote_muloco}/{my_delta_path.name}"))
            print(
                f"[muloco-{args.worker_id}] Uploaded {my_delta_path.name} in {time.perf_counter()-t_sync:.1f}s",
                flush=True,
            )

        # 5. Coordinator merges deltas IN-PROCESS, runs fast held-out eval_ce on live model, publishes next global
        next_round = cur_round + 1
        if args.is_coordinator:
            q_start = time.perf_counter()
            prefix = f"{round_tag}_delta_"
            while True:
                if use_r2:
                    files = sorted(set(_hub_list(args.r2_url, args.r2_token)) | {my_delta_path.name})
                elif use_coord_hub:
                    files = [p.name for p in delta_dir.glob(f"{prefix}*.pt")]
                else:
                    files = _rclone_ls(rclone_bin, args.rclone_conf, remote_muloco)
                found_deltas = sorted(f for f in files if f.startswith(prefix) and f.endswith(".pt"))
                if len(found_deltas) >= args.expected_workers:
                    print(
                        f"[muloco-coord] Round {cur_round} quorum met ({len(found_deltas)}/{args.expected_workers}): {found_deltas}",
                        flush=True,
                    )
                    break
                if (time.perf_counter() - q_start) >= args.quorum_wait_sec and len(found_deltas) >= 1:
                    print(
                        f"[muloco-coord] Round {cur_round} quorum timeout ({args.quorum_wait_sec}s), proceeding fault-tolerantly with {len(found_deltas)} delta(s): {found_deltas}",
                        flush=True,
                    )
                    break
                time.sleep(3 if (use_r2 or use_coord_hub) else 10)

            # Pull only missing peer deltas (skip re-downloading coordinator's own local delta)
            deltas: list[dict[str, torch.Tensor]] = []
            for fname in found_deltas:
                lp = delta_dir / fname
                if fname == my_delta_path.name:
                    deltas.append(my_delta)
                    continue
                if not lp.exists():
                    if use_r2:
                        _hub_download(args.r2_url, args.r2_token, fname, lp)
                    else:
                        _run([rclone_bin, "--config", args.rclone_conf, "copyto", f"{remote_muloco}/{fname}", str(lp)])
                deltas.append(torch.load(lp, map_location="cpu", weights_only=False)["delta"])

            outer_buf_path = work_dir / "outer_momentum.pt"
            if len(deltas) == 1:
                # Solo GPU guard: bypass Outer Nesterov amplification when K==1 so single-GPU
                # preserves exact pure inner NorMuon weights without overshooting the loss valley.
                d0 = deltas[0]
                next_sd = {
                    k: (
                        (base_t.detach().float().cpu() - d0[k].detach().float().cpu()).to(base_t.dtype)
                        if (base_t.is_floating_point() and k in d0)
                        else base_t.detach().clone().cpu()
                    )
                    for k, base_t in base_sd.items()
                }
                del deltas
            else:
                outer_buf = torch.load(outer_buf_path, map_location="cpu", weights_only=False) if outer_buf_path.exists() else None
                next_sd, next_buf = apply_outer_nesterov_step(
                    base_sd,
                    deltas,
                    outer_buf,
                    outer_lr=args.outer_lr,
                    outer_momentum=args.outer_momentum,
                )
                torch.save(next_buf, outer_buf_path)
                del deltas, outer_buf, next_buf

            compact_sd = {k: (v.to(torch.bfloat16) if v.is_floating_point() else v) for k, v in next_sd.items()}
            next_global_step = global_step + len(found_deltas) * int(args.local_steps)
            next_global = work_dir / f"round_{next_round:04d}_global.pt"
            merged_payload: dict[str, Any] = {
                "model": compact_sd,
                "config": base_obj.get("config") or rt["cfg"].to_dict(),
                "step": next_global_step,
                "train_cursor": final_train_cursor,
                "anneal_cursor": final_anneal_cursor,
                "muloco_round": cur_round,
                "muloco_workers": [pathlib.Path(f).stem for f in found_deltas],
            }
            _atomic_torch_save(merged_payload, next_global)
            del next_sd, merged_payload

            if use_r2:
                t_up = time.perf_counter()
                r2_upload_multipart(args.r2_url, args.r2_token, next_global, next_global.name)
                print(
                    f"[muloco-coord] Uploaded {next_global.name} ({next_global.stat().st_size/1e6:.1f} MB) -> Cloudflare R2 in {time.perf_counter()-t_up:.1f}s",
                    flush=True,
                )
                # Keep R2 bucket inside 10 GB free tier: delete consumed peer deltas + old globals (>2 rounds old)
                for fname in found_deltas:
                    if fname != my_delta_path.name:
                        r2_delete_key(args.r2_url, args.r2_token, fname)
                r2_globals = sorted(f for f in _hub_list(args.r2_url, args.r2_token) if re.fullmatch(r"round_\d{4}_global\.pt", f))
                for old_g in r2_globals[:-2]:
                    r2_delete_key(args.r2_url, args.r2_token, old_g)
            elif not use_coord_hub:
                t_up = time.perf_counter()
                _run(_rclone_upload_cmd(rclone_bin, args.rclone_conf, str(next_global), f"{remote_muloco}/{next_global.name}"))
                print(
                    f"[muloco-coord] Uploaded {next_global.name} ({next_global.stat().st_size/1e6:.1f} MB) in {time.perf_counter()-t_up:.1f}s",
                    flush=True,
                )
            else:
                print(
                    f"[muloco-coord] Published {next_global.name} ({next_global.stat().st_size/1e6:.1f} MB) on HTTP Hub immediately!",
                    flush=True,
                )

            # Evaluate held-out CE directly on live raw_model (zero extra VRAM allocation!)
            eval_ce: float | None = None
            if rt["eval_ds"] is not None:
                load_weights_inplace(rt["raw_model"], compact_sd)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                eval_ce = evaluate_ce_only(rt["raw_model"], rt["eval_ds"], device, eval_batches=args.eval_batches)

            rec: dict[str, Any] = {
                "round": cur_round,
                "next_round": next_round,
                "global_step": next_global_step,
                "global_tokens_b": round(next_global_step * rt["tokens_per_step"] / 1e9, 4),
                "eval_ce": round(eval_ce, 4) if eval_ce is not None else None,
                "workers_merged": len(found_deltas),
                "sync_sec": round(time.perf_counter() - t_sync, 1),
                "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            }
            print(f"[muloco-coord] MERGED ROUND {cur_round} -> {json.dumps(rec, ensure_ascii=False)}", flush=True)
            metrics_path = work_dir / "muloco_metrics.jsonl"
            with metrics_path.open("a", encoding="utf-8") as mf:
                mf.write(json.dumps(rec, ensure_ascii=False) + "\n")

            # Non-blocking Drive durability mirror (never stalls GPU training even if Drive rate-limits!)
            if remote_ckpt:
                if async_mirror_proc is not None and async_mirror_proc.poll() is None:
                    # Don't block next round if previous Drive backup is still retrying
                    pass
                elif use_r2 or use_coord_hub:
                    stage = work_dir / ".async_drive_latest.pt"
                    stage.unlink(missing_ok=True)
                    try:
                        os.link(next_global, stage)
                    except OSError:
                        shutil.copy2(next_global, stage)
                    cmd_str = (
                        f'"{rclone_bin}" --config "{args.rclone_conf}" copyto --drive-chunk-size 32M --low-level-retries 20 "{stage}" "{remote_ckpt}/latest.pt" '
                        f'&& "{rclone_bin}" --config "{args.rclone_conf}" copyto "{metrics_path}" "{remote_ckpt}/muloco_metrics.jsonl" '
                        f'; rm -f "{stage}"'
                    )
                    async_mirror_proc = subprocess.Popen(["/bin/sh", "-c", cmd_str], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                else:
                    cmd_str = (
                        f'"{rclone_bin}" --config "{args.rclone_conf}" copyto "{remote_muloco}/{next_global.name}" "{remote_ckpt}/latest.pt" '
                        f'&& "{rclone_bin}" --config "{args.rclone_conf}" copyto "{metrics_path}" "{remote_ckpt}/muloco_metrics.jsonl"'
                    )
                    async_mirror_proc = subprocess.Popen(["/bin/sh", "-c", cmd_str], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

            # Prune old local checkpoints to save SSD
            for old in sorted(work_dir.glob("round_*_global.pt"))[:-2]:
                old.unlink(missing_ok=True)
            for old_d in sorted(delta_dir.glob("round_*_delta_*.pt"))[:-8]:
                old_d.unlink(missing_ok=True)

        del base_obj, base_sd, my_delta
        cur_round = next_round
        rounds_done += 1

    # Save local inner NorMuon optimizer state cleanly on graceful exit
    if rt is not None:
        if async_mirror_proc is not None and async_mirror_proc.poll() is None:
            async_mirror_proc.wait()
        _atomic_torch_save(
            {
                "step": int(cur_round),
                "model": {k: v.detach().cpu() for k, v in rt["raw_model"].state_dict().items()},
                "optimizer": rt["opt"].state_dict(),
                "config": rt["cfg"].to_dict(),
            },
            local_latest,
        )
        print(f"[muloco-{args.worker_id}] Saved graceful exit state -> {local_latest}", flush=True)


    if hub_server is not None:
        hub_server.shutdown()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Persistent In-Process Multi-Colab MuLoCo Worker/Coordinator")
    p.add_argument("--worker-id", required=True, help="Unique ID (e.g. w0, w1, w2)")
    p.add_argument("--worker-rank", type=int, required=True, help="0, 1, 2, 3... for disjoint data slicing")
    p.add_argument("--is-coordinator", action="store_true", default=False)
    p.add_argument("--r2-url", default="", help="Cloudflare R2 Worker URL for ultra-fast parallel multipart sync (0 rate limits, 0 egress).")
    p.add_argument("--r2-token", default="", help="Bearer auth token for Cloudflare R2 Worker.")
    p.add_argument("--hub-port", type=int, default=0, help="Coordinator embedded HTTP Hub port (e.g. 18999) for direct sync.")
    p.add_argument("--hub-url", default="", help="Peer worker Coordinator HTTP Hub URL (e.g. https://xxxx.trycloudflare.com).")
    p.add_argument("--hub-token", default="", help="Bearer auth token for Coordinator HTTP Hub.")
    p.add_argument("--expected-workers", type=int, default=2)
    p.add_argument("--quorum-wait-sec", type=int, default=480)
    p.add_argument("--seed-ckpt", default="", help="Optional local checkpoint to seed round_0000_global.pt")
    p.add_argument("--start-round", type=int, default=-1, help="-1 auto-discovers latest global round on Drive")
    p.add_argument("--max-rounds", type=int, default=0, help="0 = unlimited until max-wall-hours")
    p.add_argument("--local-steps", type=int, default=500, help="Inner NorMuon steps H per MuLoCo round (default 500)")
    p.add_argument("--outer-lr", type=float, default=0.7)
    p.add_argument("--outer-momentum", type=float, default=0.7)
    p.add_argument("--work-dir", default="/content/meiiie_lab/muloco_run")
    p.add_argument("--muloco-drive-dir", default="meiiie_gdrive:Meiiie_Data_Vault/muloco_1b_v4")
    p.add_argument("--ckpt-drive-dir", default="meiiie_gdrive:Meiiie_Data_Vault/checkpoints/meiiie_1b_v4")
    p.add_argument("--rclone-conf", default="/root/.config/rclone/rclone.conf")
    p.add_argument("--preset", default="meiiie-1b-v4")
    p.add_argument("--train-bin", required=True)
    p.add_argument("--anneal-bin", required=True)
    p.add_argument("--eval-bin", required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--micro-batch", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=16)
    p.add_argument("--max-steps", type=int, default=95367)
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--decay-steps", type=int, default=14305)
    p.add_argument("--early-anneal-start-step", type=int, default=0, help="Optional step to start 25%% early Diamond mixing before WSD decay.")
    p.add_argument("--muon-lr", type=float, default=0.008)
    p.add_argument("--adam-lr", type=float, default=3e-4)
    p.add_argument("--ce-chunk-tokens", type=int, default=16384)
    p.add_argument("--fused-ce", default="chunked", choices=["chunked", "liger"])
    p.add_argument("--fp8", default="tensorwise", choices=["none", "tensorwise", "rowwise", "mxfp8", "mxfp8_cublas"])
    p.add_argument("--compile", action="store_true", default=True)
    p.add_argument("--no-compile", dest="compile", action="store_false")
    p.add_argument("--compile-mode", default="default", choices=["default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs"])
    p.add_argument("--triton-canon", action="store_true", default=False)
    p.add_argument("--checkpoint-blocks", action="store_true", default=False)
    p.add_argument("--checkpoint-every", type=int, default=1)
    p.add_argument("--eval-batches", type=int, default=32)
    p.add_argument("--log-interval", type=int, default=20)
    p.add_argument("--base-cursor", type=int, default=104000)
    p.add_argument("--max-wall-hours", type=float, default=22.5)
    p.add_argument("--seed", type=int, default=20261128)
    return p.parse_args()


if __name__ == "__main__":
    run_muloco_loop(parse_args())
