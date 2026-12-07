"""Autonomous Fault-Tolerant Multi-Colab MuLoCo Worker & Coordinator Runner.

Links 2 to 4+ independent Google Colab Blackwell G4 GPUs (across 1 or multiple accounts) via Google Drive:
  - Each worker pulls `round_{r:04d}_global.pt`, trains `H` inner NorMuon steps on its own disjoint
    data partition (`--worker-rank`), uploads a compact ~1.98 GB BF16 weight delta to Drive.
  - The coordinator waits up to `--quorum-wait-sec` for `--expected-workers` deltas (fault-tolerant:
    proceeds with >= 1 surviving delta if another Colab hits 24h cutoff), applies Outer SGD Nesterov
    (`muloco_drive_sync.py`), runs fast held-out `eval_ce` verification on the merged global weights,
    uploads `round_{r+1:04d}_global.pt` + updates `checkpoints/meiiie_1b_v4/latest.pt`, and starts round r+1.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import shutil
import subprocess
import sys
import time
from typing import Any

import torch


def _run(cmd: list[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, text=True, capture_output=True, check=check)


def _rclone_ls(rclone_bin: str, rclone_conf: str, remote_dir: str) -> list[str]:
    proc = _run([rclone_bin, "--config", rclone_conf, "lsf", remote_dir], check=False)
    if proc.returncode != 0:
        return []
    return [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]


def find_latest_global_round(files: list[str]) -> int | None:
    best: int | None = None
    for name in files:
        m = re.fullmatch(r"round_(\d{4})_global\.pt", name)
        if m:
            r = int(m.group(1))
            if best is None or r > best:
                best = r
    return best


def compute_disjoint_cursor(base_cursor: int, worker_rank: int, round_idx: int, local_steps: int, grad_accum: int, stride: int = 1_100_000) -> int:
    return int(base_cursor + worker_rank * stride + round_idx * local_steps * grad_accum)


def _eval_global_ckpt(ckpt_path: pathlib.Path, eval_bin: str, preset: str, seq_len: int) -> float | None:
    if not eval_bin or not pathlib.Path(eval_bin).exists():
        return None
    from meiiie.config import get_preset
    from meiiie.dataset import MemmapPackedDataset
    from meiiie.kaggle_train_60m import evaluate_ce_only
    from meiiie.model import MeiiieV2

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = get_preset(preset, max_seq_len=seq_len)
    model = MeiiieV2(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    eval_ds = MemmapPackedDataset(eval_bin, seq_len=seq_len, dtype="uint16")
    ce = evaluate_ce_only(model, eval_ds, device, eval_batches=32)
    del model, ckpt
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return float(ce)


def run_muloco_loop(args: argparse.Namespace) -> None:
    work_dir = pathlib.Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    delta_dir = work_dir / "deltas"
    delta_dir.mkdir(parents=True, exist_ok=True)
    local_run_dir = work_dir / f"worker_{args.worker_id}"
    local_run_dir.mkdir(parents=True, exist_ok=True)
    rclone_bin = shutil.which("rclone") or "rclone"
    remote_muloco = args.muloco_drive_dir.rstrip("/")
    remote_ckpt = args.ckpt_drive_dir.rstrip("/")

    t_start = time.perf_counter()
    max_wall_sec = args.max_wall_hours * 3600.0 if args.max_wall_hours > 0 else float("inf")

    # Seed round_0000_global.pt on Drive if coordinator and --seed-ckpt is provided
    if args.is_coordinator and args.seed_ckpt:
        existing = _rclone_ls(rclone_bin, args.rclone_conf, remote_muloco)
        if find_latest_global_round(existing) is None:
            seed_p = pathlib.Path(args.seed_ckpt)
            r0_local = work_dir / "round_0000_global.pt"
            if seed_p != r0_local:
                shutil.copy2(seed_p, r0_local)
            print(f"[muloco-{args.worker_id}] Seeding round_0000_global.pt -> {remote_muloco}", flush=True)
            _run([rclone_bin, "--config", args.rclone_conf, "copyto", str(r0_local), f"{remote_muloco}/round_0000_global.pt"])

    rounds_done = 0
    cur_round = args.start_round

    while True:
        if args.max_rounds > 0 and rounds_done >= args.max_rounds:
            print(f"[muloco-{args.worker_id}] Completed requested max_rounds={args.max_rounds}. Exiting cleanly.", flush=True)
            break
        if (time.perf_counter() - t_start) >= max_wall_sec:
            print(f"[muloco-{args.worker_id}] Reached max_wall_hours={args.max_wall_hours}h. Exiting cleanly.", flush=True)
            break

        # 1. Discover / wait for global round checkpoint on Drive
        wait_start = time.perf_counter()
        while True:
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
            if (time.perf_counter() - wait_start) > 1200:
                raise TimeoutError(f"Timed out waiting for round_{cur_round:04d}_global.pt on {remote_muloco}")
            time.sleep(10)

        global_name = f"round_{cur_round:04d}_global.pt"
        global_local = work_dir / global_name
        if not global_local.exists():
            print(f"[muloco-{args.worker_id}] Pulling {global_name} from Drive...", flush=True)
            _run([rclone_bin, "--config", args.rclone_conf, "copyto", f"{remote_muloco}/{global_name}", str(global_local)])

        # 2. Launch inner NorMuon training for H steps on this worker's disjoint data slice
        local_latest = local_run_dir / "latest.pt"
        disjoint_cursor = compute_disjoint_cursor(
            args.base_cursor, args.worker_rank, cur_round, args.local_steps, args.grad_accum
        )
        train_cmd = [
            sys.executable, "-u", "-m", "meiiie.kaggle_train_60m",
            "--preset", args.preset,
            "--train-bin", args.train_bin,
            "--anneal-bin", args.anneal_bin,
            "--eval-bin", args.eval_bin,
            "--tokenizer", args.tokenizer,
            "--output-dir", str(local_run_dir),
            "--seq-len", str(args.seq_len),
            "--micro-batch", str(args.micro_batch),
            "--grad-accum", str(args.grad_accum),
            "--max-steps", str(args.max_steps),
            "--warmup-steps", str(args.warmup_steps),
            "--decay-steps", str(args.decay_steps),
            "--muon-lr", str(args.muon_lr),
            "--adam-lr", str(args.adam_lr),
            "--eval-interval", "999999",
            "--save-interval", str(args.local_steps),
            "--save-interval-minutes", "0",
            "--log-interval", str(args.log_interval),
            "--max-wall-hours", "0",
            "--stop-after-steps", str(args.local_steps),
            "--force-train-cursor", str(disjoint_cursor),
            "--compile",
            "--compile-mode", "default",
            "--ce-chunk-tokens", str(args.ce_chunk_tokens),
            "--fused-ce", "chunked",
            "--fp8", "tensorwise",
        ]
        if local_latest.exists():
            # Keep worker's inner NorMuon momentum, override weights with global Outer Nesterov weights
            train_cmd += ["--resume", str(local_latest), "--override-weights", str(global_local)]
        else:
            train_cmd += ["--resume", str(global_local)]

        print(
            f"[muloco-{args.worker_id}] Round {cur_round} START | H={args.local_steps} | cursor={disjoint_cursor:,}",
            flush=True,
        )
        t_r = time.perf_counter()
        rc = subprocess.run(train_cmd)
        if rc.returncode != 0:
            raise RuntimeError(f"Inner training failed with code {rc.returncode} at round {cur_round}")
        print(f"[muloco-{args.worker_id}] Round {cur_round} INNER DONE in {(time.perf_counter()-t_r)/60:.1f}m", flush=True)

        # 3. Push compact BF16 delta (~1.98 GB) to Drive
        push_cmd = [
            sys.executable, "-u", "-m", "meiiie.muloco_drive_sync",
            "--action", "push-delta",
            "--base-ckpt", str(global_local),
            "--worker-ckpt", str(local_latest),
            "--worker-id", args.worker_id,
            "--round", str(cur_round),
            "--delta-dir", str(delta_dir),
            "--drive-dir", remote_muloco,
            "--rclone-conf", args.rclone_conf,
        ]
        rc_p = subprocess.run(push_cmd)
        if rc_p.returncode != 0:
            raise RuntimeError(f"push-delta failed ({rc_p.returncode}) at round {cur_round}")

        # 4. Coordinator waits for quorum, merges Outer Nesterov, evaluates held-out CE, uploads next global round
        next_round = cur_round + 1
        if args.is_coordinator:
            q_start = time.perf_counter()
            prefix = f"round_{cur_round:04d}_delta_"
            while True:
                files = _rclone_ls(rclone_bin, args.rclone_conf, remote_muloco)
                found_deltas = sorted(f for f in files if f.startswith(prefix) and f.endswith(".pt"))
                if len(found_deltas) >= args.expected_workers:
                    print(f"[muloco-coord] Round {cur_round} quorum met ({len(found_deltas)}/{args.expected_workers}): {found_deltas}", flush=True)
                    break
                if (time.perf_counter() - q_start) >= args.quorum_wait_sec and len(found_deltas) >= 1:
                    print(
                        f"[muloco-coord] Round {cur_round} quorum timeout ({args.quorum_wait_sec}s), proceeding fault-tolerantly with {len(found_deltas)} delta(s): {found_deltas}",
                        flush=True,
                    )
                    break
                time.sleep(10)

            next_global = work_dir / f"round_{next_round:04d}_global.pt"
            merge_cmd = [
                sys.executable, "-u", "-m", "meiiie.muloco_drive_sync",
                "--action", "merge-round",
                "--base-ckpt", str(global_local),
                "--round", str(cur_round),
                "--delta-dir", str(delta_dir),
                "--drive-dir", remote_muloco,
                "--rclone-conf", args.rclone_conf,
                "--outer-lr", str(args.outer_lr),
                "--outer-momentum", str(args.outer_momentum),
                "--local-steps", str(args.local_steps),
                "--outer-state", str(work_dir / "outer_momentum.pt"),
                "--output-ckpt", str(next_global),
            ]
            rc_m = subprocess.run(merge_cmd)
            if rc_m.returncode != 0:
                raise RuntimeError(f"merge-round failed ({rc_m.returncode}) at round {cur_round}")

            # Upload next global round + mirror to checkpoints/meiiie_1b_v4/latest.pt + run held-out eval CE
            eval_ce = _eval_global_ckpt(next_global, args.eval_bin, args.preset, args.seq_len)
            merged_meta = torch.load(next_global, map_location="cpu", weights_only=False)
            g_step = int(merged_meta.get("step", 0))
            del merged_meta
            rec: dict[str, Any] = {
                "round": cur_round,
                "next_round": next_round,
                "global_step": g_step,
                "global_tokens_b": round(g_step * args.micro_batch * args.grad_accum * args.seq_len / 1e9, 4),
                "eval_ce": round(eval_ce, 4) if eval_ce is not None else None,
                "workers_merged": len(found_deltas),
                "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            }
            print(f"[muloco-coord] MERGED ROUND {cur_round} -> {json.dumps(rec, ensure_ascii=False)}", flush=True)
            with (work_dir / "muloco_metrics.jsonl").open("a", encoding="utf-8") as mf:
                mf.write(json.dumps(rec, ensure_ascii=False) + "\n")

            # muloco_drive_sync already uploaded round_{next_round:04d}_global.pt to remote_muloco;
            # mirror to checkpoints/meiiie_1b_v4/latest.pt for single-file resume convenience
            if remote_ckpt:
                _run([rclone_bin, "--config", args.rclone_conf, "copyto", str(next_global), f"{remote_ckpt}/latest.pt"])
                _run([rclone_bin, "--config", args.rclone_conf, "copyto", str(work_dir / "muloco_metrics.jsonl"), f"{remote_ckpt}/muloco_metrics.jsonl"])

            # Clean old local global checkpoints (keep only latest 2 to save SSD)
            for old in sorted(work_dir.glob("round_*_global.pt"))[:-2]:
                old.unlink(missing_ok=True)
            for old_d in sorted(delta_dir.glob("round_*_delta_*.pt"))[:-8]:
                old_d.unlink(missing_ok=True)

        cur_round = next_round
        rounds_done += 1


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Autonomous Multi-Colab MuLoCo Worker/Coordinator")
    p.add_argument("--worker-id", required=True, help="Unique ID (e.g. w0, w1, w2)")
    p.add_argument("--worker-rank", type=int, required=True, help="0, 1, 2, 3... for disjoint data slicing")
    p.add_argument("--is-coordinator", action="store_true", default=False)
    p.add_argument("--expected-workers", type=int, default=2)
    p.add_argument("--quorum-wait-sec", type=int, default=360)
    p.add_argument("--seed-ckpt", default="", help="Optional local checkpoint to seed round_0000_global.pt")
    p.add_argument("--start-round", type=int, default=-1, help="-1 auto-discovers latest global round on Drive")
    p.add_argument("--max-rounds", type=int, default=0, help="0 = unlimited until max-wall-hours")
    p.add_argument("--local-steps", type=int, default=200)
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
    p.add_argument("--muon-lr", type=float, default=0.008)
    p.add_argument("--adam-lr", type=float, default=3e-4)
    p.add_argument("--ce-chunk-tokens", type=int, default=16384)
    p.add_argument("--log-interval", type=int, default=20)
    p.add_argument("--base-cursor", type=int, default=100000)
    p.add_argument("--max-wall-hours", type=float, default=22.5)
    return p.parse_args()


if __name__ == "__main__":
    run_muloco_loop(parse_args())
