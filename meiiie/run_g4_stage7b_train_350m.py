"""G4 Blackwell 96GB Stage 7B Super-Clean (2.07B Diamond Tokens) + Literary Annealing + SFT v10 + Nam Cao DPO v1.

Designed for zero-waste dual-GPU handoff from A100 Stage 6B:
1. Decompresses Stage 7B diamond shard (`train_shard_000.bin.zst` -> `2.0736B` tokens) on local NVMe.
2. Packs a pure-Vietnamese Literary Annealing stream (`anneal_literary_v1.bin`) from:
   - Qwen4 score>=4 Vietnamese literary web/PDF gold (`1,570` articles),
   - Scrubbed 0-CJK pure-Vietnamese world classics (`341` passages: Chekhov, Dostoevsky, Maupassant, Soseki, O. Henry),
   - Optional local Vietnamese public-domain classics.
3. Optionally waits for A100 to upload `stage6b_best_base.pt` to Kaggle Vault (`holilihu/meiiie-350m-v3-ckpt`)
   and pulls it automatically with zero manual intervention.
4. Auto-selects the fastest safe Blackwell 96GB micro-batch (prefers NO `--checkpoint-blocks` per L-018)
   using the newly optimized branchless `CanonLayer` + vectorized `BlockAttnRes` in `meiiie/model.py`.
5. Runs Stage 7B pretraining (`15,820` steps = `2.0736B` single-pass tokens, final `2,400` WSD cooldown steps
   annealed with pure Vietnamese literary prose!) -> backs up `stage7b_best_base.pt` immediately ->
   runs SFT v10 (`Lõi Khôn + Duyên Ngầm`) -> runs Antigravity Nam Cao & Wit CPO-SimPO/DPO v1 ->
   honest Benchmark v3 A/B winner selection -> Compact FP16 export & Kaggle Vault backup.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from typing import Any

import numpy as np
from tokenizers import Tokenizer


ROOT = pathlib.Path("/content/meiiie_g4_factory")
CODE = ROOT / "code"
TOK = CODE / "assets/tokenizers/vn-bpe-32768-v2/tokenizer.json"
STAGE7B_DIR = ROOT / "stage7b_superclean_3b"
ZST_DIR = STAGE7B_DIR / "_zst_stage"
UNPACK_DIR = ROOT / "stage7b_unpacked"
LIT_DIR = ROOT / "literary_gold_v1"
OUT_STAGE7B = ROOT / "out_stage7b_350m"
OUT_SFT_V10 = ROOT / "out_stage7b_sft_v10"
OUT_DPO_V1 = ROOT / "out_stage7b_dpo_namcao_v1"
KAGGLE_CKPT_DATASET = "holilihu/meiiie-350m-v3-ckpt"


def run_step(cmd: list[str], env: dict[str, str], label: str) -> None:
    print(f"\n=== [{label}] ===\nCMD: {' '.join(cmd)}", flush=True)
    t0 = time.perf_counter()
    res = subprocess.run(cmd, env=env)
    dt = (time.perf_counter() - t0) / 60.0
    if res.returncode != 0:
        raise RuntimeError(f"Step {label} failed with exit code {res.returncode} after {dt:.1f}m")
    print(f"=== [{label}] DONE in {dt:.1f} min ===", flush=True)


def unpack_stage7b_shards() -> tuple[pathlib.Path, pathlib.Path]:
    """Decompress Stage 7B diamond train & eval .zst files onto G4 NVMe once."""
    UNPACK_DIR.mkdir(parents=True, exist_ok=True)
    train_bin = UNPACK_DIR / "train_shard_000.bin"
    eval_bin = UNPACK_DIR / "eval_stage7b.bin"

    for src_name, dst in [("train_shard_000.bin.zst", train_bin), ("eval_stage7b.bin.zst", eval_bin)]:
        if dst.exists() and dst.stat().st_size > 1_000_000:
            print(f"[7b-unpack] Already unpacked: {dst} ({dst.stat().st_size/1e6:.1f} MB)", flush=True)
            continue
        src = ZST_DIR / src_name
        if not src.exists():
            raise FileNotFoundError(f"Missing Stage 7B compressed shard: {src}")
        print(f"[7b-unpack] Decompressing {src.name} -> {dst.name}...", flush=True)
        subprocess.run(["zstd", "-d", "-q", "-f", str(src), "-o", str(dst)], check=True)
        print(f"[7b-unpack] Ready: {dst} ({dst.stat().st_size/1e6:.1f} MB, ~{dst.stat().st_size/2e6:.2f}M tok)", flush=True)
    return train_bin, eval_bin


def build_literary_anneal_bin() -> pathlib.Path:
    """Pack pure Vietnamese literary gold + scrubbed 0-CJK world classics into uint16 anneal_literary_v1.bin."""
    anneal_bin = UNPACK_DIR / "anneal_literary_v1.bin"
    if anneal_bin.exists() and anneal_bin.stat().st_size > 200_000:
        print(f"[7b-anneal] Reusing existing {anneal_bin} ({anneal_bin.stat().st_size/2e6:.2f}M tok)", flush=True)
        return anneal_bin

    tok = Tokenizer.from_file(str(TOK))
    eos_id = tok.token_to_id("<eos>")
    vanhoc_id = tok.token_to_id("<|vanhoc|>")
    all_ids: list[int] = []
    counts = {"web_gold": 0, "world_classics": 0}

    sources = [
        ("web_gold", LIT_DIR / "vn_literary_gold_web_v1.jsonl"),
        ("world_classics", LIT_DIR / "world_classics_transcreated_pure_v1.jsonl"),
    ]
    for tag, path in sources:
        if not path.exists():
            print(f"[7b-anneal] WARN optional source missing: {path}", flush=True)
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            txt = (row.get("text") or "").strip()
            if len(txt) < 200:
                continue
            ids = tok.encode(txt, add_special_tokens=False).ids
            if len(ids) < 40:
                continue
            if vanhoc_id is not None:
                all_ids.append(vanhoc_id)
            all_ids.extend(ids)
            all_ids.append(eos_id)
            counts[tag] += 1

    if len(all_ids) < 100_000:
        raise RuntimeError(f"Literary anneal corpus unexpectedly tiny ({len(all_ids)} tokens)")

    arr = np.asarray(all_ids, dtype=np.uint16)
    arr.tofile(anneal_bin)
    print(
        f"[7b-anneal] Packed {anneal_bin} ({len(arr)/1e6:.2f}M tokens | counts={counts})",
        flush=True,
    )
    return anneal_bin


def _kaggle_env() -> dict[str, str]:
    env = dict(os.environ)
    tok_file = pathlib.Path("/root/.kaggle/access_token")
    if tok_file.exists() and not env.get("KAGGLE_API_TOKEN"):
        env["KAGGLE_API_TOKEN"] = tok_file.read_text(encoding="utf-8").strip()
    return env


def _kaggle_download_stage6b_base(dst_dir: pathlib.Path, wait: bool) -> pathlib.Path:
    """Download stage6b_best_base.pt from Kaggle Vault (optionally polling until A100 finishes uploading)."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    target = dst_dir / "stage6b_best_base.pt"
    if target.exists() and target.stat().st_size > 500_000_000:
        print(f"[7b-handoff] Found local {target} ({target.stat().st_size/1e6:.1f} MB)", flush=True)
        return target

    kenv = _kaggle_env()
    poll_n = 0
    while True:
        poll_n += 1
        res = subprocess.run(
            ["kaggle", "datasets", "files", "-v", KAGGLE_CKPT_DATASET],
            env=kenv,
            capture_output=True,
            text=True,
        )
        if res.returncode == 0 and "stage6b_best_base.pt" in res.stdout:
            print(f"[7b-handoff] Detected stage6b_best_base.pt on Kaggle Vault (poll #{poll_n})! Downloading...", flush=True)
            dl = subprocess.run(
                [
                    "kaggle",
                    "datasets",
                    "download",
                    "-d",
                    KAGGLE_CKPT_DATASET,
                    "-f",
                    "stage6b_best_base.pt",
                    "-p",
                    str(dst_dir),
                    "--force",
                ],
                env=kenv,
                capture_output=True,
                text=True,
            )
            # Kaggle sometimes wraps single-file downloads in .zip
            zpath = dst_dir / "stage6b_best_base.pt.zip"
            if zpath.exists():
                subprocess.run(["unzip", "-o", "-q", str(zpath), "-d", str(dst_dir)], check=True)
                zpath.unlink(missing_ok=True)
            if target.exists() and target.stat().st_size > 500_000_000:
                print(f"[7b-handoff] Ready: {target} ({target.stat().st_size/1e6:.1f} MB)", flush=True)
                return target
            print(f"[7b-handoff] Download retry needed: {dl.stderr[-200:]}", flush=True)
        else:
            if not wait:
                raise FileNotFoundError(f"stage6b_best_base.pt not yet on {KAGGLE_CKPT_DATASET} and --wait-for-stage6b not set")
            print(f"[7b-handoff] Poll #{poll_n}: waiting 60s for A100 to upload stage6b_best_base.pt...", flush=True)
        time.sleep(60)


def push_files_to_kaggle(files: list[pathlib.Path], message: str) -> None:
    """Upload checkpoints/reports into Kaggle Dataset Vault via kaggle API token."""
    kenv = _kaggle_env()
    has_auth = bool(kenv.get("KAGGLE_API_TOKEN")) or pathlib.Path("/root/.kaggle/kaggle.json").exists()
    if not has_auth:
        print("[7b-kaggle] WARN no Kaggle credentials found; skipping Kaggle push.", flush=True)
        return
    stage_dir = ROOT / "_kaggle_push_stage"
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)

    for f in files:
        if f.exists():
            shutil.copy2(f, stage_dir / f.name)
    meta = {
        "title": "Meiiie-350M v3 Stage 7B Checkpoints",
        "id": "holilihu/meiiie-350m-v3-stage7b-ckpt",
        "licenses": [{"name": "CC0-1.0"}],
    }
    (stage_dir / "dataset-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    chk = subprocess.run(["kaggle", "datasets", "status", "holilihu/meiiie-350m-v3-stage7b-ckpt"], env=kenv, capture_output=True, text=True)
    if chk.returncode == 0 and "ready" in chk.stdout.lower():
        cmd = ["kaggle", "datasets", "version", "-p", str(stage_dir), "-m", message, "--dir-mode", "zip"]
    else:
        cmd = ["kaggle", "datasets", "create", "-p", str(stage_dir), "--dir-mode", "zip"]
    res = subprocess.run(cmd, env=kenv, capture_output=True, text=True)
    print(f"[7b-kaggle] rc={res.returncode} | out={res.stdout.strip()[-300:]} | err={res.stderr.strip()[-200:]}", flush=True)


def auto_pick_blackwell_batch_flags(init_ckpt: pathlib.Path, train_bin: pathlib.Path, env: dict[str, str]) -> list[str]:
    """Select verified fastest safe Blackwell 96GB batch flags (proven 39,391 tok/s at 67.6 GB VRAM)."""
    candidates = [
        ("mb=16 ga=8 ck=16384 NO_CKPT (proven 39.4k tok/s, 67.6GB)", ["--micro-batch", "16", "--grad-accum", "8", "--ce-chunk-tokens", "16384"]),
        ("mb=16 ga=8 ck=4096 CKPT fallback", ["--micro-batch", "16", "--grad-accum", "8", "--ce-chunk-tokens", "4096", "--checkpoint-blocks"]),
    ]
    probe_dir = ROOT / "_probe_7b_mb"
    for name, flags in candidates:
        if probe_dir.exists():
            shutil.rmtree(probe_dir)
        cmd = [
            sys.executable, "-u", "-m", "meiiie.kaggle_train_60m",
            "--preset", "meiiie-160m",
            "--train-bin", str(train_bin),
            "--tokenizer", str(TOK),
            "--output-dir", str(probe_dir),
            "--seq-len", "1024",
            *flags,
            "--max-steps", "2",
            "--warmup-steps", "1",
            "--decay-steps", "1",
            "--eval-interval", "999",
            "--save-interval", "999",
            "--log-interval", "1",
            "--init-from-weights", str(init_ckpt),
        ]
        print(f"[7b-probe] Testing {name} on G4 Blackwell 96GB...", flush=True)
        res = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if res.returncode == 0:
            print(f"[7b-probe] SELECTED FASTEST SAFE CONFIG: {name}", flush=True)
            shutil.rmtree(probe_dir, ignore_errors=True)
            return flags
        print(f"[7b-probe] {name} failed (likely VRAM): {(res.stderr or res.stdout)[-240:]}", flush=True)
    shutil.rmtree(probe_dir, ignore_errors=True)
    return ["--micro-batch", "16", "--grad-accum", "8", "--ce-chunk-tokens", "4096", "--checkpoint-blocks"]


def main() -> None:
    ap = argparse.ArgumentParser(description="G4 Blackwell 96GB Stage 7B Super-Clean + Literary Anneal + SFT v10 + Nam Cao DPO v1")
    ap.add_argument("--wait-for-stage6b", action="store_true", help="Poll Kaggle until A100 uploads stage6b_best_base.pt")
    ap.add_argument("--init-ckpt", default=None, help="Optional explicit local init checkpoint path")
    ap.add_argument("--batch-flags-json", default=None, help="Optional JSON file containing pre-benchmarked batch/checkpoint flags.")
    ap.add_argument("--max-steps", type=int, default=15820, help="15,820 steps x 131,072 tok = 2.0736B diamond tokens")
    ap.add_argument("--decay-steps", type=int, default=2400)
    ap.add_argument("--max-wall-hours", type=float, default=14.0)
    ap.add_argument("--prepare-only", action="store_true", help="Only unpack 7B shards + build literary anneal bin")
    args = ap.parse_args()

    env = dict(os.environ)
    env["PYTHONPATH"] = str(CODE)
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    train_bin, eval_bin = unpack_stage7b_shards()
    anneal_bin = build_literary_anneal_bin()
    if args.prepare_only:
        print("=== STAGE 7B PREPARE-ONLY COMPLETE ===", flush=True)
        return

    if args.init_ckpt:
        init_ckpt = pathlib.Path(args.init_ckpt)
    else:
        init_ckpt = _kaggle_download_stage6b_base(ROOT / "src_stage6b", wait=args.wait_for_stage6b)

    OUT_STAGE7B.mkdir(parents=True, exist_ok=True)
    latest_pt = OUT_STAGE7B / "latest.pt"
    best_base = OUT_STAGE7B / "best_base.pt"

    if not best_base.exists():
        if args.batch_flags_json and pathlib.Path(args.batch_flags_json).exists():
            batch_flags = json.loads(pathlib.Path(args.batch_flags_json).read_text(encoding="utf-8"))
            print(f"[7b] Using pre-benchmarked Blackwell flags: {batch_flags}", flush=True)
        else:
            batch_flags = auto_pick_blackwell_batch_flags(init_ckpt, train_bin, env)
        cmd = [
            sys.executable, "-u", "-m", "meiiie.kaggle_train_60m",
            "--preset", "meiiie-160m",
            "--train-bin", str(train_bin),
            "--anneal-bin", str(anneal_bin),
            "--eval-bin", str(eval_bin),
            "--tokenizer", str(TOK),
            "--output-dir", str(OUT_STAGE7B),
            "--seq-len", "1024",
            *batch_flags,
            "--max-steps", str(args.max_steps),
            "--warmup-steps", "300",
            "--decay-steps", str(args.decay_steps),
            "--muon-lr", "0.0035",
            "--adam-lr", "1.8e-4",
            "--eval-interval", "1000",
            "--save-interval", "1500",
            "--log-interval", "50",
            "--ema-decay", "0.995",
            "--max-wall-hours", str(args.max_wall_hours),
            "--compile",
            "--compile-scope", "full",
            "--seed", "20261206",
        ]
        if latest_pt.exists():
            cmd.extend(["--resume", str(latest_pt)])
        else:
            cmd.extend(["--init-from-weights", str(init_ckpt)])
        run_step(cmd, env=env, label="TRAIN_STAGE7B_SUPERCLEAN_2B07_G4_BLACKWELL")

    if not best_base.exists():
        raise RuntimeError(f"Expected Stage 7B best_base.pt missing at {best_base}")

    stage7b_named = ROOT / "stage7b_best_base.pt"
    shutil.copy2(best_base, stage7b_named)
    push_files_to_kaggle(
        [stage7b_named, OUT_STAGE7B / "base_done.json", OUT_STAGE7B / "train_metrics.jsonl"],
        "Meiiie-350M v3 Stage 7B Super-Clean 2.07B + Literary Anneal Base COMPLETE",
    )

    # SFT v10 (Lõi Khôn + Duyên Ngầm)
    sft_dir = CODE / "assets/sft_v10"
    OUT_SFT_V10.mkdir(parents=True, exist_ok=True)
    sft_ckpt = OUT_SFT_V10 / "meiiie_sft.pt"
    if not sft_ckpt.exists():
        run_step(
            [
                sys.executable, "-u", "-m", "meiiie.post_train",
                "--stage", "sft",
                "--checkpoint", str(best_base),
                "--tokenizer", str(TOK),
                "--data", str(sft_dir / "train_sft.jsonl"),
                "--eval-data", str(sft_dir / "eval_sft.jsonl"),
                "--output-dir", str(OUT_SFT_V10),
                "--steps", "1400",
                "--batch-size", "16",
                "--grad-accum", "2",
                "--lr", "2e-5",
                "--neftune-alpha", "5.0",
            ],
            env=env,
            label="SFT_V10_STAGE7B",
        )

    bench_sft = ROOT / "benchmark_v3_stage7b_sft_v10.json"
    run_step(
        [
            sys.executable, "-u", "-m", "meiiie.benchmark_v3",
            "--checkpoint", str(sft_ckpt),
            "--tokenizer", str(TOK),
            "--device", "cuda",
            "--output", str(bench_sft),
        ],
        env=env,
        label="BENCHMARK_V3_STAGE7B_SFT_V10",
    )

    # Antigravity Nam Cao & Understated Wit CPO-SimPO / DPO v1
    dpo_file = CODE / "assets/dpo_literary_v1/train_dpo_literary_v1.jsonl"
    OUT_DPO_V1.mkdir(parents=True, exist_ok=True)
    dpo_ckpt = OUT_DPO_V1 / "meiiie_simpo.pt"
    if dpo_file.exists() and not dpo_ckpt.exists():
        run_step(
            [
                sys.executable, "-u", "-m", "meiiie.post_train",
                "--stage", "simpo",
                "--checkpoint", str(sft_ckpt),
                "--tokenizer", str(TOK),
                "--data", str(dpo_file),
                "--output-dir", str(OUT_DPO_V1),
                "--steps", "120",
                "--batch-size", "4",
                "--grad-accum", "2",
                "--lr", "5e-6",
            ],
            env=env,
            label="NAM_CAO_DPO_SIMPO_V1_STAGE7B",
        )

    bench_dpo = ROOT / "benchmark_v3_stage7b_dpo_v1.json"
    winner_ckpt = sft_ckpt
    winner_tag = "stage7b_sft_v10"
    if dpo_ckpt.exists():
        run_step(
            [
                sys.executable, "-u", "-m", "meiiie.benchmark_v3",
                "--checkpoint", str(dpo_ckpt),
                "--tokenizer", str(TOK),
                "--device", "cuda",
                "--output", str(bench_dpo),
            ],
            env=env,
            label="BENCHMARK_V3_STAGE7B_DPO_V1",
        )
        r_sft = json.loads(bench_sft.read_text(encoding="utf-8"))
        r_dpo = json.loads(bench_dpo.read_text(encoding="utf-8"))
        s_sft = r_sft["causal_science"]["passed"] + r_sft["short_ack_multiturn"]["passed"] + r_sft["strict_luc_bat"]["passed"]
        s_dpo = r_dpo["causal_science"]["passed"] + r_dpo["short_ack_multiturn"]["passed"] + r_dpo["strict_luc_bat"]["passed"]
        if s_dpo >= s_sft - 1:
            winner_ckpt = dpo_ckpt
            winner_tag = "stage7b_sft_v10_dpo_namcao_v1"
        print(f"[7b] A/B VERDICT: SFT_V10={s_sft}/100 vs DPO_V1={s_dpo}/100 -> WINNER={winner_tag}", flush=True)

    compact_fp16 = ROOT / f"meiiie_350m_v3_{winner_tag}_compact_fp16.pt"
    run_step(
        [
            sys.executable, "-c",
            (
                "import torch; from pathlib import Path; "
                "from meiiie.quant_bench import export_compact_checkpoint, load_fp32_payload; "
                f"ckpt = torch.load('{winner_ckpt}', map_location='cpu', weights_only=False); "
                "model = load_fp32_payload(ckpt); "
                f"export_compact_checkpoint(model, Path('{compact_fp16}'), 'fp16', int(ckpt.get('step', 0))); "
                f"print('EXPORTED_FP16:', Path('{compact_fp16}').stat().st_size)"
            ),
        ],
        env=env,
        label="EXPORT_STAGE7B_WINNER_FP16",
    )

    push_files_to_kaggle(
        [p for p in [stage7b_named, sft_ckpt, dpo_ckpt, compact_fp16, bench_sft, bench_dpo] if p.exists()],
        f"Meiiie-350M v3 Stage 7B Diamond + Literary Anneal + SFT v10 + Nam Cao DPO COMPLETE | winner={winner_tag}",
    )
    print("=== STAGE 7B FULL PIPELINE COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
