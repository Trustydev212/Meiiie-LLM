"""Phase 4: Zero-Loss-Spike Growth (Meiiie-160M v2.5 -> Meiiie-350M v3: 48L x 768 + Engram-65536) on G4 Blackwell 96GB.

Includes:
1. Strict zero-loss-spike verification (max_logit_diff < 1e-4, ce_diff < 1e-5) before training.
2. Quick 12-step Blackwell 96GB throughput/VRAM auto-benchmark (picks fastest OOM-free mb/ckpt_blocks).
3. 4,500-step (590M tok) adaptation + 700-step Public Books WSD Anneal + EMA 0.995 with zero-pause background Kaggle backup every 1,000 steps.
4. SFT v6.5 (1,800 steps, bs=32, lr=2.5e-5, NEFTune=5.0) + Full 5-Bench Eval + Blind 20 + Compact FP16 Export + Kaggle Vault Push.
"""
from __future__ import annotations

import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import threading
import time
import zipfile
import torch

ROOT = pathlib.Path("/content/meiiie_g4_pilot_v64")
CODE = ROOT / "code"
POST_DATA = ROOT / "post_data"
STAGE5 = pathlib.Path("/content/meiiie_g4_stage5_1b2")
SRC_CKPT = STAGE5 / "out_midtrain/best_base.pt"
TRAIN_BIN = STAGE5 / "bins/midtrain_train.bin"
ANNEAL_BIN = STAGE5 / "bins/anneal_books_v1.bin"
EVAL_BIN = STAGE5 / "bins/midtrain_eval.bin"
TOK = CODE / "assets/tokenizers/vn-bpe-32768-v2/tokenizer.json"

OUT = pathlib.Path("/content/meiiie_g4_350m_v3")
OUT.mkdir(parents=True, exist_ok=True)
GROWN_INIT = OUT / "meiiie_350m_v3_init.pt"
KAGGLE_OWNER = "holilihu"
KAGGLE_SLUG = "meiiie-350m-v3-ckpt"
KAGGLE_TITLE = "Meiiie 350M v3 48L Engram65k Ckpt"  # 33 chars <= 50

sys.path.insert(0, str(CODE))


def find_kaggle_token() -> str:
    t = os.environ.get("KAGGLE_API_TOKEN", "").strip()
    if t:
        return t
    for cand in (pathlib.Path("/root/.kaggle/access_token"), pathlib.Path("/content/.kaggle/access_token")):
        if cand.exists():
            txt = cand.read_text(encoding="utf-8", errors="ignore").strip()
            if txt:
                return txt
    for root in (pathlib.Path("/content"), pathlib.Path("/tmp")):
        for p in sorted(root.glob("*")):
            if p.is_file() and p.stat().st_size < 1_000_000:
                m = re.search(r"KGAT_[A-Za-z0-9_\-]+", p.read_text(encoding="utf-8", errors="ignore"))
                if m:
                    return m.group(0)
    return ""


def push_files_to_kaggle(token: str, files: list[pathlib.Path], notes: str) -> None:
    if not token:
        print("[backup-skip] no Kaggle token available", flush=True)
        return
    try:
        import requests
        from kagglesdk import KaggleClient
        from kagglesdk.blobs.types.blob_api_service import ApiBlobType, ApiStartBlobUploadRequest
        from kagglesdk.datasets.types.dataset_api_service import (
            ApiCreateDatasetRequest,
            ApiCreateDatasetVersionRequest,
            ApiCreateDatasetVersionRequestBody,
            ApiDatasetNewFile,
        )
    except Exception as exc:
        print(f"[backup-skip] kagglesdk unavailable: {exc}", flush=True)
        return

    with KaggleClient(api_token=token) as client:
        nfs = []
        for fpath in files:
            if not fpath.exists():
                continue
            t0 = time.perf_counter()
            sreq = ApiStartBlobUploadRequest()
            sreq.type = ApiBlobType.DATASET
            sreq.name = fpath.name
            sreq.content_length = fpath.stat().st_size
            sreq.last_modified_epoch_seconds = int(fpath.stat().st_mtime)
            sresp = client.blobs.blob_api_client.start_blob_upload(sreq)
            with fpath.open("rb") as f:
                r = requests.put(sresp.create_url, data=f, timeout=1800)
                r.raise_for_status()
            nf = ApiDatasetNewFile()
            nf.token = sresp.token
            nfs.append(nf)
            print(f"[backup] uploaded {fpath.name} ({fpath.stat().st_size/1e6:.1f} MB) in {time.perf_counter()-t0:.1f}s", flush=True)
        if not nfs:
            return
        try:
            vreq = ApiCreateDatasetVersionRequest()
            vreq.owner_slug = KAGGLE_OWNER
            vreq.dataset_slug = KAGGLE_SLUG
            body = ApiCreateDatasetVersionRequestBody()
            body.version_notes = notes[:200]
            body.files = nfs
            vreq.body = body
            resp = client.datasets.dataset_api_client.create_dataset_version(vreq)
            if "Error" in str(resp) and getattr(resp, "status", "") == "Error":
                raise RuntimeError(str(resp))
            print(f"[backup-version] {resp}", flush=True)
        except Exception:
            creq = ApiCreateDatasetRequest()
            creq.owner_slug = KAGGLE_OWNER
            creq.slug = KAGGLE_SLUG
            creq.title = KAGGLE_TITLE
            creq.is_private = True
            creq.license_name = "CC0-1.0"
            creq.files = nfs
            resp2 = client.datasets.dataset_api_client.create_dataset(creq)
            print(f"[backup-created] {resp2}", flush=True)


def start_bg_watcher(token: str, out_mid: pathlib.Path, stop_evt: threading.Event) -> threading.Thread:
    def _loop() -> None:
        last_mtime = 0.0
        latest = out_mid / "latest.pt"
        while not stop_evt.is_set():
            stop_evt.wait(25.0)
            if stop_evt.is_set() or not latest.exists():
                continue
            mt = latest.stat().st_mtime
            if mt <= last_mtime:
                continue
            last_mtime = mt
            try:
                snap_dir = out_mid / "_bg_snap"
                snap_dir.mkdir(exist_ok=True)
                snap_pt = snap_dir / "latest.pt"
                shutil.copy2(latest, snap_pt)
                files = [snap_pt]
                for extra in (out_mid / "latest_ema.pt", out_mid / "train_metrics.jsonl", out_mid / "config.json"):
                    if extra.exists():
                        dst = snap_dir / extra.name
                        shutil.copy2(extra, dst)
                        files.append(dst)
                push_files_to_kaggle(token, files, f"Meiiie-350M v3 mid-run snapshot ({time.strftime('%H:%M UTC')})")
            except Exception as exc:
                print(f"[bg-backup-warn] {exc}", flush=True)

    t = threading.Thread(target=_loop, daemon=True)
    t.start()
    return t


def auto_bench_350m(grown_init: pathlib.Path, py_env: dict[str, str]) -> tuple[int, int, bool]:
    """Quick 8-step compiled throughput & VRAM probe on 96GB Blackwell."""
    candidates = [
        (32, 4, False),  # fastest if compiled activations fit in 96GB!
        (16, 8, False),  # compiled without checkpoint_blocks
        (32, 4, True),   # compiled with checkpoint_blocks
        (16, 8, True),   # ultra-safe fallback
    ]
    best = None
    for mb, ga, ckpt_blk in candidates:
        bdir = OUT / f"_bench_mb{mb}_ck{int(ckpt_blk)}"
        shutil.rmtree(bdir, ignore_errors=True)
        cmd = [
            sys.executable, "-u", "-m", "meiiie.kaggle_train_60m",
            "--preset", "meiiie-160m",
            "--init-from-weights", str(grown_init),
            "--train-bin", str(TRAIN_BIN),
            "--eval-bin", str(EVAL_BIN),
            "--tokenizer", str(TOK),
            "--output-dir", str(bdir),
            "--seq-len", "1024",
            "--micro-batch", str(mb),
            "--grad-accum", str(ga),
            "--max-steps", "10",
            "--warmup-steps", "4",
            "--decay-steps", "0",
            "--muon-lr", "0.0020",
            "--adam-lr", "6e-5",
            "--eval-interval", "999",
            "--save-interval", "999",
            "--log-interval", "5",
            "--compile",
        ]
        if ckpt_blk:
            cmd.append("--checkpoint-blocks")
        t0 = time.perf_counter()
        res = subprocess.run(cmd, env=py_env, cwd=str(CODE), capture_output=True, text=True)
        dt = time.perf_counter() - t0
        shutil.rmtree(bdir, ignore_errors=True)
        if res.returncode == 0:
            m_tps = re.findall(r"([\d,]+)\s+tok/s", res.stdout)
            tps = int(m_tps[-1].replace(",", "")) if m_tps else int((10 * mb * ga * 1024) / max(dt, 1e-3))
            print(f"[350m-bench] mb={mb} ga={ga} ckpt_blocks={ckpt_blk} compile=True -> PASS {tps:,} tok/s ({dt:.1f}s)", flush=True)
            if best is None or tps > best[0]:
                best = (tps, mb, ga, ckpt_blk)
            if not ckpt_blk:
                break
        else:
            tail = (res.stderr or res.stdout)[-240:].replace("\n", " ")
            print(f"[350m-bench] mb={mb} ga={ga} ckpt_blocks={ckpt_blk} compile=True -> FAIL ({tail})", flush=True)
    assert best is not None, "All 350M benchmark configs failed!"
    print(f"[350m-bench] SELECTED: mb={best[1]} ga={best[2]} ckpt_blocks={best[3]} compile=True ({best[0]:,} tok/s)", flush=True)
    return best[1], best[2], best[3]


def main() -> None:
    from meiiie.config import MeiiieConfig
    from meiiie.model import MeiiieV2
    from meiiie.scale_350m_lab import grow_depth_preserving
    from meiiie.train import MemmapPackedDataset
    from meiiie.quant_bench import export_compact_checkpoint, load_fp32_payload

    t_start = time.perf_counter()
    assert SRC_CKPT.exists(), f"Missing Stage 5 best_base.pt at {SRC_CKPT}"
    token = find_kaggle_token()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── 1. Zero-Loss-Spike Growth (146.73M -> 350.99M) ─────────────────────
    if not GROWN_INIT.exists():
        print("=== [1/4] GROWING Meiiie-160M v2.5 -> Meiiie-350M v3 (48L x 768 + Engram-65536) ===", flush=True)
        ckpt = torch.load(SRC_CKPT, map_location="cpu", weights_only=False)
        src_cfg = MeiiieConfig(**ckpt["config"])
        src_model = MeiiieV2(src_cfg).to(device).eval()
        src_model.load_state_dict(ckpt["model"])

        grown = grow_depth_preserving(src_model, target_n_layers=48, engram_buckets=65536).eval()
        ds = MemmapPackedDataset(EVAL_BIN, seq_len=1024, dtype="uint16")
        x, y = ds.sample_batch(0, batch_size=2, device=device)
        with torch.no_grad():
            ref = src_model(x, y, respect_doc_boundaries=False, ignore_index_present=False, return_logits=True)
            out = grown(x, y, respect_doc_boundaries=False, ignore_index_present=False, return_logits=True)
        max_logit_diff = float((out["logits"] - ref["logits"]).abs().max().item())
        ce_diff = float(abs(out["ce_loss"].item() - ref["ce_loss"].item()))
        report = {
            "src_ckpt": str(SRC_CKPT),
            "src_params": src_model.count_parameters()["total"],
            "grown_params": grown.count_parameters()["total"],
            "src_ce": round(float(ref["ce_loss"].item()), 6),
            "grown_ce": round(float(out["ce_loss"].item()), 6),
            "ce_diff": ce_diff,
            "max_logit_diff": max_logit_diff,
            "zero_spike_verified": max_logit_diff < 1e-4 and ce_diff < 1e-5,
            "config": grown.cfg.to_dict(),
        }
        print(json.dumps(report, indent=2), flush=True)
        assert report["zero_spike_verified"], f"Growth verification failed: {report}"

        torch.save(
            {"step": 0, "grown_from_step": ckpt.get("step", 0), "model": grown.cpu().state_dict(), "config": grown.cfg.to_dict()},
            GROWN_INIT,
        )
        (OUT / "growth_verify.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        del src_model, grown, ckpt
        torch.cuda.empty_cache()

    py_env = dict(os.environ)
    py_env["PYTHONPATH"] = str(CODE)
    py_env["PYTHONUNBUFFERED"] = "1"
    py_env["PYTHONUTF8"] = "1"

    # ── 2. Phase 4 Mid-Training (4,500 steps = 590M tok + 700-step Public Books Anneal + EMA) ──
    out_run = OUT / "out_midtrain_350m"
    best_base = out_run / "best_base.pt"
    base_done = out_run / "base_done.json"

    if not (base_done.exists() and best_base.exists()):
        mb, ga, ckpt_blk = auto_bench_350m(GROWN_INIT, py_env)
        resume_flag = ["--resume", str(out_run / "latest.pt")] if (out_run / "latest.pt").exists() else ["--init-from-weights", str(GROWN_INIT)]
        print(f"=== [2/4] LAUNCHING Meiiie-350M v3 TRAINING (4500 steps = 590M tok, mb={mb}xga={ga}, ckpt={ckpt_blk}) ===", flush=True)
        stop_evt = threading.Event()
        watcher = start_bg_watcher(token, out_run, stop_evt)
        try:
            cmd = [
                sys.executable, "-u", "-m", "meiiie.kaggle_train_60m",
                "--preset", "meiiie-160m",
                *resume_flag,
                "--train-bin", str(TRAIN_BIN),
                "--anneal-bin", str(ANNEAL_BIN),
                "--eval-bin", str(EVAL_BIN),
                "--tokenizer", str(TOK),
                "--output-dir", str(out_run),
                "--seq-len", "1024",
                "--micro-batch", str(mb),
                "--grad-accum", str(ga),
                "--max-steps", "4500",
                "--warmup-steps", "300",
                "--decay-steps", "700",
                "--muon-lr", "0.0022",
                "--adam-lr", "7e-5",
                "--ema-decay", "0.995",
                "--eval-interval", "750",
                "--save-interval", "1000",
                "--log-interval", "50",
                "--compile",
            ]
            if ckpt_blk:
                cmd.append("--checkpoint-blocks")
            subprocess.run(cmd, env=py_env, cwd=str(CODE), check=True)
        finally:
            stop_evt.set()
            watcher.join(timeout=5.0)

        # Preserve trainer's raw-vs-EMA selected best_base.pt & base_done.json if already written!
        if not best_base.exists():
            src_best = out_run / "latest_ema.pt" if (out_run / "latest_ema.pt").exists() else out_run / "latest.pt"
            shutil.copy2(src_best, best_base)
        if not base_done.exists():
            base_done.write_text(json.dumps({"completed": True, "selected": "best_base.pt", "steps": 4500}, indent=2), encoding="utf-8")
        push_files_to_kaggle(token, [best_base, base_done, out_run / "train_metrics.jsonl", OUT / "growth_verify.json"], "Meiiie-350M v3 best_base.pt after 4500 steps")

    # ── 3. SFT v7 (or v6.5 fallback) on Meiiie-350M v3 ──
    sft_v7_train = POST_DATA / "assets/sft_v7/train_sft.jsonl"
    sft_v7_eval = POST_DATA / "assets/sft_v7/eval_sft.jsonl"
    if sft_v7_train.exists() and sft_v7_eval.exists():
        sft_tag = "sft_v7"
        sft_train, sft_eval = sft_v7_train, sft_v7_eval
    else:
        sft_tag = "sft_v65"
        sft_train = POST_DATA / "assets/sft_v6/train_sft.jsonl"
        sft_eval = POST_DATA / "assets/sft_v6/eval_sft.jsonl"

    sft_dir = OUT / f"out_{sft_tag}"
    sft_ckpt = sft_dir / "meiiie_sft.pt"
    if not sft_ckpt.exists():
        print(f"=== [3/4] LAUNCHING Meiiie-350M v3 {sft_tag} (1800 steps, bs=16xga=2, lr=2.5e-5, NEFTune=5.0) ===", flush=True)
        subprocess.run(
            [
                sys.executable, "-u", "-m", "meiiie.post_train",
                "--stage", "sft",
                "--checkpoint", str(best_base),
                "--data", str(sft_train),
                "--eval-data", str(sft_eval),
                "--tokenizer", str(TOK),
                "--output-dir", str(sft_dir),
                "--steps", "1800",
                "--batch-size", "16",
                "--grad-accum", "2",
                "--lr", "2.5e-5",
                "--max-len", "512",
                "--neftune-alpha", "5.0",
            ],
            env=py_env, cwd=str(CODE), check=True,
        )

    # ── 4. Full 5-Bench Eval + Blind 20 + Compact FP16 Export + Final Kaggle Vault ──
    bench_dir = OUT / "out_bench"
    bench_dir.mkdir(exist_ok=True)
    eval_out = bench_dir / f"eval_v2_350m_{sft_tag}.json"
    if not eval_out.exists():
        print("=== [4/4] RUNNING FULL 5-BENCH EVAL + BLIND 20 ON Meiiie-350M v3 ===", flush=True)
        subprocess.run(
            [
                sys.executable, "-u", "-m", "meiiie.eval_suite_v2",
                "--checkpoint", str(sft_ckpt),
                "--tokenizer", str(TOK),
                "--tasks", "vivid,math,heldout,multiturn,vmlu",
                "--device", "auto",
                "--out", str(eval_out),
            ],
            env=py_env, cwd=str(CODE), check=True,
        )

    blind_out = bench_dir / f"blind20_350m_{sft_tag}.json"
    if not blind_out.exists():
        from tokenizers import Tokenizer
        from meiiie.forensic_audit import blind_snapshot, load_checkpoint
        tok_b = Tokenizer.from_file(str(TOK))
        m_b, meta_b = load_checkpoint(sft_ckpt, tok_b)
        snap = blind_snapshot(m_b, tok_b, meta_b)
        blind_out.write_text(json.dumps(snap, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        del m_b
        torch.cuda.empty_cache()

    canary_out = bench_dir / f"canary_v7_350m_{sft_tag}.json"
    if not canary_out.exists():
        print("=== RUNNING RELEASE CANARY v7 (30 anti-echo + 10 chat luc bat + 16 math) ===", flush=True)
        subprocess.run(
            [
                sys.executable, "-u", "-m", "meiiie.release_canary_v7",
                "--checkpoint", str(sft_ckpt),
                "--tokenizer", str(TOK),
                "--device", "auto",
                "--out", str(canary_out),
            ],
            env=py_env, cwd=str(CODE), check=True,
        )

    compact_fp16 = OUT / f"meiiie_350m_v3_{sft_tag}_compact_fp16.pt"
    if not compact_fp16.exists():
        ckpt = torch.load(sft_ckpt, map_location="cpu", weights_only=False)
        model = load_fp32_payload(ckpt)
        export_compact_checkpoint(model, compact_fp16, "fp16", step=int(ckpt.get("step", 0)))
        print(f"[export] {compact_fp16.name} ({compact_fp16.stat().st_size/1e6:.1f} MB)", flush=True)

    done_file = OUT / "DONE_350M_V3.json"
    done_file.write_text(
        json.dumps(
            {
                "completed": True,
                "elapsed_sec": round(time.perf_counter() - t_start, 1),
                "sft_tag": sft_tag,
                "best_base": str(best_base),
                "sft_ckpt": str(sft_ckpt),
                "compact_fp16": str(compact_fp16),
                "eval_v2": str(eval_out),
                "canary_v7": str(canary_out),
                "blind20": str(blind_out),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    rep_zip = OUT / "meiiie_350m_v3_reports.zip"
    with zipfile.ZipFile(rep_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in (eval_out, canary_out, blind_out, done_file, OUT / "growth_verify.json", out_run / "train_metrics.jsonl"):
            if p.exists():
                zf.write(p, arcname=p.name)

    push_files_to_kaggle(
        token,
        [best_base, sft_ckpt, compact_fp16, rep_zip],
        "Meiiie-350M v3 COMPLETE: 48L+Engram65k 4500 steps + SFT v6.5 + Full Eval + Blind 20 + Compact FP16",
    )
    print("=== MEIIIE-350M v3 PHASE 4 COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
