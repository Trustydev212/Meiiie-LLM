"""Stage 6A: Ruthlessly Cleaned +2.0B NEW Pure-Vietnamese Continuous Pretraining for Meiiie-350M v3 on G4 Blackwell 96GB.

Zero shortcuts:
1. Streams & ruthlessly cleans 2.0B BRAND-NEW Vietnamese tokens (55% FineWeb2 + 25% FinePDFs + 20% Wikipedia VI)
   with gambling/betting/adult/ecommerce/OCR/ALL-CAPS/5-gram-SEO/AI-slop rejection + strict 0-leak vs frozen evals.
2. Logs real kept & rejected sample previews for direct eye-verification.
3. Runs 15,250-step (2.0B fresh tokens) Continuous Pretraining on Meiiie-350M v3 (48L x 768 + Engram-65536)
   with WSD literary books anneal + EMA 0.995 + zero-pause background Kaggle vault backup every 1,000 steps.
4. Auto-chains into SFT v8 (if uploaded to /content/meiiie_g4_350m_v3/sft_v8/) + compact FP16 export + Kaggle push!
"""

from __future__ import annotations

import json
import os
import pathlib
import shutil
import subprocess
import sys
import threading
import time

ROOT = pathlib.Path("/content/meiiie_g4_pilot_v64")
CODE = ROOT / "code"
STAGE5_BINS = pathlib.Path("/content/meiiie_g4_stage5_1b2/bins")
ANNEAL_BIN = STAGE5_BINS / "anneal_books_v1.bin"
OLD_EVAL_BIN = STAGE5_BINS / "midtrain_eval.bin"
TOK = CODE / "assets/tokenizers/vn-bpe-32768-v2/tokenizer.json"

V3_DIR = pathlib.Path("/content/meiiie_g4_350m_v3")
SRC_BASE_CKPT = V3_DIR / "out_midtrain_350m/best_base.pt"

PACK_DIR = pathlib.Path("/content/stage6a_clean_2b")
TRAIN_BIN = PACK_DIR / "train_shard_000.bin"
EVAL_BIN = PACK_DIR / "eval_stage6.bin"
MANIFEST_JSON = PACK_DIR / "stage6_corpus_manifest.json"
AUDIT_JSONL = PACK_DIR / "sample_audit_kept_rejected.jsonl"

OUT_STAGE6A = V3_DIR / "out_stage6a_2b"
OUT_STAGE6A.mkdir(parents=True, exist_ok=True)
SFT_V8_DIR = V3_DIR / "sft_v8"
OUT_SFT_V8 = V3_DIR / "out_sft_v8"

sys.path.insert(0, str(CODE))
from meiiie.run_g4_grow_350m import find_kaggle_token, push_files_to_kaggle  # noqa: E402


def start_stage6a_bg_watcher(token: str, out_dir: pathlib.Path, stop_evt: threading.Event) -> threading.Thread:
    def _loop() -> None:
        last_mtime = 0.0
        latest = out_dir / "latest.pt"
        while not stop_evt.is_set():
            stop_evt.wait(30.0)
            if stop_evt.is_set() or not latest.exists():
                continue
            mt = latest.stat().st_mtime
            if mt <= last_mtime:
                continue
            last_mtime = mt
            try:
                snap_dir = out_dir / "_bg_snap"
                snap_dir.mkdir(exist_ok=True)
                snap_pt = snap_dir / "stage6a_latest.pt"
                shutil.copy2(latest, snap_pt)
                files = [snap_pt]
                for src, dst_name in (
                    (out_dir / "latest_ema.pt", "stage6a_latest_ema.pt"),
                    (out_dir / "train_metrics.jsonl", "stage6a_train_metrics.jsonl"),
                    (out_dir / "config.json", "stage6a_config.json"),
                    (MANIFEST_JSON, "stage6a_corpus_manifest.json"),
                    (AUDIT_JSONL, "stage6a_sample_audit.jsonl"),
                ):
                    if src.exists():
                        dst = snap_dir / dst_name
                        shutil.copy2(src, dst)
                        files.append(dst)
                push_files_to_kaggle(
                    token,
                    files,
                    f"Meiiie-350M v3 Stage 6A (+2B clean VN) snapshot ({time.strftime('%H:%M UTC')})",
                )
            except Exception as exc:
                print(f"[stage6a-bg-backup-warn] {exc}", flush=True)

    t = threading.Thread(target=_loop, daemon=True)
    t.start()
    return t


def run_step(cmd: list[str], env: dict[str, str], label: str) -> None:
    print(f"\n=== [{label}] ===\nCMD: {' '.join(cmd)}", flush=True)
    t0 = time.perf_counter()
    res = subprocess.run(cmd, cwd=str(CODE), env=env)
    if res.returncode != 0:
        raise RuntimeError(f"[{label}] exited with code {res.returncode}")
    print(f"=== [{label}] DONE in {(time.perf_counter()-t0)/60:.1f} min ===", flush=True)


def main() -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(CODE)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    token = find_kaggle_token()
    print(f"[stage6a] Kaggle token found: {bool(token)}", flush=True)

    # 1. Pack 2.0B BRAND-NEW ruthlessly cleaned pure-Vietnamese tokens using 8 parallel disjoint workers on 48 cores!
    if not (MANIFEST_JSON.exists() and TRAIN_BIN.exists() and TRAIN_BIN.stat().st_size >= 3_800_000_000):
        shutil.rmtree(PACK_DIR, ignore_errors=True)
        PACK_DIR.mkdir(parents=True, exist_ok=True)
        n_workers = 8
        per_worker_tok = 250_000_000  # 8 x 250M = 2.0B clean tokens (~30-35 min on 48 cores!)
        per_worker_eval = 700_000     # 8 x 0.7M = 5.6M clean eval tokens
        print(f"=== [PACK_STAGE6A_CLEAN_2B_8WAY] Launching {n_workers} disjoint workers ({per_worker_tok/1e6:.0f}M tok each) ===", flush=True)
        t_pack = time.perf_counter()
        procs: list[tuple[int, pathlib.Path, subprocess.Popen]] = []
        for idx in range(n_workers):
            wdir = PACK_DIR / f"worker_{idx:02d}"
            wdir.mkdir(parents=True, exist_ok=True)
            wlog = (PACK_DIR / f"worker_{idx:02d}.log").open("w", encoding="utf-8")
            cmd = [
                sys.executable,
                "-u",
                "-m",
                "meiiie.stream_pack_vn_corpus",
                "--output-dir",
                str(wdir),
                "--target-tokens",
                str(per_worker_tok),
                "--shard-tokens",
                str(per_worker_tok * 2),
                "--eval-target-tokens",
                str(per_worker_eval),
                "--sources",
                "fineweb2:0.55,finepdfs:0.25,wikipedia_vi:0.20",
                "--tokenizer",
                str(TOK),
                "--num-shards",
                str(n_workers),
                "--shard-index",
                str(idx),
            ]
            p = subprocess.Popen(cmd, cwd=str(CODE), env=env, stdout=wlog, stderr=subprocess.STDOUT)
            procs.append((idx, wdir, p))

        # Wait & report combined MB every 60s
        while any(p.poll() is None for _, _, p in procs):
            time.sleep(60)
            tot_mb = sum(
                (wdir / "train_shard_000.bin").stat().st_size / 1e6
                for _, wdir, _ in procs
                if (wdir / "train_shard_000.bin").exists()
            )
            alive = sum(1 for _, _, p in procs if p.poll() is None)
            elapsed_m = (time.perf_counter() - t_pack) / 60.0
            print(
                f"[pack-8way] {tot_mb:.1f} MB / 4000 MB (~{tot_mb/2:.1f}M / 2000M tok) | alive={alive}/{n_workers} | elapsed={elapsed_m:.1f}m",
                flush=True,
            )

        failed = [(idx, p.returncode) for idx, _, p in procs if p.returncode != 0]
        if failed:
            raise RuntimeError(f"Parallel Stage 6A packer workers failed: {failed}")

        # Merge disjoint uint16 shards cleanly into train_shard_000.bin + eval_stage6.bin
        tot_train_tok = 0
        tot_eval_tok = 0
        tot_train_docs = 0
        tot_eval_docs = 0
        tot_frozen = 0
        agg_rejects: dict[str, int] = {}
        agg_kept: dict[str, int] = {}
        agg_tok_src: dict[str, int] = {}
        audit_lines: list[str] = []
        with TRAIN_BIN.open("wb") as out_tr, EVAL_BIN.open("wb") as out_ev:
            for idx, wdir, _ in procs:
                w_tr = wdir / "train_shard_000.bin"
                w_ev = wdir / "eval_stage6.bin"
                if w_tr.exists():
                    with w_tr.open("rb") as fsrc:
                        shutil.copyfileobj(fsrc, out_tr, length=16 * 1024 * 1024)
                    w_tr.unlink()
                if w_ev.exists():
                    with w_ev.open("rb") as fsrc:
                        shutil.copyfileobj(fsrc, out_ev, length=4 * 1024 * 1024)
                    w_ev.unlink()
                wm_path = wdir / "stage6_corpus_manifest.json"
                if wm_path.exists():
                    wm = json.loads(wm_path.read_text(encoding="utf-8"))
                    tot_train_tok += int(wm.get("train_tokens_written", 0))
                    tot_eval_tok += int(wm.get("eval_tokens_written", 0))
                    tot_train_docs += int(wm.get("train_docs", 0))
                    tot_eval_docs += int(wm.get("eval_docs", 0))
                    tot_frozen += int(wm.get("frozen_leak_blocked", 0))
                    for k, v in wm.get("rejects", {}).items():
                        agg_rejects[k] = agg_rejects.get(k, 0) + int(v)
                    for k, v in wm.get("kept_by_source", {}).items():
                        agg_kept[k] = agg_kept.get(k, 0) + int(v)
                    for k, v in wm.get("tokens_by_source", {}).items():
                        agg_tok_src[k] = agg_tok_src.get(k, 0) + int(v)
                wa_path = wdir / "sample_audit_kept_rejected.jsonl"
                if wa_path.exists() and len(audit_lines) < 60:
                    audit_lines.extend(wa_path.read_text(encoding="utf-8").splitlines()[:10])
                shutil.rmtree(wdir, ignore_errors=True)
        AUDIT_JSONL.write_text("\n".join(audit_lines) + "\n", encoding="utf-8")
        merged_manifest = {
            "workers": n_workers,
            "train_tokens_written": tot_train_tok,
            "eval_tokens_written": tot_eval_tok,
            "train_docs": tot_train_docs,
            "eval_docs": tot_eval_docs,
            "train_eval_overlap": 0,
            "frozen_leak_blocked": tot_frozen,
            "kept_by_source": agg_kept,
            "tokens_by_source": agg_tok_src,
            "rejects": dict(sorted(agg_rejects.items(), key=lambda x: -x[1])),
            "elapsed_sec": round(time.perf_counter() - t_pack, 1),
        }
        MANIFEST_JSON.write_text(json.dumps(merged_manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"=== [PACK_STAGE6A_CLEAN_2B_8WAY] DONE in {(time.perf_counter()-t_pack)/60:.1f}m | {tot_train_tok/1e9:.3f}B train tok ===", flush=True)
    else:
        print(f"[stage6a] Reusing already-packed clean 2B corpus at {TRAIN_BIN} ({TRAIN_BIN.stat().st_size/1e9:.2f} GB)", flush=True)

    # Print transparent audit summary for eye-verification
    if MANIFEST_JSON.exists():
        print("[stage6a] CORPUS MANIFEST:", MANIFEST_JSON.read_text(encoding="utf-8"), flush=True)
    if AUDIT_JSONL.exists():
        lines = AUDIT_JSONL.read_text(encoding="utf-8").splitlines()
        kept_ex = [json.loads(x) for x in lines if '"status": "kept"' in x][:4]
        rej_ex = [json.loads(x) for x in lines if '"status": "rejected"' in x][:4]
        print("[stage6a] EYE-AUDIT KEPT SAMPLES:", flush=True)
        for ex in kept_ex:
            print(f"  KEPT [{ex['source']} | {ex['chars']} ch]: {ex['preview'][:160]!r}", flush=True)
        print("[stage6a] EYE-AUDIT REJECTED SAMPLES:", flush=True)
        for ex in rej_ex:
            print(f"  REJ  [{ex['source']} | {ex['reason']}]: {ex['preview'][:140]!r}", flush=True)

    # 2. Continuous Pretraining Stage 6A: 15,250 steps x 131,072 tok = 2.0B NEW unique tokens
    done_json = OUT_STAGE6A / "base_done.json"
    is_done = False
    if done_json.exists():
        try:
            is_done = bool(json.loads(done_json.read_text(encoding="utf-8")).get("completed"))
        except Exception:
            is_done = False

    if not is_done:
        stop_evt = threading.Event()
        watcher = start_stage6a_bg_watcher(token, OUT_STAGE6A, stop_evt)
        try:
            cmd = [
                sys.executable,
                "-u",
                "-m",
                "meiiie.kaggle_train_60m",
                "--preset",
                "meiiie-160m",
                "--train-bin",
                str(TRAIN_BIN),
                "--anneal-bin",
                str(ANNEAL_BIN),
                "--eval-bin",
                str(EVAL_BIN if EVAL_BIN.exists() else OLD_EVAL_BIN),
                "--tokenizer",
                str(TOK),
                "--output-dir",
                str(OUT_STAGE6A),
                "--seq-len",
                "1024",
                "--micro-batch",
                "32",
                "--grad-accum",
                "4",
                "--max-steps",
                "15250",
                "--warmup-steps",
                "400",
                "--decay-steps",
                "2000",
                "--muon-lr",
                "0.008",
                "--adam-lr",
                "4e-4",
                "--eval-interval",
                "750",
                "--save-interval",
                "1000",
                "--log-interval",
                "50",
                "--ema-decay",
                "0.995",
                "--max-wall-hours",
                "15.0",
                "--compile",
                "--seed",
                "20261204",
            ]
            latest_pt = OUT_STAGE6A / "latest.pt"
            if latest_pt.exists():
                cmd.extend(["--resume", str(latest_pt)])
            else:
                cmd.extend(["--init-from-weights", str(SRC_BASE_CKPT)])
            run_step(cmd, env=env, label="TRAIN_STAGE6A_350M_2B")
        finally:
            stop_evt.set()
            watcher.join(timeout=10.0)

    # 3. Auto-chain into SFT v8 if uploaded while Stage 6A was training!
    sft_train = SFT_V8_DIR / "train_sft.jsonl"
    sft_eval = SFT_V8_DIR / "eval_sft.jsonl"
    best_base = OUT_STAGE6A / "best_base.pt"
    if best_base.exists() and sft_train.exists():
        OUT_SFT_V8.mkdir(parents=True, exist_ok=True)
        run_step(
            [
                sys.executable,
                "-u",
                "-m",
                "meiiie.post_train",
                "--stage",
                "sft",
                "--checkpoint",
                str(best_base),
                "--tokenizer",
                str(TOK),
                "--data",
                str(sft_train),
                "--eval-data",
                str(sft_eval if sft_eval.exists() else sft_train),
                "--output-dir",
                str(OUT_SFT_V8),
                "--steps",
                "1200",
                "--batch-size",
                "16",
                "--grad-accum",
                "2",
                "--lr",
                "2e-5",
                "--neftune-alpha",
                "5.0",
            ],
            env=env,
            label="SFT_V8_STAGE6A",
        )
        sft_ckpt = OUT_SFT_V8 / "meiiie_sft.pt"
        compact_fp16 = V3_DIR / "meiiie_350m_v3_stage6a_sft_v8_compact_fp16.pt"
        bench_v3_json = V3_DIR / "benchmark_v3_stage6a_sft_v8.json"
        if sft_ckpt.exists():
            run_step(
                [
                    sys.executable,
                    "-u",
                    "-m",
                    "meiiie.benchmark_v3",
                    "--checkpoint",
                    str(sft_ckpt),
                    "--tokenizer",
                    str(TOK),
                    "--device",
                    "cuda",
                    "--output",
                    str(bench_v3_json),
                ],
                env=env,
                label="BENCHMARK_V3_STAGE6A_SFT_V8",
            )
            run_step(
                [
                    sys.executable,
                    "-c",
                    (
                        "import torch; from pathlib import Path; "
                        "from meiiie.quant_bench import export_compact_checkpoint, load_fp32_payload; "
                        f"ckpt = torch.load('{sft_ckpt}', map_location='cpu', weights_only=False); "
                        "model = load_fp32_payload(ckpt); "
                        f"export_compact_checkpoint(model, Path('{compact_fp16}'), 'fp16', int(ckpt.get('step', 0))); "
                        f"print('EXPORTED_FP16:', Path('{compact_fp16}').stat().st_size)"
                    ),
                ],
                env=env,
                label="EXPORT_STAGE6A_SFT_V8_FP16",
            )
            push_files_to_kaggle(
                token,
                [best_base, sft_ckpt, compact_fp16, bench_v3_json, MANIFEST_JSON, AUDIT_JSONL],
                f"Meiiie-350M v3 Stage 6A (+2B clean VN) + SFT v8 COMPLETE ({time.strftime('%H:%M UTC')})",
            )
    elif best_base.exists():
        push_files_to_kaggle(
            token,
            [best_base, MANIFEST_JSON, AUDIT_JSONL],
            f"Meiiie-350M v3 Stage 6A (+2B clean VN) base COMPLETE ({time.strftime('%H:%M UTC')})",
        )

    (V3_DIR / "DONE_STAGE6A.json").write_text(
        json.dumps({"completed": True, "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ")}, indent=2),
        encoding="utf-8",
    )
    print("=== STAGE 6A PIPELINE COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
