"""Stage 5 Flagship 1.20B Mid-Training + 120M Public-Books WSD Annealing + SFT v6.4 + Live SimPO + 6-Task RLVR v2 (with NIGHT-1 Naturalness Gate) on Colab G4 Blackwell 96GB."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import subprocess
import sys
import time
import zipfile


def get_kaggle_token() -> str:
    for p in (pathlib.Path("/root/.kaggle/access_token"), pathlib.Path("/content/.kaggle_token")):
        if p.exists():
            return p.read_text(encoding="utf-8").strip()
    if os.environ.get("KAGGLE_API_TOKEN"):
        return os.environ["KAGGLE_API_TOKEN"].strip()
    raise RuntimeError("Missing Kaggle access token")


def pull_kaggle_zip(token: str, owner: str, slug: str, dest: pathlib.Path, sentinel: str) -> pathlib.Path:
    dest.mkdir(parents=True, exist_ok=True)
    existing = list(dest.rglob(sentinel))
    if existing:
        print(f"[cached] {owner}/{slug} -> {existing[0]}", flush=True)
        return existing[0]
    import requests
    zpath = dest.parent / f"{slug}.zip"
    url = f"https://www.kaggle.com/api/v1/datasets/download/{owner}/{slug}"
    t0 = time.perf_counter()
    print(f"[pull] {owner}/{slug} ...", flush=True)
    with requests.get(url, headers={"Authorization": f"Bearer {token}"}, stream=True, timeout=600) as r:
        r.raise_for_status()
        with zpath.open("wb") as f:
            for chunk in r.iter_content(chunk_size=16 * 1024 * 1024):
                if chunk:
                    f.write(chunk)
    print(f"[pull] downloaded {zpath.stat().st_size / (1024**2):.1f} MiB in {time.perf_counter()-t0:.1f}s", flush=True)
    with zipfile.ZipFile(zpath) as zf:
        zf.extractall(dest)
    zpath.unlink(missing_ok=True)
    found = list(dest.rglob(sentinel))
    if not found:
        raise FileNotFoundError(f"Sentinel {sentinel} not found in {dest}")
    return found[0]


def reassemble_parts(raw_dir: pathlib.Path, out_dir: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path, pathlib.Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    train_bin = out_dir / "midtrain_train.bin"
    eval_bin = out_dir / "midtrain_eval.bin"
    anneal_bin = out_dir / "anneal_books_v1.bin"

    if not train_bin.exists() or train_bin.stat().st_size != 2_400_000_000:
        print("[reassemble] building midtrain_train.bin (2.40 GB)...", flush=True)
        t0 = time.perf_counter()
        raw_parts = sorted(p for p in raw_dir.rglob("midtrain_train.bin.part*") if p.is_file() and p.suffix != ".zip")
        zip_parts = sorted(p for p in raw_dir.rglob("midtrain_train.bin.part*.zip") if p.is_file())
        parts = raw_parts if raw_parts else zip_parts
        assert len(parts) >= 6, f"Expected >=6 train parts, found raw={len(raw_parts)} zip={len(zip_parts)}"
        with train_bin.open("wb") as out_f:
            for p in parts:
                if p.suffix == ".zip":
                    with zipfile.ZipFile(p) as zf:
                        with zf.open(zf.namelist()[0]) as src:
                            while buf := src.read(16 * 1024 * 1024):
                                out_f.write(buf)
                else:
                    with p.open("rb") as src:
                        while buf := src.read(16 * 1024 * 1024):
                            out_f.write(buf)
        assert train_bin.stat().st_size == 2_400_000_000, f"Unexpected train_bin size: {train_bin.stat().st_size}"
        print(f"[reassemble] midtrain_train.bin = {train_bin.stat().st_size:,} bytes ({len(parts)} parts) in {time.perf_counter()-t0:.1f}s", flush=True)

    if not eval_bin.exists():
        raw_ev = [p for p in raw_dir.rglob("midtrain_eval.bin*") if p.is_file() and p.suffix != ".zip"]
        if raw_ev:
            eval_bin.write_bytes(raw_ev[0].read_bytes())
        else:
            ep = next(raw_dir.rglob("midtrain_eval.bin.part*.zip"))
            with zipfile.ZipFile(ep) as zf:
                eval_bin.write_bytes(zf.read(zf.namelist()[0]))
        print(f"[reassemble] midtrain_eval.bin = {eval_bin.stat().st_size:,} bytes", flush=True)

    if not anneal_bin.exists():
        raw_an = [p for p in raw_dir.rglob("anneal_books_v1.bin") if p.is_file()]
        if raw_an:
            anneal_bin.write_bytes(raw_an[0].read_bytes())
        else:
            ap = next(raw_dir.rglob("anneal_books_v1.bin.zip"))
            with zipfile.ZipFile(ap) as zf:
                anneal_bin.write_bytes(zf.read(zf.namelist()[0]))
        print(f"[reassemble] anneal_books_v1.bin = {anneal_bin.stat().st_size:,} bytes", flush=True)

    return train_bin, eval_bin, anneal_bin


def upload_ckpt_vault(token: str, owner: str, slug: str, out_dir: pathlib.Path, notes: str) -> None:
    try:
        from kagglesdk import KaggleClient
        from kagglesdk.blobs.types.blob_api_service import ApiBlobType, ApiStartBlobUploadRequest
        from kagglesdk.datasets.types.dataset_api_service import (
            ApiCreateDatasetRequest,
            ApiCreateDatasetVersionRequest,
            ApiCreateDatasetVersionRequestBody,
            ApiDatasetNewFile,
        )
        import requests
    except Exception as exc:
        print(f"[warn] kagglesdk unavailable for backup: {exc}", flush=True)
        return

    zpath = out_dir / "meiiie_stage5_1b2_bundle.zip"
    with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_STORED) as zf:
        for p in sorted(out_dir.rglob("*")):
            if not p.is_file() or p == zpath:
                continue
            if p.name in {
                "best_base.pt", "base_done.json", "train_metrics.jsonl",
                "meiiie_sft.pt", "sft_report.json",
                "meiiie_simpo.pt", "simpo_report.json",
                "meiiie_grpo.pt", "grpo_report.json",
                "DONE_STAGE5_1B2.json",
            } or p.suffix == ".json" and ("eval_v2" in p.name or "blind20" in p.name):
                zf.write(p, arcname=p.relative_to(out_dir).as_posix())
    print(f"[backup] {zpath.name} ({zpath.stat().st_size / (1024**2):.1f} MiB) -> {owner}/{slug}", flush=True)
    with KaggleClient(api_token=token) as client:
        sreq = ApiStartBlobUploadRequest()
        sreq.type = ApiBlobType.DATASET
        sreq.name = zpath.name
        sreq.content_length = zpath.stat().st_size
        sreq.last_modified_epoch_seconds = int(zpath.stat().st_mtime)
        sresp = client.blobs.blob_api_client.start_blob_upload(sreq)
        with zpath.open("rb") as f:
            r = requests.put(sresp.create_url, data=f, timeout=1800)
            r.raise_for_status()
        nf = ApiDatasetNewFile()
        nf.token = sresp.token
        try:
            creq = ApiCreateDatasetRequest()
            creq.owner_slug = owner
            creq.slug = slug
            creq.title = "Meiiie 160M v2 Stage 5 1.96B Ckpt"
            creq.is_private = True
            creq.license_name = "CC0-1.0"
            creq.files = [nf]
            resp = client.datasets.dataset_api_client.create_dataset(creq)
            print(f"[backup-created] {resp}", flush=True)
            if getattr(resp, "status", "") == "Error" or "Error" in str(resp):
                raise RuntimeError(str(resp))
        except Exception:
            vreq = ApiCreateDatasetVersionRequest()
            vreq.owner_slug = owner
            vreq.dataset_slug = slug
            body = ApiCreateDatasetVersionRequestBody()
            body.version_notes = notes
            body.files = [nf]
            vreq.body = body
            resp = client.datasets.dataset_api_client.create_dataset_version(vreq)
            print(f"[backup-version] {resp}", flush=True)
    zpath.unlink(missing_ok=True)


def start_midrun_backup_watcher(token: str, owner: str, slug: str, out_mid: pathlib.Path, stop_evt) -> None:
    """Background watcher: copies latest.pt after each atomic save and pushes to Kaggle without pausing GPU."""
    import shutil
    last_mtime = 0.0
    latest = out_mid / "latest.pt"
    while not stop_evt.is_set():
        try:
            if latest.exists():
                mt = latest.stat().st_mtime
                if mt > last_mtime + 1.0:
                    last_mtime = mt
                    snap_dir = out_mid / "_bg_snap"
                    snap_dir.mkdir(exist_ok=True)
                    shutil.copy2(latest, snap_dir / "latest.pt")
                    metrics = out_mid / "train_metrics.jsonl"
                    if metrics.exists():
                        shutil.copy2(metrics, snap_dir / "train_metrics.jsonl")
                    zpath = snap_dir / "meiiie_stage5_latest_ckpt.zip"
                    with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_STORED) as zf:
                        zf.write(snap_dir / "latest.pt", arcname="out_midtrain/latest.pt")
                        if (snap_dir / "train_metrics.jsonl").exists():
                            zf.write(snap_dir / "train_metrics.jsonl", arcname="out_midtrain/train_metrics.jsonl")
                    from kagglesdk import KaggleClient
                    from kagglesdk.blobs.types.blob_api_service import ApiBlobType, ApiStartBlobUploadRequest
                    from kagglesdk.datasets.types.dataset_api_service import (
                        ApiCreateDatasetRequest, ApiCreateDatasetVersionRequest,
                        ApiCreateDatasetVersionRequestBody, ApiDatasetNewFile,
                    )
                    import requests
                    t_up = time.perf_counter()
                    with KaggleClient(api_token=token) as client:
                        sreq = ApiStartBlobUploadRequest()
                        sreq.type = ApiBlobType.DATASET
                        sreq.name = zpath.name
                        sreq.content_length = zpath.stat().st_size
                        sreq.last_modified_epoch_seconds = int(zpath.stat().st_mtime)
                        sresp = client.blobs.blob_api_client.start_blob_upload(sreq)
                        with zpath.open("rb") as f:
                            requests.put(sresp.create_url, data=f, timeout=1800).raise_for_status()
                        nf = ApiDatasetNewFile()
                        nf.token = sresp.token
                        try:
                            creq = ApiCreateDatasetRequest()
                            creq.owner_slug = owner
                            creq.slug = slug
                            creq.title = "Meiiie-160M v2.5 Stage 5 1.2B + Books Anneal Checkpoints"
                            creq.is_private = True
                            creq.license_name = "CC0-1.0"
                            creq.files = [nf]
                            client.datasets.dataset_api_client.create_dataset(creq)
                        except Exception:
                            vreq = ApiCreateDatasetVersionRequest()
                            vreq.owner_slug = owner
                            vreq.dataset_slug = slug
                            body = ApiCreateDatasetVersionRequestBody()
                            body.version_notes = f"Mid-run auto-backup latest.pt (mtime={int(mt)})"
                            body.files = [nf]
                            vreq.body = body
                            client.datasets.dataset_api_client.create_dataset_version(vreq)
                    zpath.unlink(missing_ok=True)
                    print(f"[bg-backup] pushed latest.pt to {owner}/{slug} in {time.perf_counter()-t_up:.1f}s", flush=True)
        except Exception as exc:
            print(f"[bg-backup-warn] {type(exc).__name__}: {exc}", flush=True)
        stop_evt.wait(30.0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--micro-batch", type=int, default=64)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--checkpoint-blocks", action="store_true", default=False)
    parser.add_argument("--max-steps", type=int, default=9155)
    parser.add_argument("--warmup-steps", type=int, default=300)
    parser.add_argument("--decay-steps", type=int, default=1200)
    parser.add_argument("--muon-lr", type=float, default=0.004)
    parser.add_argument("--adam-lr", type=float, default=1.25e-4)
    parser.add_argument("--sft-lr", type=str, default="3e-5")
    parser.add_argument("--sft-steps", type=int, default=1600)
    parser.add_argument("--sft-bs", type=int, default=8)
    parser.add_argument("--sft-ga", type=int, default=4)
    parser.add_argument("--grpo-group-size", type=int, default=8)
    parser.add_argument("--eval-interval", type=int, default=500)
    parser.add_argument("--save-interval", type=int, default=500)
    parser.add_argument("--log-interval", type=int, default=50)
    args = parser.parse_args()

    t0 = time.perf_counter()
    token = get_kaggle_token()
    owner = "holilihu"

    pilot_root = pathlib.Path("/content/meiiie_g4_pilot_v64")
    code_dir = pilot_root / "code"
    post_dir = pilot_root / "post_data"
    pilot_ckpt_dir = pilot_root / "out_midtrain"
    for d in (pilot_root, code_dir, post_dir, pilot_ckpt_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Ensure deps & pull code v20 + post v6.4 + Pilot v1.2 best_base.pt if fresh VM
    for pkg in ("tokenizers", "scikit-learn", "joblib", "kagglesdk"):
        try:
            __import__(pkg.replace("-", "_").replace("scikit_learn", "sklearn"))
        except ImportError:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=True)

    code_anchor = pull_kaggle_zip(token, owner, "meiiie-60m-v2-code-20261128", code_dir, "kaggle_train_60m.py")
    code_root = code_anchor.parent.parent
    pull_kaggle_zip(token, owner, "meiiie-60m-v2-sft-v1-20261130", post_dir, "rlvr_multitask_v2.jsonl")
    init_base = pull_kaggle_zip(token, owner, "meiiie-160m-v2-stage34-ckpt", pilot_ckpt_dir, "pilot_base.pt")
    print(f"[init_base] {init_base}", flush=True)

    # Mirror post_data/assets into code_root/assets for mine_hard_negatives & audit helpers
    for sub_name in ("sft_v5", "sft_v6", "simpo_v5"):
        src_sub = post_dir / "assets" / sub_name
        dst_sub = code_root / "assets" / sub_name
        if src_sub.exists() and not dst_sub.exists():
            dst_sub.symlink_to(src_sub, target_is_directory=True)
    src_astra = post_dir / "assets" / "astra_curriculum"
    dst_astra = code_root / "assets" / "astra_curriculum"
    if src_astra.exists():
        dst_astra.mkdir(parents=True, exist_ok=True)
        for f in src_astra.iterdir():
            target = dst_astra / f.name
            if not target.exists():
                target.symlink_to(f)

    work = pathlib.Path("/content/meiiie_g4_stage5_1b2")
    raw_s5 = work / "raw_kaggle_stage5"
    bins_dir = work / "bins"
    out_mid = work / "out_midtrain"
    out_sft = work / "out_sft_v64"
    out_mined = work / "out_mined_simpo"
    out_simpo = work / "out_simpo_v64"
    out_grpo = work / "out_grpo_v64_natgate"
    out_bench = work / "out_bench"
    for d in (work, raw_s5, bins_dir, out_mid, out_sft, out_mined, out_simpo, out_grpo, out_bench):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Pull Stage 5 1.2B + Books Anneal from Kaggle at datacenter speed
    pull_kaggle_zip(token, owner, "meiiie-160m-v2-stage5-1b2", raw_s5, "stage5_manifest.json")
    train_bin, eval_bin, anneal_bin = reassemble_parts(raw_s5, bins_dir)

    tok_json = code_root / "assets/tokenizers/vn-bpe-32768-v2/tokenizer.json"
    train_sft_v64 = post_dir / "assets/sft_v6/train_sft.jsonl"
    eval_sft_v64 = post_dir / "assets/sft_v6/eval_sft.jsonl"
    train_simpo_base = post_dir / "assets/simpo_v5/train_simpo.jsonl"
    rlvr_v2 = post_dir / "assets/simpo_v5/rlvr_multitask_v2.jsonl"

    py_env = dict(os.environ)
    py_env["PYTHONPATH"] = str(code_root)
    py_env["PYTHONUNBUFFERED"] = "1"
    py_env["PYTHONUTF8"] = "1"

    def run_eval_v2(tag: str, ckpt_path: pathlib.Path) -> pathlib.Path:
        out_json = out_bench / f"eval_v2_{tag}.json"
        if out_json.exists():
            print(f"[cached-eval] {out_json}", flush=True)
            return out_json
        subprocess.run(
            [
                sys.executable, "-u", "-m", "meiiie.eval_suite_v2",
                "--checkpoint", str(ckpt_path),
                "--tokenizer", str(tok_json),
                "--tasks", "vivid,math,heldout,multiturn,vmlu",
                "--device", "auto",
                "--out", str(out_json),
            ],
            env=py_env, cwd=str(code_root), check=True,
        )
        return out_json

    # 2. Stage 5 Mid-Training (1.20B unique tokens + 120M Public Books/Literary WSD Anneal + EMA)
    stage5_base = out_mid / "best_base.pt"
    if not stage5_base.exists():
        import threading
        stop_bg = threading.Event()
        bg_thread = threading.Thread(
            target=start_midrun_backup_watcher,
            args=(token, owner, "meiiie-160m-v2-stage5-ckpt", out_mid, stop_bg),
            daemon=True,
        )
        bg_thread.start()
        ckpt_flag = ["--checkpoint-blocks"] if args.checkpoint_blocks else []
        resume_flag = ["--resume", str(out_mid / "latest.pt")] if (out_mid / "latest.pt").exists() else ["--init-from-weights", str(init_base)]
        print(
            f"=== STAGE 5 FULL MID-TRAINING ({args.max_steps} steps = 1.20B tok + 120M Books Anneal, "
            f"mb={args.micro_batch}, ga={args.grad_accum}, ckpt_blocks={args.checkpoint_blocks}) ===",
            flush=True,
        )
        try:
            subprocess.run(
                [
                    sys.executable, "-u", "-m", "meiiie.kaggle_train_60m",
                    "--preset", "meiiie-160m",
                    *resume_flag,
                    "--train-bin", str(train_bin),
                    "--anneal-bin", str(anneal_bin),
                    "--eval-bin", str(eval_bin),
                    "--tokenizer", str(tok_json),
                    "--output-dir", str(out_mid),
                    "--seq-len", "1024",
                    "--micro-batch", str(args.micro_batch),
                    "--grad-accum", str(args.grad_accum),
                    "--max-steps", str(args.max_steps),
                    "--warmup-steps", str(args.warmup_steps),
                    "--decay-steps", str(args.decay_steps),
                    "--muon-lr", str(args.muon_lr),
                    "--adam-lr", str(args.adam_lr),
                    "--ema-decay", "0.995",
                    "--eval-interval", str(args.eval_interval),
                    "--save-interval", str(args.save_interval),
                    "--log-interval", str(args.log_interval),
                    "--compile",
                    *ckpt_flag,
                ],
                env=py_env, cwd=str(code_root), check=True,
            )
        finally:
            stop_bg.set()
            bg_thread.join(timeout=10.0)
    assert stage5_base.exists(), "Stage 5 failed to produce best_base.pt"
    # Immediate crash-proof backup of Stage 5 best_base.pt BEFORE starting post-training (L-020)!
    upload_ckpt_vault(
        token, owner, "meiiie-160m-v2-stage5-ckpt", work,
        f"Stage 5 Mid-Training best_base.pt checkpoint ({args.max_steps} steps + Public Books Anneal, pre-post-training backup)",
    )

    # 3. Stage 5 SFT v6.5/v6.4 (tuned LR & steps from ablation; eff_bs = sft_bs * sft_ga = 32)
    sft_ckpt = out_sft / "meiiie_sft.pt"
    if not sft_ckpt.exists():
        print(f"=== STAGE 5 SFT ({args.sft_steps} steps, bs={args.sft_bs}xga={args.sft_ga}, lr={args.sft_lr}, NEFTune=5.0) ===", flush=True)
        subprocess.run(
            [
                sys.executable, "-u", "-m", "meiiie.post_train",
                "--stage", "sft",
                "--checkpoint", str(stage5_base),
                "--tokenizer", str(tok_json),
                "--data", str(train_sft_v64),
                "--eval-data", str(eval_sft_v64),
                "--output-dir", str(out_sft),
                "--steps", str(args.sft_steps),
                "--batch-size", str(args.sft_bs),
                "--grad-accum", str(args.sft_ga),
                "--lr", str(args.sft_lr),
                "--max-len", "768",
                "--neftune-alpha", "5.0",
            ],
            env=py_env, cwd=str(code_root), check=True,
        )
    ev_sft = run_eval_v2("stage5_sft_v64", sft_ckpt)

    # 4. Stage 5 Live On-Policy Hard-Negative Mining + SimPO v6.4 (250 steps)
    merged_simpo = out_mined / "train_simpo_stage5_live.jsonl"
    if not merged_simpo.exists():
        print("=== STAGE 5 LIVE HARD-NEGATIVE MINING ===", flush=True)
        subprocess.run(
            [
                sys.executable, "-u", "-m", "meiiie.mine_hard_negatives",
                "--checkpoint", str(sft_ckpt),
                "--tokenizer", str(tok_json),
                "--max-prompts-per-source", "150",
                "--max-new-tokens", "96",
                "--merge-base-simpo", str(train_simpo_base),
                "--device", "auto",
                "--out", str(merged_simpo),
            ],
            env=py_env, cwd=str(code_root), check=True,
        )
    simpo_ckpt = out_simpo / "meiiie_simpo.pt"
    if not simpo_ckpt.exists():
        print("=== STAGE 5 SIMPO v6.4 (250 steps, bs=8, lr=5e-6) ===", flush=True)
        subprocess.run(
            [
                sys.executable, "-u", "-m", "meiiie.post_train",
                "--stage", "simpo",
                "--checkpoint", str(sft_ckpt),
                "--tokenizer", str(tok_json),
                "--data", str(merged_simpo),
                "--output-dir", str(out_simpo),
                "--steps", "250",
                "--batch-size", "8",
                "--lr", "5e-6",
                "--max-len", "768",
                "--beta", "2.0",
                "--gamma", "0.5",
                "--nll-anchor", "0.1",
            ],
            env=py_env, cwd=str(code_root), check=True,
        )

    # 5. Stage 5 6-Task RLVR v2 Dr.GRPO-RSI + NIGHT-1 Naturalness Gate
    grpo_ckpt = out_grpo / "meiiie_grpo.pt"
    if not grpo_ckpt.exists():
        print(f"=== STAGE 5 6-TASK RLVR v2 Dr.GRPO-RSI + NIGHT-1 NATURALNESS GATE (240 steps, G={args.grpo_group_size}) ===", flush=True)
        subprocess.run(
            [
                sys.executable, "-u", "-m", "meiiie.post_train",
                "--stage", "grpo",
                "--checkpoint", str(simpo_ckpt),
                "--tokenizer", str(tok_json),
                "--rlvr-file", str(rlvr_v2),
                "--output-dir", str(out_grpo),
                "--steps", "240",
                "--group-size", str(args.grpo_group_size),
                "--lr", "1e-6",
                "--kl-coef", "0.02",
                "--use-naturalness-gate",
            ],
            env=py_env, cwd=str(code_root), check=True,
        )
    ev_rsi = run_eval_v2("stage5_rsi_v64", grpo_ckpt)

    # 6. Capture Blind 20 snapshots on BOTH SFT v6.4 and final RSI v6.4 (apples-to-apples vs baseline_sft_v5_blind20.json!)
    def capture_blind20(tag: str, ckpt_path: pathlib.Path) -> pathlib.Path:
        out_p = out_bench / f"blind20_{tag}.json"
        if out_p.exists():
            return out_p
        subprocess.run(
            [
                sys.executable, "-u", "-c",
                (
                    "import json, pathlib, torch; from tokenizers import Tokenizer; "
                    "from meiiie.forensic_audit import load_checkpoint, blind_snapshot; "
                    f"tok = Tokenizer.from_file({str(tok_json)!r}); "
                    f"model, meta = load_checkpoint(pathlib.Path({str(ckpt_path)!r}), tok); "
                    "snap = blind_snapshot(model, tok, meta); "
                    f"pathlib.Path({str(out_p)!r}).write_text(json.dumps(snap, indent=2, ensure_ascii=False)+'\\n', encoding='utf-8'); "
                    "print('[blind20] saved', len(snap.get('results', [])), 'prompts ->', " + repr(str(out_p)) + ", flush=True)"
                ),
            ],
            env=py_env, cwd=str(code_root), check=True,
        )
        return out_p

    ev_simpo = run_eval_v2("stage5_simpo_v64", simpo_ckpt)
    blind20_sft = capture_blind20("stage5_sft_v64", sft_ckpt)
    blind20_out = capture_blind20("stage5_rsi_v64", grpo_ckpt)

    done = {
        "completed": True,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "stage5_base": str(stage5_base),
        "stage5_sft_eval": str(ev_sft),
        "stage5_simpo_eval": str(ev_simpo),
        "stage5_rsi_eval": str(ev_rsi),
        "blind20_sft": str(blind20_sft),
        "blind20": str(blind20_out),
        "micro_batch": args.micro_batch,
        "grad_accum": args.grad_accum,
        "checkpoint_blocks": args.checkpoint_blocks,
    }
    (work / "DONE_STAGE5_1B2.json").write_text(json.dumps(done, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(done, indent=2), flush=True)

    # 7. Permanent Kaggle Vault backup
    upload_ckpt_vault(
        token, owner, "meiiie-160m-v2-stage5-ckpt", work,
        f"Meiiie-160M v2.5 Stage 5 (1.96B total tokens + 120M Public Books Anneal + SFT v6.4 + Live SimPO + 6-Task RLVR v2 + NIGHT-1 Naturalness Gate)",
    )


if __name__ == "__main__":
    main()
