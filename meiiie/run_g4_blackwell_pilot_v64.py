"""Blackwell G4 (96 GB) / A100-80GB Master Pipeline:
Stage 3A Pilot v1.2 (151M 0-leak tokens)
-> Stage 3B Matched SFT v5 Control (Gate #2 apples-to-apples vs Stage 2 SFT v5)
-> Stage 3C Flagship SFT v6.4 (~17.8k rows: 15 Deep Codex packs + Dec-2026 VN Public Books)
-> Stage 4A Live On-Policy Hard-Negative RSI Mining + SimPO v6
-> Stage 4B 6-Task Multi-Task RLVR v2 Dr.GRPO-RSI (2,307 deterministic verifier prompts)
-> Full 5-Benchmark Eval + 20-Prompt Blind A/B Snapshot + Kaggle/Drive Auto-Backup.
"""

from __future__ import annotations

import json
import os
import pathlib
import shutil
import subprocess
import sys
import time
import zipfile


def ensure_deps() -> None:
    for mod, pkg in [("tokenizers", "tokenizers"), ("kagglesdk", "kagglesdk"), ("requests", "requests")]:
        try:
            __import__(mod)
        except ImportError:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=True)


def get_kaggle_token() -> str:
    if os.environ.get("KAGGLE_API_TOKEN", "").strip():
        return os.environ["KAGGLE_API_TOKEN"].strip()
    for cand in [pathlib.Path("/content/kaggle_access_token"), pathlib.Path("/root/.kaggle/access_token")]:
        if cand.exists() and cand.read_text(encoding="utf-8").strip():
            return cand.read_text(encoding="utf-8").strip()
    raise RuntimeError("Missing KAGGLE_API_TOKEN env var or /content/kaggle_access_token.")


def pull_kaggle(token: str, owner: str, slug: str, dst: pathlib.Path, expected: str, force: bool = False) -> pathlib.Path:
    existing = list(dst.rglob(expected)) if (dst.exists() and not force) else []
    if existing:
        print(f"[cached] {owner}/{slug} -> {existing[0]}", flush=True)
        return existing[0]
    from kagglesdk import KaggleClient
    from kagglesdk.datasets.types.dataset_api_service import ApiDownloadDatasetRequest

    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)
    zpath = dst.with_suffix(".zip")
    with KaggleClient(api_token=token) as client:
        req = ApiDownloadDatasetRequest()
        req.owner_slug = owner
        req.dataset_slug = slug
        resp = client.datasets.dataset_api_client.download_dataset(req)
        with zpath.open("wb") as f:
            for chunk in resp.iter_content(chunk_size=16 * 1024 * 1024):
                if chunk:
                    f.write(chunk)
    with zipfile.ZipFile(zpath, "r") as zf:
        zf.extractall(dst)
    zpath.unlink(missing_ok=True)
    for _ in range(2):
        nested = sorted(dst.rglob("*.zip"))
        if not nested:
            break
        for nz in nested:
            with zipfile.ZipFile(nz, "r") as zf:
                zf.extractall(nz.parent)
            nz.unlink(missing_ok=True)
    found = list(dst.rglob(expected))
    assert found, f"Missing {expected} in {owner}/{slug}"
    print(f"[ready] {owner}/{slug} -> {found[0]}", flush=True)
    return found[0]


def upload_or_create_zip_version(token: str, owner: str, slug: str, title: str, zpath: pathlib.Path, notes: str) -> None:
    import requests
    from kagglesdk import KaggleClient
    from kagglesdk.blobs.types.blob_api_service import ApiBlobType, ApiStartBlobUploadRequest
    from kagglesdk.datasets.types.dataset_api_service import (
        ApiCreateDatasetRequest,
        ApiCreateDatasetVersionRequest,
        ApiCreateDatasetVersionRequestBody,
        ApiDatasetNewFile,
        ApiGetDatasetStatusRequest,
    )

    assert len(title) <= 50, f"Kaggle title must be <=50 chars: {title}"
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

        exists = False
        try:
            greq = ApiGetDatasetStatusRequest()
            greq.owner_slug = owner
            greq.dataset_slug = slug
            client.datasets.dataset_api_client.get_dataset_status(greq)
            exists = True
        except Exception:
            exists = False

        if exists:
            vreq = ApiCreateDatasetVersionRequest()
            vreq.owner_slug = owner
            vreq.dataset_slug = slug
            body = ApiCreateDatasetVersionRequestBody()
            body.version_notes = notes
            body.files = [nf]
            vreq.body = body
            resp = client.datasets.dataset_api_client.create_dataset_version(vreq)
        else:
            creq = ApiCreateDatasetRequest()
            creq.owner_slug = owner
            creq.slug = slug
            creq.title = title
            creq.is_private = True
            creq.license_name = "CC0-1.0"
            creq.files = [nf]
            resp = client.datasets.dataset_api_client.create_dataset(creq)
        print(f"[kaggle-upload] {owner}/{slug} -> {resp}", flush=True)


def probe_torch_compile_ok() -> bool:
    """Fast 3-second CUDA smoke test to confirm torch.compile works cleanly on Blackwell sm_120."""
    try:
        import torch
        m = torch.nn.Sequential(torch.nn.Linear(256, 256), torch.nn.GELU(), torch.nn.Linear(256, 256)).to("cuda", dtype=torch.bfloat16)
        cm = torch.compile(m)
        x = torch.randn(8, 256, device="cuda", dtype=torch.bfloat16)
        y = cm(x).sum()
        y.backward()
        torch.cuda.synchronize()
        print("[compile-probe] torch.compile PASSED cleanly on CUDA!", flush=True)
        return True
    except Exception as exc:
        print(f"[compile-probe] torch.compile fallback to eager ({type(exc).__name__}: {exc})", flush=True)
        return False


def main() -> None:
    t0 = time.perf_counter()
    ensure_deps()
    token = get_kaggle_token()

    import torch

    assert torch.cuda.is_available(), "CUDA GPU not available!"
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    cap = torch.cuda.get_device_capability(0)
    print(f"[GPU] {gpu_name} | sm_{cap[0]}{cap[1]} | VRAM={vram_gb:.1f} GB | PyTorch={torch.__version__}", flush=True)
    assert cap[0] >= 8, f"Stage 3 Mid-Training requires Ampere/Hopper/Blackwell (sm_80+), got sm_{cap[0]}{cap[1]}"

    use_compile = probe_torch_compile_ok()
    compile_flag = ["--compile"] if use_compile else []

    owner = "holilihu"
    work = pathlib.Path("/content/meiiie_g4_pilot_v64")
    code_dir = work / "code"
    post_dir = work / "post_data"
    mid_dir = work / "midtrain_data"
    ckpt_dir = work / "ckpt_vault"
    out_mid = work / "out_midtrain"
    out_sft_v5 = work / "out_pilot_sft_v5"
    out_sft_v64 = work / "out_pilot_sft_v64"
    out_mined = work / "out_mined_simpo"
    out_simpo = work / "out_pilot_simpo_v64"
    out_grpo = work / "out_pilot_grpo_v64"
    out_bench = work / "out_bench"
    for d in (work, out_mid, out_sft_v5, out_sft_v64, out_mined, out_simpo, out_grpo, out_bench):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Pull latest verified Kaggle vaults (use cached if already pulled on this G4 session)
    code_anchor = pull_kaggle(token, owner, "meiiie-60m-v2-code-20261128", code_dir, "kaggle_train_60m.py", force=False)
    code_root = code_anchor.parent.parent
    tok_json = next(p for p in code_dir.rglob("tokenizer.json") if "32768" in str(p))

    pull_kaggle(token, owner, "meiiie-60m-v2-sft-v1-20261130", post_dir, "rlvr_multitask_v2.jsonl", force=False)
    train_sft_v5 = next(p for p in post_dir.rglob("train_sft.jsonl") if "sft_v5" in str(p))
    eval_sft_v5 = next(p for p in post_dir.rglob("eval_sft.jsonl") if "sft_v5" in str(p))
    train_sft_v64 = next(p for p in post_dir.rglob("train_sft.jsonl") if "sft_v6" in str(p))
    eval_sft_v64 = next(p for p in post_dir.rglob("eval_sft.jsonl") if "sft_v6" in str(p))
    train_simpo_base = next(post_dir.rglob("train_simpo.jsonl"))
    rlvr_v2 = next(post_dir.rglob("rlvr_multitask_v2.jsonl"))

    # Copy astra_curriculum into code_root/assets so eval_suite_v2 & mine_hard_negatives resolve cleanly
    astra_src = next(post_dir.rglob("math_logic_vn_v1.jsonl")).parent
    astra_dst = code_root / "assets" / "astra_curriculum"
    if astra_dst.exists():
        shutil.rmtree(astra_dst)
    shutil.copytree(astra_src, astra_dst)

    mid_train_bin = pull_kaggle(token, owner, "meiiie-160m-v2-midtrain-pilot-v1", mid_dir, "midtrain_train.bin")
    mid_eval_bin = next(mid_dir.rglob("midtrain_eval.bin"))
    base_ckpt = pull_kaggle(token, owner, "meiiie-160m-v2-a100-ckpt", ckpt_dir, "best_base.pt")

    py_env = os.environ.copy()
    py_env["PYTHONPATH"] = str(code_root)
    py_env["PYTHONUNBUFFERED"] = "1"
    py_env["TOKENIZERS_PARALLELISM"] = "false"

    # Optimal micro-batch for 96GB Blackwell / 80GB A100 / 40GB A100 / 24GB L4 (constant eff_bs=128 = 131,072 tok/step!)
    if vram_gb >= 85.0:
        mid_mb, mid_ga = 64, 2  # RTX PRO 6000 Blackwell 96GB: ~26.6 GiB peak, massive Tensor Core occupancy
        sft_bs = 32
        sft_steps_v5 = 935      # 935 x 32 == 1870 x 16 = exact matched token budget vs Stage 2 SFT v5!
        sft_steps_v64 = 1250    # 1250 x 32 = 40,000 rows (~2.24 epochs over ~17,845 SFT v6.4 rows)
    elif vram_gb >= 70.0:
        mid_mb, mid_ga = 64, 2
        sft_bs = 16
        sft_steps_v5 = 1870
        sft_steps_v64 = 2500
    elif vram_gb >= 38.0:
        mid_mb, mid_ga = 32, 4
        sft_bs = 16
        sft_steps_v5 = 1870
        sft_steps_v64 = 2500
    else:
        mid_mb, mid_ga = 16, 8
        sft_bs = 16
        sft_steps_v5 = 1870
        sft_steps_v64 = 2500

    # Mirror post_data/assets into code_root/assets so build/mining helpers resolve all curriculum/eval paths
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

    # 2. Stage 3A: Pilot v1.2 Mid-Training (1,152 steps = 150,994,944 unique 0-leak tokens)
    pilot_base_ckpt = out_mid / "best_base.pt"
    if not pilot_base_ckpt.exists():
        print(f"=== STAGE 3A: PILOT v1.2 MID-TRAINING (1152 steps, mb={mid_mb}, ga={mid_ga}, compile={use_compile}) ===", flush=True)
        subprocess.run(
            [
                sys.executable, "-u", "-m", "meiiie.kaggle_train_60m",
                "--preset", "meiiie-160m",
                "--init-from-weights", str(base_ckpt),
                "--train-bin", str(mid_train_bin),
                "--eval-bin", str(mid_eval_bin),
                "--tokenizer", str(tok_json),
                "--output-dir", str(out_mid),
                "--seq-len", "1024",
                "--micro-batch", str(mid_mb),
                "--grad-accum", str(mid_ga),
                "--max-steps", "1152",
                "--warmup-steps", "58",
                "--decay-steps", "230",
                "--muon-lr", "0.004",
                "--adam-lr", "1.25e-4",
                "--ema-decay", "0.995",
                "--eval-interval", "384",
                "--save-interval", "576",
                "--log-interval", "32",
                "--checkpoint-blocks",
                *compile_flag,
            ],
            env=py_env, cwd=str(code_root), check=True,
        )
    assert pilot_base_ckpt.exists()

    # 3. Stage 3B-Control: Matched SFT v5 (Gate #2 exact apples-to-apples vs Stage 2 meiiie_sft_v5.pt)
    pilot_sft_v5_ckpt = out_sft_v5 / "meiiie_sft.pt"
    if not pilot_sft_v5_ckpt.exists():
        print(f"=== STAGE 3B-CONTROL: MATCHED SFT v5 ({sft_steps_v5} steps, bs={sft_bs}, lr=2e-5, NEFTune=5.0) ===", flush=True)
        subprocess.run(
            [
                sys.executable, "-u", "-m", "meiiie.post_train",
                "--stage", "sft",
                "--checkpoint", str(pilot_base_ckpt),
                "--tokenizer", str(tok_json),
                "--data", str(train_sft_v5),
                "--eval-data", str(eval_sft_v5),
                "--output-dir", str(out_sft_v5),
                "--steps", str(sft_steps_v5),
                "--batch-size", str(sft_bs),
                "--lr", "2e-5",
                "--max-len", "768",
                "--neftune-alpha", "5.0",
            ],
            env=py_env, cwd=str(code_root), check=True,
        )
    ev_v5 = run_eval_v2("pilot_sft_v5", pilot_sft_v5_ckpt)

    # 4. Stage 3C: Flagship Purified SFT v6.4 (~17,845 train rows across ALL 17 sources + Dec-2026 VN Public Books!)
    pilot_sft_v64_ckpt = out_sft_v64 / "meiiie_sft.pt"
    if not pilot_sft_v64_ckpt.exists():
        print(f"=== STAGE 3C: FLAGSHIP SFT v6.4 ({sft_steps_v64} steps, bs={sft_bs}, lr=2e-5, NEFTune=5.0) ===", flush=True)
        subprocess.run(
            [
                sys.executable, "-u", "-m", "meiiie.post_train",
                "--stage", "sft",
                "--checkpoint", str(pilot_base_ckpt),
                "--tokenizer", str(tok_json),
                "--data", str(train_sft_v64),
                "--eval-data", str(eval_sft_v64),
                "--output-dir", str(out_sft_v64),
                "--steps", str(sft_steps_v64),
                "--batch-size", str(sft_bs),
                "--lr", "2e-5",
                "--max-len", "768",
                "--neftune-alpha", "5.0",
            ],
            env=py_env, cwd=str(code_root), check=True,
        )
    ev_v64 = run_eval_v2("pilot_sft_v64", pilot_sft_v64_ckpt)

    # 5. Stage 4A: Live On-Policy Hard-Negative RSI Mining + Hard-Negative SimPO v6.4
    print("=== STAGE 4A: LIVE ON-POLICY HARD-NEGATIVE MINING + SIMPO v6.4 ===", flush=True)
    merged_simpo = out_mined / "train_simpo_v64_live.jsonl"
    if not merged_simpo.exists():
        subprocess.run(
            [
                sys.executable, "-u", "-m", "meiiie.mine_hard_negatives",
                "--checkpoint", str(pilot_sft_v64_ckpt),
                "--tokenizer", str(tok_json),
                "--max-prompts-per-source", "150",
                "--max-new-tokens", "96",
                "--merge-base-simpo", str(train_simpo_base),
                "--device", "auto",
                "--out", str(merged_simpo),
            ],
            env=py_env, cwd=str(code_root), check=True,
        )
    pilot_simpo_ckpt = out_simpo / "meiiie_simpo.pt"
    if not pilot_simpo_ckpt.exists():
        subprocess.run(
            [
                sys.executable, "-u", "-m", "meiiie.post_train",
                "--stage", "simpo",
                "--checkpoint", str(pilot_sft_v64_ckpt),
                "--tokenizer", str(tok_json),
                "--data", str(merged_simpo),
                "--output-dir", str(out_simpo),
                "--steps", "200",
                "--batch-size", "8",
                "--lr", "5e-6",
                "--max-len", "768",
                "--beta", "2.0",
                "--gamma", "0.5",
                "--nll-anchor", "0.1",
            ],
            env=py_env, cwd=str(code_root), check=True,
        )

    # 6. Stage 4B: 6-Task Multi-Task RLVR v2 Dr.GRPO-RSI (2,307 deterministic verifier prompts + NIGHT-1 Naturalness Gate!)
    pilot_grpo_ckpt = out_grpo / "meiiie_grpo.pt"
    if not pilot_grpo_ckpt.exists():
        nat_gate_flag = ["--use-naturalness-gate"] if (code_root / "assets/filters/vn_naturalness_gate_v1.joblib").exists() else []
        print(f"=== STAGE 4B: 6-TASK RLVR v2 Dr.GRPO-RSI (160 steps, G=8, lr=1e-6, kl=0.02, nat_gate={bool(nat_gate_flag)}) ===", flush=True)
        subprocess.run(
            [
                sys.executable, "-u", "-m", "meiiie.post_train",
                "--stage", "grpo",
                "--checkpoint", str(pilot_simpo_ckpt),
                "--tokenizer", str(tok_json),
                "--rlvr-file", str(rlvr_v2),
                "--output-dir", str(out_grpo),
                "--steps", "160",
                "--group-size", "8",
                "--lr", "1e-6",
                "--kl-coef", "0.02",
                *nat_gate_flag,
            ],
            env=py_env, cwd=str(code_root), check=True,
        )
    ev_rsi = run_eval_v2("pilot_stage4_rsi_v64", pilot_grpo_ckpt)

    # 7. Capture 20-prompt Blind A/B snapshot on final checkpoint (apples-to-apples vs baseline_sft_v5_blind20.json!)
    blind20_out = out_bench / "blind20_pilot_stage4_rsi_v64.json"
    try:
        subprocess.run(
            [
                sys.executable, "-u", "-c",
                (
                    "import json, pathlib, torch; from tokenizers import Tokenizer; "
                    "from meiiie.forensic_audit import load_checkpoint, blind_snapshot; "
                    f"tok = Tokenizer.from_file({str(tok_json)!r}); "
                    f"model, meta = load_checkpoint(pathlib.Path({str(pilot_grpo_ckpt)!r}), tok); "
                    "snap = blind_snapshot(model, tok, meta); "
                    f"pathlib.Path({str(blind20_out)!r}).write_text(json.dumps(snap, indent=2, ensure_ascii=False)+'\\n', encoding='utf-8'); "
                    "print('[blind20] saved', len(snap.get('results', [])), 'prompts', flush=True)"
                ),
            ],
            env=py_env, cwd=str(code_root), check=False,
        )
    except Exception as exc:
        print(f"[blind20] non-fatal skip: {exc}", flush=True)

    # 8. Build summary & check 3 Go/No-Go Gates
    def summarize(p: pathlib.Path) -> dict:
        d = json.loads(p.read_text(encoding="utf-8"))["tasks"]
        return {
            "vmlu": d["vmlu"].get("vmlu_cloze_norm_acc", d["vmlu"].get("cloze_norm_acc")),
            "vivid": d["vivid"].get("pass_rate"),
            "vivid_passed": f"{d['vivid'].get('passed')}/{d['vivid'].get('total')}",
            "math": d["math"].get("pass_rate"),
            "heldout_raw": d["heldout"].get("raw_pass_rate"),
            "heldout_strict": d["heldout"].get("strict_pass_rate"),
            "multiturn_raw": d["multiturn"].get("raw_pass_rate"),
            "multiturn_strict": d["multiturn"].get("strict_pass_rate"),
        }

    done = {
        "status": "DONE",
        "gpu": gpu_name,
        "vram_gb": round(vram_gb, 1),
        "compile_used": use_compile,
        "total_elapsed_sec": round(time.perf_counter() - t0, 1),
        "pilot_base": json.loads((out_mid / "base_done.json").read_text(encoding="utf-8")),
        "pilot_sft_v5_control": summarize(ev_v5),
        "pilot_sft_v64": summarize(ev_v64),
        "pilot_stage4_rsi_v64": summarize(ev_rsi),
    }
    done_path = work / "DONE_G4_PILOT_V64.json"
    done_path.write_text(json.dumps(done, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # 9. Dual persistence: Google Drive (if mounted) + Kaggle private vault `holilihu/meiiie-160m-v2-stage34-ckpt`
    zout = work / "meiiie_160m_g4_pilot_v64_bundle.zip"
    with zipfile.ZipFile(zout, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
        for src, arc in [
            (pilot_base_ckpt, "g4_pilot_v64/pilot_base.pt"),
            (out_mid / "base_done.json", "g4_pilot_v64/pilot_base_done.json"),
            (pilot_sft_v5_ckpt, "g4_pilot_v64/pilot_sft_v5_control.pt"),
            (out_sft_v5 / "sft_report.json", "g4_pilot_v64/pilot_sft_v5_report.json"),
            (pilot_sft_v64_ckpt, "g4_pilot_v64/pilot_sft_v64.pt"),
            (out_sft_v64 / "sft_report.json", "g4_pilot_v64/pilot_sft_v64_report.json"),
            (merged_simpo, "g4_pilot_v64/train_simpo_v64_live.jsonl"),
            (pilot_simpo_ckpt, "g4_pilot_v64/pilot_simpo_v64.pt"),
            (out_simpo / "simpo_report.json", "g4_pilot_v64/pilot_simpo_v64_report.json"),
            (pilot_grpo_ckpt, "g4_pilot_v64/pilot_stage4_rsi_v64.pt"),
            (out_grpo / "grpo_report.json", "g4_pilot_v64/pilot_grpo_v64_report.json"),
            (ev_v5, "g4_pilot_v64/eval_v2_pilot_sft_v5.json"),
            (ev_v64, "g4_pilot_v64/eval_v2_pilot_sft_v64.json"),
            (ev_rsi, "g4_pilot_v64/eval_v2_pilot_stage4_rsi_v64.json"),
            (blind20_out, "g4_pilot_v64/blind20_pilot_stage4_rsi_v64.json"),
            (done_path, "g4_pilot_v64/DONE_G4_PILOT_V64.json"),
        ]:
            if src.exists():
                zf.write(src, arcname=arc)

    drive_vault = pathlib.Path("/content/drive/MyDrive/Meiiie_G4_Vault")
    if pathlib.Path("/content/drive/MyDrive").exists():
        drive_vault.mkdir(parents=True, exist_ok=True)
        shutil.copy2(zout, drive_vault / zout.name)
        shutil.copy2(done_path, drive_vault / done_path.name)
        print(f"[drive-backup] Copied bundle to {drive_vault}", flush=True)

    upload_or_create_zip_version(
        token,
        owner,
        "meiiie-160m-v2-stage34-ckpt",
        "Meiiie 160M v2 Stage34 Pilot Ckpt",
        zout,
        "G4 Blackwell 96GB: Pilot v1.2 + Matched SFT v5 + SFT v6.4 (17.8k rows incl. VN Public Books) + Live SimPO + 6-Task RLVR v2 Dr.GRPO-RSI",
    )
    print("\n================ ALL DONE (G4 BLACKWELL 96GB) ================", flush=True)
    print(json.dumps(done, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
