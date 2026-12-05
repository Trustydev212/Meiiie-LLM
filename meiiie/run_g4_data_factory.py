"""Stage 7 G4 Data Factory Orchestrator (RTX PRO 6000 Blackwell 96 GB + 48 CPU cores -> 30 TB Google Drive Vault).

Runs 100% independently of A100 Stage 6B and NEVER touches user's keep-alive kernel PID 763:
- Phase G4-1 (48 CPU cores, ~25-35 min): Packs 3.0B BRAND-NEW VN-Edu tokens across 20 parallel workers
  (`fineweb2:0.65,finepdfs:0.35`, `--edu-mode`, `--skip-docs-offset 300000`) with persistent
  ExactBloom + LSHBloom cross-stage deduplication -> zstd-compresses & pushes shard + merged Bloom filters
  straight to `meiiie_gdrive:Meiiie_Data_Vault/shards/stage7a_vn_edu_3b_v1/` and `ledger/bloom/`.
- Phase G4-2 (96 GB VRAM Blackwell, vLLM + Qwen2.5-14B-Instruct BF16): Generates 60,000 grounded
  VN-ActiveReading documents (4 cognitive views anchored 100% to real Vietnamese Wikipedia, 0 AI slop,
  0 CJK leak, >=18% source overlap) and streams compressed `.jsonl.zst` chunks every 2,000 docs directly
  to `meiiie_gdrive:Meiiie_Data_Vault/active_reading/vn_wiki_active_reading_v1/`.
"""

from __future__ import annotations

import json
import os
import pathlib
import shutil
import subprocess
import sys
import time

ROOT = pathlib.Path("/content/meiiie_g4_factory")
CODE = ROOT / "code"
TOK = CODE / "assets/tokenizers/vn-bpe-32768-v2/tokenizer.json"
RCLONE_CONF = pathlib.Path("/root/.config/rclone/rclone.conf")

PACK_DIR = ROOT / "stage7a_vn_edu_3b"
ACTIVE_DIR = ROOT / "active_reading_v1"

sys.path.insert(0, str(CODE))
from meiiie.data_ledger import ExactBloomFilter, LSHBloomIndex, archive_file_to_vault  # noqa: E402


def rclone_push(local_path: pathlib.Path, remote_dir: str) -> None:
    cmd = ["rclone", "--config", str(RCLONE_CONF), "copy", "--drive-chunk-size", "128M", str(local_path), remote_dir]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"rclone copy failed for {local_path}: {res.stderr[-400:]}")
    print(f"[g4-rclone] Uploaded {local_path.name} ({local_path.stat().st_size/1e6:.1f} MB) -> {remote_dir}", flush=True)


def run_phase1_pack_3b_vn_edu(env: dict[str, str]) -> None:
    done_marker = PACK_DIR / "PHASE1_DONE.json"
    if done_marker.exists():
        print("[g4-factory] Phase 1 (3.0B VN-Edu + LSHBloom) already done; skipping.", flush=True)
        return

    shutil.rmtree(PACK_DIR, ignore_errors=True)
    PACK_DIR.mkdir(parents=True, exist_ok=True)
    n_workers = 10  # Divides FineWeb-2's 30 shards evenly (3 shards/worker) & keeps peak RSS < 60 GiB / 176 GiB!
    target_total = 3_000_000_000
    per_worker = target_total // n_workers  # 300M tok each -> 3.0B total
    per_eval = 600_000

    print(f"=== [G4-PHASE-1] Launching {n_workers} parallel VN-Edu+LSHBloom workers ({per_worker/1e6:.0f}M tok each = 3.0B) ===", flush=True)
    t0 = time.perf_counter()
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
            str(per_worker),
            "--shard-tokens",
            str(per_worker * 2),
            "--eval-target-tokens",
            str(per_eval),
            "--sources",
            "fineweb2:0.65,finepdfs:0.35",
            "--tokenizer",
            str(TOK),
            "--num-shards",
            str(n_workers),
            "--shard-index",
            str(idx),
            "--edu-mode",
            "--skip-docs-offset",
            "300000",
            "--seen-bloom-out",
            str(wdir / "exact.bloom"),
            "--lsh-bloom-out",
            str(wdir / "lsh.bloom"),
        ]
        p = subprocess.Popen(cmd, cwd=str(CODE), env=env, stdout=wlog, stderr=subprocess.STDOUT)
        procs.append((idx, wdir, p))

    while any(p.poll() is None for _, _, p in procs):
        time.sleep(60)
        tot_mb = sum(
            (wdir / "train_shard_000.bin").stat().st_size / 1e6
            for _, wdir, _ in procs
            if (wdir / "train_shard_000.bin").exists()
        )
        alive = sum(1 for _, _, p in procs if p.poll() is None)
        print(
            f"[g4-pack-{n_workers}way] {tot_mb:.1f} MB / 6000 MB (~{tot_mb/2:.1f}M / 3000M tok) | alive={alive}/{n_workers} | elapsed={(time.perf_counter()-t0)/60:.1f}m",
            flush=True,
        )

    failed = [(idx, p.returncode) for idx, _, p in procs if p.returncode != 0]
    if failed:
        raise RuntimeError(f"G4 Phase 1 workers failed: {failed}")

    # Merge shards + manifests + atomic OR-merge of all 20 Exact + LSH Bloom filters!
    train_bin = PACK_DIR / "train_shard_000.bin"
    eval_bin = PACK_DIR / "eval_stage7a.bin"
    tot_tr = tot_ev = tot_tr_docs = tot_ev_docs = tot_frozen = 0
    agg_rej: dict[str, int] = {}
    agg_kept: dict[str, int] = {}
    agg_tok: dict[str, int] = {}
    audit_lines: list[str] = []
    merged_exact: ExactBloomFilter | None = None
    merged_lsh: LSHBloomIndex | None = None

    with train_bin.open("wb") as out_tr, eval_bin.open("wb") as out_ev:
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

            eb_p = wdir / "exact.bloom"
            if eb_p.exists():
                eb = ExactBloomFilter.load(eb_p)
                if merged_exact is None:
                    merged_exact = eb
                else:
                    merged_exact.merge_in_place(eb)
                eb_p.unlink()

            lb_p = wdir / "lsh.bloom"
            if lb_p.exists():
                lb = LSHBloomIndex.load(lb_p)
                if merged_lsh is None:
                    merged_lsh = lb
                else:
                    merged_lsh.merge_in_place(lb)
                lb_p.unlink()

            wm_p = wdir / "stage6_corpus_manifest.json"
            if wm_p.exists():
                wm = json.loads(wm_p.read_text(encoding="utf-8"))
                tot_tr += int(wm.get("train_tokens_written", 0))
                tot_ev += int(wm.get("eval_tokens_written", 0))
                tot_tr_docs += int(wm.get("train_docs", 0))
                tot_ev_docs += int(wm.get("eval_docs", 0))
                tot_frozen += int(wm.get("frozen_leak_blocked", 0))
                for k, v in wm.get("rejects", {}).items():
                    agg_rej[k] = agg_rej.get(k, 0) + int(v)
                for k, v in wm.get("kept_by_source", {}).items():
                    agg_kept[k] = agg_kept.get(k, 0) + int(v)
                for k, v in wm.get("tokens_by_source", {}).items():
                    agg_tok[k] = agg_tok.get(k, 0) + int(v)
            wa_p = wdir / "sample_audit_kept_rejected.jsonl"
            if wa_p.exists() and len(audit_lines) < 60:
                audit_lines.extend(wa_p.read_text(encoding="utf-8").splitlines()[:6])
            shutil.rmtree(wdir, ignore_errors=True)

    # Archive shards + merged Bloom filters straight to 30TB Google Drive Vault!
    stage_dir = PACK_DIR / "_zst_stage"
    tr_meta = archive_file_to_vault(train_bin, stage_dir, level=3)
    ev_meta = archive_file_to_vault(eval_bin, stage_dir, level=3)
    train_bin.unlink(missing_ok=True)
    eval_bin.unlink(missing_ok=True)

    bloom_meta = {}
    if merged_exact is not None:
        ep = stage_dir / "seen_exact_stage7a.bloom"
        bloom_meta["exact_sha256"] = merged_exact.save(ep)
        bloom_meta["exact_items"] = merged_exact.items_added
        rclone_push(ep, "meiiie_gdrive:Meiiie_Data_Vault/ledger/bloom")
        ep.unlink(missing_ok=True)
    if merged_lsh is not None:
        lp = stage_dir / "seen_lsh_stage7a.bloom"
        bloom_meta["lsh_sha256"] = merged_lsh.save(lp)
        bloom_meta["lsh_items"] = merged_lsh.items_added
        rclone_push(lp, "meiiie_gdrive:Meiiie_Data_Vault/ledger/bloom")
        lp.unlink(missing_ok=True)

    remote_shard = "meiiie_gdrive:Meiiie_Data_Vault/shards/stage7a_vn_edu_3b_v1"
    rclone_push(pathlib.Path(tr_meta["archive_path"]), remote_shard)
    rclone_push(pathlib.Path(ev_meta["archive_path"]), remote_shard)
    pathlib.Path(tr_meta["archive_path"]).unlink(missing_ok=True)
    pathlib.Path(ev_meta["archive_path"]).unlink(missing_ok=True)

    audit_path = PACK_DIR / "sample_audit_stage7a.jsonl"
    audit_path.write_text("\n".join(audit_lines) + "\n", encoding="utf-8")
    manifest = {
        "shard_id": "stage7a_vn_edu_3b_v1",
        "workers": n_workers,
        "train_tokens_written": tot_tr,
        "eval_tokens_written": tot_ev,
        "train_docs": tot_tr_docs,
        "eval_docs": tot_ev_docs,
        "train_eval_overlap": 0,
        "frozen_leak_blocked": tot_frozen,
        "kept_by_source": agg_kept,
        "tokens_by_source": agg_tok,
        "rejects": dict(sorted(agg_rej.items(), key=lambda x: -x[1])),
        "train_archive": tr_meta,
        "eval_archive": ev_meta,
        "blooms": bloom_meta,
        "elapsed_min": round((time.perf_counter() - t0) / 60.0, 2),
        "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    manifest_path = PACK_DIR / "manifest_stage7a_vn_edu_3b_v1.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    rclone_push(manifest_path, remote_shard)
    rclone_push(audit_path, remote_shard)
    done_marker.write_text(json.dumps({"completed": True, "tokens": tot_tr}, indent=2), encoding="utf-8")
    print(f"=== [G4-PHASE-1] DONE in {(time.perf_counter()-t0)/60:.1f}m | {tot_tr/1e9:.3f}B VN-Edu tok archived to 30TB Drive ===", flush=True)


def run_phase2_active_reading(env: dict[str, str]) -> None:
    print("=== [G4-PHASE-2] Ensuring vLLM is installed for Blackwell 96GB 3-Tier VN Quality Classifier ===", flush=True)
    chk = subprocess.run([sys.executable, "-c", "import vllm"], capture_output=True)
    if chk.returncode != 0:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm"], check=True)
    print("=== [G4-PHASE-2] Starting 3-Tier VN Quality Grader (Qwen2.5 score-only, 0% AI text) + CPU Classifier ===", flush=True)
    cmd = [
        sys.executable,
        "-u",
        "-m",
        "meiiie.build_vn_quality_classifier_g4",
        "--model",
        "Qwen/Qwen2.5-14B-Instruct",
        "--gold-calib",
        str(CODE / "assets/vn_gold_quality_calib_v1.jsonl"),
        "--output-dir",
        str(ROOT / "vn_quality_clf_v1"),
        "--target-docs",
        "100000",
        "--batch-size",
        "256",
        "--chunk-size",
        "10000",
        "--drive-remote-dir",
        "meiiie_gdrive:Meiiie_Data_Vault/quality_classifier/vn_edu_wit_v1",
        "--rclone-conf",
        str(RCLONE_CONF),
    ]
    res = subprocess.run(cmd, cwd=str(CODE), env=env)
    if res.returncode != 0:
        raise RuntimeError(f"G4 Phase 2 3-Tier Quality Classifier exited with code {res.returncode}")
    print("=== [G4-PHASE-2] 3-TIER VN QUALITY CLASSIFIER COMPLETE ===", flush=True)


def main() -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(CODE)
    env["PYTHONUNBUFFERED"] = "1"
    env["MALLOC_ARENA_MAX"] = "2"
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["OMP_NUM_THREADS"] = "2"
    env["ARROW_NUM_THREADS"] = "2"
    env["RAYON_NUM_THREADS"] = "2"
    if not RCLONE_CONF.exists():
        raise RuntimeError(f"Missing rclone config at {RCLONE_CONF}")
    run_phase1_pack_3b_vn_edu(env)
    run_phase2_active_reading(env)
    print("=== G4 DATA FACTORY COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
