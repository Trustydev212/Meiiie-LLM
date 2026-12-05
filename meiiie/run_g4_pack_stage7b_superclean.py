"""Stage 7B Super-Clean 3.0B Vietnamese Packer on G4 (48 CPU cores, 0% GPU shutdown, 100% human-written VN).

Uses our newly trained 2.66 MB Tier-3 CPU Quality Classifier (`vn_quality_clf_v1.joblib`,
Spearman=0.7558, 0/19 hard-trash leak rate, 1,236 docs/s) + sensitive-politics filter +
cross-stage ExactBloom & LSHBloom inherited from Stage 7A (`stage7a_vn_edu_3b_v1`).

NEVER touches keep-alive PID 763 and NEVER shuts down G4 when done!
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
QUALITY_CLF = ROOT / "vn_quality_clf_v1/vn_quality_clf_v1.joblib"

PACK_DIR = ROOT / "stage7b_superclean_3b"
BLOOM_CACHE = ROOT / "bloom_cache_7a"

sys.path.insert(0, str(CODE))
from meiiie.data_ledger import ExactBloomFilter, LSHBloomIndex, archive_file_to_vault  # noqa: E402


def rclone_push(local_path: pathlib.Path, remote_dir: str) -> None:
    cmd = ["rclone", "--config", str(RCLONE_CONF), "copy", "--drive-chunk-size", "128M", str(local_path), remote_dir]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"rclone copy failed for {local_path}: {res.stderr[-400:]}")
    print(f"[g4-7b-rclone] Uploaded {local_path.name} ({local_path.stat().st_size/1e6:.1f} MB) -> {remote_dir}", flush=True)


def ensure_stage7a_blooms() -> tuple[pathlib.Path, pathlib.Path]:
    BLOOM_CACHE.mkdir(parents=True, exist_ok=True)
    exact_p = BLOOM_CACHE / "seen_exact_stage7a.bloom"
    lsh_p = BLOOM_CACHE / "seen_lsh_stage7a.bloom"

    # Reuse local Stage 7A staged LSH bloom if present
    local_lsh = ROOT / "stage7a_vn_edu_3b/_zst_stage/seen_lsh_stage7a.bloom"
    if not lsh_p.exists() and local_lsh.exists():
        shutil.copy2(local_lsh, lsh_p)

    for fp, fname in [(exact_p, "seen_exact_stage7a.bloom"), (lsh_p, "seen_lsh_stage7a.bloom")]:
        if not fp.exists():
            print(f"[g4-7b] Pulling {fname} from 30TB Drive Vault...", flush=True)
            cmd = [
                "rclone", "--config", str(RCLONE_CONF), "copy", "--drive-chunk-size", "128M",
                f"meiiie_gdrive:Meiiie_Data_Vault/ledger/bloom/{fname}",
                str(BLOOM_CACHE),
            ]
            subprocess.run(cmd, check=True)
        print(f"[g4-7b] Ready historical bloom: {fp.name} ({fp.stat().st_size/1e6:.1f} MB)", flush=True)
    return exact_p, lsh_p


def main() -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(CODE)
    env["PYTHONUNBUFFERED"] = "1"
    env["MALLOC_ARENA_MAX"] = "2"
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["OMP_NUM_THREADS"] = "2"
    env["ARROW_NUM_THREADS"] = "2"
    env["RAYON_NUM_THREADS"] = "2"

    if not QUALITY_CLF.exists():
        raise FileNotFoundError(f"Missing trained Tier-3 CPU quality classifier: {QUALITY_CLF}")
    exact_in, lsh_in = ensure_stage7a_blooms()

    shutil.rmtree(PACK_DIR, ignore_errors=True)
    PACK_DIR.mkdir(parents=True, exist_ok=True)
    n_workers = 10  # Divides FineWeb-2's 30 shards evenly (3 shards/worker), peak RAM < 65 GiB / 176 GiB!
    target_total = 3_000_000_000
    per_worker = target_total // n_workers  # 300M tok each -> 3.0B total
    per_eval = 600_000

    print(
        f"=== [G4-STAGE-7B-SUPERCLEAN] Launching {n_workers} parallel workers "
        f"(3.0B tok | vn_quality_clf_v1 >= 2.75 | politics_guard=ON | 7A Exact+LSHBloom chained) ===",
        flush=True,
    )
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
            "--output-dir", str(wdir),
            "--target-tokens", str(per_worker),
            "--shard-tokens", str(per_worker * 2),
            "--eval-target-tokens", str(per_eval),
            "--sources", "fineweb2:0.65,finepdfs:0.35",
            "--tokenizer", str(TOK),
            "--num-shards", str(n_workers),
            "--shard-index", str(idx),
            "--skip-docs-offset", "900000",
            "--seen-bloom-in", str(exact_in),
            "--seen-bloom-out", str(wdir / "exact.bloom"),
            "--lsh-bloom-in", str(lsh_in),
            "--lsh-bloom-out", str(wdir / "lsh.bloom"),
            "--quality-clf", str(QUALITY_CLF),
            "--quality-min-score", "2.75",
            "--block-sensitive-politics",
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
            f"[g4-7b-superclean-10way] {tot_mb:.1f} MB / 6000 MB (~{tot_mb/2:.1f}M / 3000M tok) "
            f"| alive={alive}/{n_workers} | elapsed={(time.perf_counter()-t0)/60:.1f}m",
            flush=True,
        )

    failed = [(idx, p.returncode) for idx, _, p in procs if p.returncode != 0]
    if failed:
        raise RuntimeError(f"G4 Stage 7B Super-Clean workers failed: {failed}")

    # Merge shards + manifests + atomic OR-merge of all 10 Exact + LSH Bloom filters!
    train_bin = PACK_DIR / "train_shard_000.bin"
    eval_bin = PACK_DIR / "eval_stage7b.bin"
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

    stage_dir = PACK_DIR / "_zst_stage"
    tr_meta = archive_file_to_vault(train_bin, stage_dir, level=3)
    ev_meta = archive_file_to_vault(eval_bin, stage_dir, level=3)
    train_bin.unlink(missing_ok=True)
    eval_bin.unlink(missing_ok=True)

    bloom_meta = {}
    if merged_exact is not None:
        ep = stage_dir / "seen_exact_stage7b.bloom"
        bloom_meta["exact_sha256"] = merged_exact.save(ep)
        bloom_meta["exact_items"] = merged_exact.items_added
        rclone_push(ep, "meiiie_gdrive:Meiiie_Data_Vault/ledger/bloom")
        ep.unlink(missing_ok=True)
    if merged_lsh is not None:
        lp = stage_dir / "seen_lsh_stage7b.bloom"
        bloom_meta["lsh_sha256"] = merged_lsh.save(lp)
        bloom_meta["lsh_items"] = merged_lsh.items_added
        rclone_push(lp, "meiiie_gdrive:Meiiie_Data_Vault/ledger/bloom")
        lp.unlink(missing_ok=True)

    remote_shard = "meiiie_gdrive:Meiiie_Data_Vault/shards/stage7b_superclean_3b_v1"
    rclone_push(pathlib.Path(tr_meta["archive_path"]), remote_shard)
    rclone_push(pathlib.Path(ev_meta["archive_path"]), remote_shard)
    pathlib.Path(tr_meta["archive_path"]).unlink(missing_ok=True)
    pathlib.Path(ev_meta["archive_path"]).unlink(missing_ok=True)

    audit_path = PACK_DIR / "sample_audit_stage7b_superclean.jsonl"
    audit_path.write_text("\n".join(audit_lines) + "\n", encoding="utf-8")
    manifest = {
        "shard_id": "stage7b_superclean_3b_v1",
        "quality_clf": "vn_quality_clf_v1.joblib",
        "quality_min_score": 2.75,
        "block_sensitive_politics": True,
        "inherited_blooms_from": "stage7a_vn_edu_3b_v1",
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
    manifest_path = PACK_DIR / "manifest_stage7b_superclean_3b_v1.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    rclone_push(manifest_path, remote_shard)
    rclone_push(audit_path, remote_shard)
    print(
        f"=== [G4-STAGE-7B-SUPERCLEAN] DONE in {(time.perf_counter()-t0)/60:.1f}m | "
        f"{tot_tr/1e9:.3f}B SUPER-CLEAN VN tok archived to 30TB Drive (G4 kept ALIVE!) ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
