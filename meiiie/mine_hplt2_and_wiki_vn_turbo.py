"""NVMe 16-Worker Inline-Refined VN-GC-Cascade Miner for Vietnamese Wikipedia + HPLT 2.0 Cleaned.

Designed for `Meiiie-1B v4` Stage 2 (Chinchilla 15B-20B pure Vietnamese vault):
1. Mines 100% of `wikimedia/wikipedia` (`20231101.vi`, 4 Parquet shards) FIRST for dense factual &
   encyclopedic Vietnamese knowledge, then bulk-prefetches `HPLT/HPLT2.0_cleaned` (`vie_Latn`, 1,136
   Parquet shards crawled independently from FineWeb-2).
2. Runs our hardened deterministic `refine_gold_document()` **INLINE inside the 16 zero-GIL CPU
   workers** BEFORE GPU Tier-2 scoring — eliminating 100% of broken TCVN3 accents, dot-censored
   obfuscations (`kh.ông`), partisan political polemics, hard NSFW, SEO, convert slang, and AI slop
   while wasting ZERO Blackwell GPU FLOPs on dirty documents!
3. Scores surviving clean documents with compiled BF16 `Tier-2 Neural` (`multilingual-e5-small`)
   and uploads spotless refined `.jsonl.zst` shards straight to 30 TB Google Drive.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import pathlib
import queue
import shutil
import signal
import threading
import time
from typing import Any

import torch

from meiiie.build_vn_quality_classifier_g4 import _upload_to_drive, load_vn_quality_scorer
from meiiie.mine_vn_gc_cascade_billion import ShardedZstWriter
from meiiie.refine_vn_1b_v4_gold import refine_gold_document
from meiiie.stream_pack_vn_corpus import clean_vietnamese_document
from meiiie.train_vn_gc_cascade_tier2 import DualAxisEncoder


def _inline_refined_worker(
    rank: int,
    task_q: mp.Queue,
    out_q: mp.Queue,
    done_rg_q: mp.Queue,
    tier1_clf: str,
    tier1_min: float,
    worker_flush: int,
    stop_ev: Any,
) -> None:
    """Zero-GIL OS worker: reads NVMe Parquet row-group -> clean -> INLINE refine -> Tier-1 TF-IDF."""
    import pyarrow.parquet as pq

    t1_scorer = load_vn_quality_scorer(tier1_clf) if tier1_clf and pathlib.Path(tier1_clf).exists() else None
    buf: list[tuple[str, str]] = []
    raw_batch = 0
    ref_dropped = 0

    def _flush() -> None:
        nonlocal buf, raw_batch, ref_dropped
        if not buf and raw_batch == 0:
            return
        if buf and t1_scorer is not None:
            # Always keep Wikipedia articles past Tier-1; score HPLT with Tier-1 TF-IDF
            wiki_items = [p for p in buf if p[0] == "wiki_vi"]
            other_items = [p for p in buf if p[0] != "wiki_vi"]
            kept = list(wiki_items)
            if other_items:
                sc, _ = t1_scorer([t[:1600] for _, t in other_items])
                kept.extend([p for p, s in zip(other_items, sc) if float(s) >= tier1_min])
        else:
            kept = buf
        buf = []
        rb, rd = raw_batch, ref_dropped
        raw_batch = 0
        ref_dropped = 0
        out_q.put((rb, rd, kept))

    try:
        while not stop_ev.is_set():
            try:
                task = task_q.get(timeout=2.0)
            except queue.Empty:
                continue
            if task is None:
                break
            src_tag, local_parquet, rg_idx = task
            try:
                pf = pq.ParquetFile(local_parquet)
                col_names = pf.schema_arrow.names
                text_col = "text" if "text" in col_names else col_names[0]
                cols = [text_col]
                has_title = src_tag == "wiki_vi" and "title" in col_names
                if has_title:
                    cols.append("title")
                table = pf.read_row_group(rg_idx, columns=cols)
                texts = table.column(text_col).to_pylist()
                titles = table.column("title").to_pylist() if has_title else [None] * len(texts)
                for raw_txt, title in zip(texts, titles):
                    if stop_ev.is_set():
                        break
                    raw_batch += 1
                    txt_in = f"{title}\n\n{raw_txt}" if (title and raw_txt) else (raw_txt or "")
                    cleaned = clean_vietnamese_document(txt_in)
                    if not cleaned or len(cleaned) < 400:
                        continue
                    dec = refine_gold_document(cleaned, min_chars=400)
                    if not dec.keep:
                        ref_dropped += 1
                        continue
                    buf.append((src_tag, dec.cleaned_text))
                    if len(buf) >= worker_flush:
                        _flush()
            except Exception as exc:
                print(f"[hplt-miner-w{rank}] row-group err {local_parquet}#{rg_idx}: {exc}", flush=True)
            finally:
                done_rg_q.put(local_parquet)
        _flush()
    finally:
        out_q.put(None)


def _build_manifest(include_wiki: bool, skip_hplt_shards: int, max_hplt_shards: int) -> list[tuple[str, str, str]]:
    from huggingface_hub import HfApi

    api = HfApi()
    manifest: list[tuple[str, str, str]] = []
    if include_wiki:
        wiki_files = sorted(
            f for f in api.list_repo_files("wikimedia/wikipedia", repo_type="dataset")
            if "20231101.vi/" in f and f.endswith(".parquet")
        )
        for wf in wiki_files:
            manifest.append(("wiki_vi", "wikimedia/wikipedia", wf))

    hplt_files = sorted(
        f for f in api.list_repo_files("HPLT/HPLT2.0_cleaned", repo_type="dataset")
        if "vie_Latn" in f and f.endswith(".parquet")
    )[skip_hplt_shards : skip_hplt_shards + max_hplt_shards]
    for hf in hplt_files:
        manifest.append(("hplt2_vi", "HPLT/HPLT2.0_cleaned", hf))
    return manifest


def run_hplt_miner(args: argparse.Namespace) -> None:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer

    os.environ["TOKENIZERS_PARALLELISM"] = "true"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out_dir = pathlib.Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stage_dir = pathlib.Path(args.stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)
    rclone_bin = shutil.which("rclone") or "rclone"

    ckpt = torch.load(args.tier2_ckpt, map_location="cpu", weights_only=False)
    backbone = ckpt["backbone"]
    max_length = int(ckpt.get("max_length", 384))
    tok_dir = pathlib.Path(args.tier2_ckpt).parent / "tokenizer"
    tok = AutoTokenizer.from_pretrained(str(tok_dir) if tok_dir.exists() else backbone)
    model = DualAxisEncoder(backbone, dropout=0.0)
    model.load_state_dict(ckpt["state_dict"])
    model = model.to(device, dtype=torch.bfloat16).eval()
    if args.compile_model:
        model = torch.compile(model)

    manifest = _build_manifest(args.include_wiki, args.skip_hplt_shards, args.max_hplt_shards)
    print(
        f"[hplt-miner] Loaded Tier-2 Neural ({backbone}, compile={args.compile_model}) "
        f"| workers={args.num_producers} | batch={args.batch_size} | shards={len(manifest)} (INLINE REFINER ON!)",
        flush=True,
    )

    ctx = mp.get_context("spawn")
    task_q: mp.Queue = ctx.Queue(maxsize=max(64, args.num_producers * 8))
    out_q: mp.Queue = ctx.Queue(maxsize=max(32, args.num_producers * 4))
    done_rg_q: mp.Queue = ctx.Queue()
    stop_ev = ctx.Event()

    def _handle_sig(_signum, _frame):
        print("[hplt-miner] Signal received, flushing shards cleanly...", flush=True)
        stop_ev.set()

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)

    workers: list[mp.Process] = []
    for r in range(args.num_producers):
        p = ctx.Process(
            target=_inline_refined_worker,
            args=(r, task_q, out_q, done_rg_q, args.tier1_clf, args.tier1_min, 256, stop_ev),
            daemon=True,
        )
        p.start()
        workers.append(p)

    remaining_rgs: dict[str, int] = {}
    rg_lock = threading.Lock()
    staged_sem = threading.Semaphore(args.max_staged_files)

    def _cleanup_loop() -> None:
        while not stop_ev.is_set() or bool(remaining_rgs):
            try:
                done_path = done_rg_q.get(timeout=1.0)
            except queue.Empty:
                if stop_ev.is_set():
                    break
                continue
            with rg_lock:
                if done_path in remaining_rgs:
                    remaining_rgs[done_path] -= 1
                    if remaining_rgs[done_path] <= 0:
                        del remaining_rgs[done_path]
                        try:
                            pathlib.Path(done_path).unlink(missing_ok=True)
                        except OSError:
                            pass
                        staged_sem.release()

    def _prefetch_loop() -> None:
        try:
            for idx, (src_tag, repo_id, rel_file) in enumerate(manifest):
                if stop_ev.is_set():
                    break
                while not staged_sem.acquire(timeout=1.0):
                    if stop_ev.is_set():
                        return
                local_name = f"{src_tag}_{idx:04d}_{pathlib.Path(rel_file).name}"
                local_target = stage_dir / local_name
                t_dl = time.perf_counter()
                downloaded = None
                for attempt in range(5):
                    try:
                        cached = hf_hub_download(
                            repo_id=repo_id,
                            filename=rel_file,
                            repo_type="dataset",
                            local_dir=str(stage_dir / f"_dl_{idx:04d}"),
                        )
                        shutil.move(cached, local_target)
                        shutil.rmtree(stage_dir / f"_dl_{idx:04d}", ignore_errors=True)
                        downloaded = str(local_target)
                        break
                    except Exception as exc:
                        time.sleep(min(30.0, 2.0 * (attempt + 1)))
                        if attempt == 4:
                            print(f"[hplt-prefetch] skip {repo_id}/{rel_file}: {exc}", flush=True)
                if downloaded is None:
                    staged_sem.release()
                    continue
                pf = pq.ParquetFile(downloaded)
                n_rg = pf.num_row_groups
                sz_mb = pathlib.Path(downloaded).stat().st_size / 1e6
                print(
                    f"[hplt-prefetch] Ready {src_tag}/{pathlib.Path(rel_file).name} "
                    f"({sz_mb:.0f} MB, {n_rg} rgs, {pf.metadata.num_rows:,} rows) in {time.perf_counter()-t_dl:.1f}s",
                    flush=True,
                )
                with rg_lock:
                    remaining_rgs[downloaded] = n_rg
                for rg in range(n_rg):
                    while not stop_ev.is_set():
                        try:
                            task_q.put((src_tag, downloaded, rg), timeout=1.0)
                            break
                        except queue.Full:
                            continue
        finally:
            for _ in range(args.num_producers):
                try:
                    task_q.put(None, timeout=2.0)
                except Exception:
                    pass

    threading.Thread(target=_cleanup_loop, daemon=True).start()
    threading.Thread(target=_prefetch_loop, daemon=True).start()

    w_sci = ShardedZstWriter(
        out_dir, "hplt2_wiki_causal_science_refined",
        start_shard_idx=args.start_shard_idx, max_docs_per_shard=args.docs_per_shard,
        drive_remote_dir=args.drive_remote_dir, rclone_bin=rclone_bin, rclone_conf=args.rclone_conf,
    )
    w_lit = ShardedZstWriter(
        out_dir, "hplt2_wiki_literary_soul_refined",
        start_shard_idx=args.start_shard_idx, max_docs_per_shard=args.docs_per_shard,
        drive_remote_dir=args.drive_remote_dir, rclone_bin=rclone_bin, rclone_conf=args.rclone_conf,
    )
    w_gen = ShardedZstWriter(
        out_dir, "hplt2_wiki_general_clean_refined",
        start_shard_idx=args.start_shard_idx, max_docs_per_shard=args.docs_per_shard,
        drive_remote_dir=args.drive_remote_dir, rclone_bin=rclone_bin, rclone_conf=args.rclone_conf,
    )

    seen_hashes: set[bytes] = set()
    stats = {
        "raw_seen": 0,
        "refiner_dropped": 0,
        "t1_passed": 0,
        "t2_scored": 0,
        "dup_skipped": 0,
        "sci_kept": 0,
        "lit_kept": 0,
        "gen_kept": 0,
    }
    pending: list[tuple[str, str]] = []
    active_workers = args.num_producers
    t0 = time.perf_counter()
    last_log = t0

    def _score_and_write(batch: list[tuple[str, str]]) -> None:
        texts = [t[:1400] for _, t in batch]
        enc = tok(texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
        enc = {k: v.to(device, non_blocking=True) for k, v in enc.items()}
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            preds = model(enc["input_ids"], enc["attention_mask"]).float().clamp(0.0, 5.0).cpu().numpy()

        stats["t2_scored"] += len(batch)
        for (src, full_txt), (ps, pl) in zip(batch, preds):
            ps_f = round(float(ps), 3)
            pl_f = round(float(pl), 3)
            written_special = False
            if ps_f >= args.sci_thresh or (src == "wiki_vi" and ps_f >= 2.7):
                w_sci.write({"source": src, "sci": ps_f, "lit": pl_f, "text": full_txt})
                stats["sci_kept"] += 1
                written_special = True
            if pl_f >= args.lit_thresh:
                w_lit.write({"source": src, "sci": ps_f, "lit": pl_f, "text": full_txt})
                stats["lit_kept"] += 1
                written_special = True
            if not written_special and (max(ps_f, pl_f) >= args.gen_thresh or src == "wiki_vi"):
                w_gen.write({"source": src, "sci": ps_f, "lit": pl_f, "text": full_txt})
                stats["gen_kept"] += 1

    try:
        while active_workers > 0 and stats["t2_scored"] < args.max_t2_docs and not stop_ev.is_set():
            try:
                item = out_q.get(timeout=5.0)
            except queue.Empty:
                continue
            if item is None:
                active_workers -= 1
                continue
            raw_inc, ref_inc, kept_list = item
            stats["raw_seen"] += raw_inc
            stats["refiner_dropped"] += ref_inc
            stats["t1_passed"] += len(kept_list)

            for src, txt in kept_list:
                h = hashlib.blake2b(txt[:1024].encode("utf-8", errors="ignore"), digest_size=12).digest()
                if h in seen_hashes:
                    stats["dup_skipped"] += 1
                    continue
                if len(seen_hashes) < 12_000_000:
                    seen_hashes.add(h)
                pending.append((src, txt))

            if len(pending) >= args.batch_size * 2:
                pending.sort(key=lambda x: len(x[1][:1400]))
            while len(pending) >= args.batch_size and stats["t2_scored"] < args.max_t2_docs:
                batch = pending[: args.batch_size]
                pending = pending[args.batch_size :]
                _score_and_write(batch)

            now = time.perf_counter()
            if now - last_log >= 20.0:
                last_log = now
                dt = max(now - t0, 1.0)
                est_sci = w_sci.total_chars / 4.2 / 1e6
                est_lit = w_lit.total_chars / 4.2 / 1e6
                est_gen = w_gen.total_chars / 4.2 / 1e6
                tot_m = est_sci + est_lit + est_gen
                print(
                    f"[hplt-miner] raw={stats['raw_seen']:,} | ref_drop={stats['refiner_dropped']:,} | "
                    f"t2={stats['t2_scored']:,}/{args.max_t2_docs:,} ({stats['t2_scored']/dt:.0f} t2/s, {stats['raw_seen']/dt:.0f} raw/s) | "
                    f"sci={stats['sci_kept']:,} (~{est_sci:.1f}M) | lit={stats['lit_kept']:,} (~{est_lit:.1f}M) | "
                    f"gen={stats['gen_kept']:,} (~{est_gen:.1f}M) | rate={tot_m/dt*3600/1000:.2f}B tok/h | q={out_q.qsize()}",
                    flush=True,
                )
        if pending and stats["t2_scored"] < args.max_t2_docs:
            _score_and_write(pending)
    finally:
        stop_ev.set()
        w_sci.close()
        w_lit.close()
        w_gen.close()
        for p in workers:
            p.join(timeout=5)
            if p.is_alive():
                p.terminate()
        shutil.rmtree(stage_dir, ignore_errors=True)

    dt_tot = max(time.perf_counter() - t0, 1.0)
    summary = {
        **stats,
        "elapsed_sec": round(dt_tot, 1),
        "raw_docs_per_sec": round(stats["raw_seen"] / dt_tot, 1),
        "t2_docs_per_sec": round(stats["t2_scored"] / dt_tot, 1),
        "est_sci_m_tok": round(w_sci.total_chars / 4.2 / 1e6, 2),
        "est_lit_m_tok": round(w_lit.total_chars / 4.2 / 1e6, 2),
        "est_gen_m_tok": round(w_gen.total_chars / 4.2 / 1e6, 2),
    }
    rep = out_dir / args.report_name
    rep.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[hplt-miner] COMPLETE: {json.dumps(summary)}", flush=True)
    if args.drive_remote_dir:
        _upload_to_drive(rep, args.drive_remote_dir, rclone_bin, args.rclone_conf, compress=False)


def main() -> None:
    p = argparse.ArgumentParser(description="NVMe 16-Worker Inline-Refined Wikipedia VI + HPLT 2.0 Miner")
    p.add_argument("--tier2-ckpt", default="/content/meiiie_lab/vn_gc_cascade_tier2/vn_gc_cascade_tier2_best.pt")
    p.add_argument("--tier1-clf", default="/content/meiiie_lab/vn_quality_clf_v2_qwen4.joblib")
    p.add_argument("--tier1-min", type=float, default=1.4)
    p.add_argument("--output-dir", default="/content/meiiie_lab/hplt2_wiki_gold_refined")
    p.add_argument("--stage-dir", default="/tmp/hplt2_parquet_stage")
    p.add_argument("--max-staged-files", type=int, default=6)
    p.add_argument("--num-producers", type=int, default=16)
    p.add_argument("--include-wiki", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--report-name", default="hplt2_wiki_mine_report.json")
    p.add_argument("--skip-hplt-shards", type=int, default=0)
    p.add_argument("--max-hplt-shards", type=int, default=120)
    p.add_argument("--start-shard-idx", type=int, default=0)
    p.add_argument("--max-t2-docs", type=int, default=10000000)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--docs-per-shard", type=int, default=25000)
    p.add_argument("--sci-thresh", type=float, default=3.2)
    p.add_argument("--lit-thresh", type=float, default=3.2)
    p.add_argument("--gen-thresh", type=float, default=2.6)
    p.add_argument("--compile-model", action="store_true")
    p.add_argument("--drive-remote-dir", default="meiiie_gdrive:Meiiie_Data_Vault/meiiie_1b_v4_hplt2_wiki_refined")
    p.add_argument("--rclone-conf", default="/root/.config/rclone/rclone.conf")
    run_hplt_miner(p.parse_args())


if __name__ == "__main__":
    main()
