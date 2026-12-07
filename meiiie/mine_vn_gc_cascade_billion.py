"""Multi-Process NVMe-Prefetched Blackwell Turbo VN-GC-Cascade Miner for Meiiie-1B v4.

Zero HTTP 429 rate-limits & 80-95% Blackwell GPU saturation:
1. A dedicated **Prefetcher Thread** bulk-downloads whole `vie_Latn` Parquet shards from
   `HuggingFaceFW/finepdfs` (all 3 shards) and `HuggingFaceFW/fineweb-2` (30 shards) via
   authenticated `hf_hub_download` into local NVMe staging (`/tmp/vn_parquet_stage`),
   keeping at most `max_staged_files` on disk at a time and deleting each shard once drained.
2. **N independent OS CPU Worker Processes** (default 16 on uni5's 48-core Xeon; ZERO Python GIL)
   read Parquet row-groups directly off NVMe via `pyarrow.parquet`, clean Vietnamese text, and
   run CPU Tier-1 TF-IDF (`vn_quality_clf_v2_qwen4.joblib`), pushing pre-filtered batches into `out_q`.
3. Main Blackwell 96 GB GPU process runs length-sorted microbatch inference with BF16 compiled
   Tier-2 Neural Dual-Axis Classifier (`intfloat/multilingual-e5-small`, `SCI` + `LIT` in 0..5)
   and continuously uploads zstd-compressed shards asynchronously to 30 TB Google Drive:
     - `vn_1b_v4_causal_science_chunk_XXXX.jsonl.zst`  (sci >= sci_thresh)
     - `vn_1b_v4_literary_soul_chunk_XXXX.jsonl.zst`   (lit >= lit_thresh)
     - `vn_1b_v4_general_clean_chunk_XXXX.jsonl.zst`   (max(sci, lit) >= gen_thresh)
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
import zstandard as zstd

from meiiie.build_vn_quality_classifier_g4 import _upload_to_drive, load_vn_quality_scorer
from meiiie.stream_pack_vn_corpus import clean_vietnamese_document
from meiiie.train_vn_gc_cascade_tier2 import DualAxisEncoder


class ShardedZstWriter:
    """Streams JSONL rows into rolling zstd chunks and uploads completed chunks asynchronously to 30 TB Drive."""

    def __init__(
        self,
        out_dir: pathlib.Path,
        prefix: str,
        *,
        start_shard_idx: int = 0,
        max_docs_per_shard: int = 25000,
        drive_remote_dir: str = "",
        rclone_bin: str = "rclone",
        rclone_conf: str = "/root/.config/rclone/rclone.conf",
    ) -> None:
        self.out_dir = out_dir
        self.prefix = prefix
        self.max_docs_per_shard = max_docs_per_shard
        self.drive_remote_dir = drive_remote_dir
        self.rclone_bin = rclone_bin
        self.rclone_conf = rclone_conf
        self.shard_idx = start_shard_idx
        self.shard_docs = 0
        self.total_docs = 0
        self.total_chars = 0
        self._fp = None
        self._zst = None
        self._cur_path: pathlib.Path | None = None

    def _open_next(self) -> None:
        self.shard_idx += 1
        self.shard_docs = 0
        self._cur_path = self.out_dir / f"{self.prefix}_chunk_{self.shard_idx:04d}.jsonl.zst"
        self._fp = self._cur_path.open("wb")
        self._zst = zstd.ZstdCompressor(level=3).stream_writer(self._fp)

    def write(self, obj: dict[str, Any]) -> None:
        if self._zst is None:
            self._open_next()
        line = (json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8")
        self._zst.write(line)
        self.shard_docs += 1
        self.total_docs += 1
        self.total_chars += len(obj.get("text") or "")
        if self.shard_docs >= self.max_docs_per_shard:
            self.rotate(upload=True)

    def rotate(self, upload: bool = True) -> None:
        if self._zst is None:
            return
        self._zst.flush(zstd.FLUSH_FRAME)
        self._zst.close()
        self._fp.close()
        done_path = self._cur_path
        self._zst = None
        self._fp = None
        self._cur_path = None
        if upload and done_path is not None and self.drive_remote_dir:
            _upload_to_drive(done_path, self.drive_remote_dir, self.rclone_bin, self.rclone_conf, compress=False)

    def close(self) -> None:
        self.rotate(upload=True)


def _nvme_rowgroup_worker(
    rank: int,
    task_q: mp.Queue,
    out_q: mp.Queue,
    done_rg_q: mp.Queue,
    tier1_clf: str,
    tier1_min: float,
    worker_flush: int,
    stop_ev: Any,
) -> None:
    """Zero-GIL OS worker: reads local NVMe Parquet row-groups, cleans VN text, runs CPU Tier-1 TF-IDF."""
    import pyarrow.parquet as pq

    t1_scorer = load_vn_quality_scorer(tier1_clf) if tier1_clf and pathlib.Path(tier1_clf).exists() else None
    buf: list[tuple[str, str]] = []
    raw_batch = 0

    def _flush() -> None:
        nonlocal buf, raw_batch
        if not buf and raw_batch == 0:
            return
        if buf and t1_scorer is not None:
            sc, _ = t1_scorer([t[:1600] for _, t in buf])
            kept = [p for p, s in zip(buf, sc) if float(s) >= tier1_min]
        else:
            kept = buf
        buf = []
        rb = raw_batch
        raw_batch = 0
        out_q.put((rb, kept))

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
                table = pf.read_row_group(rg_idx, columns=["text"])
                texts = table.column("text").to_pylist()
                for raw_txt in texts:
                    if stop_ev.is_set():
                        break
                    raw_batch += 1
                    cleaned = clean_vietnamese_document(raw_txt or "")
                    if not cleaned or len(cleaned) < 400:
                        continue
                    buf.append((src_tag, cleaned))
                    if len(buf) >= worker_flush:
                        _flush()
            except Exception as exc:
                print(f"[vn-miner-w{rank}] row-group err {local_parquet}#{rg_idx}: {exc}", flush=True)
            finally:
                done_rg_q.put(local_parquet)
        _flush()
    finally:
        out_q.put(None)


def _build_parquet_manifest(skip_fpdf_shards: int, skip_fw2_shards: int) -> list[tuple[str, str, str]]:
    """Build interleaved list of (source_tag, repo_id, filename) prioritizing FinePDFs + FineWeb-2."""
    from huggingface_hub import HfApi

    api = HfApi()
    fpdf_files = sorted(
        f for f in api.list_repo_files("HuggingFaceFW/finepdfs", repo_type="dataset")
        if "vie_Latn/train/" in f and f.endswith(".parquet")
    )[skip_fpdf_shards:]
    fw2_files = sorted(
        f for f in api.list_repo_files("HuggingFaceFW/fineweb-2", repo_type="dataset")
        if "vie_Latn/train/" in f and f.endswith(".parquet")
    )[skip_fw2_shards:]

    # Interleave: all FinePDFs early (rich science/books/textbooks) interleaved with FineWeb-2
    manifest: list[tuple[str, str, str]] = []
    i_fp, i_fw = 0, 0
    while i_fp < len(fpdf_files) or i_fw < len(fw2_files):
        if i_fp < len(fpdf_files):
            manifest.append(("finepdfs", "HuggingFaceFW/finepdfs", fpdf_files[i_fp]))
            i_fp += 1
        for _ in range(3):
            if i_fw < len(fw2_files):
                manifest.append(("fineweb2", "HuggingFaceFW/fineweb-2", fw2_files[i_fw]))
                i_fw += 1
    return manifest


def run_miner(args: argparse.Namespace) -> None:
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

    # 1. Load Tier-2 Neural Dual-Axis Classifier (BF16 + optional torch.compile)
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

    manifest = _build_parquet_manifest(args.skip_fpdf_shards, args.skip_fw2_shards)
    print(
        f"[vn-miner-nvme] Loaded Tier-2 Neural ({backbone}, max_len={max_length}, compile={args.compile_model}) "
        f"| workers={args.num_producers} | batch_size={args.batch_size} | parquet_shards={len(manifest)}",
        flush=True,
    )

    # 2. Spawn N local NVMe row-group CPU worker processes (ZERO GIL, ZERO HTTP 429!)
    ctx = mp.get_context("spawn")
    task_q: mp.Queue = ctx.Queue(maxsize=max(64, args.num_producers * 8))
    out_q: mp.Queue = ctx.Queue(maxsize=max(32, args.num_producers * 4))
    done_rg_q: mp.Queue = ctx.Queue()
    stop_ev = ctx.Event()

    def _handle_sig(_signum, _frame):
        print("[vn-miner-nvme] Signal received, flushing shards cleanly...", flush=True)
        stop_ev.set()

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)

    workers: list[mp.Process] = []
    for r in range(args.num_producers):
        p = ctx.Process(
            target=_nvme_rowgroup_worker,
            args=(r, task_q, out_q, done_rg_q, args.tier1_clf, args.tier1_min, 256, stop_ev),
            daemon=True,
        )
        p.start()
        workers.append(p)

    # 3. Dedicated Bulk Parquet Prefetcher Thread (single bulk GET per shard, auto-deletes finished shards!)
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
                local_name = f"{src_tag}_{idx:03d}_{pathlib.Path(rel_file).name}"
                local_target = stage_dir / local_name
                t_dl = time.perf_counter()
                downloaded = None
                for attempt in range(5):
                    try:
                        cached = hf_hub_download(
                            repo_id=repo_id,
                            filename=rel_file,
                            repo_type="dataset",
                            local_dir=str(stage_dir / f"_dl_{idx:03d}"),
                        )
                        shutil.move(cached, local_target)
                        shutil.rmtree(stage_dir / f"_dl_{idx:03d}", ignore_errors=True)
                        downloaded = str(local_target)
                        break
                    except Exception as exc:
                        wait = min(30.0, 2.0 * (attempt + 1))
                        print(f"[vn-miner-prefetch] retry {attempt+1}/5 {repo_id}/{rel_file}: {exc} (wait {wait:.0f}s)", flush=True)
                        time.sleep(wait)
                if downloaded is None:
                    staged_sem.release()
                    continue
                pf = pq.ParquetFile(downloaded)
                n_rg = pf.num_row_groups
                sz_mb = pathlib.Path(downloaded).stat().st_size / 1e6
                print(
                    f"[vn-miner-prefetch] Ready {src_tag}/{pathlib.Path(rel_file).name} "
                    f"({sz_mb:.0f} MB, {n_rg} row_groups, {pf.metadata.num_rows:,} rows) in {time.perf_counter()-t_dl:.1f}s",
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

    cleaner_th = threading.Thread(target=_cleanup_loop, daemon=True)
    prefetch_th = threading.Thread(target=_prefetch_loop, daemon=True)
    cleaner_th.start()
    prefetch_th.start()

    # 4. Sharded writers + global exact dedup
    w_sci = ShardedZstWriter(
        out_dir, "vn_1b_v4_causal_science",
        start_shard_idx=args.start_shard_idx,
        max_docs_per_shard=args.docs_per_shard,
        drive_remote_dir=args.drive_remote_dir, rclone_bin=rclone_bin, rclone_conf=args.rclone_conf,
    )
    w_lit = ShardedZstWriter(
        out_dir, "vn_1b_v4_literary_soul",
        start_shard_idx=args.start_shard_idx,
        max_docs_per_shard=args.docs_per_shard,
        drive_remote_dir=args.drive_remote_dir, rclone_bin=rclone_bin, rclone_conf=args.rclone_conf,
    )
    w_gen = ShardedZstWriter(
        out_dir, "vn_1b_v4_general_clean",
        start_shard_idx=args.start_shard_idx,
        max_docs_per_shard=args.docs_per_shard,
        drive_remote_dir=args.drive_remote_dir, rclone_bin=rclone_bin, rclone_conf=args.rclone_conf,
    )

    seen_hashes: set[bytes] = set()
    stats = {
        "raw_seen": 0,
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
            if ps_f >= args.sci_thresh:
                w_sci.write({"source": src, "sci": ps_f, "lit": pl_f, "text": full_txt})
                stats["sci_kept"] += 1
                written_special = True
            if pl_f >= args.lit_thresh:
                w_lit.write({"source": src, "sci": ps_f, "lit": pl_f, "text": full_txt})
                stats["lit_kept"] += 1
                written_special = True
            if not written_special and max(ps_f, pl_f) >= args.gen_thresh:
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
            raw_inc, kept_list = item
            stats["raw_seen"] += raw_inc
            stats["t1_passed"] += len(kept_list)

            for src, txt in kept_list:
                h = hashlib.blake2b(txt[:1024].encode("utf-8", errors="ignore"), digest_size=8).digest()
                if h in seen_hashes:
                    stats["dup_skipped"] += 1
                    continue
                if len(seen_hashes) < 8_000_000:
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
                    f"[vn-miner-nvme] raw={stats['raw_seen']:,} | t2={stats['t2_scored']:,}/{args.max_t2_docs:,} "
                    f"({stats['t2_scored']/dt:.0f} t2/s, {stats['raw_seen']/dt:.0f} raw/s) | "
                    f"sci={stats['sci_kept']:,} (~{est_sci:.1f}M) | "
                    f"lit={stats['lit_kept']:,} (~{est_lit:.1f}M) | "
                    f"gen={stats['gen_kept']:,} (~{est_gen:.1f}M) | "
                    f"rate={tot_m / dt * 3600 / 1000:.2f}B tok/h | q={out_q.qsize()}",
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
        "num_producers": args.num_producers,
        "elapsed_sec": round(dt_tot, 1),
        "raw_docs_per_sec": round(stats["raw_seen"] / dt_tot, 1),
        "t2_docs_per_sec": round(stats["t2_scored"] / dt_tot, 1),
        "est_sci_m_tok": round(w_sci.total_chars / 4.2 / 1e6, 2),
        "est_lit_m_tok": round(w_lit.total_chars / 4.2 / 1e6, 2),
        "est_gen_m_tok": round(w_gen.total_chars / 4.2 / 1e6, 2),
    }
    rep = out_dir / "vn_gc_cascade_mine_report_nvme.json"
    rep.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[vn-miner-nvme] COMPLETE: {json.dumps(summary)}", flush=True)
    if args.drive_remote_dir:
        _upload_to_drive(rep, args.drive_remote_dir, rclone_bin, args.rclone_conf, compress=False)


def main() -> None:
    p = argparse.ArgumentParser(description="NVMe-Prefetched 16-Process Blackwell Turbo VN-GC-Cascade Miner")
    p.add_argument("--tier2-ckpt", default="/content/meiiie_lab/vn_gc_cascade_tier2/vn_gc_cascade_tier2_best.pt")
    p.add_argument("--tier1-clf", default="/content/meiiie_lab/vn_quality_clf_v2_qwen4.joblib")
    p.add_argument("--tier1-min", type=float, default=1.4)
    p.add_argument("--output-dir", default="/content/meiiie_lab/meiiie_1b_v4_gold")
    p.add_argument("--stage-dir", default="/tmp/vn_parquet_stage")
    p.add_argument("--max-staged-files", type=int, default=3)
    p.add_argument("--num-producers", type=int, default=16)
    p.add_argument("--skip-fpdf-shards", type=int, default=0)
    p.add_argument("--skip-fw2-shards", type=int, default=1)
    p.add_argument("--start-shard-idx", type=int, default=2)
    p.add_argument("--max-t2-docs", type=int, default=8000000)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--docs-per-shard", type=int, default=25000)
    p.add_argument("--sci-thresh", type=float, default=3.2)
    p.add_argument("--lit-thresh", type=float, default=3.2)
    p.add_argument("--gen-thresh", type=float, default=2.6)
    p.add_argument("--compile-model", action="store_true")
    p.add_argument("--drive-remote-dir", default="meiiie_gdrive:Meiiie_Data_Vault/meiiie_1b_v4_gold")
    p.add_argument("--rclone-conf", default="/root/.config/rclone/rclone.conf")
    run_miner(p.parse_args())


if __name__ == "__main__":
    main()
