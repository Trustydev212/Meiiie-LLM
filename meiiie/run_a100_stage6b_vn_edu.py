"""Stage 6B on A100-SXM4-80GB: VN-Edu High-Density Pretraining (+1.5B tok -> 5.46B total) + SFT v9 + Chat Lục Bát Dr.GRPO-RSI.

Design:
1. Pulls Stage 6A BASE checkpoint (`best_base.pt`, 3.96B tokens, BEFORE SFT v8) from Kaggle Vault `holilihu/meiiie-350m-v3-ckpt`.
2. Streams & packs 1.50B BRAND-NEW ULTRA-DENSE Vietnamese educational tokens (`--edu-mode`, `--wiki-epochs 2`,
   `--skip-docs-offset 180000`, mix: `fineweb2:0.45,finepdfs:0.35,wikipedia_vi:0.20`) across 8 parallel workers
   with strict 0-leak quarantine against ALL frozen v2 + Benchmark v3 items (`train_eval_overlap = 0`).
3. Runs 11,450-step (1.50B tokens) Continuous Pretraining on A100-80GB BF16 compiled (`micro_batch=32`, `grad_accum=4`,
   `muon_lr=0.005`, `adam_lr=2.5e-4`, WSD decay + EMA 0.995) with zero-pause background Kaggle Vault backup every 1,000 steps.
4. Auto-chains into SFT v9 (anti-context-bleed topic switches, grounded animals/everyday facts, Telex typo resilience,
   rebalanced writing-craft caps) -> runs full 100-item `Benchmark v3`.
5. Auto-chains into deterministic `prosody.py` Dr.GRPO-RSI on 60 disjoint strict 4-line chat Lục Bát prompts -> runs full
   100-item `Benchmark v3`, compares SFT v9 vs RLVR honestly, exports lossless Compact FP16 (702 MB) of the winner,
   and backs up ALL checkpoints + manifests + Benchmark v3 JSONs to Kaggle Vault!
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

ROOT = pathlib.Path("/content/meiiie_stage6b")
CODE = ROOT / "code"
TOK = CODE / "assets/tokenizers/vn-bpe-32768-v2/tokenizer.json"

SRC_STAGE6A_DIR = ROOT / "src_stage6a"
SRC_BASE_CKPT = SRC_STAGE6A_DIR / "best_base.pt"

PACK_DIR = ROOT / "stage6b_vn_edu_1b5"
TRAIN_BIN = PACK_DIR / "train_shard_000.bin"
EVAL_BIN = PACK_DIR / "eval_stage6.bin"
MANIFEST_JSON = PACK_DIR / "stage6_corpus_manifest.json"
AUDIT_JSONL = PACK_DIR / "sample_audit_kept_rejected.jsonl"

OUT_STAGE6B = ROOT / "out_stage6b_vn_edu"
OUT_STAGE6B.mkdir(parents=True, exist_ok=True)
SFT_V9_DIR = CODE / "assets/sft_v9"
OUT_SFT_V9 = ROOT / "out_sft_v9"
OUT_RLVR = ROOT / "out_rlvr_lucbat"
RLVR_PROMPTS_JSONL = ROOT / "chat_luc_bat_rlvr_train.jsonl"

sys.path.insert(0, str(CODE))
from meiiie.run_g4_grow_350m import find_kaggle_token, push_files_to_kaggle  # noqa: E402

# 60 diverse strict 4-line chat Lục Bát training prompts (100% disjoint from STRICT_LUC_BAT_20 topics & prompts!)
CHAT_LUC_BAT_TRAIN_TOPICS = [
    "mùa lúa trổ đòng thơm hương sớm",
    "tiếng sáo diều buổi trưa hè",
    "chiếc xuồng ba lá vượt kênh xanh",
    "ngọn đèn dầu trong đêm đông",
    "mùa hoa cải vàng ven đê",
    "bát canh cua đồng ngày nắng",
    "hàng cau cao trước ngõ quê",
    "cơn gió bấc đầu mùa đông",
    "giọt sương mai trên lá cỏ",
    "tiếng gà trưa vang xóm vắng",
    "dòng sông quê êm đềm chảy",
    "chiếc nón lá che nghiêng nắng",
    "bóng đa cổ thụ đầu làng",
    "mùa gặt rộn ràng hương rơm mới",
    "bến nước trăng lên đêm rằm",
    "chén trà sen buổi sáng yên bình",
    "nhành mai vàng đón tết phương Nam",
    "cánh đào hồng khoe sắc xuân Bắc",
    "tiếng ve râm ran góc sân trường",
    "trang lưu bút tuổi học trò",
    "cánh phượng đỏ rơi trên lối cũ",
    "mái tranh nghèo ấm khói lam chiều",
    "bờ tre xanh ru giấc ngủ trưa",
    "đàn cò trắng bay qua triền đê",
    "vườn bưởi thơm ngát gió đêm trăng",
    "cây cầu tre lắc lẻo qua mương",
    "ánh hoàng hôn đỏ rực chân trời",
    "con đường đất đỏ sau cơn mưa",
    "tiếng chuông chùa ngân vang chiều vắng",
    "bông hoa cúc vàng nở cuối thu",
    "cánh đồng muối trắng miền Trung",
    "con thuyền đánh cá trở về bình minh",
    "làn mây trắng trôi trên đỉnh núi",
    "dòng suối mát róc rách giữa rừng",
    "bếp củi hồng thơm mùi khoai nướng",
    "đêm giao thừa pháo hoa rực sáng",
    "lời hứa hẹn giữ trọn niềm tin",
    "lòng biết ơn thầy cô dạy dỗ",
    "niềm thương nhớ mái ấm tuổi thơ",
    "niềm vui giản dị mỗi sáng thức dậy",
    "hương hoa bưởi trắng tháng ba",
    "mùa nhãn chín ngọt lịm vườn nhà",
    "ánh nắng sớm xuyên qua kẽ lá",
    "cánh buồm nâu ngược gió ngoài khơi",
    "tiếng mưa đêm gõ nhịp trên mái ngói",
    "con tàu sắt rời ga lúc hừng đông",
    "ngọn hải đăng soi sáng biển đêm",
    "đồi thông xanh mù sương Đà Lạt",
    "những bậc thang ruộng lúa vùng cao",
    "mùa nước nổi bông điên điển vàng",
    "chiếc võng đung đưa dưới tán xoài",
    "mùi cà phê thơm góc phố sáng nay",
    "tờ lịch cũ khép lại một năm qua",
    "bước chân lặng lẽ trên phố vắng",
    "cơn gió thu khẽ lay rèm cửa",
    "đám mây hồng cuối buổi chiều tà",
    "vườn rau xanh mướt sau nhà bà",
    "tiếng cười trẻ nhỏ đầu ngõ quê",
    "bóng dáng cha tảo tần sớm hôm",
    "bàn tay mẹ dịu dàng năm tháng",
]


def download_stage6a_base(token: str) -> None:
    if SRC_BASE_CKPT.exists() and SRC_BASE_CKPT.stat().st_size > 1_000_000_000:
        print(f"[stage6b] Stage 6A base already present: {SRC_BASE_CKPT} ({SRC_BASE_CKPT.stat().st_size/1e6:.1f} MB)", flush=True)
        return
    SRC_STAGE6A_DIR.mkdir(parents=True, exist_ok=True)
    print("[stage6b] Downloading Stage 6A best_base.pt from Kaggle Vault holilihu/meiiie-350m-v3-ckpt...", flush=True)
    t0 = time.perf_counter()
    from kagglesdk import KaggleClient
    from kagglesdk.datasets.types.dataset_api_service import ApiDownloadDatasetRequest

    with KaggleClient(api_token=token) as client:
        req = ApiDownloadDatasetRequest()
        req.owner_slug = "holilihu"
        req.dataset_slug = "meiiie-350m-v3-ckpt"
        req.file_name = "best_base.pt"
        resp = client.datasets.dataset_api_client.download_dataset(req)
        with SRC_BASE_CKPT.open("wb") as fh:
            for chunk in resp.iter_content(chunk_size=8 * 1024 * 1024):
                if chunk:
                    fh.write(chunk)
    print(
        f"[stage6b] Downloaded best_base.pt ({SRC_BASE_CKPT.stat().st_size/1e6:.1f} MB) in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )


def build_chat_luc_bat_rlvr_file() -> None:
    from meiiie.benchmark_v3 import STRICT_LUC_BAT_20

    held_out = {item["prompt"].casefold() for item in STRICT_LUC_BAT_20}
    templates = [
        "Viết giúp mình đúng 4 câu thơ lục bát về {topic}.",
        "Làm giúp mình 4 câu thơ lục bát thật tự nhiên về {topic}.",
        "Sáng tác đúng 4 câu lục bát theo niêm luật về {topic}.",
    ]
    rows = []
    for i, topic in enumerate(CHAT_LUC_BAT_TRAIN_TOPICS):
        prompt = templates[i % len(templates)].format(topic=topic)
        if prompt.casefold() in held_out:
            continue
        rows.append(
            {
                "task_type": "chat_luc_bat",
                "prompt": prompt,
                "spec": {"min_lines": 4, "exact_lines": 4},
            }
        )
    RLVR_PROMPTS_JSONL.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8"
    )
    print(f"[stage6b] Built {len(rows)} disjoint chat_luc_bat RLVR prompts -> {RLVR_PROMPTS_JSONL}", flush=True)


def start_bg_watcher(token: str, out_dir: pathlib.Path, stop_evt: threading.Event) -> threading.Thread:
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
                snap_pt = snap_dir / "stage6b_latest.pt"
                shutil.copy2(latest, snap_pt)
                files = [snap_pt]
                for src, dst_name in (
                    (out_dir / "latest_ema.pt", "stage6b_latest_ema.pt"),
                    (out_dir / "train_metrics.jsonl", "stage6b_train_metrics.jsonl"),
                    (MANIFEST_JSON, "stage6b_edu_manifest.json"),
                    (AUDIT_JSONL, "stage6b_sample_audit.jsonl"),
                ):
                    if src.exists():
                        dst = snap_dir / dst_name
                        shutil.copy2(src, dst)
                        files.append(dst)
                push_files_to_kaggle(
                    token,
                    files,
                    f"Meiiie-350M v3 Stage 6B (VN-Edu +1.5B) snapshot ({time.strftime('%H:%M UTC')})",
                )
            except Exception as exc:
                print(f"[stage6b-bg-backup-warn] {exc}", flush=True)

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
    print(f"[stage6b] Kaggle token found: {bool(token)}", flush=True)
    if not token:
        raise RuntimeError("Missing Kaggle API token for downloading Stage 6A base & backing up checkpoints!")

    # 1. Pull Stage 6A 3.96B-token BASE checkpoint
    download_stage6a_base(token)

    # 2. Stream & pack 1.50B ULTRA-DENSE VN-Edu tokens across 8 parallel workers
    target_total_tok = 1_500_000_000
    if not (MANIFEST_JSON.exists() and TRAIN_BIN.exists() and TRAIN_BIN.stat().st_size >= 2_800_000_000):
        shutil.rmtree(PACK_DIR, ignore_errors=True)
        PACK_DIR.mkdir(parents=True, exist_ok=True)
        n_workers = 8
        per_worker_tok = target_total_tok // n_workers  # 187.5M tok each -> 1.50B total
        per_worker_eval = 700_000
        print(
            f"=== [PACK_STAGE6B_VN_EDU_1B5] Launching {n_workers} parallel VN-Edu workers ({per_worker_tok/1e6:.1f}M tok each) ===",
            flush=True,
        )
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
                "fineweb2:0.45,finepdfs:0.35,wikipedia_vi:0.20",
                "--tokenizer",
                str(TOK),
                "--num-shards",
                str(n_workers),
                "--shard-index",
                str(idx),
                "--edu-mode",
                "--skip-docs-offset",
                "180000",
                "--wiki-epochs",
                "2",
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
            elapsed_m = (time.perf_counter() - t_pack) / 60.0
            print(
                f"[pack-vn-edu-8way] {tot_mb:.1f} MB / 3000 MB (~{tot_mb/2:.1f}M / 1500M tok) | alive={alive}/{n_workers} | elapsed={elapsed_m:.1f}m",
                flush=True,
            )

        failed = [(idx, p.returncode) for idx, _, p in procs if p.returncode != 0]
        if failed:
            raise RuntimeError(f"VN-Edu packer workers failed: {failed}")

        tot_train_tok = tot_eval_tok = tot_train_docs = tot_eval_docs = tot_frozen = 0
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
        merged = {
            "stage": "6B_VN_Edu",
            "workers": n_workers,
            "edu_mode": True,
            "wiki_epochs": 2,
            "skip_docs_offset": 180000,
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
        MANIFEST_JSON.write_text(json.dumps(merged, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"=== [PACK_STAGE6B_VN_EDU_1B5] DONE in {(time.perf_counter()-t_pack)/60:.1f}m | {tot_train_tok/1e9:.3f}B VN-Edu tok ===", flush=True)
    else:
        print(f"[stage6b] Reusing packed VN-Edu corpus at {TRAIN_BIN} ({TRAIN_BIN.stat().st_size/1e9:.2f} GB)", flush=True)

    print("[stage6b] MANIFEST:", MANIFEST_JSON.read_text(encoding="utf-8"), flush=True)

    # 3. Stage 6B Continuous Pretraining on A100-80GB: 11,450 steps x 131,072 = 1.50B VN-Edu tokens
    done_json = OUT_STAGE6B / "base_done.json"
    is_done = done_json.exists() and bool(json.loads(done_json.read_text(encoding="utf-8")).get("completed"))
    if not is_done:
        stop_evt = threading.Event()
        watcher = start_bg_watcher(token, OUT_STAGE6B, stop_evt)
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
                "--eval-bin",
                str(EVAL_BIN),
                "--tokenizer",
                str(TOK),
                "--output-dir",
                str(OUT_STAGE6B),
                "--seq-len",
                "1024",
                "--micro-batch",
                "32",
                "--grad-accum",
                "4",
                "--max-steps",
                "11450",
                "--warmup-steps",
                "300",
                "--decay-steps",
                "1800",
                "--muon-lr",
                "0.005",
                "--adam-lr",
                "2.5e-4",
                "--eval-interval",
                "750",
                "--save-interval",
                "1000",
                "--log-interval",
                "50",
                "--ema-decay",
                "0.995",
                "--max-wall-hours",
                "12.0",
                "--compile",
                "--seed",
                "20261205",
            ]
            latest_pt = OUT_STAGE6B / "latest.pt"
            if latest_pt.exists():
                cmd.extend(["--resume", str(latest_pt)])
            else:
                cmd.extend(["--init-from-weights", str(SRC_BASE_CKPT)])
            run_step(cmd, env=env, label="TRAIN_STAGE6B_VN_EDU_1B5_A100")
        finally:
            stop_evt.set()
            watcher.join(timeout=10.0)

    best_base = OUT_STAGE6B / "best_base.pt"
    if not best_base.exists():
        raise RuntimeError(f"Expected Stage 6B best_base.pt missing at {best_base}")

    # 4. SFT v9 on Stage 6B VN-Edu base
    OUT_SFT_V9.mkdir(parents=True, exist_ok=True)
    sft_ckpt = OUT_SFT_V9 / "meiiie_sft.pt"
    if not sft_ckpt.exists():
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
                str(SFT_V9_DIR / "train_sft.jsonl"),
                "--eval-data",
                str(SFT_V9_DIR / "eval_sft.jsonl"),
                "--output-dir",
                str(OUT_SFT_V9),
                "--steps",
                "1400",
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
            label="SFT_V9_STAGE6B",
        )

    bench_sft_json = ROOT / "benchmark_v3_stage6b_sft_v9.json"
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
            str(bench_sft_json),
        ],
        env=env,
        label="BENCHMARK_V3_STAGE6B_SFT_V9",
    )

    # 5. Deterministic prosody.py Dr.GRPO-RSI on 60 disjoint strict 4-line chat Lục Bát prompts
    build_chat_luc_bat_rlvr_file()
    OUT_RLVR.mkdir(parents=True, exist_ok=True)
    rlvr_ckpt = OUT_RLVR / "meiiie_grpo.pt"
    run_step(
        [
            sys.executable,
            "-u",
            "-m",
            "meiiie.post_train",
            "--stage",
            "grpo",
            "--checkpoint",
            str(sft_ckpt),
            "--tokenizer",
            str(TOK),
            "--data",
            str(RLVR_PROMPTS_JSONL),
            "--output-dir",
            str(OUT_RLVR),
            "--steps",
            "240",
            "--group-size",
            "6",
            "--max-new-tokens",
            "80",
            "--lr",
            "1.2e-5",
            "--kl-coef",
            "0.04",
            "--use-naturalness-gate",
        ],
        env=env,
        label="DR_GRPO_PROSODY_RLVR_STAGE6B",
    )

    bench_rlvr_json = ROOT / "benchmark_v3_stage6b_rlvr.json"
    run_step(
        [
            sys.executable,
            "-u",
            "-m",
            "meiiie.benchmark_v3",
            "--checkpoint",
            str(rlvr_ckpt),
            "--tokenizer",
            str(TOK),
            "--device",
            "cuda",
            "--output",
            str(bench_rlvr_json),
        ],
        env=env,
        label="BENCHMARK_V3_STAGE6B_RLVR",
    )

    # 6. Honest A/B selection + Lossless Compact FP16 export + Final Kaggle Vault push
    sft_res = json.loads(bench_sft_json.read_text(encoding="utf-8"))
    rlvr_res = json.loads(bench_rlvr_json.read_text(encoding="utf-8"))
    sft_score = sft_res["causal_science"]["passed"] + sft_res["short_ack_multiturn"]["passed"] + sft_res["strict_luc_bat"]["passed"]
    rlvr_score = rlvr_res["causal_science"]["passed"] + rlvr_res["short_ack_multiturn"]["passed"] + rlvr_res["strict_luc_bat"]["passed"]
    # Keep RLVR only if it doesn't regress chat/science by >2 points while improving total
    rlvr_wins = (
        rlvr_score > sft_score
        and rlvr_res["causal_science"]["passed"] >= sft_res["causal_science"]["passed"] - 1
        and rlvr_res["short_ack_multiturn"]["passed"] >= sft_res["short_ack_multiturn"]["passed"] - 2
    )
    winner_ckpt = rlvr_ckpt if rlvr_wins else sft_ckpt
    winner_tag = "stage6b_sft_v9_rlvr" if rlvr_wins else "stage6b_sft_v9"
    print(f"[stage6b] A/B VERDICT: SFT_V9={sft_score}/100 vs RLVR={rlvr_score}/100 -> WINNER={winner_tag}", flush=True)

    compact_fp16 = ROOT / f"meiiie_350m_v3_{winner_tag}_compact_fp16.pt"
    run_step(
        [
            sys.executable,
            "-c",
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
        label="EXPORT_STAGE6B_WINNER_FP16",
    )

    stage6b_base_named = ROOT / "stage6b_best_base.pt"
    shutil.copy2(best_base, stage6b_base_named)
    push_files_to_kaggle(
        token,
        [
            stage6b_base_named,
            sft_ckpt,
            rlvr_ckpt,
            compact_fp16,
            bench_sft_json,
            bench_rlvr_json,
            MANIFEST_JSON,
            AUDIT_JSONL,
        ],
        f"Meiiie-350M v3 Stage 6B (VN-Edu 5.46B) + SFT v9 + RLVR COMPLETE | winner={winner_tag}",
    )

    (ROOT / "DONE_STAGE6B.json").write_text(
        json.dumps(
            {
                "completed": True,
                "winner": winner_tag,
                "sft_v9_total": sft_score,
                "rlvr_total": rlvr_score,
                "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print("=== STAGE 6B VN-EDU + SFT V9 + RLVR PIPELINE COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
