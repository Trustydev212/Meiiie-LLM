"""VN-GC-Cascade Tier-2 Neural Classifier (inspired by Stanford Marin Atlantic-CC, arXiv:2612.02061).

Distills 80,116+ Qwen4-35B-A3B-FP8 Dual-Axis labels (Causal Science + Vietnamese Literary Soul)
into a fast BF16 multilingual encoder (`intfloat/multilingual-e5-small`, 12L x 384, ~118M params)
with dual regression heads (`sci`, `lit` in 0..5).

Upgrades Meiiie's curation pipeline from 1-stage TF-IDF (`Spearman 0.65 - 0.86`) to a true
Stanford-style multi-stage cascade:
  Tier 1 (CPU TF-IDF, 1,140 docs/s, $0 GPU) -> drops obvious trash
  Tier 2 (BF16 Neural Dual-Head on Blackwell, ~3,000+ docs/s) -> high-precision keep/drop + gray-zone routing
  Tier 3 (Optional Qwen4-35B-A3B-FP8 NVFP4) -> resolves gray zone & anchors
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import random
import shutil
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from meiiie.build_qwen4_dual_gold_blackwell import DUAL_CALIB_ANCHORS
from meiiie.build_vn_quality_classifier_g4 import _upload_to_drive, compute_calibration_metrics


class DualLabelDataset(Dataset):
    def __init__(self, rows: list[tuple[str, float, float]]) -> None:
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> tuple[str, float, float]:
        return self.rows[idx]


class DualAxisEncoder(nn.Module):
    def __init__(self, backbone_name: str, dropout: float = 0.1) -> None:
        super().__init__()
        from transformers import AutoModel

        self.encoder = AutoModel.from_pretrained(backbone_name)
        hidden = int(self.encoder.config.hidden_size)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, 2)  # [sci_score, lit_score] in [0, 5]

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        tok = out.last_hidden_state
        mask = attention_mask.unsqueeze(-1).to(tok.dtype)
        pooled = (tok * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        return self.head(self.drop(pooled))


def load_dual_labels(path: pathlib.Path, max_chars: int = 1400) -> list[tuple[str, float, float]]:
    rows: list[tuple[str, float, float]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            txt = str(obj.get("text") or "").strip()[:max_chars]
            if len(txt) < 40:
                continue
            rows.append((txt, float(obj["sci"]), float(obj["lit"])))
    return rows


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    tok,
    rows: list[tuple[str, float, float]],
    device: torch.device,
    *,
    batch_size: int = 256,
    max_length: int = 384,
) -> dict[str, Any]:
    model.eval()
    g_sci, p_sci, g_lit, p_lit = [], [], [], []
    t0 = time.perf_counter()
    for start in range(0, len(rows), batch_size):
        chunk = rows[start : start + batch_size]
        texts = [c[0] for c in chunk]
        enc = tok(texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
        enc = {k: v.to(device, non_blocking=True) for k, v in enc.items()}
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            preds = model(enc["input_ids"], enc["attention_mask"]).float().clamp(0.0, 5.0).cpu().numpy()
        for (_, gs, gl), (ps, pl) in zip(chunk, preds):
            g_sci.append(gs)
            p_sci.append(float(ps))
            g_lit.append(gl)
            p_lit.append(float(pl))
    dt = max(time.perf_counter() - t0, 1e-6)
    return {
        "n": len(rows),
        "docs_per_sec": round(len(rows) / dt, 1),
        "sci": compute_calibration_metrics(g_sci, p_sci, keep_threshold=3.0),
        "lit": compute_calibration_metrics(g_lit, p_lit, keep_threshold=3.0),
        "sci_ge35": compute_calibration_metrics(g_sci, p_sci, keep_threshold=3.5),
        "lit_ge35": compute_calibration_metrics(g_lit, p_lit, keep_threshold=3.5),
    }


def train_tier2(args: argparse.Namespace) -> None:
    from transformers import AutoTokenizer

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out_dir = pathlib.Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rclone_bin = shutil.which("rclone") or "rclone"

    print(f"[vn-cascade-t2] Loading labels from {args.labels_path}...", flush=True)
    all_rows = load_dual_labels(pathlib.Path(args.labels_path), max_chars=args.max_chars)
    rng = random.Random(args.seed)
    rng.shuffle(all_rows)
    n_val = min(args.val_size, max(500, len(all_rows) // 16))
    val_rows = all_rows[:n_val]
    train_rows = all_rows[n_val:]
    print(f"[vn-cascade-t2] Split: train={len(train_rows)}, val={len(val_rows)}, backbone={args.backbone}", flush=True)

    tok = AutoTokenizer.from_pretrained(args.backbone)
    model = DualAxisEncoder(args.backbone, dropout=args.dropout).to(device)

    def collate_fn(batch: list[tuple[str, float, float]]) -> dict[str, torch.Tensor]:
        texts = [b[0] for b in batch]
        y = torch.tensor([[b[1], b[2]] for b in batch], dtype=torch.float32)
        enc = tok(texts, padding=True, truncation=True, max_length=args.max_length, return_tensors="pt")
        enc["labels"] = y
        return enc

    loader = DataLoader(
        DualLabelDataset(train_rows),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        collate_fn=collate_fn,
        drop_last=True,
    )

    total_steps = len(loader) * args.epochs
    warmup_steps = max(20, int(total_steps * 0.08))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, fused=torch.cuda.is_available())
    loss_fn = nn.SmoothL1Loss(beta=0.5)

    anchor_rows = [(a["text"], float(a["sci"]), float(a["lit"])) for a in DUAL_CALIB_ANCHORS]

    best_score = -1.0
    best_metrics: dict[str, Any] = {}
    ckpt_path = out_dir / "vn_gc_cascade_tier2_best.pt"
    step = 0
    t_start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        n_batches = 0
        for batch in loader:
            step += 1
            if step <= warmup_steps:
                lr_mult = step / warmup_steps
            else:
                prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
                lr_mult = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
            for pg in opt.param_groups:
                pg["lr"] = args.lr * lr_mult

            ids = batch["input_ids"].to(device, non_blocking=True)
            mask = batch["attention_mask"].to(device, non_blocking=True)
            y = batch["labels"].to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = model(ids, mask)
                loss = loss_fn(pred, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            running_loss += float(loss.item())
            n_batches += 1
            if step % 100 == 0 or step == total_steps:
                dt = max(time.perf_counter() - t_start, 1e-6)
                print(
                    f"[vn-cascade-t2] ep={epoch}/{args.epochs} step={step}/{total_steps} | "
                    f"loss={running_loss/max(n_batches,1):.4f} | {step*args.batch_size/dt:.0f} docs/s",
                    flush=True,
                )

        val_m = evaluate_model(model, tok, val_rows, device, batch_size=256, max_length=args.max_length)
        anc_m = evaluate_model(model, tok, anchor_rows, device, batch_size=32, max_length=args.max_length)
        combo = 0.5 * (val_m["sci"]["spearman"] + val_m["lit"]["spearman"])
        print(
            f"[vn-cascade-t2] EPOCH {epoch} VAL ({val_m['docs_per_sec']} docs/s): "
            f"sci_sp={val_m['sci']['spearman']} (F1={val_m['sci']['keep_f1']}, leak={val_m['sci']['trash_leak_rate']}) | "
            f"lit_sp={val_m['lit']['spearman']} (F1={val_m['lit']['keep_f1']}, leak={val_m['lit']['trash_leak_rate']}) | "
            f"ANCHOR sci_sp={anc_m['sci']['spearman']} lit_sp={anc_m['lit']['spearman']}",
            flush=True,
        )
        if combo > best_score:
            best_score = combo
            best_metrics = {"epoch": epoch, "val": val_m, "anchors": anc_m, "combo_spearman": round(combo, 4)}
            torch.save(
                {
                    "backbone": args.backbone,
                    "max_length": args.max_length,
                    "state_dict": {k: v.cpu().to(torch.bfloat16) for k, v in model.state_dict().items()},
                    "metrics": best_metrics,
                },
                ckpt_path,
            )
            tok.save_pretrained(str(out_dir / "tokenizer"))

    report = {
        "backbone": args.backbone,
        "train_docs": len(train_rows),
        "val_docs": len(val_rows),
        "epochs": args.epochs,
        "elapsed_sec": round(time.perf_counter() - t_start, 1),
        "best": best_metrics,
        "ckpt_mb": round(ckpt_path.stat().st_size / 1e6, 2) if ckpt_path.exists() else 0.0,
    }
    rep_path = out_dir / "vn_gc_cascade_tier2_report.json"
    rep_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[vn-cascade-t2] COMPLETE: {json.dumps(report)}", flush=True)

    if args.drive_remote_dir:
        _upload_to_drive(ckpt_path, args.drive_remote_dir, rclone_bin, args.rclone_conf, compress=False)
        _upload_to_drive(rep_path, args.drive_remote_dir, rclone_bin, args.rclone_conf, compress=False)


def main() -> None:
    p = argparse.ArgumentParser(description="Train VN-GC-Cascade Tier-2 Dual-Axis Neural Classifier")
    p.add_argument("--labels-path", default="/content/meiiie_lab/qwen4_dual_gold/vn_dual_labels_qwen4_v1.jsonl")
    p.add_argument("--backbone", default="intfloat/multilingual-e5-small")
    p.add_argument("--output-dir", default="/content/meiiie_lab/vn_gc_cascade_tier2")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--max-length", type=int, default=384)
    p.add_argument("--max-chars", type=int, default=1400)
    p.add_argument("--val-size", type=int, default=4000)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--drive-remote-dir", default="meiiie_gdrive:Meiiie_Data_Vault/quality_classifier/vn_gc_cascade_tier2_v1")
    p.add_argument("--rclone-conf", default="/root/.config/rclone/rclone.conf")
    train_tier2(p.parse_args())


if __name__ == "__main__":
    main()
