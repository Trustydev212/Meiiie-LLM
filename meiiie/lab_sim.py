"""Code-enforced consistency simulator & asset verifier for Meiiie v2.

Verifies mathematical consistency across model architecture, Allen-Zhu 2-bit/param
knowledge capacity, overtraining zone, muP width LR scaling, VRAM fit, GPU hours/cost,
and asset registry integrity BEFORE launching any training run.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path

import torch

from meiiie.config import PRESETS, get_preset
from meiiie.model import MeiiieV2

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Hardware profiles: (vram_gib_per_gpu, num_gpus, effective_tflops_bf16_or_fp16, usd_low_hr, usd_high_hr)
HARDWARE_PROFILES: dict[str, tuple[float, int, float, float, float]] = {
    "kaggle_2xt4": (16.0, 2, 40.0, 0.0, 0.0),
    "1x_a100_80g": (80.0, 1, 125.0, 1.00, 1.49),
    "1x_h100_80g": (80.0, 1, 395.0, 2.15, 3.49),
    "4x_h100_80g": (80.0, 4, 1500.0, 8.60, 13.96),
    "8x_h100_80g": (80.0, 8, 2960.0, 17.20, 27.92),
}


@dataclass
class RunSimulation:
    preset: str
    hardware: str
    total_params: int
    non_emb_params: int
    emb_share_pct: float
    knowledge_capacity_mb: float
    target_tokens_b: float
    tokens_per_param: float
    overtraining_zone: str
    mup_width_mult: float
    est_vram_per_gpu_gib: float
    fits_vram: bool
    est_wall_hours: float
    est_cost_usd_low: float
    est_cost_usd_high: float
    warnings: list[str]


def classify_overtraining(tok_per_param: float) -> str:
    if tok_per_param < 20.0:
        return "UNDERTRAINED_BELOW_CHINCHILLA"
    if tok_per_param < 60.0:
        return "NEAR_CHINCHILLA"
    if tok_per_param <= 250.0:
        return "SWEET_SPOT_SMALL_LLM"
    if tok_per_param <= 1500.0:
        return "HEAVY_OVERTRAIN"
    return "CATASTROPHIC_OVERTRAIN_SFT_RISK"


def simulate_run(
    preset: str,
    target_tokens_b: float,
    hardware: str = "1x_h100_80g",
    micro_batch: int = 8,
    seq_len: int | None = None,
    base_d_model: int = 640,
) -> RunSimulation:
    if hardware not in HARDWARE_PROFILES:
        raise KeyError(f"Unknown hardware '{hardware}'. Available: {sorted(HARDWARE_PROFILES)}")
    cfg = get_preset(preset)
    eff_seq = cfg.max_seq_len if seq_len is None else seq_len
    with torch.device("meta"):
        model = MeiiieV2(cfg)
    counts = model.count_parameters()
    N = counts["total"]
    N_non_emb = counts["non_embedding"]
    emb_pct = (counts["embedding"] / N) * 100.0

    # Allen-Zhu & Li (Physics of LMs Part 3.3): ~2 bits of factual knowledge per parameter
    knowledge_mb = (2.0 * N) / (8.0 * 1024 * 1024)

    D = target_tokens_b * 1e9
    tok_per_param = D / N
    zone = classify_overtraining(tok_per_param)
    width_mult = cfg.d_model / float(base_d_model)

    vram_cap, n_gpus, eff_tflops, rate_lo, rate_hi = HARDWARE_PROFILES[hardware]

    # Memory accounting per GPU (DDP / no-ZeRO conservative upper bound):
    # weights bf16 (2B) + master fp32 (4B) + grads bf16 (2B) + AdamW/NorMuon states (~6B avg) = ~14 bytes/param
    param_state_bytes = 14.0 * N
    # Activation estimate (with gradient checkpointing off: ~24 * B * T * d * L bytes in bf16; checkpointing cuts ~65%)
    act_bytes = 12.0 * micro_batch * eff_seq * cfg.d_model * cfg.n_layers * cfg.num_loops
    # Logits tensor [B, T, V] in fp32 for CE + z-loss
    logits_bytes = 4.0 * micro_batch * eff_seq * cfg.vocab_size
    est_vram_gib = (param_state_bytes + act_bytes + logits_bytes) / (1024**3)
    fits_vram = est_vram_gib <= (vram_cap * 0.90)

    # 6 * N * D FLOPs (scaled by num_loops for active middle-layer compute)
    flops = 6.0 * N * D * (1.0 + 0.85 * (cfg.num_loops - 1))
    wall_hours = flops / (eff_tflops * 1e12 * 3600.0)
    cost_lo = wall_hours * rate_lo
    cost_hi = wall_hours * rate_hi

    warnings: list[str] = []
    if tok_per_param < 20.0:
        warnings.append(f"Undertrained ({tok_per_param:.1f} tok/param < 20x Chinchilla); model will stay incoherent.")
    if tok_per_param > 1500.0:
        warnings.append(f"Overtraining ratio {tok_per_param:.0f}x risks catastrophic SFT degradation (ICML 2025/2026).")
    if emb_pct > 25.0:
        warnings.append(f"Embedding share {emb_pct:.1f}% is high; check vocab size vs d_model.")
    if not fits_vram:
        warnings.append(
            f"Estimated VRAM {est_vram_gib:.1f} GiB exceeds 90% of {vram_cap:.0f} GiB/GPU; enable gradient checkpointing or reduce micro_batch."
        )

    return RunSimulation(
        preset=preset,
        hardware=hardware,
        total_params=N,
        non_emb_params=N_non_emb,
        emb_share_pct=round(emb_pct, 2),
        knowledge_capacity_mb=round(knowledge_mb, 2),
        target_tokens_b=target_tokens_b,
        tokens_per_param=round(tok_per_param, 1),
        overtraining_zone=zone,
        mup_width_mult=round(width_mult, 3),
        est_vram_per_gpu_gib=round(est_vram_gib, 2),
        fits_vram=fits_vram,
        est_wall_hours=round(wall_hours, 2),
        est_cost_usd_low=round(cost_lo, 2),
        est_cost_usd_high=round(cost_hi, 2),
        warnings=warnings,
    )


def check_assets(root: Path = PROJECT_ROOT) -> dict:
    reg_path = root / "assets" / "REGISTRY.json"
    reg = json.loads(reg_path.read_text(encoding="utf-8"))
    errors: list[str] = []

    for section in ("datasets", "eval_suites", "tokenizers", "filters"):
        for name, entry in reg.get(section, {}).items():
            status = entry.get("status", "")
            rel = entry.get("path", "")
            full = root / rel
            if status != "PLANNED" and not full.exists():
                errors.append(f"Missing active asset {section}.{name}: {full}")

    eval_path = root / reg["eval_suites"]["vn_eval_v1"]["path"]
    lines = [ln for ln in eval_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    ids: set[str] = set()
    lanes: dict[str, int] = {}
    for i, ln in enumerate(lines):
        row = json.loads(ln)
        rid = row.get("id", "")
        lane = row.get("lane", "")
        prompt = row.get("prompt", "")
        if not rid or rid in ids:
            errors.append(f"Duplicate or empty eval id at line {i+1}: {rid}")
        ids.add(rid)
        if not prompt.strip():
            errors.append(f"Empty prompt for {rid}")
        lanes[lane] = lanes.get(lane, 0) + 1

    expected = reg["eval_suites"]["vn_eval_v1"]["items"]
    if len(lines) != expected:
        errors.append(f"vn_eval_v1 item count mismatch: found {len(lines)}, registry says {expected}")

    return {"ok": len(errors) == 0, "eval_items": len(lines), "eval_lanes": lanes, "errors": errors}


def main() -> None:
    parser = argparse.ArgumentParser(description="Meiiie v2 consistency simulator & asset verifier.")
    parser.add_argument("--preset", default="meiiie-60m", choices=sorted(PRESETS))
    parser.add_argument("--tokens-b", type=float, default=5.0)
    parser.add_argument("--hardware", default="kaggle_2xt4", choices=sorted(HARDWARE_PROFILES))
    parser.add_argument("--micro-batch", type=int, default=4)
    parser.add_argument("--check-assets", action="store_true")
    args = parser.parse_args()

    if args.check_assets:
        res = check_assets()
        print(json.dumps(res, indent=2, ensure_ascii=False))
        if not res["ok"]:
            raise SystemExit(1)
        return

    sim = simulate_run(args.preset, args.tokens_b, args.hardware, micro_batch=args.micro_batch)
    print(json.dumps(asdict(sim), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
