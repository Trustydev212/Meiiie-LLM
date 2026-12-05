"""Hybrid NorMuon + AdamW optimizer and WSD learning rate schedule."""

from __future__ import annotations

import math
from typing import Iterable

import torch
from torch.optim import AdamW, Optimizer


def newton_schulz_orthogonalize(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """5-step quintic Newton-Schulz orthogonalization (Keller Jordan Muon).

    Uses BF16 Tensor Cores on Ampere+ CUDA (sm_80+) with FP32 Frobenius normalization
    for ~2x faster optimizer steps while matching FP32 polar geometry.
    """
    assert G.ndim == 2
    a, b, c = 3.4445, -4.7750, 2.0315
    use_bf16 = G.is_cuda and torch.cuda.get_device_capability(G.device)[0] >= 8
    X = G.float()
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    X = X / (X.norm() + eps)
    if use_bf16:
        X = X.bfloat16()
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(G.dtype)


class NorMuon(Optimizer):
    """Muon with row-wise adaptive RMS normalization (NorMuon 2025/2026) for 2D hidden matrices."""

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 0.02,
        momentum: float = 0.95,
        beta2: float = 0.95,
        weight_decay: float = 0.01,
        ns_steps: int = 5,
        nesterov: bool = True,
        eps: float = 1e-7,
    ) -> None:
        defaults = dict(
            lr=lr,
            momentum=momentum,
            beta2=beta2,
            weight_decay=weight_decay,
            ns_steps=ns_steps,
            nesterov=nesterov,
            eps=eps,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            mu = group["momentum"]
            beta2 = group["beta2"]
            wd = group["weight_decay"]
            ns_steps = group["ns_steps"]
            nesterov = group["nesterov"]
            eps = group["eps"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                if g.ndim != 2:
                    raise ValueError(f"NorMuon expects 2D matrices only, got shape {tuple(g.shape)}")

                state = self.state[p]
                if len(state) == 0:
                    state["momentum_buffer"] = torch.zeros_like(p)
                    state["row_rms_sq"] = torch.ones((p.size(0), 1), device=p.device, dtype=torch.float32)

                buf = state["momentum_buffer"]
                buf.mul_(mu).add_(g)
                update = g.add(buf, alpha=mu) if nesterov else buf

                ortho = newton_schulz_orthogonalize(update, steps=ns_steps, eps=eps).float()

                # NorMuon: preserve neuron/row-level adaptive scale while normalizing matrix geometry
                row_rms_sq = state["row_rms_sq"]
                cur_row_sq = ortho.pow(2).mean(dim=-1, keepdim=True)
                row_rms_sq.mul_(beta2).add_(cur_row_sq, alpha=1.0 - beta2)
                normed = ortho / torch.sqrt(row_rms_sq + eps)
                # Moonlight Muon RMS-aligned target: per-entry RMS == 0.2 (keeps zero update zero)
                rms = normed.norm() / math.sqrt(p.numel())
                scale = torch.where(rms > eps, 0.2 / rms.clamp_min(eps), torch.zeros_like(rms))
                normed = normed * scale

                if wd > 0.0:
                    # Cautious Weight Decay (modded-nanogpt 2025/2026): decay only where update aligns with weight sign
                    normed_p = normed.to(p.dtype)
                    cwd_mask = (normed_p * p > 0).to(p.dtype)
                    p.addcmul_(p, cwd_mask, value=-lr * wd)
                    p.add_(normed_p, alpha=-lr)
                else:
                    p.add_(normed.to(p.dtype), alpha=-lr)

        return loss


class HybridOptimizer:
    """Pairs NorMuon (2D hidden matrices) with AdamW (embeddings, engram, norms, gates, 1D)."""

    def __init__(self, optimizers: list[Optimizer]) -> None:
        self.optimizers = optimizers
        self.base_lrs = [[g["lr"] for g in opt.param_groups] for opt in optimizers]

    def zero_grad(self, set_to_none: bool = True) -> None:
        for opt in self.optimizers:
            opt.zero_grad(set_to_none=set_to_none)

    def step(self) -> None:
        for opt in self.optimizers:
            opt.step()

    def set_lr_multiplier(self, mult: float) -> None:
        for opt, base_group_lrs in zip(self.optimizers, self.base_lrs):
            for g, base_lr in zip(opt.param_groups, base_group_lrs):
                g["lr"] = base_lr * mult

    def state_dict(self) -> dict:
        return {"optimizers": [opt.state_dict() for opt in self.optimizers]}

    def load_state_dict(self, state: dict) -> None:
        for opt, sd in zip(self.optimizers, state["optimizers"]):
            opt.load_state_dict(sd)


def safe_fp16_step(
    opt: HybridOptimizer,
    model: torch.nn.Module,
    scaler: torch.amp.GradScaler,
    max_grad_norm: float = 1.0,
) -> bool:
    """Atomic multi-optimizer FP16 GradScaler step.

    Prevents the classic PyTorch multi-optimizer GradScaler NaN bug where one optimizer
    (e.g. AdamW on lm_head) overflows while another (NorMuon) stays finite, causing
    global clip_grad_norm_ to produce 0 * inf = NaN and corrupting weights on step().
    Returns True if weights were updated, False if the step was skipped due to inf/NaN.
    """
    for o in opt.optimizers:
        scaler.unscale_(o)

    # A nonfinite norm catches any nonfinite element and finite-element norm overflow.
    # All ranks either step or discard the clipped gradients together.
    total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
    bad = ~torch.isfinite(total_norm)
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        bad = bad.to(torch.int32)
        torch.distributed.all_reduce(bad, op=torch.distributed.ReduceOp.MAX)
    if bad.item():
        opt.zero_grad(set_to_none=True)
        scaler.update(new_scale=max(1.0, scaler.get_scale() * 0.5))
        return False

    # All grads are verified strictly finite across ALL optimizers -> step cleanly
    for o in opt.optimizers:
        scaler.step(o)
    scaler.update()
    return True


def safe_step(
    opt: HybridOptimizer,
    model: torch.nn.Module,
    max_grad_norm: float = 1.0,
    loss_tensor: torch.Tensor | None = None,
) -> bool:
    """Atomic BF16/FP32 multi-optimizer step with single-sync global nonfinite guard.

    Checks global gradient L2 norm (and optional loss tensor) BEFORE any optimizer
    mutates weights or AdamW moments. Syncs across DDP ranks if initialized.
    """
    total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm, error_if_nonfinite=False)
    bad = ~torch.isfinite(total_norm)
    if loss_tensor is not None:
        bad = bad | ~torch.isfinite(loss_tensor)
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        flag = bad.to(dtype=torch.int32).reshape(1)
        torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MAX)
        is_bad = bool(flag.item())
    else:
        is_bad = bool(bad.item())
    if is_bad:
        opt.zero_grad(set_to_none=True)
        return False
    opt.step()
    return True


def build_optimizer(
    model: torch.nn.Module,
    use_normuon: bool = True,
    muon_lr: float = 0.015,
    adam_lr: float = 6e-4,
    weight_decay: float = 0.05,
) -> HybridOptimizer:
    muon_params: list[torch.nn.Parameter] = []
    adam_decay: list[torch.nn.Parameter] = []
    adam_no_decay: list[torch.nn.Parameter] = []

    seen: set[int] = set()
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        is_embed_or_head = name.startswith(("embed.", "lm_head.", "engram.table."))
        if use_normuon and p.ndim == 2 and not is_embed_or_head:
            muon_params.append(p)
        elif p.ndim >= 2 and not is_embed_or_head:
            adam_decay.append(p)
        else:
            adam_no_decay.append(p)

    opts: list[Optimizer] = []
    if muon_params:
        opts.append(NorMuon(muon_params, lr=muon_lr, weight_decay=min(weight_decay, 0.01)))
    adam_groups = []
    if adam_decay:
        adam_groups.append({"params": adam_decay, "lr": adam_lr, "weight_decay": weight_decay})
    if adam_no_decay:
        adam_groups.append({"params": adam_no_decay, "lr": adam_lr, "weight_decay": 0.0})
    if adam_groups:
        all_cuda = all(p.is_cuda for g in adam_groups for p in g["params"])
        try:
            opts.append(AdamW(adam_groups, betas=(0.9, 0.95), eps=1e-8, fused=all_cuda))
        except (RuntimeError, TypeError):
            opts.append(AdamW(adam_groups, betas=(0.9, 0.95), eps=1e-8))
    return HybridOptimizer(opts)


def wsd_lr_multiplier(
    step: int,
    total_steps: int,
    warmup_steps: int,
    decay_steps: int,
    min_lr_ratio: float = 0.0,
) -> float:
    """Warmup-Stable-Decay (WSD) schedule multiplier in [min_lr_ratio, 1.0]."""
    if total_steps <= 0:
        return 1.0
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    decay_start = max(warmup_steps, total_steps - decay_steps)
    if decay_steps <= 0 or step < decay_start:
        return 1.0
    progress = min(1.0, float(step - decay_start) / float(decay_steps))
    # 1 - sqrt(progress) cooldown (empirically strong in WSD / OLMo / Moonlight)
    decayed = 1.0 - math.sqrt(progress)
    return min_lr_ratio + (1.0 - min_lr_ratio) * decayed
