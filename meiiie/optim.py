"""Hybrid NorMuon + AdamW optimizer and WSD learning rate schedule."""

from __future__ import annotations

import math
from collections.abc import Iterable

import torch
from torch.optim import AdamW, Optimizer

POLAR_EXPRESS_COEFFS: tuple[tuple[float, float, float], ...] = (
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
)


def newton_schulz_orthogonalize_batched(
    G: torch.Tensor,
    steps: int = 5,
    eps: float = 1e-7,
    polar_express: bool = True,
) -> torch.Tensor:
    """Batched quintic orthogonalization over [N, R, C] via torch.bmm.

    Uses Amsel et al. Polar Express minimax coefficients (BF16 safety factor 1.02)
    when polar_express=True and steps == 5, falling back to classic Muon NS-5 otherwise.
    Runs in BF16 Tensor Cores on Ampere+ (sm_80+) with FP32 Frobenius normalization.
    """
    assert G.ndim == 3, f"Expected 3D tensor [N, R, C], got {tuple(G.shape)}"
    use_bf16 = G.is_cuda and torch.cuda.get_device_capability(G.device)[0] >= 8
    use_pe = polar_express and steps == len(POLAR_EXPRESS_COEFFS)
    safety = 1.02 if use_pe else 1.0
    norms = G.float().flatten(1).norm(dim=1).view(-1, 1, 1)
    X = G.float() / (norms * safety + eps)
    if use_bf16:
        X = X.bfloat16()
    transposed = X.size(1) > X.size(2)
    if transposed:
        X = X.transpose(1, 2).contiguous()

    coeffs = POLAR_EXPRESS_COEFFS if use_pe else ((3.4445, -4.7750, 2.0315),) * steps
    for a, b, c in coeffs:
        A = torch.bmm(X, X.transpose(1, 2))
        B = torch.baddbmm(A, A, A, beta=b, alpha=c)
        X = torch.baddbmm(X, B, X, beta=a, alpha=1.0)

    if transposed:
        X = X.transpose(1, 2).contiguous()
    return X.to(G.dtype)


def newton_schulz_orthogonalize(
    G: torch.Tensor,
    steps: int = 5,
    eps: float = 1e-7,
    polar_express: bool = True,
) -> torch.Tensor:
    """5-step quintic Polar Express / Newton-Schulz orthogonalization for a 2D matrix."""
    assert G.ndim == 2
    return newton_schulz_orthogonalize_batched(G.unsqueeze(0), steps=steps, eps=eps, polar_express=polar_express)[0]


class NorMuon(Optimizer):
    """Shape-grouped Batched NorMuon (Polar Express + row-wise adaptive RMS + Cautious WD)."""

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
        polar_express: bool = True,
    ) -> None:
        defaults = dict(
            lr=lr,
            momentum=momentum,
            beta2=beta2,
            weight_decay=weight_decay,
            ns_steps=ns_steps,
            nesterov=nesterov,
            eps=eps,
            polar_express=polar_express,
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
            polar_express = group.get("polar_express", True)

            # Group 2D matrices by (shape, dtype, device) so 48-layer models run ~6 bmm calls instead of 336 loops.
            buckets: dict[tuple, list[tuple[torch.nn.Parameter, torch.Tensor, torch.Tensor, torch.Tensor]]] = {}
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

                key = (tuple(p.shape), p.dtype, p.device)
                buckets.setdefault(key, []).append((p, g, state["momentum_buffer"], state["row_rms_sq"]))

            for (shape, dtype, _device), items in buckets.items():
                params = [it[0] for it in items]
                grads = [it[1] for it in items]
                bufs = [it[2] for it in items]
                rms_list = [it[3] for it in items]

                torch._foreach_mul_(bufs, mu)
                torch._foreach_add_(bufs, grads)
                if nesterov:
                    updates = torch._foreach_add(grads, bufs, alpha=mu)
                else:
                    updates = bufs

                stacked_u = torch.stack(updates, dim=0)  # [N, R, C]
                ortho = newton_schulz_orthogonalize_batched(
                    stacked_u, steps=ns_steps, eps=eps, polar_express=polar_express
                ).float()

                # NorMuon: preserve neuron/row-level adaptive scale while normalizing matrix geometry
                row_rms_sq = torch.stack(rms_list, dim=0)  # [N, R, 1]
                cur_row_sq = ortho.pow(2).mean(dim=-1, keepdim=True)
                row_rms_sq.mul_(beta2).add_(cur_row_sq, alpha=1.0 - beta2)
                torch._foreach_copy_(rms_list, list(row_rms_sq.unbind(0)))

                normed = ortho / torch.sqrt(row_rms_sq + eps)
                # Moonlight Muon RMS-aligned target: per-entry RMS == 0.2 (keeps zero update zero)
                numel = shape[0] * shape[1]
                rms = normed.flatten(1).norm(dim=1).view(-1, 1, 1) / math.sqrt(numel)
                scale = torch.where(rms > eps, 0.2 / rms.clamp_min(eps), torch.zeros_like(rms))
                normed_p = (normed * scale).to(dtype)
                normed_list = list(normed_p.unbind(0))

                if wd > 0.0:
                    # Cautious Weight Decay (modded-nanogpt 2025/2026): decay only where update aligns with weight sign
                    stacked_p = torch.stack(params, dim=0)
                    cwd_masks = list((normed_p * stacked_p > 0).to(dtype).unbind(0))
                    torch._foreach_addcmul_(params, params, cwd_masks, value=-lr * wd)
                torch._foreach_add_(params, normed_list, alpha=-lr)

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
        for opt, base_group_lrs in zip(self.optimizers, self.base_lrs, strict=True):
            for g, base_lr in zip(opt.param_groups, base_group_lrs, strict=True):
                g["lr"] = base_lr * mult

    def state_dict(self) -> dict:
        return {"optimizers": [opt.state_dict() for opt in self.optimizers]}

    def load_state_dict(self, state: dict) -> None:
        for opt, sd in zip(self.optimizers, state["optimizers"], strict=True):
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
