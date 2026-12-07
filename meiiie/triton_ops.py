"""Fused Triton kernels for MeiiieV2 memory-bound ops (zero F.pad HBM copies).

Provides `triton_canon4(x, weight, bias)` for causal 4-tap CanonLayer when `doc_ids is None`
on CUDA, registered via `torch.library.custom_op` so `torch.compile` traces cleanly with zero
graph breaks. Falls back seamlessly to PyTorch reference on CPU or when Triton is unavailable.
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False


def canon4_reference(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """Exact PyTorch reference for causal 4-tap CanonLayer (doc_ids=None)."""
    T = x.size(1)
    w = weight.to(x.dtype)
    out = x * (1.0 + w[:, 3]) + bias.to(x.dtype)
    for offset in range(1, min(4, T)):
        shifted = torch.nn.functional.pad(x[:, :-offset, :], (0, 0, offset, 0))
        out = out + shifted * w[:, 3 - offset]
    return out


if HAS_TRITON:

    @triton.jit
    def _canon4_fwd_kernel(
        X_ptr,
        W_ptr,
        B_ptr,
        Y_ptr,
        stride_xb,
        stride_xt,
        stride_xd,
        stride_yb,
        stride_yt,
        stride_yd,
        T,
        D,
        BLOCK_T: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_t = tl.program_id(1)
        pid_d = tl.program_id(2)

        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D

        # Weight layout: [D, 4] contiguous -> stride (4, 1)
        w0 = tl.load(W_ptr + offs_d * 4 + 0, mask=mask_d, other=0.0).to(tl.float32)
        w1 = tl.load(W_ptr + offs_d * 4 + 1, mask=mask_d, other=0.0).to(tl.float32)
        w2 = tl.load(W_ptr + offs_d * 4 + 2, mask=mask_d, other=0.0).to(tl.float32)
        w3 = 1.0 + tl.load(W_ptr + offs_d * 4 + 3, mask=mask_d, other=0.0).to(tl.float32)
        b_val = tl.load(B_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)

        t_start = pid_t * BLOCK_T
        x_base = X_ptr + pid_b * stride_xb
        y_base = Y_ptr + pid_b * stride_yb

        # Preload 3-token halo into registers (zero F.pad HBM copies)
        t_m3 = t_start - 3
        t_m2 = t_start - 2
        t_m1 = t_start - 1
        x_m3 = tl.load(x_base + t_m3 * stride_xt + offs_d * stride_xd, mask=(t_m3 >= 0) & mask_d, other=0.0).to(tl.float32)
        x_m2 = tl.load(x_base + t_m2 * stride_xt + offs_d * stride_xd, mask=(t_m2 >= 0) & mask_d, other=0.0).to(tl.float32)
        x_m1 = tl.load(x_base + t_m1 * stride_xt + offs_d * stride_xd, mask=(t_m1 >= 0) & mask_d, other=0.0).to(tl.float32)

        for dt in range(BLOCK_T):
            t = t_start + dt
            if t < T:
                x0 = tl.load(x_base + t * stride_xt + offs_d * stride_xd, mask=mask_d, other=0.0).to(tl.float32)
                y = x0 * w3 + x_m1 * w2 + x_m2 * w1 + x_m3 * w0 + b_val
                tl.store(y_base + t * stride_yt + offs_d * stride_yd, y, mask=mask_d)
                x_m3 = x_m2
                x_m2 = x_m1
                x_m1 = x0

    @triton.jit
    def _canon4_bwd_kernel(
        X_ptr,
        W_ptr,
        DY_ptr,
        DX_ptr,
        PARTIAL_ptr,
        stride_xb,
        stride_xt,
        stride_xd,
        stride_dyb,
        stride_dyt,
        stride_dyd,
        stride_dxb,
        stride_dxt,
        stride_dxd,
        T,
        D,
        num_t_blocks,
        BLOCK_T: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_t = tl.program_id(1)
        pid_d = tl.program_id(2)

        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D

        w0 = tl.load(W_ptr + offs_d * 4 + 0, mask=mask_d, other=0.0).to(tl.float32)
        w1 = tl.load(W_ptr + offs_d * 4 + 1, mask=mask_d, other=0.0).to(tl.float32)
        w2 = tl.load(W_ptr + offs_d * 4 + 2, mask=mask_d, other=0.0).to(tl.float32)
        w3 = 1.0 + tl.load(W_ptr + offs_d * 4 + 3, mask=mask_d, other=0.0).to(tl.float32)

        t_start = pid_t * BLOCK_T
        x_base = X_ptr + pid_b * stride_xb
        dy_base = DY_ptr + pid_b * stride_dyb
        dx_base = DX_ptr + pid_b * stride_dxb

        # Preload causal X halo for dW and anti-causal DY lookahead for dX
        t_m3 = t_start - 3
        t_m2 = t_start - 2
        t_m1 = t_start - 1
        x_m3 = tl.load(x_base + t_m3 * stride_xt + offs_d * stride_xd, mask=(t_m3 >= 0) & mask_d, other=0.0).to(tl.float32)
        x_m2 = tl.load(x_base + t_m2 * stride_xt + offs_d * stride_xd, mask=(t_m2 >= 0) & mask_d, other=0.0).to(tl.float32)
        x_m1 = tl.load(x_base + t_m1 * stride_xt + offs_d * stride_xd, mask=(t_m1 >= 0) & mask_d, other=0.0).to(tl.float32)

        dy0 = tl.load(dy_base + t_start * stride_dyt + offs_d * stride_dyd, mask=(t_start < T) & mask_d, other=0.0).to(tl.float32)
        dy1 = tl.load(dy_base + (t_start + 1) * stride_dyt + offs_d * stride_dyd, mask=((t_start + 1) < T) & mask_d, other=0.0).to(tl.float32)
        dy2 = tl.load(dy_base + (t_start + 2) * stride_dyt + offs_d * stride_dyd, mask=((t_start + 2) < T) & mask_d, other=0.0).to(tl.float32)

        acc_w0 = tl.zeros((BLOCK_D,), dtype=tl.float32)
        acc_w1 = tl.zeros((BLOCK_D,), dtype=tl.float32)
        acc_w2 = tl.zeros((BLOCK_D,), dtype=tl.float32)
        acc_w3 = tl.zeros((BLOCK_D,), dtype=tl.float32)
        acc_b = tl.zeros((BLOCK_D,), dtype=tl.float32)

        for dt in range(BLOCK_T):
            t = t_start + dt
            if t < T:
                x0 = tl.load(x_base + t * stride_xt + offs_d * stride_xd, mask=mask_d, other=0.0).to(tl.float32)
                t_p3 = t + 3
                dy3 = tl.load(dy_base + t_p3 * stride_dyt + offs_d * stride_dyd, mask=(t_p3 < T) & mask_d, other=0.0).to(tl.float32)

                dx = dy0 * w3 + dy1 * w2 + dy2 * w1 + dy3 * w0
                tl.store(dx_base + t * stride_dxt + offs_d * stride_dxd, dx, mask=mask_d)

                acc_w0 += dy0 * x_m3
                acc_w1 += dy0 * x_m2
                acc_w2 += dy0 * x_m1
                acc_w3 += dy0 * x0
                acc_b += dy0

                x_m3 = x_m2
                x_m2 = x_m1
                x_m1 = x0
                dy0 = dy1
                dy1 = dy2
                dy2 = dy3

        # Deterministic partial reduction buffer [B * num_t_blocks, 5, D] (zero atomics)
        block_id = pid_b * num_t_blocks + pid_t
        p_base = PARTIAL_ptr + block_id * (5 * D)
        tl.store(p_base + 0 * D + offs_d, acc_w0, mask=mask_d)
        tl.store(p_base + 1 * D + offs_d, acc_w1, mask=mask_d)
        tl.store(p_base + 2 * D + offs_d, acc_w2, mask=mask_d)
        tl.store(p_base + 3 * D + offs_d, acc_w3, mask=mask_d)
        tl.store(p_base + 4 * D + offs_d, acc_b, mask=mask_d)


@torch.library.custom_op("meiiie::canon4_fwd", mutates_args=())
def _canon4_fwd_op(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    if not (HAS_TRITON and x.is_cuda):
        return canon4_reference(x, weight, bias)
    x_c = x.contiguous()
    w_c = weight.contiguous()
    b_c = bias.contiguous()
    B, T, D = x_c.shape
    y = torch.empty_like(x_c)
    BLOCK_T = 64
    BLOCK_D = 128
    grid = (B, triton.cdiv(T, BLOCK_T), triton.cdiv(D, BLOCK_D))
    _canon4_fwd_kernel[grid](
        x_c, w_c, b_c, y,
        x_c.stride(0), x_c.stride(1), x_c.stride(2),
        y.stride(0), y.stride(1), y.stride(2),
        T, D,
        BLOCK_T=BLOCK_T, BLOCK_D=BLOCK_D,
    )
    return y


@_canon4_fwd_op.register_fake
def _canon4_fwd_fake(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(x)


@torch.library.custom_op("meiiie::canon4_bwd", mutates_args=())
def _canon4_bwd_op(
    x: torch.Tensor,
    weight: torch.Tensor,
    dy: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if not (HAS_TRITON and x.is_cuda):
        x_req = x.detach().requires_grad_(True)
        w_req = weight.detach().requires_grad_(True)
        b_req = torch.zeros(weight.size(0), device=weight.device, dtype=weight.dtype, requires_grad=True)
        with torch.enable_grad():
            y = canon4_reference(x_req, w_req, b_req)
            dx, dw, db = torch.autograd.grad(y, (x_req, w_req, b_req), dy)
        return dx, dw, db

    x_c = x.contiguous()
    w_c = weight.contiguous()
    dy_c = dy.contiguous()
    B, T, D = x_c.shape
    dx = torch.empty_like(x_c)
    BLOCK_T = 128
    BLOCK_D = 128
    num_t_blocks = triton.cdiv(T, BLOCK_T)
    partial = torch.empty((B * num_t_blocks, 5, D), device=x_c.device, dtype=torch.float32)
    grid = (B, num_t_blocks, triton.cdiv(D, BLOCK_D))
    _canon4_bwd_kernel[grid](
        x_c, w_c, dy_c, dx, partial,
        x_c.stride(0), x_c.stride(1), x_c.stride(2),
        dy_c.stride(0), dy_c.stride(1), dy_c.stride(2),
        dx.stride(0), dx.stride(1), dx.stride(2),
        T, D, num_t_blocks,
        BLOCK_T=BLOCK_T, BLOCK_D=BLOCK_D,
    )
    reduced = partial.sum(dim=0)  # [5, D] FP32
    dw = reduced[:4].transpose(0, 1).contiguous().to(weight.dtype)  # [D, 4]
    db = reduced[4].contiguous().to(weight.dtype)  # [D]
    return dx, dw, db


@_canon4_bwd_op.register_fake
def _canon4_bwd_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    dy: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return torch.empty_like(x), torch.empty_like(weight), torch.empty((weight.size(0),), device=weight.device, dtype=weight.dtype)


def _canon4_setup_context(ctx, inputs, output):
    x, weight, _bias = inputs
    ctx.save_for_backward(x, weight)


def _canon4_backward(ctx, grad_output):
    x, weight = ctx.saved_tensors
    dx, dw, db = _canon4_bwd_op(x, weight, grad_output)
    return dx, dw, db


_canon4_fwd_op.register_autograd(_canon4_backward, setup_context=_canon4_setup_context)


def triton_canon4(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """Zero-pad-copy fused Triton 4-tap causal CanonLayer (torch.compile safe)."""
    if not (HAS_TRITON and x.is_cuda):
        return canon4_reference(x, weight, bias)
    return _canon4_fwd_op(x, weight, bias)
