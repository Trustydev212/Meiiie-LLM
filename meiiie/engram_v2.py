"""EngramV2: Multi-Order (2/3/4-gram) Multi-Head Hashed Conditional Memory with QK-Norm Sigmoid Gating.

Synthesizes DeepSeek Engram (Jan 2026) and Qwen4 PLE N-gram gating (Dec 2026, @miyashita_03):
1. Multi-order causal N-grams (default orders=(2, 3, 4)) tailored to Vietnamese 2-4 syllable
   compounds, idioms ("bát cháo hành", "nước đổ đầu vịt"), and proper entities.
2. Multi-head independent multiplicative hashing per N-gram order to slash hash collisions.
3. Attention-like QK-Norm sigmoid gating:
     q = RMSNorm(h),  k = RMSNorm(W_k(e)),  v = W_v(e)
     gate = sigmoid( (q . k) / sqrt(d_k) + bias )
     out  = h + gate * v
   Far leaner and more context-selective than a dense d_model -> d_model gate matrix.
4. Strict document-boundary isolation (doc_ids): N-grams never cross <eos> boundaries.
5. Optional CPU-offloaded embedding table (cpu_offload=True) for 500k-2M bucket tables in
   Meiiie-1B v4 with exact numerical parity against GPU-resident tables.
6. Exact incremental decoding parity via `forward_step(h, token_id, prev_ids, doc_ids)`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from meiiie.model import RMSNorm


# Distinct large odd primes for independent multi-head polynomial rolling hashes
_HASH_PRIMES: tuple[tuple[int, int, int, int], ...] = (
    (1000003, 9176, 31337, 1315423911),
    (2000003, 19283, 65537, 2654435761),
    (3000017, 29989, 99991, 1597334677),
    (4000037, 41117, 131071, 2246822519),
)


@dataclass(frozen=True)
class EngramV2Config:
    d_model: int = 768
    buckets: int = 65536
    mem_dim: int = 128
    orders: tuple[int, ...] = (2, 3, 4)
    num_hash_heads: int = 2
    gate_dim: int = 64
    cpu_offload: bool = False
    rms_norm_eps: float = 1e-6

    def __post_init__(self) -> None:
        if self.buckets < 64:
            raise ValueError("buckets must be >= 64")
        if self.mem_dim < 8:
            raise ValueError("mem_dim must be >= 8")
        if not self.orders or any(o < 2 or o > 4 for o in self.orders):
            raise ValueError("orders must be a non-empty subset of (2, 3, 4)")
        if self.num_hash_heads < 1 or self.num_hash_heads > len(_HASH_PRIMES):
            raise ValueError(f"num_hash_heads must be in 1..{len(_HASH_PRIMES)}")
        if self.gate_dim < 8:
            raise ValueError("gate_dim must be >= 8")


class EngramV2(nn.Module):
    """Multi-order, multi-head hashed N-gram conditional memory with QK-Norm sigmoid gating."""

    def __init__(self, cfg: EngramV2Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.orders = tuple(sorted(set(cfg.orders)))
        self.max_order = max(self.orders)
        self.num_hash_heads = cfg.num_hash_heads
        self.buckets = cfg.buckets
        self.cpu_offload = cfg.cpu_offload

        n_slots = len(self.orders) * self.num_hash_heads
        self.slot_dim = cfg.mem_dim // n_slots
        if self.slot_dim < 4:
            raise ValueError(
                f"mem_dim={cfg.mem_dim} too small for {n_slots} slots "
                f"(orders={self.orders}, num_hash_heads={self.num_hash_heads})"
            )
        self.total_mem_dim = self.slot_dim * n_slots

        # One shared flat table partitioned by slot offset so a single fused lookup fetches all slots
        self.table = nn.Embedding(cfg.buckets, self.slot_dim)
        nn.init.normal_(self.table.weight, mean=0.0, std=0.02)

        # Attention-like QK-Norm scalar gating (Qwen4 PLE style)
        self.q_proj = nn.Linear(cfg.d_model, cfg.gate_dim, bias=False)
        self.k_proj = nn.Linear(self.total_mem_dim, cfg.gate_dim, bias=False)
        self.v_proj = nn.Linear(self.total_mem_dim, cfg.d_model, bias=False)
        self.q_norm = RMSNorm(cfg.gate_dim, eps=cfg.rms_norm_eps)
        self.k_norm = RMSNorm(cfg.gate_dim, eps=cfg.rms_norm_eps)
        self.gate_bias = nn.Parameter(torch.tensor(-2.0))  # conservative initial gate ~0.12

        nn.init.normal_(self.q_proj.weight, std=0.02)
        nn.init.normal_(self.k_proj.weight, std=0.02)
        nn.init.zeros_(self.v_proj.weight)  # exact identity perturbation at init

        # Precompute per-slot deterministic offset so different (order, head) pairs do not alias
        offsets = [
            ((order_idx * 17 + head_idx * 31 + 1) * 2654435761) % cfg.buckets
            for order_idx in range(len(self.orders))
            for head_idx in range(self.num_hash_heads)
        ]
        self.register_buffer("slot_offsets", torch.tensor(offsets, dtype=torch.long), persistent=False)

    def _to_table_device(self, indices: torch.Tensor, target_device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if self.cpu_offload:
            if self.table.weight.device.type != "cpu":
                self.table.weight.data = self.table.weight.data.cpu()
            idx_cpu = indices.to("cpu", non_blocking=False)
            emb_cpu = F.embedding(idx_cpu, self.table.weight)
            return emb_cpu.to(device=target_device, dtype=dtype, non_blocking=True)
        if self.table.weight.device != target_device:
            idx_dev = indices.to(self.table.weight.device)
            return F.embedding(idx_dev, self.table.weight).to(device=target_device, dtype=dtype)
        return self.table(indices).to(dtype)

    def _compute_ngram_ids_and_masks(
        self,
        input_ids: torch.Tensor,
        doc_ids: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return hashed bucket indices [B, T, n_slots] and validity masks [B, T, n_slots]."""
        B, T = input_ids.shape
        device = input_ids.device

        # Build shifted token views t, t-1, t-2, t-3
        shifts: list[torch.Tensor] = [input_ids]
        for lag in range(1, self.max_order):
            if lag < T:
                shifted = F.pad(input_ids[:, :-lag], (lag, 0), value=0)
            else:
                shifted = torch.zeros_like(input_ids)
            shifts.append(shifted)

        # Build shifted document validity masks (must stay in same doc & have enough prefix tokens)
        pos = torch.arange(T, device=device).unsqueeze(0)  # [1, T]
        order_valid: dict[int, torch.Tensor] = {}
        for order in self.orders:
            valid = pos >= (order - 1)  # [1, T]
            valid = valid.expand(B, T)
            if doc_ids is not None:
                for lag in range(1, order):
                    if lag < T:
                        same = F.pad(doc_ids[:, lag:] == doc_ids[:, :-lag], (lag, 0), value=False)
                    else:
                        same = torch.zeros((B, T), dtype=torch.bool, device=device)
                    valid = valid & same
            order_valid[order] = valid

        idx_list: list[torch.Tensor] = []
        mask_list: list[torch.Tensor] = []
        slot_i = 0
        for order in self.orders:
            valid_o = order_valid[order]
            for h_idx in range(self.num_hash_heads):
                primes = _HASH_PRIMES[h_idx]
                acc = shifts[0] * primes[0]
                for lag in range(1, order):
                    acc = acc ^ (shifts[lag] * primes[lag])
                hashed = (acc + self.slot_offsets[slot_i]) % self.buckets
                idx_list.append(hashed)
                mask_list.append(valid_o)
                slot_i += 1

        return torch.stack(idx_list, dim=-1), torch.stack(mask_list, dim=-1)

    def _apply_qknorm_gate(self, h: torch.Tensor, mem: torch.Tensor) -> torch.Tensor:
        q = self.q_norm(self.q_proj(h))
        k = self.k_norm(self.k_proj(mem))
        v = self.v_proj(mem)
        scale = 1.0 / math.sqrt(float(self.cfg.gate_dim))
        score = (q * k).sum(dim=-1, keepdim=True) * scale + self.gate_bias.to(h.dtype)
        gate = torch.sigmoid(score)
        return h + gate * v

    def forward(
        self,
        h: torch.Tensor,
        input_ids: torch.Tensor,
        doc_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Full-sequence forward pass: h [B, T, D], input_ids [B, T]."""
        B, T, _ = h.shape
        indices, valid_mask = self._compute_ngram_ids_and_masks(input_ids, doc_ids)
        emb = self._to_table_device(indices, h.device, h.dtype)  # [B, T, n_slots, slot_dim]
        emb = emb * valid_mask.to(h.dtype).unsqueeze(-1)
        mem = emb.reshape(B, T, self.total_mem_dim)
        return self._apply_qknorm_gate(h, mem)

    def forward_step(
        self,
        h_step: torch.Tensor,
        token_ids: torch.Tensor,
        history_ids: Optional[torch.Tensor] = None,
        history_doc_ids: Optional[torch.Tensor] = None,
        step_doc_ids: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Exact incremental decoding step matching full-sequence forward()."""
        step_len = token_ids.size(1)
        if history_ids is not None and history_ids.size(1) > 0:
            full_ids = torch.cat((history_ids, token_ids), dim=1)
        else:
            full_ids = token_ids

        full_docs: Optional[torch.Tensor] = None
        if step_doc_ids is not None:
            if history_doc_ids is not None and history_doc_ids.size(1) > 0:
                full_docs = torch.cat((history_doc_ids, step_doc_ids), dim=1)
            else:
                full_docs = step_doc_ids

        indices, valid_mask = self._compute_ngram_ids_and_masks(full_ids, full_docs)
        # Keep only the newly decoded trailing slice
        indices = indices[:, -step_len:]
        valid_mask = valid_mask[:, -step_len:]
        emb = self._to_table_device(indices, h_step.device, h_step.dtype)
        emb = emb * valid_mask.to(h_step.dtype).unsqueeze(-1)
        mem = emb.reshape(h_step.size(0), step_len, self.total_mem_dim)
        out = self._apply_qknorm_gate(h_step, mem)

        keep = self.max_order - 1
        new_hist_ids = full_ids[:, -keep:] if keep > 0 else full_ids[:, :0]
        new_hist_docs = full_docs[:, -keep:] if (full_docs is not None and keep > 0) else None
        return out, new_hist_ids, new_hist_docs
