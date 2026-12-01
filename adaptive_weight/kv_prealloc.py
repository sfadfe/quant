#!/usr/bin/env python3
"""Preallocated in-place KV cache for the non-arena bench policies.

Each layer allocates contiguous K and V buffers [B, kv_heads, capacity, head_dim]
once, at its first update (dtype/device/B from the incoming key), writes new
tokens in place and returns views [:, :, :length]. This replaces DynamicCache,
which torch.cat's K/V every decode step. The views keep stride(-1) == 1 and the
buffer's alignment, as the fused decode attention kernel requires.
"""

from __future__ import annotations

import torch
from transformers.cache_utils import Cache, CacheLayerMixin


class _PreallocLayer(CacheLayerMixin):
    is_sliding = False
    is_croppable = False

    def __init__(self, capacity: int) -> None:
        super().__init__()
        self.capacity = capacity
        self.length = 0
        self.kb: torch.Tensor | None = None
        self.vb: torch.Tensor | None = None

    def lazy_initialization(self, key_states: torch.Tensor, value_states: torch.Tensor) -> None:
        b, h, _, d = key_states.shape
        self.dtype, self.device = key_states.dtype, key_states.device
        self.batch_size = b
        self.kb = torch.empty((b, h, self.capacity, d), dtype=key_states.dtype, device=key_states.device)
        self.vb = torch.empty_like(self.kb)
        self.keys, self.values = self.kb[:, :, :0], self.vb[:, :, :0]
        self.is_initialized = True

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, *args, **kwargs):
        b, h, n, d = key_states.shape
        if self.is_initialized and self.length == 0 and (
            (b, h, d) != (self.kb.shape[0], self.kb.shape[1], self.kb.shape[3])
            or key_states.dtype != self.dtype or key_states.device != self.device
        ):
            # After reset: new shape/dtype/device, reallocate // 리셋 후: 새 shape/dtype/device로 재할당
            self.kb = self.vb = None
            self.is_initialized = False
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        if b != self.batch_size:
            raise ValueError(f"PreallocCache batch size {self.batch_size} fixed at first update, got {b}")
        t0, t1 = self.length, self.length + n
        if t1 > self.capacity:
            raise RuntimeError(
                f"PreallocCache capacity {self.capacity} tokens exceeded: need {t1} ({t0} cached + {n} new)"
            )
        self.kb[:, :, t0:t1].copy_(key_states)
        self.vb[:, :, t0:t1].copy_(value_states)
        self.length = t1
        self.keys = self.kb[:, :, :t1]
        self.values = self.vb[:, :, :t1]
        return self.keys, self.values

    def get_mask_sizes(self, query_length: int) -> tuple[int, int]:
        return self.length + query_length, 0

    def get_seq_length(self) -> int:
        return self.length

    def get_max_length(self) -> int:
        return -1

    def reset(self) -> None:
        # Keep buffers for reuse // 재사용을 위해 버퍼 유지
        self.length = 0
        if self.is_initialized:
            self.keys, self.values = self.kb[:, :, :0], self.vb[:, :, :0]


class PreallocCache(Cache):
    """transformers Cache with per-layer K/V buffers allocated once and written in place."""

    def __init__(self, n_layers: int, capacity_tokens: int) -> None:
        super().__init__(layers=[_PreallocLayer(capacity_tokens) for _ in range(n_layers)])
        self.capacity_tokens = capacity_tokens
