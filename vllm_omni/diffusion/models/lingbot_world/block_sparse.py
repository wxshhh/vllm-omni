# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Plan first-frame and current-chunk protection on a paged LingBot window."""

from __future__ import annotations

from decimal import Decimal
from typing import TYPE_CHECKING

import torch
from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm_omni.experimental.ar_diffusion.kv_cache.paged_attention import ARDiffusionPagedForwardContext

logger = init_logger(__name__)

# Logical scoring tile, independent of the physical KV page size.
BLOCK_SIZE = 128


def parse_keep_ratio(value: object) -> tuple[int, int] | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value <= 1:
        raise ValueError("lingbot_bsa_keep_ratio must be a finite number in (0, 1].")
    # Avoid rounding a whole-block budget up again (e.g. 0.55 * 220).
    return None if value == 1 else Decimal(str(value)).as_integer_ratio()


def plan_bsa(
    table: torch.Tensor,
    *,
    page_size: int,
    tokens_per_frame: int,
    query_len: int,
    kv_len: int,
    keep_ratio: tuple[int, int],
    block_size: int = BLOCK_SIZE,
) -> tuple[torch.Tensor, tuple[int, int, int] | None]:
    """Prepare one shared read table and (prefix, suffix, middle top-k) for a full window."""
    pages = -(-kv_len // page_size)
    if pages > table.size(1) or not 0 < tokens_per_frame <= query_len < kv_len:
        raise ValueError("Invalid LingBot BSA window or page table.")
    blocks = -(-kv_len // block_size)
    prefix = -(-tokens_per_frame // block_size)
    current = kv_len - query_len
    # An unaligned current chunk can straddle one extra block. If the slack
    # after the first frame fits, move whole current pages in front of it.
    # Never move the last page: only its leading slots may be valid.
    suffix = -(-query_len // block_size)
    spill = max(0, (blocks - suffix) * block_size - current)
    move = -(-spill // page_size)
    if move * page_size > prefix * block_size - tokens_per_frame or (pages - 1 - move) * page_size < current:
        move = 0
    suffix = blocks - (current + move * page_size) // block_size
    numerator, denominator = keep_ratio
    budget = -(-(numerator * blocks) // denominator)
    if max(prefix + suffix, budget) >= blocks:
        return table, None
    if move:
        last = pages - 1
        start = last - move
        table = torch.cat((table[:, start:last], table[:, :start], table[:, last:]), dim=1)
    return table, (prefix, suffix, max(0, budget - prefix - suffix))


def prepare_bsa(
    context: ARDiffusionPagedForwardContext,
    *,
    tokens_per_frame: int,
    current_start: int,
    sink_tokens: int,
    window_frames: int,
    keep_ratio: tuple[int, int],
) -> tuple[torch.Tensor, tuple[int, int, int] | None]:
    """Use the same plan for all layers of a probe or clean writeback."""
    table = context.block_table
    window = window_frames * tokens_per_frame
    if (
        table is None
        or context.sink_tokens != sink_tokens
        or context.max_video_tokens != window
        or context.kv_cache.spec.reset_at_boundary
        or context.kv_cache.superpage_size
    ):
        raise ValueError("LingBot BSA requires the checkpoint sliding window without superpages.")
    if current_start + context.query_len < window:
        return table, None
    if context.kv_len < window:
        raise ValueError("LingBot BSA expected a full visible KV window.")
    read_table, plan = plan_bsa(
        table,
        page_size=context.block_size,
        tokens_per_frame=tokens_per_frame,
        query_len=context.query_len,
        kv_len=context.kv_len,
        keep_ratio=keep_ratio,
    )
    blocks = -(-context.kv_len // BLOCK_SIZE)
    logger.info_once(
        "LingBot attention: Q=%d KV=%d page=%d BSA plan=%s kept=%d/%d",
        context.query_len,
        context.kv_len,
        context.block_size,
        plan,
        sum(plan) if plan else blocks,
        blocks,
    )
    return read_table, plan
