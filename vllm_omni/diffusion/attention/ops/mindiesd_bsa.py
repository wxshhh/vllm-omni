# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Explicit 128-token block masks for the MindIE-SD BSA operator."""

from __future__ import annotations

import torch

BLOCK_SIZE = 128


def require_mindiesd_bsa(device: torch.device) -> None:
    from vllm_omni.platforms.npu import is_a5

    if not is_a5(device):
        raise ValueError("MindIE-SD BF16 block-sparse attention requires an Ascend A5 NPU")
    try:
        from mindiesd.layers import _custom_ops  # noqa: F401

        torch.ops.mindiesd.block_sparse_attention
    except (ImportError, AttributeError, OSError) as exc:
        raise ImportError("MindIE-SD with block_sparse_attention is required for NPU BSA.") from exc


def native_mask_forward(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    mask: torch.Tensor,
    scale: float,
    inner_precise: int,
) -> torch.Tensor:
    """Run one rectangular BSA over BSND inputs with an explicit per-head keep mask."""
    from mindiesd.layers import _custom_ops  # noqa: F401

    out, _ = torch.ops.mindiesd.block_sparse_attention(
        query=query.transpose(1, 2).contiguous(),
        key=key.transpose(1, 2).contiguous(),
        value=value.transpose(1, 2).contiguous(),
        block_sparse_mask=mask.to(torch.int8).contiguous(),
        block_shape=[BLOCK_SIZE, BLOCK_SIZE],
        q_input_layout="BNSD",
        kv_input_layout="BNSD",
        num_key_value_heads=query.shape[2],
        scale_value=scale,
        inner_precise=inner_precise,
        actual_seq_lengths=[query.shape[1]],
        actual_seq_lengths_kv=[key.shape[1]],
        softmax_lse_flag=0,
    )
    return out.transpose(1, 2)


def mindiesd_block_sparse_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    block_map: torch.Tensor,
    block_sizes: torch.Tensor | None,
    softmax_scale: float,
) -> torch.Tensor:
    """Attend to one packed sequence. A short final tile is bounded by the tensor lengths."""
    from .block_sparse import validate_softmax_scale

    validate_softmax_scale(softmax_scale)
    if block_sizes is not None:
        raise ValueError("MindIE-SD BSA requires packed inputs without per-block padding")
    if query.ndim != 4 or key.ndim != 4 or query.size(0) != 1 or min(query.shape) < 1 or key.size(1) < 1:
        raise ValueError("MindIE-SD BSA requires nonempty BSHD inputs with batch size one")
    if key.shape != value.shape or query.shape[0] != key.shape[0] or query.shape[2:] != key.shape[2:]:
        raise ValueError("MindIE-SD BSA requires matching Q/K/V heads and K/V shapes")
    if (
        key.dtype != query.dtype
        or value.dtype != query.dtype
        or any(t.device != query.device for t in (key, value, block_map))
    ):
        raise ValueError("MindIE-SD BSA requires matching Q/K/V dtypes and a common device")
    rows = -(-query.size(1) // BLOCK_SIZE)
    cols = -(-key.size(1) // BLOCK_SIZE)
    if block_map.dtype != torch.bool or block_map.shape != (1, query.size(2), rows, cols):
        raise ValueError("MindIE-SD BSA requires a boolean [1,H,Qblocks,Kblocks] block map")
    return native_mask_forward(query, key, value, block_map, softmax_scale, inner_precise=4).contiguous()
