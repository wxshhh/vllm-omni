# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU checks for packed pooling and explicit MindIE-SD provider selection."""

import sys

import pytest
import torch

from vllm_omni.diffusion.attention.ops.block_sparse import (
    block_sparse_attn_bshd,
    mean_pool_tiles,
    resolve_block_sparse_provider,
)
from vllm_omni.platforms import npu

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.mark.parametrize("length", [1, 127, 128, 129, 4680])
def test_packed_pooling_matches_padded_tiles(length):
    x = torch.randn(2, length, 3, 4, dtype=torch.bfloat16)
    sizes = (length - torch.arange(0, length, 128)).clamp_max(128)
    padded = torch.nn.functional.pad(x, (0, 0, 0, 0, 0, -length % 128))
    expected = torch.stack([chunk.float().mean(1) for chunk in x.split(128, dim=1)], dim=2)
    torch.testing.assert_close(mean_pool_tiles(x, None, 128), expected)
    torch.testing.assert_close(mean_pool_tiles(padded, sizes, 128), expected)


@pytest.mark.parametrize(
    "precision,dtype,dim,tile",
    [
        ("sage", torch.bfloat16, 128, 128),
        ("bf16", torch.float16, 128, 128),
        ("bf16", torch.bfloat16, 64, 128),
        ("bf16", torch.bfloat16, 128, 64),
    ],
)
def test_unsupported_mindiesd_formats_fail_before_import(precision, dtype, dim, tile):
    with pytest.raises(ValueError, match="BF16.*128"):
        resolve_block_sparse_provider("mindiesd", precision, torch.device("cpu"), dtype, dim, tile)


def test_explicit_mindiesd_checks_device_and_dependency(monkeypatch):
    args = ("mindiesd", "bf16", torch.device("cpu"), torch.bfloat16, 128, 128)
    with pytest.raises(ValueError, match="A5"):
        resolve_block_sparse_provider(*args)
    monkeypatch.setattr(npu, "is_a5", lambda device: True)
    monkeypatch.setitem(sys.modules, "mindiesd.layers", None)
    with pytest.raises(ImportError, match="block_sparse_attention"):
        resolve_block_sparse_provider(*args)


def test_mindiesd_rejects_invalid_packed_metadata(monkeypatch):
    from vllm_omni.diffusion.attention.ops import block_sparse

    monkeypatch.setattr(block_sparse, "resolve_block_sparse_provider", lambda *args: "mindiesd")
    q = torch.ones(1, 128, 1, 128, dtype=torch.bfloat16)
    mask = torch.ones(1, 1, 1, 1, dtype=torch.bool)
    with pytest.raises(ValueError, match="per-block"):
        block_sparse_attn_bshd(q, q, q, mask, torch.tensor([5]), 0.1, provider="mindiesd", block_size=128)
    with pytest.raises(ValueError, match="boolean"):
        block_sparse_attn_bshd(q, q, q, mask.to(torch.int8), None, 0.1, provider="mindiesd", block_size=128)
