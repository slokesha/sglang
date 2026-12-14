# SPDX-License-Identifier: Apache-2.0
"""SGL_XPU_DEEPKLOX_DECODE_MAX_KV routing decision (shapes only, no device)."""

import pytest
import torch
from sgl_kernel import flash_attn


def _kw(pages_per_seq, page_size=64, max_seqlen_q=1, page_table=True, cache_dim=4):
    k_cache = torch.empty((8, page_size, 2, 128)[:cache_dim], device="meta")
    pt = (
        torch.empty((4, pages_per_seq), dtype=torch.int32, device="meta")
        if page_table
        else None
    )
    return dict(k_cache=k_cache, page_table=pt, max_seqlen_q=max_seqlen_q)


@pytest.fixture
def threshold(monkeypatch):
    def set_(v):
        monkeypatch.setattr(flash_attn, "_DEEPKLOX_DECODE_MAX_KV", v)

    return set_


def test_off_by_default(threshold):
    threshold(0)
    assert not flash_attn._decode_on_native_kernel(_kw(1024))


def test_capacity_threshold(threshold):
    threshold(16384)
    assert not flash_attn._decode_on_native_kernel(
        _kw(256)
    )  # 16384 tokens: stays on deepklox
    assert flash_attn._decode_on_native_kernel(_kw(257))
    assert flash_attn._decode_on_native_kernel(_kw(130, page_size=128))


def test_only_single_token_paged_decode(threshold):
    threshold(16384)
    assert not flash_attn._decode_on_native_kernel(_kw(1024, max_seqlen_q=2))
    assert not flash_attn._decode_on_native_kernel(_kw(1024, page_table=False))
    assert not flash_attn._decode_on_native_kernel(_kw(1024, cache_dim=3))
    assert not flash_attn._decode_on_native_kernel({})
