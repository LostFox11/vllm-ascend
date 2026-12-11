# SPDX-License-Identifier: Apache-2.0
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.models.hy_v4_flash import ring


@pytest.mark.parametrize("page", [64, 128])
def test_paged_swa_reuses_plan_but_reads_each_layers_pages(monkeypatch, page):
    metadata = Mock(return_value=object())
    flash = Mock(return_value=(torch.zeros(4, 6, 64, 512), None))
    ops = SimpleNamespace(flash_mla=flash, flash_mla_metadata=metadata)
    monkeypatch.setitem(sys.modules, "cann_ops_transformer.ops", ops)
    lengths = torch.tensor([0, 517, 580, 133141])
    table = torch.arange(4096, dtype=torch.int32).repeat(4, 1)
    q = torch.zeros(24, 64, 576)
    pool = torch.empty(4096, page, 1, 576, device="meta")
    shared = {}
    for mapping in (table, table.flip(1)):
        result = ring.attend(q, pool, mapping, lengths, page, torch.zeros(64), 0.04, shared)
        assert result.shape == (24, 64, 512)
        args, kw = flash.call_args
        assert args[1].untyped_storage() is pool.untyped_storage()
        assert (kw["mask_mode"], kw["win_left"], kw["win_right"]) == (4, 511, 0)
        assert kw["metadata"] is metadata.return_value
        for i, n in enumerate(lengths.tolist()):
            end = max(6, n)
            first = max(0, end - 517) // page
            expected = mapping[i, first : (end + page - 1) // page]
            assert torch.equal(kw["block_table"][i, : expected.numel()], expected)
            assert kw["cache_seqlens"][i] == end - first * page
    metadata.assert_called_once()
    assert flash.call_args_list[0].kwargs["attn_mask"] is flash.call_args_list[1].kwargs["attn_mask"]
    ring.attend(q, pool, table, lengths, page, torch.zeros(64), 0.04, {})
    assert metadata.call_count == 2
