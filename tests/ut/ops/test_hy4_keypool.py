# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from vllm_ascend.ascend_config import AscendConfig
from vllm_ascend.ops import hy4_keypool


class TestHy4IndexPool(unittest.TestCase):
    def test_opt_in_config_and_legacy_default(self):
        for enabled in (False, True):
            config = AscendConfig(
                sparse_kv_offload_config=SimpleNamespace(enabled=False),
                hy4_index_pool_config={"enable_keypool": enabled, "enable_pki": enabled},
            )
            with patch.object(hy4_keypool, "get_ascend_config", return_value=config):
                self.assertEqual(hy4_keypool.keypool_enabled(), enabled)
                self.assertEqual(hy4_keypool.pki_enabled(), enabled)
        with patch.object(hy4_keypool, "get_ascend_config", side_effect=RuntimeError):
            self.assertFalse(hy4_keypool.keypool_enabled())
            self.assertFalse(hy4_keypool.pki_enabled())

    def test_pki_admission_for_expanded_paged_geometry(self):
        query = torch.zeros((16 * 6, 16, 128), dtype=torch.bfloat16)
        pages = torch.empty((2, 16, 1, 128), dtype=torch.float8_e4m3fn)
        table = torch.zeros((16, 16384), dtype=torch.int32)
        config = SimpleNamespace(hy4_index_pool_config=SimpleNamespace(enable_pki=True))
        with (
            patch.object(hy4_keypool, "get_ascend_config", return_value=config),
            patch.object(hy4_keypool, "is_950", return_value=True),
        ):
            self.assertTrue(hy4_keypool.supports_decode_pki(query, pages, table, 262144, 4))
            self.assertFalse(hy4_keypool.supports_decode_pki(query, pages, table, 262145, 4))
            self.assertFalse(
                hy4_keypool.supports_decode_pki(query, pages, torch.zeros((16, 16385), dtype=torch.int32), 262144, 4)
            )

    def test_pool_adapter_preserves_parameters_and_fp32_inputs(self):
        raw = torch.arange(2 * 4 * 128, dtype=torch.float32).reshape(2, 128, 4).transpose(1, 2)
        wk = torch.eye(128)
        gate = torch.zeros_like(wk)
        ape = torch.zeros((4, 128))
        expected = raw.mean(dim=1)

        def pool(hidden, value_projection, gate_projection, position_bias, **kwargs):
            self.assertEqual(hidden.shape, (1, 8, 128))
            self.assertTrue(hidden.is_contiguous())
            self.assertEqual(hidden.dtype, torch.float32)
            self.assertIs(value_projection, wk)
            self.assertIs(gate_projection, gate)
            self.assertIs(position_bias, ape)
            self.assertEqual(kwargs["cmp_ratio"], 4)
            return hidden.reshape(2, 4, 128).mean(dim=1).unsqueeze(0)

        module = SimpleNamespace(hy_v4=SimpleNamespace(key_pool_norm=pool))
        with patch.dict(sys.modules, {"flashinfer": module}):
            torch.testing.assert_close(hy4_keypool.pool_complete_groups(raw, wk, gate, ape), expected)
