# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# top-level folder for each specific model found within the models/ directory at
# the top-level of this source tree.

import math
import os
import socket
import unittest

import torch

from llama_models.llama3.args import ModelArgs
from llama_models.sku_list import all_registered_models, arch_args_1b, arch_args_3b

try:
    import fairscale.nn.model_parallel.initialize as fs_init
    import torch.distributed as dist

    from llama_models.llama3.model import Transformer, precompute_freqs_cis

    HAS_DEPS = True
except ImportError:
    HAS_DEPS = False


def reference_llama3_inv_freq(head_dim: int, theta: float, factor: float) -> torch.Tensor:
    """Llama 3 RoPE scaling, written out per frequency (low_freq_factor=1, high_freq_factor=4, 8192 tokens)."""
    old_context_len, low_freq_factor, high_freq_factor = 8192, 1.0, 4.0
    low_freq_wavelen = old_context_len / low_freq_factor
    high_freq_wavelen = old_context_len / high_freq_factor
    out = []
    for i in range(0, head_dim, 2):
        freq = 1.0 / (theta ** (i / head_dim))
        wavelen = 2 * math.pi / freq
        if wavelen < high_freq_wavelen:
            out.append(freq)
        elif wavelen > low_freq_wavelen:
            out.append(freq / factor)
        else:
            smooth = (old_context_len / wavelen - low_freq_factor) / (high_freq_factor - low_freq_factor)
            out.append((1 - smooth) * freq / factor + smooth * freq)
    return torch.tensor(out, dtype=torch.float32)


def params_json(arch_args: dict) -> dict:
    """The params.json shipped with the checkpoints has no rope scaling factor."""
    return {k: v for k, v in arch_args.items() if k != "rope_scaling_factor"}


class TestRopeScalingFactor(unittest.TestCase):
    def test_llama3_2_1b_and_3b_use_32(self):
        for arch_args in (arch_args_1b(), arch_args_3b()):
            self.assertEqual(ModelArgs(**arch_args).rope_scaling_factor, 32)
            self.assertEqual(ModelArgs(**params_json(arch_args)).rope_scaling_factor, 32)

    def test_every_registered_llama3_model(self):
        small_llama3_2 = {"Llama3.2-1B", "Llama3.2-3B", "Llama3.2-1B-Instruct", "Llama3.2-3B-Instruct"}
        checked = 0
        for model in all_registered_models():
            if not model.model_family.value.startswith("llama3") or not model.arch_args.get("use_scaled_rope"):
                continue
            expected = 32 if model.core_model_id.value in small_llama3_2 else 8
            with self.subTest(model=model.descriptor()):
                self.assertEqual(ModelArgs(**params_json(model.arch_args)).rope_scaling_factor, expected)
            checked += 1
        self.assertGreater(checked, 10)

    def test_explicit_factor_is_kept(self):
        self.assertEqual(ModelArgs(**params_json(arch_args_1b()), rope_scaling_factor=16).rope_scaling_factor, 16)


@unittest.skipUnless(HAS_DEPS, "requires torch and fairscale")
class TestRopeFrequencies(unittest.TestCase):
    def _assert_freqs(self, freqs_cis: torch.Tensor, head_dim: int, theta: float, factor: float):
        expected = reference_llama3_inv_freq(head_dim, theta, factor)
        # freqs_cis[1] = exp(i * 1 * inv_freq)
        torch.testing.assert_close(freqs_cis[1].angle(), expected, rtol=1e-5, atol=1e-7)

    def test_precompute_freqs_cis_1b(self):
        args = ModelArgs(**params_json(arch_args_1b()))
        head_dim = args.dim // args.n_heads
        freqs_cis = precompute_freqs_cis(head_dim, 4, args.rope_theta, args.use_scaled_rope, args.rope_scaling_factor)
        self._assert_freqs(freqs_cis, head_dim, args.rope_theta, 32)

    def test_transformer_uses_rope_scaling_factor(self):
        if not dist.is_initialized():
            with socket.socket() as s:
                s.bind(("127.0.0.1", 0))
                port = s.getsockname()[1]
            os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
            os.environ.setdefault("MASTER_PORT", str(port))
            dist.init_process_group("gloo", rank=0, world_size=1)
        if not fs_init.model_parallel_is_initialized():
            fs_init.initialize_model_parallel(1)

        for factor in (8, 32):
            args = ModelArgs(
                dim=64,
                n_layers=1,
                n_heads=2,
                vocab_size=16,
                rope_theta=500000.0,
                use_scaled_rope=True,
                rope_scaling_factor=factor,
                max_seq_len=8,
                max_batch_size=1,
            )
            model = Transformer(args)
            self._assert_freqs(model.freqs_cis, 32, 500000.0, factor)


if __name__ == "__main__":
    unittest.main()
