# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# top-level folder for each specific model found within the models/ directory at
# the top-level of this source tree.

import os
import socket
import unittest
from unittest import mock

import torch

try:
    import fairscale.nn.model_parallel.initialize as fs_init
    import torch.distributed as dist

    from llama_models.llama4.args import ModelArgs
    from llama_models.llama4.datatypes import TransformerInput
    from llama_models.llama4.model import Transformer, create_chunked_attention_mask

    HAS_DEPS = True
except ImportError:
    HAS_DEPS = False


def _init_model_parallel():
    if not dist.is_initialized():
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", str(port))
        dist.init_process_group("gloo", rank=0, world_size=1)
    if not fs_init.model_parallel_is_initialized():
        fs_init.initialize_model_parallel(1)


@unittest.skipUnless(HAS_DEPS, "requires torch and fairscale")
class TestChunkedAttentionMask(unittest.TestCase):
    def test_matches_reference_without_cache(self):
        mask = create_chunked_attention_mask(6, 2, torch.device("cpu"))
        expected = torch.tensor(
            [
                [1, 0, 0, 0, 0, 0],
                [1, 1, 0, 0, 0, 0],
                [0, 0, 1, 0, 0, 0],
                [0, 0, 1, 1, 0, 0],
                [0, 0, 0, 0, 1, 0],
                [0, 0, 0, 0, 1, 1],
            ],
            dtype=torch.bool,
        )
        self.assertTrue(torch.equal(mask, expected))

    def test_offset_rows_match_full_mask(self):
        full = create_chunked_attention_mask(10, 4, torch.device("cpu"))
        for start_pos in range(10):
            for seqlen in range(1, 10 - start_pos + 1):
                mask = create_chunked_attention_mask(seqlen, 4, torch.device("cpu"), start_pos=start_pos)
                self.assertEqual(mask.shape, (seqlen, start_pos + seqlen))
                self.assertTrue(torch.equal(mask, full[start_pos : start_pos + seqlen, : start_pos + seqlen]))


@unittest.skipUnless(HAS_DEPS, "requires torch and fairscale")
class TestKVCacheConsistency(unittest.TestCase):
    """Decoding with the KV cache must give the same logits as one full forward pass."""

    def setUp(self):
        _init_model_parallel()
        # The reference model allocates its KV cache with `.cuda()`; keep it on CPU here.
        patcher = mock.patch.object(torch.Tensor, "cuda", lambda self, *args, **kwargs: self)
        patcher.start()
        self.addCleanup(patcher.stop)

        torch.manual_seed(0)
        args = ModelArgs(
            dim=32,
            n_layers=2,
            n_heads=4,
            n_kv_heads=2,
            vocab_size=64,
            attention_chunk_size=4,
            nope_layer_interval=2,  # layer 0: chunked RoPE layer, layer 1: global NoPE layer
            max_seq_len=32,
            max_batch_size=1,
        )
        self.model = Transformer(args)
        for p in self.model.parameters():
            torch.nn.init.normal_(p, std=0.2)
        self.tokens = torch.randint(0, args.vocab_size, (1, 12))

    def _forward(self, tokens, start_pos):
        return self.model(TransformerInput(tokens=tokens, tokens_position=start_pos)).logits

    def test_single_token_decode_past_first_chunk(self):
        full = self._forward(self.tokens, 0)

        outputs = [self._forward(self.tokens[:, :3], 0)]
        for pos in range(3, self.tokens.shape[1]):
            outputs.append(self._forward(self.tokens[:, pos : pos + 1], pos))
        incremental = torch.cat(outputs, dim=1)

        torch.testing.assert_close(incremental, full, rtol=1e-4, atol=1e-4)

    def test_multi_token_step_with_cache(self):
        full = self._forward(self.tokens, 0)

        first = self._forward(self.tokens[:, :6], 0)
        second = self._forward(self.tokens[:, 6:], 6)

        torch.testing.assert_close(torch.cat([first, second], dim=1), full, rtol=1e-4, atol=1e-4)


if __name__ == "__main__":
    unittest.main()
