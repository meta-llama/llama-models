# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# top-level folder for each specific model found within the models/ directory at
# the top-level of this source tree.

import unittest

try:
    import torch

    from llama_models.llama3.args import ModelArgs
    from llama_models.llama3.chat_format import LLMInput, VisionInput
    from llama_models.llama3.generation import Llama3
    from llama_models.llama3.tokenizer import Tokenizer

    HAS_DEPS = True
except ImportError:
    HAS_DEPS = False

IMAGE_TOKEN_IN_MODEL_INPUT = 128256


if HAS_DEPS:

    class RecordingVisionModel(torch.nn.Module):
        """Stands in for CrossAttentionTransformer and records the tokens fed at each position."""

        def __init__(self):
            super().__init__()
            self.params = ModelArgs(max_seq_len=64, max_batch_size=4, vocab_size=128256)
            self.fed = {}

        def compute_vision_tokens_masks(self, **kwargs):
            return None, None, None

        def forward(self, position_ids, tokens, *args):
            for pos in position_ids.tolist():
                self.fed.setdefault(pos, tokens[:, pos].clone())
            return torch.zeros(tokens.shape[0], len(position_ids), self.params.vocab_size)


@unittest.skipUnless(HAS_DEPS, "requires torch and fairscale")
class TestVisionBatchGeneration(unittest.TestCase):
    def setUp(self):
        self.tokenizer = Tokenizer.get_instance()
        self.model = RecordingVisionModel()
        self.generator = Llama3(self.model, self.tokenizer, self.model.params)

        encode = lambda s: self.tokenizer.encode(s, bos=False, eos=False)  # noqa: E731
        bos = self.tokenizer.bos_id
        self.short = [bos] + encode("hi")
        self.long = [bos] + encode("describe this picture please") + [IMAGE_TOKEN_IN_MODEL_INPUT] + encode(" now")
        self.image_pos = self.long.index(IMAGE_TOKEN_IN_MODEL_INPUT)
        # the image token comes after the end of the shorter prompt
        self.assertGreater(self.image_pos, len(self.short))

        self.inputs = [
            LLMInput(tokens=self.short),
            LLMInput(tokens=self.long, vision=VisionInput(mask=[[self.image_pos, -1]], images=[])),
        ]

    def test_image_token_past_shortest_prompt(self):
        results = []
        for step in self.generator.generate(self.inputs, temperature=0, max_gen_len=4):
            results.extend(r for r in step if r.batch_idx == 1)

        # every prompt token reaches the model unchanged
        for pos, token in enumerate(self.long):
            self.assertEqual(self.model.fed[pos][1].item(), token, f"position {pos}")

        image_results = [r for r in results if r.token == IMAGE_TOKEN_IN_MODEL_INPUT]
        self.assertEqual(len(image_results), 1)
        self.assertEqual(image_results[0].text, "<|image|>")

    def test_echo_with_image(self):
        echoed = [
            r
            for step in self.generator.generate(self.inputs[1:], temperature=0, max_gen_len=2, echo=True)
            for r in step
            if r.source == "input"
        ]
        self.assertEqual([r.token for r in echoed], self.long)
        self.assertEqual(echoed[self.image_pos].text, "<|image|>")


if __name__ == "__main__":
    unittest.main()
