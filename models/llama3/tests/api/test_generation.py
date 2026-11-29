# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# top-level folder for each specific model found within the models/ directory at
# the top-level of this source tree.

import math
import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from llama_models.datatypes import RawMediaItem, RawMessage, RawTextItem
from llama_models.llama3.chat_format import LLMInput
from llama_models.llama3.generation import Llama3
from llama_models.llama3.model import Transformer

THIS_DIR = Path(__file__).parent


@pytest.mark.parametrize("prompts", [[[1, 2, 1]], [[1], [1, 2, 1]]], ids=["single", "mixed-length"])
@pytest.mark.parametrize("logprobs", [True, False])
def test_echo_prompt_logprobs(prompts, logprobs):
    params = SimpleNamespace(max_seq_len=32, max_batch_size=2)
    model = Mock(spec=Transformer)
    model.params = params
    model.forward.side_effect = lambda tokens, start_pos: torch.zeros((*tokens.shape, 4), device=tokens.device)
    tokenizer = SimpleNamespace(pad_id=-1, stop_tokens=[3], decode=str, special_tokens={"<|image|>": 128256})
    llama = Llama3(model, tokenizer, params)

    steps = list(
        llama.generate(
            [LLMInput(tokens=prompt) for prompt in prompts],
            temperature=0,
            max_gen_len=1,
            echo=True,
            logprobs=logprobs,
        )
    )

    prompt_steps = max(map(len, prompts))
    first_output = min(map(len, prompts))
    assert len(steps) == prompt_steps + prompt_steps - first_output + 1
    for index, batch in enumerate(steps[:prompt_steps]):
        for result, prompt in zip(batch, prompts, strict=True):
            assert result.source == "input"
            if index >= len(prompt):
                assert result.token == tokenizer.pad_id
                assert result.ignore_token
                assert result.logprobs == ([0.0] if logprobs else None)
            else:
                assert result.token == prompt[index]
                assert not result.ignore_token
                if logprobs and index > 0:
                    assert result.logprobs == pytest.approx([-math.log(4)])
                elif not logprobs:
                    assert result.logprobs is None

    for index, batch in enumerate(steps[prompt_steps:], start=first_output):
        for result, prompt in zip(batch, prompts, strict=True):
            assert result.source == "output"
            assert result.ignore_token == (index < len(prompt))
    assert steps[-1][-1].token == 0
    assert steps[-1][-1].logprobs == (pytest.approx([-math.log(4)]) if logprobs else None)


def get_device():
    if "DEVICE" in os.environ:
        return os.environ["DEVICE"]

    if torch.cuda.is_available():
        return "cuda"
    elif torch.xpu.is_available():
        return "xpu"
    return ""


def build_generator(env_var: str, device: str):
    if env_var not in os.environ:
        raise ValueError(f"{env_var} must be specified for this test")

    os.environ["RANK"] = "0"
    os.environ["WORLD_SIZE"] = "1"
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "29501"
    return Llama3.build(ckpt_dir=os.environ[env_var], max_seq_len=128, max_batch_size=1, world_size=1, device=device)


class TestTextModelInference(unittest.TestCase):
    device = "cpu"

    @classmethod
    def setUpClass(cls):
        cls.generator = build_generator("TEXT_MODEL_CHECKPOINT_DIR", cls.device)

    def test_run_generation(self):
        dialogs = [
            [
                RawMessage(role="system", content="Always answer with Haiku"),
                RawMessage(role="user", content="I am going to Paris, what should I see?"),
            ],
            [
                RawMessage(role="system", content="Always answer with emojis"),
                RawMessage(role="user", content="How to go from Beijing to NY?"),
            ],
        ]
        for dialog in dialogs:
            batch = [dialog]
            out_message = []
            for token_results in self.__class__.generator.chat_completion(
                batch,
                temperature=0,
                logprobs=True,
            ):
                result = token_results[0]
                if result.finished:
                    break
                out_message += [result]
                self.assertTrue(len(result.text) > 0)
            # assert at least 10 tokens
            self.assertTrue(len(out_message) > 10)


@pytest.mark.skipif(get_device() == "", reason="No device available and none specified")
class TestTextModelInferenceOnDevice(TestTextModelInference):
    device = get_device()


class TestVisionModelInference(unittest.TestCase):
    device = "cpu"

    @classmethod
    def setUpClass(cls):
        cls.generator = build_generator("VISION_MODEL_CHECKPOINT_DIR", cls.device)

    @unittest.skip("Disabling vision model test")
    @pytest.mark.skip(reason="Disabling vision model test")
    def test_run_generation(self):
        with open(THIS_DIR.parent.parent.parent / "resources/dog.jpg", "rb") as f:
            img = f.read()

        dialogs = [
            [
                RawMessage(
                    role="user",
                    content=[
                        RawMediaItem(data=img),
                        RawTextItem(text="Describe this image in two sentences"),
                    ],
                )
            ],
            [
                RawMessage(
                    role="user",
                    content="what is the recipe of mayonnaise in two sentences?",
                )
            ],
        ]

        for dialog in dialogs:
            batch = [dialog]
            out_message = []
            for token_results in self.__class__.generator.chat_completion(
                batch,
                temperature=0,
                logprobs=True,
            ):
                result = token_results[0]
                if result.finished:
                    break
                out_message += [result]
                self.assertTrue(len(result.text) > 0)
            # assert at least 10 tokens
            self.assertTrue(len(out_message) > 10)


@pytest.mark.skipif(get_device() == "", reason="No device available and none specified")
class TestVisionModelInferenceOnDevice(TestVisionModelInference):
    device = get_device()
