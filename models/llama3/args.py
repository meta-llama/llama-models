# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# top-level folder for each specific model found within the models/ directory at
# the top-level of this source tree.

from dataclasses import dataclass
from enum import Enum
from typing import Optional


class QuantizationScheme(Enum):
    int4_weight_int8_dynamic_activation = "int4_weight_int8_dynamic_activation"


@dataclass
class QuantizationArgs:
    scheme: Optional[QuantizationScheme] = None
    group_size: Optional[int] = None
    spinquant: bool = False

    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            if k == "scheme":
                setattr(self, k, QuantizationScheme(v))
            else:
                if hasattr(self, k):
                    setattr(self, k, v)


@dataclass
class LoRAArgs:
    rank: int
    scale: float


@dataclass
class ModelArgs:
    dim: int = 4096
    n_layers: int = 32
    n_heads: int = 32
    n_kv_heads: Optional[int] = None
    vocab_size: int = -1
    multiple_of: int = 256  # make SwiGLU hidden layer size multiple of large power of 2
    ffn_dim_multiplier: Optional[float] = None
    norm_eps: float = 1e-5
    rope_theta: float = 500000
    use_scaled_rope: bool = False
    # Llama 3.1 / 3.3 and the 3.2 vision models use 8; the Llama 3.2 1B and 3B text models use 32.
    # If unset, it is inferred from the architecture (see `default_rope_scaling_factor`).
    rope_scaling_factor: Optional[float] = None

    max_batch_size: int = 32
    max_seq_len: int = 2048

    # vision model params
    vision_chunk_size: int = -1  # image resolution for image models
    vision_max_num_chunks: int = 4
    vision_num_cross_attention_layers: int = -1

    quantization_args: Optional[QuantizationArgs] = None
    lora_args: Optional[LoRAArgs] = None

    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            if k == "lora_args":
                setattr(self, k, LoRAArgs(**v))
            elif k == "quantization_args":
                setattr(self, k, QuantizationArgs(**v))
            elif k == "vision_model" and "cross_attention_adapter" in v:
                self.vision_num_cross_attention_layers = v["cross_attention_adapter"]["num_layers"]
            else:
                if hasattr(self, k):
                    setattr(self, k, v)

        if self.n_kv_heads is None:
            self.n_kv_heads = self.n_heads
        if self.use_scaled_rope and self.rope_scaling_factor is None:
            self.rope_scaling_factor = default_rope_scaling_factor(self)
        assert self.n_kv_heads <= self.n_heads
        assert self.n_heads % self.n_kv_heads == 0
        assert self.dim % self.n_heads == 0


# (dim, n_layers) of the Llama 3.2 1B and 3B text models. Their params.json files were shipped
# without a rope scaling factor, but these models use 32 (as in their Hugging Face config.json),
# not the factor 8 used by every other Llama 3 model with scaled RoPE.
_LLAMA3_2_SMALL_TEXT_MODEL_SHAPES = {(2048, 16), (3072, 28)}


def default_rope_scaling_factor(args: "ModelArgs") -> float:
    if (args.dim, args.n_layers) in _LLAMA3_2_SMALL_TEXT_MODEL_SHAPES:
        return 32.0
    return 8.0
