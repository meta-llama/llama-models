# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# top-level folder for each specific model found within the models/ directory at
# the top-level of this source tree.

import pytest

from llama_models.checkpoint import map_mp_rank


@pytest.mark.parametrize(
    ("old_mp_size", "new_mp_size", "new_mp_rank", "expected"),
    [
        (2, 4, 0, [0]),
        (2, 4, 1, [0]),
        (2, 4, 2, [1]),
        (4, 2, 0, [0, 1]),
        (4, 2, 1, [2, 3]),
        (4, 4, 3, [3]),
    ],
)
def test_map_mp_rank_valid_mappings(old_mp_size: int, new_mp_size: int, new_mp_rank: int, expected: list[int]) -> None:
    assert map_mp_rank(old_mp_size, new_mp_size, new_mp_rank) == expected


@pytest.mark.parametrize(
    ("old_mp_size", "new_mp_size", "new_mp_rank"),
    [
        (4, 2, 5),
        (4, 2, 2),
        (2, 4, -1),
        (2, 4, 4),
    ],
)
def test_map_mp_rank_rejects_out_of_range_rank(old_mp_size: int, new_mp_size: int, new_mp_rank: int) -> None:
    with pytest.raises(ValueError, match="new_mp_rank must satisfy"):
        map_mp_rank(old_mp_size, new_mp_size, new_mp_rank)


@pytest.mark.parametrize(
    ("old_mp_size", "new_mp_size", "new_mp_rank"),
    [
        (0, 2, 0),
        (2, 0, 0),
        (-2, 2, 0),
        (2, -2, 0),
    ],
)
def test_map_mp_rank_rejects_non_positive_sizes(old_mp_size: int, new_mp_size: int, new_mp_rank: int) -> None:
    with pytest.raises(ValueError, match="must be positive"):
        map_mp_rank(old_mp_size, new_mp_size, new_mp_rank)
