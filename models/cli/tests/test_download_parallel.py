# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# top-level folder for each specific model found within the models/ directory at
# the top-level of this source tree.

import argparse

import pytest

from llama_models.cli.download import ParallelDownloader, setup_download_parser


@pytest.mark.parametrize("value", ["0", "-1"])
def test_max_parallel_rejects_non_positive_values(value: str) -> None:
    parser = argparse.ArgumentParser()
    setup_download_parser(parser)

    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args(["--max-parallel", value])
    assert exc_info.value.code == 2


def test_max_parallel_accepts_positive_value() -> None:
    parser = argparse.ArgumentParser()
    setup_download_parser(parser)

    args = parser.parse_args(["--max-parallel", "2"])
    assert args.max_parallel == 2


@pytest.mark.parametrize("value", [0, -1])
def test_downloader_rejects_non_positive_max_concurrent_downloads(value: int) -> None:
    with pytest.raises(ValueError, match="max_concurrent_downloads must be at least 1"):
        ParallelDownloader(max_concurrent_downloads=value)


@pytest.mark.parametrize("value", [0, -1])
def test_downloader_rejects_non_positive_buffer_size(value: int) -> None:
    with pytest.raises(ValueError, match="buffer_size must be positive"):
        ParallelDownloader(buffer_size=value)


@pytest.mark.parametrize("value", [0, -1])
def test_downloader_rejects_non_positive_timeout(value: int) -> None:
    with pytest.raises(ValueError, match="timeout must be positive"):
        ParallelDownloader(timeout=value)


def test_downloader_accepts_positive_values() -> None:
    downloader = ParallelDownloader(max_concurrent_downloads=1, buffer_size=1, timeout=1)
    assert downloader.max_concurrent_downloads == 1
