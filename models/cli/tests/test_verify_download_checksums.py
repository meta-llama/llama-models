# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# top-level folder for each specific model found within the models/ directory at
# the top-level of this source tree.

from pathlib import Path

import pytest

from llama_models.cli.verify_download import load_checksums


def _write_checklist(tmp_path: Path, contents: str) -> Path:
    checklist = tmp_path / "checklist.chk"
    checklist.write_text(contents)
    return checklist


def test_load_checksums_standard_format(tmp_path: Path) -> None:
    checklist = _write_checklist(tmp_path, "abc123  ./model.pth\ndef456  ./tokenizer.model\n")

    assert load_checksums(checklist) == {"model.pth": "abc123", "tokenizer.model": "def456"}


def test_load_checksums_preserves_hidden_filename(tmp_path: Path) -> None:
    checklist = _write_checklist(tmp_path, "abc123  ./.hidden\n")

    assert load_checksums(checklist) == {".hidden": "abc123"}


def test_load_checksums_single_space_separator(tmp_path: Path) -> None:
    checklist = _write_checklist(tmp_path, "abc123 model.pth\n")

    assert load_checksums(checklist) == {"model.pth": "abc123"}


def test_load_checksums_binary_marker(tmp_path: Path) -> None:
    checklist = _write_checklist(tmp_path, "abc123 *model.pth\n")

    assert load_checksums(checklist) == {"model.pth": "abc123"}


def test_load_checksums_malformed_line_reports_line_number(tmp_path: Path) -> None:
    checklist = _write_checklist(tmp_path, "abc123  ./model.pth\nnot-a-checksum-line\n")

    with pytest.raises(ValueError, match="Malformed checksum line 2"):
        load_checksums(checklist)


@pytest.mark.parametrize("filepath", ["../model.pth", "./../model.pth", "subdir/../../model.pth", "/model.pth"])
def test_load_checksums_rejects_paths_outside_model_dir(tmp_path: Path, filepath: str) -> None:
    checklist = _write_checklist(tmp_path, f"abc123  {filepath}\n")

    with pytest.raises(ValueError, match="Invalid checksum path on line 1"):
        load_checksums(checklist)


def test_load_checksums_rejects_duplicate_entries(tmp_path: Path) -> None:
    checklist = _write_checklist(tmp_path, "abc123  ./model.pth\ndef456  model.pth\n")

    with pytest.raises(ValueError, match="Duplicate checksum entry"):
        load_checksums(checklist)
