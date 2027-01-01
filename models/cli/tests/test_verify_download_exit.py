# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# top-level folder for each specific model found within the models/ directory at
# the top-level of this source tree.

import argparse
import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from llama_models.cli.verify_download import run_verify_cmd


@pytest.fixture
def model_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(
        "llama_models.utils.model_utils.model_local_dir",
        lambda model_id: str(tmp_path),
    )
    return tmp_path


def _run() -> None:
    run_verify_cmd(SimpleNamespace(model_id="test-model"), argparse.ArgumentParser())


def test_all_files_matching_exits_normally(model_dir: Path) -> None:
    contents = b"weights"
    (model_dir / "model.pth").write_bytes(contents)
    digest = hashlib.sha256(contents).hexdigest()
    (model_dir / "checklist.chk").write_text(f"{digest}  ./model.pth\n")

    _run()


def test_hash_mismatch_exits_non_zero(model_dir: Path) -> None:
    (model_dir / "model.pth").write_bytes(b"weights")
    (model_dir / "checklist.chk").write_text(f"{'0' * 64}  ./model.pth\n")

    with pytest.raises(SystemExit) as exc_info:
        _run()
    assert exc_info.value.code == 1


def test_missing_file_exits_non_zero(model_dir: Path) -> None:
    (model_dir / "checklist.chk").write_text(f"{'0' * 64}  ./model.pth\n")

    with pytest.raises(SystemExit) as exc_info:
        _run()
    assert exc_info.value.code == 1


def test_empty_checklist_exits_non_zero(model_dir: Path) -> None:
    (model_dir / "checklist.chk").write_text("")

    with pytest.raises(SystemExit) as exc_info:
        _run()
    assert exc_info.value.code == 1
