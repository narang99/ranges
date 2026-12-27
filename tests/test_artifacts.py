import json
from pathlib import Path

import pytest

from ranges import artifacts


def test_a_missing_run_file_names_its_path():
    with pytest.raises(FileNotFoundError, match="runs/nope/x.safetensors not found"):
        artifacts.required(Path("runs/nope/x.safetensors"))


def test_write_json_leaves_no_partial_file(tmp_path):
    path = tmp_path / "new" / "x.json"
    artifacts.write_json(path, {"a": 1})
    with pytest.raises(TypeError):
        artifacts.write_json(path, {"a": object()})
    assert json.loads(path.read_text()) == {"a": 1} and list(path.parent.iterdir()) == [path]
