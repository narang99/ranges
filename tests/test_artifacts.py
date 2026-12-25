import json
from pathlib import Path

import pytest

from ranges import artifacts


def test_a_missing_run_file_names_its_path_and_the_s3_copy(monkeypatch):
    monkeypatch.setenv("RANGES_S3_PREFIX", "s3://bucket/ranges/runs/")
    with pytest.raises(FileNotFoundError) as error:
        artifacts.required(Path("runs/nope/x.safetensors"))
    message = str(error.value)
    assert "runs/nope/x.safetensors" in message and "repository root" in message
    assert "aws s3 sync s3://bucket/ranges/runs/nope/ runs/nope/" in message


def test_a_missing_file_outside_runs_names_no_s3_copy(tmp_path):
    with pytest.raises(FileNotFoundError) as error:
        artifacts.required(tmp_path / "x.safetensors")
    assert "s3" not in str(error.value)


def test_prefix_comes_from_the_repo_env_file(monkeypatch):
    monkeypatch.delenv("RANGES_S3_PREFIX", raising=False)
    assert artifacts.s3_uri("x") == "s3://narang99-private/ranges/runs/x/"


def test_write_json_leaves_no_partial_file(tmp_path):
    path = tmp_path / "new" / "x.json"
    artifacts.write_json(path, {"a": 1})
    with pytest.raises(TypeError):
        artifacts.write_json(path, {"a": object()})
    assert json.loads(path.read_text()) == {"a": 1} and list(path.parent.iterdir()) == [path]
