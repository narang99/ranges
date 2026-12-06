from pathlib import Path

import pytest

from ranges import artifacts


def test_missing_artifact_names_path_root_and_s3(monkeypatch):
    monkeypatch.setenv("RANGES_S3_PREFIX", "s3://bucket/ranges/runs/")
    with pytest.raises(FileNotFoundError) as error:
        artifacts.required(Path("runs/nope/x.safetensors"), "nope", "some.yaml")
    message = str(error.value)
    assert "runs/nope/x.safetensors" in message
    assert "repository root" in message
    assert "some.yaml" in message
    assert "aws s3 sync s3://bucket/ranges/runs/nope/ runs/nope/" in message


def test_prefix_comes_from_the_repo_env_file(monkeypatch):
    monkeypatch.delenv("RANGES_S3_PREFIX", raising=False)
    assert artifacts.s3_uri("x") == "s3://narang99-private/ranges/runs/x/"
