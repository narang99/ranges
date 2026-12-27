"""Every script imports, so a renamed library name fails here instead of on a GPU machine."""

import importlib.util
from pathlib import Path

import pytest

SCRIPTS = sorted(Path("scripts").glob("*.py"))


@pytest.mark.parametrize("path", SCRIPTS, ids=str)
def test_script_imports(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    spec.loader.exec_module(importlib.util.module_from_spec(spec))
