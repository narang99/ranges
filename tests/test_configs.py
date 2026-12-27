"""Every YAML under experiments/ is valid for the script it belongs to."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from ranges.config import (
    AttentionSwapRunConfig,
    BandArm,
    BandTrainingRunConfig,
    BenchmarkRunConfig,
    EvaluationConfig,
    HeldoutRunConfig,
    LayerRange,
    OutputMapRunConfig,
    PolesRunConfig,
    load_run_config,
)

CONFIG_OF_PREFIX = {
    "poles": PolesRunConfig,
    "train": BandTrainingRunConfig,
    "train_map": OutputMapRunConfig,
    "heldout": HeldoutRunConfig,
    "benchmarks": BenchmarkRunConfig,
    "attention_swap": AttentionSwapRunConfig,
}
CONFIGS = sorted(Path("experiments").glob("*/*.yaml"))


def config_class_of(path: Path) -> type:
    """The class of the longest prefix of the file name, so `train_map.yaml` is not read as `train`."""
    prefixes = [prefix for prefix in CONFIG_OF_PREFIX if path.stem == prefix or path.stem.startswith(prefix + "_")]
    return CONFIG_OF_PREFIX[max(prefixes, key=len)]


@pytest.mark.parametrize("path", CONFIGS, ids=str)
def test_experiment_config_is_valid(path):
    config_class = config_class_of(path)
    cfg = load_run_config(config_class, ["--config", str(path)])
    assert cfg.model.revision is not None, "pin the model revision"
    for benchmark in getattr(cfg, "benchmarks", []):
        assert benchmark.kind != "humaneval" or benchmark.problems.exists()


def test_there_are_configs():
    assert CONFIGS


def test_command_line_overrides_the_yaml():
    argv = ["--config", "experiments/open-start/train.yaml", "--seed", "3", "--training.micro-batch-size", "4"]
    cfg = load_run_config(BandTrainingRunConfig, argv)
    assert cfg.seed == 3 and cfg.training.micro_batch_size == 4
    assert cfg.training.lr == 0.005, "the rest of the section keeps its YAML values"


def test_the_environment_does_not_change_a_config(monkeypatch):
    monkeypatch.setenv("DEVICE", "tpu")
    assert EvaluationConfig(run_id="x").device == "cuda"


def test_arm_names_are_unique_and_never_intact():
    arm = BandArm(name="a", thresholds="x")
    with pytest.raises(ValidationError):
        EvaluationConfig(run_id="x", bands=[arm, arm])
    with pytest.raises(ValidationError):
        EvaluationConfig(run_id="x", bands=[arm.model_copy(update={"name": "intact"})])


def test_layer_range():
    assert LayerRange(start=1).layers(4) == [1, 2, 3]
    with pytest.raises(ValueError):
        LayerRange(start=2, stop=5).layers(4)
