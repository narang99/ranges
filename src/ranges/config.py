"""Typed YAML settings of every script. A flag on the command line overrides the YAML value."""

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict

Writer = Literal["mlp", "attention"]


class Section(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ModelConfig(Section):
    name: str = "Qwen/Qwen3-0.6B-Base"
    revision: str | None = None
    dtype: Literal["auto", "bfloat16", "float16", "float32"] = Field(
        "auto", description="auto: float32 on CPU, bfloat16 elsewhere. A T4 has no bfloat16: use float32 or float16."
    )


class CorpusConfig(Section):
    name: str
    path: str
    config: str | None = None
    revision: str | None = None
    split: str = "train"
    field: str = "text"
    tokens: int = Field(gt=0)
    skip_tokens: int = Field(0, ge=0, description="Pass over the windows a run with this many tokens would take.")
    data_files: str | None = Field(
        None, description="A local file for a generic loader, e.g. path `json` with data_files `texts.jsonl`."
    )


class TextSample(Section):
    corpora: list[CorpusConfig] = Field(min_length=1)
    window: int = Field(256, ge=2)
    min_window: int = Field(32, ge=2)
    batch_size: int = Field(4, gt=0)
    seed: int = Field(0, description="Shuffles the documents of each corpus.")

    @model_validator(mode="after")
    def check_corpora(self) -> "TextSample":
        if self.window < self.min_window:
            raise ValueError("Expected window >= min_window")
        names = [corpus.name for corpus in self.corpora]
        if len(set(names)) != len(names):
            raise ValueError("Corpus names must be unique")
        return self


class LayerRange(Section):
    start: int = Field(0, ge=0)
    stop: int | None = Field(None, gt=0, description="Exclusive. Omit to go up to the last layer.")

    def layers(self, n_layers: int) -> list[int]:
        stop = n_layers if self.stop is None else self.stop
        if not self.start < stop <= n_layers:
            raise ValueError(f"Layer range [{self.start}, {stop}) is empty or outside the model's {n_layers} layers")
        return list(range(self.start, stop))


class RunConfig(BaseSettings):
    model_config = SettingsConfigDict(extra="forbid", cli_kebab_case=True)

    config: Path | None = None
    run_id: str
    model: ModelConfig = ModelConfig()
    device: str = "cuda"
    writer: Writer = "mlp"
    layers: LayerRange = LayerRange()
    results_dir: Path = Path("runs")

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        """Keep settings reproducible when a shell happens to set MODEL or DEVICE."""
        return (init_settings,)

    @property
    def result_dir(self) -> Path:
        return self.results_dir / self.run_id


def load_run_config[Config: RunConfig](config_class: type[Config], argv: Sequence[str]) -> Config:
    """Use the YAML values as defaults, with explicit command-line flags on top."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--config", type=Path)
    known, _ = parser.parse_known_args(argv)
    values = yaml.safe_load(known.config.read_text()) if known.config else {}
    return config_class(_cli_parse_args=list(argv), **(values or {}))


class PolesRunConfig(RunConfig):
    text: TextSample
    percentile_step: float | None = Field(
        0.5,
        gt=0,
        le=50,
        description="Also save each neuron's value every this many percentile points, p0 to p100, so learned "
        "thresholds can be read as percentiles. None: skip.",
    )


class BandTraining(Section):
    """The schedules of `ranges.training.train`. Lengths are in epochs, thresholds in widths (see `ranges.gate`)."""

    epochs: int = Field(30, gt=0)
    lr: float = Field(0.005, gt=0)
    warmup_epochs: float = Field(1, ge=0, description="Linear rise of the lr from 0. A cosine to 0 follows.")
    sparsity_weight: float = Field(ge=0, description="Weight of the kept share, next to the KL.")
    sparsity_ramp_epochs: float = Field(10, ge=0, description="Linear rise of the sparsity weight from 0.")
    kernel_width: float = Field(0.02, gt=0, description="Final gradient window around a threshold.")
    kernel_width_start: float = Field(
        0.4,
        gt=0,
        description="First gradient window. A wide one hears many cells per batch: a less noisy push, but not a local one.",
    )
    kernel_anneal_epochs: float = Field(10, ge=0, description="Geometric shrink of the gradient window.")
    early_epochs: int = Field(3, ge=0)
    early_batches_per_step: int = Field(
        4, ge=1, description="Batches averaged into one optimizer step during the first `early_epochs` epochs."
    )
    micro_batch_size: int | None = Field(
        None, gt=0, description="Rows per forward pass, to save memory. The gradient still covers the whole batch."
    )
    log_every: int = Field(10, gt=0)
    snapshot_every_epochs: int | None = Field(
        None, gt=0, description="Also save the thresholds every this many epochs, as thresholds_epoch<N>.safetensors."
    )


class BandTrainingRunConfig(RunConfig):
    poles: Path = Field(description="A calibration: p50 is the replacement, p95 - p5 the unit of width.")
    text: TextSample
    training: BandTraining
    seed: int = Field(0, description="Shuffles the training windows once. Every epoch repeats that order.")


class BandArm(Section):
    """One band per neuron. The default names read a trained gate; p5, p95 and p50 read a fixed band off the poles."""

    name: str
    thresholds: Path
    low: str = "lo"
    high: str = "hi"
    replacement: str = "replacement"


class TopKArm(Section):
    """Per token, keep the `k` writer units with the largest absolute value (arXiv 2610.24521)."""

    name: str
    k: int = Field(gt=0)
    medians: Path | None = Field(None, description="A poles file: dropped units get its `p50`. None: 0, as in the paper.")
    output_map: Path | None = Field(
        None, description="Trained maps on the writer's output (`scripts/train_output_map.py`). None: no map."
    )

    @model_validator(mode="after")
    def check_map_fill(self) -> "TopKArm":
        if self.output_map is not None and self.medians is not None:
            raise ValueError("A trained output map is trained with zero fill. Leave out `medians`")
        return self


class OutputMapTraining(Section):
    """A map per layer after top-k MLP neurons, trained on FVU plus KL. See `ranges.output_map`."""

    k: int = Field(gt=0)
    lr: float = Field(0.003, gt=0)
    warmup_steps: int = Field(50, ge=0)
    batches_per_step: int = Field(4, gt=0, description="Text batches averaged into one optimizer step.")
    max_steps: int | None = Field(None, gt=0, description="Stop early, for learning rate pilots. None: all the text once.")
    validation_windows: int = Field(64, gt=0, description="Windows held out from the end of each corpus.")
    validate_every: int = Field(50, gt=0)
    autocast: bool = Field(True, description="bfloat16 autocast in training. Validation runs in the model's dtype.")


class OutputMapRunConfig(RunConfig):
    text: TextSample
    training: OutputMapTraining
    seed: int = Field(0, description="Shuffles the training windows once.")


class EvaluationConfig(RunConfig):
    bands: list[BandArm] = []
    top_k: list[TopKArm] = []
    snapshots_of: Path | None = Field(
        None, description="A training run's folder. Each of its thresholds_epoch<N>.safetensors is an arm `epoch <N>`."
    )

    @model_validator(mode="after")
    def check_arm_names(self) -> "EvaluationConfig":
        names = [arm.name for arm in [*self.bands, *self.top_k]]
        if len(set(names)) != len(names) or "intact" in names:
            raise ValueError("Arm names must be unique and may not be 'intact'")
        return self


class HeldoutRunConfig(EvaluationConfig):
    text: TextSample


class BenchmarkSample(Section):
    """Which items of a benchmark are scored: a fixed random subsample, the same for every arm."""

    n_items: int | None = Field(None, ge=2, description="None: every item of the split")
    seed: int = 0
    batch_size: int = Field(16, gt=0)


class Mmlu(BenchmarkSample):
    """MMLU (`cais/mmlu`), lm-eval's prompt: subject header, question, lettered choices, ` A` to ` D` scored."""

    kind: Literal["mmlu"] = "mmlu"
    shots: int = Field(0, ge=0, le=5, description="examples from the subject's dev split before each question")


class Arc(BenchmarkSample):
    """ARC (`allenai/ai2_arc`), lm-eval's prompt: `Question: ...\\nAnswer:`, each choice's text scored."""

    kind: Literal["arc"] = "arc"
    subset: Literal["easy", "challenge"]


class HellaSwag(BenchmarkSample):
    """HellaSwag (`Rowan/hellaswag`, validation), lm-eval's preprocessing: each ending scored after the context."""

    kind: Literal["hellaswag"] = "hellaswag"


class WinoGrande(BenchmarkSample):
    """WinoGrande (`allenai/winogrande`, xl, validation), lm-eval's partial scoring: the shared rest of the sentence
    is scored after each option."""

    kind: Literal["winogrande"] = "winogrande"


class Gsm8k(BenchmarkSample):
    """GSM8K (`openai/gsm8k`), lm-eval's 5-shot prompt, greedy generation, strict and flexible answer match."""

    kind: Literal["gsm8k"] = "gsm8k"
    shots: int = Field(5, ge=0)
    max_new_tokens: int = Field(256, gt=0)


class HumanEval(BenchmarkSample):
    """HumanEval problems from a JSONL file, greedy completion of the body, pass/fail by the unit tests."""

    kind: Literal["humaneval"] = "humaneval"
    problems: Path
    max_new_tokens: int = Field(512, gt=0)
    test_timeout: float = Field(10.0, gt=0, description="seconds per problem's tests")


class HumanEvalPlus(BenchmarkSample):
    """HumanEval+ (`evalplus/humanevalplus`): all 164 HumanEval problems with the original and the extended tests."""

    kind: Literal["humaneval_plus"] = "humaneval_plus"
    max_new_tokens: int = Field(512, gt=0)
    test_timeout: float = Field(60.0, gt=0, description="seconds per problem's tests")


class MbppPlus(BenchmarkSample):
    """MBPP+ (`evalplus/mbppplus`): 378 short Python tasks with the original and the extended tests, zero shot."""

    kind: Literal["mbpp_plus"] = "mbpp_plus"
    max_new_tokens: int = Field(512, gt=0)
    test_timeout: float = Field(60.0, gt=0, description="seconds per problem's tests")


class CruxEvalOutput(BenchmarkSample):
    """CRUXEval output prediction (`cruxeval-org/cruxeval`): the value a short function returns, answered directly."""

    kind: Literal["cruxeval_output"] = "cruxeval_output"
    max_new_tokens: int = Field(128, gt=0)


class Math500(BenchmarkSample):
    """MATH-500 (`HuggingFaceH4/MATH-500`) with Minerva's 4-shot prompt, answers compared by `math_verify`."""

    kind: Literal["math500"] = "math500"
    max_new_tokens: int = Field(1024, gt=0)


BenchmarkConfig = Annotated[
    Mmlu | Arc | HellaSwag | WinoGrande | Gsm8k | HumanEval | HumanEvalPlus | MbppPlus | CruxEvalOutput | Math500,
    Field(discriminator="kind"),
]


class BenchmarkRunConfig(EvaluationConfig):
    benchmarks: list[BenchmarkConfig] = Field(min_length=1)
    only: list[str] | None = Field(
        None,
        description="Run only the benchmarks of these names (e.g. `gsm8k`, `arc_easy`). The results join the other "
        "benchmarks of the run in one benchmarks.json, so one long run can be split.",
    )


class AttentionSwapRunConfig(EvaluationConfig):
    """Generation benchmarks where the `running` arm reads with the `donor` arm's attention patterns.

    See `ranges.attention_swap`. Each benchmark also scores the intact model and the running arm with its own patterns,
    with eager attention and the same batches, as the baselines.
    """

    benchmarks: list[BenchmarkConfig] = Field(min_length=1, description="Generation benchmarks only.")
    running: str = Field(description="The arm that picks the tokens, by name.")
    donor: str | None = Field(None, description="The arm whose patterns are borrowed, by name. None: the intact model.")

    @model_validator(mode="after")
    def check_swap_arms(self) -> "AttentionSwapRunConfig":
        names = {arm.name for arm in [*self.bands, *self.top_k]}
        if missing := {self.running, self.donor} - names - {None}:
            raise ValueError(f"No arm named {sorted(missing)}")
        return self
