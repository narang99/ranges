"""Typed YAML settings shared by calibration, training, and evaluation."""

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict


class Section(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Qwen3Model(Section):
    name: str = "Qwen/Qwen3-8B"
    revision: str | None = None
    dtype: Literal["auto", "bfloat16", "float16", "float32"] = Field(
        "auto", description="auto: float32 on CPU, bfloat16 elsewhere. A T4 has no bfloat16: use float32 or float16."
    )
    matmul_precision: Literal["highest", "high"] = Field(
        "highest",
        description="torch.set_float32_matmul_precision at load. high: float32 matmuls run as TF32 on Ampere and "
        "newer GPUs (about 8x faster, 10-bit mantissa inputs). Storage, the gate and the loss stay float32.",
    )


class CorpusConfig(Section):
    name: str
    path: str
    config: str | None = None
    revision: str | None = None
    split: str = "train"
    field: str = "text"
    tokens: int = Field(gt=0)
    skip_tokens: int = Field(0, ge=0)
    data_files: str | None = Field(
        None, description="A local file for a generic loader, e.g. path `json` with data_files `texts.jsonl`."
    )


class TextSample(Section):
    corpora: list[CorpusConfig] = Field(min_length=1)
    window: int = Field(256, ge=2)
    min_window: int = Field(32, ge=2)
    skip_first: int = Field(0, ge=0)
    batch_size: int = Field(4, gt=0)
    seed: int = 0

    @model_validator(mode="after")
    def check_windows(self) -> "TextSample":
        if self.window < self.min_window or self.skip_first >= self.min_window - 1:
            raise ValueError("Expected window >= min_window and at least one readable next token in each window")
        return self


Writer = Literal["mlp", "attention"]


class RunConfig(BaseSettings):
    model_config = SettingsConfigDict(extra="forbid", cli_kebab_case=True)

    config: Path | None = None
    run_id: str
    model: Qwen3Model = Qwen3Model()
    device: str = "cuda"
    writer: Writer = "mlp"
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


class LayerRange(Section):
    start: int = Field(0, ge=0)
    stop: int | None = Field(None, gt=0, description="Exclusive. Omit to go up to the last layer.")

    def layers(self, n_layers: int) -> list[int]:
        stop = n_layers if self.stop is None else self.stop
        if not self.start < stop <= n_layers:
            raise ValueError(f"Layer range [{self.start}, {stop}) is empty or outside the model's {n_layers} layers")
        return list(range(self.start, stop))


class PolesRunConfig(RunConfig):
    layers: LayerRange
    text: TextSample
    percentile_step: float | None = Field(
        0.5,
        gt=0,
        le=50,
        description="Also save each neuron's value every this many percentile points, p0 to p100, so learned "
        "thresholds can be read as percentiles. None: skip.",
    )


LrSchedule = Literal["constant", "linear", "cosine"]


class BandTraining(LayerRange):
    sparsity_weight: float = Field(ge=0)
    eps: float = Field(0.05, gt=0)
    lr: float = Field(0.01, gt=0)
    epochs: int = Field(1, gt=0)
    schedule: LrSchedule = "constant"
    log_every: int = Field(10, gt=0)
    micro_batch: int | None = Field(
        None, gt=0, description="Rows per forward pass. The gradient still covers the whole batch. None: the whole batch."
    )
    pairs: int = Field(0, ge=0, description="Bounded keep ranges per neuron besides the two tails. 0: the two-tail gate.")
    pair_start_width: float = Field(
        1.0, ge=0, description="Starting width of each pair, in gradient windows (eps times the neuron's start width)."
    )
    warmup_epochs: float = Field(
        0, ge=0, description="Linear lr warmup from 0 over this many epochs; `schedule` then runs over the rest."
    )
    eps_start: float | None = Field(
        None,
        gt=0,
        description="Start gradient window, in start widths. It shrinks geometrically to `eps` over "
        "`eps_anneal_epochs`. A wide early window hears many cells per batch: a less noisy push, but not a local one. "
        "None: `eps` throughout.",
    )
    eps_anneal_epochs: float = Field(0, ge=0)
    early_batches: int = Field(
        1, ge=1, description="Batches averaged into one optimizer step during the first `early_epochs` epochs."
    )
    early_epochs: float = Field(
        0, ge=0, description="May be fractional: the early phase is the first round(early_epochs x batches per epoch) batches."
    )
    start_open: bool = Field(
        False,
        description="Start with every value kept. `low` and `high` then only set the unit of width. See `LearnedBands`.",
    )
    sparsity_ramp_epochs: float = Field(
        0, ge=0, description="Raise the sparsity weight linearly from 0 to `sparsity_weight` over this many epochs."
    )
    attention_weight: float = Field(
        0, ge=0, description="Weight of KL(intact || gated) of the attention patterns, a mean over layers, heads and tokens."
    )
    residual_weight: float = Field(
        0, ge=0, description="Weight of the residual stream FVU, a mean over `residual_layers`. See `ranges.residual_fvu`."
    )
    residual_layers: list[int] = Field(
        default_factory=list, description="Checkpoints: the residual stream is compared after each of these layers."
    )
    snapshot_epochs: int | None = Field(
        None, gt=0, description="Also save the thresholds every this many epochs, as thresholds_epoch<N>.safetensors."
    )

    @model_validator(mode="after")
    def check_residual_term(self) -> "BandTraining":
        if bool(self.residual_weight) != bool(self.residual_layers):
            raise ValueError("Set residual_weight and residual_layers together")
        if len(set(self.residual_layers)) != len(self.residual_layers):
            raise ValueError("residual_layers must be unique")
        if self.residual_weight and self.attention_weight:
            raise ValueError("The residual and attention terms cannot be trained together")
        return self


class BandTrainingRunConfig(RunConfig):
    thresholds: Path
    attention_thresholds: Path | None = Field(
        None,
        description="Also learn attention-writer bands jointly with the `writer` bands, started from this attention "
        "poles run (same `low`, `high`, `replacement` names). Saved as `attention_thresholds.safetensors`.",
    )
    low: str = "p5"
    high: str = "p95"
    replacement: str = "p50"
    text: TextSample
    training: BandTraining
    seed: int = 0
    """Shuffles the training windows once; every epoch repeats that batch order."""
    init_seed: int = 0
    """Draws where each pair starts inside its slice of the band. Unused without pairs."""


class TopKTraining(Section):
    """Output maps after a top-k MLP, trained on per-layer FVU plus the final KL. See `ranges.topk`."""

    k: int = Field(gt=0)
    medians: Path | None = Field(None, description="A poles file: dropped units get its `p50`. None: 0, as in the paper.")
    lr: float = Field(0.003, gt=0)
    warmup_steps: int = Field(50, ge=0)
    batches_per_step: int = Field(2, gt=0, description="Text batches averaged into one optimizer step.")
    max_steps: int | None = Field(None, gt=0, description="Stop early, for learning rate pilots. None: all the text once.")
    validation_windows: int = Field(64, gt=0, description="Windows held out from the end of each corpus.")
    validate_every: int = Field(50, gt=0)
    autocast: bool = Field(True, description="bfloat16 autocast in training. Validation always runs in the model's dtype.")


class TopKTrainingRunConfig(RunConfig):
    text: TextSample
    training: TopKTraining
    seed: int = 0


class RolloutTraining(LayerRange):
    """KL training on generated continuations. See `ranges.rollouts`.

    Starts from trained thresholds (`start` in the run config), or with every value kept if the run config has no `start`.
    From the open start, `eps_start`, `eps_anneal_steps` and `sparsity_ramp_steps` repeat the schedules of the open-start
    band training (`BandTraining`), counted in steps instead of epochs.
    """

    writer_model: Literal["gated", "intact", "corpus"] = Field(
        description="Who writes the continuations. gated: the model in training, so it sees its own mistakes. "
        "intact: the control, text of the same length without them. corpus: nothing is generated; the KL is read at every "
        "token of real text, `prompt_tokens + rollout_tokens` long, as in `learned_bands`."
    )
    prompt_tokens: int = Field(128, gt=0)
    rollout_tokens: int = Field(gt=0, description="K: generated tokens per prompt. The KL is read at these only.")
    steps: int = Field(300, gt=0)
    batch_size: int = Field(8, gt=0)
    micro_batch: int = Field(4, gt=0)
    refresh_steps: int = Field(4, gt=0, description="Rollouts for this many steps are written at once, by the current gate.")
    greedy_share: float = Field(0.5, ge=0, le=1, description="Rows written greedily. The rest are sampled at temperature 1.")
    sparsity_weight: float = Field(4, ge=0)
    attention_weight: float = Field(
        0, ge=0, description="Weight of KL(intact || gated) of the attention patterns, a mean over layers, heads and tokens."
    )
    lr: float = Field(0.002, gt=0)
    warmup_steps: int = Field(20, ge=0)
    eps: float = Field(0.05, gt=0)
    eps_start: float | None = Field(None, gt=0, description="Gradient window at step 0; shrinks geometrically to `eps`.")
    eps_anneal_steps: int = Field(0, ge=0)
    sparsity_ramp_steps: int = Field(0, ge=0, description="The sparsity weight rises linearly from 0 over these steps.")
    validation_prompts: int = Field(32, gt=0)
    validate_every: int = Field(75, gt=0)
    log_every: int = Field(10, gt=0)


class RolloutTrainingRunConfig(RunConfig):
    thresholds: Path = Field(description="The poles file that sets each neuron's unit of width, as in the first training run.")
    low: str = "p5"
    high: str = "p95"
    replacement: str = "p50"
    start: Path | None = Field(None, description="Trained thresholds to continue from. None: every value kept at step 0.")
    text: TextSample
    training: RolloutTraining
    seed: int = 0


class BandArm(Section):
    name: str
    thresholds: Path
    low: str = "lo"
    high: str = "hi"
    replacement: str = "replacement"


class TopKArm(Section):
    """Per token, keep the `k` writer units with the largest absolute value (arXiv 2610.24521). See `ranges.topk`."""

    name: str
    k: int = Field(gt=0)
    medians: Path | None = Field(None, description="A poles file: dropped units get its `p50`. None: 0, as in the paper.")
    correction: Path | None = Field(None, description="Trained output maps from scripts/train_topk_correction.py.")


class EvaluationConfig(RunConfig):
    layers: LayerRange
    bands: list[BandArm] = Field(default_factory=list, description="No `bands` and no `top_k`: only the intact model.")
    top_k: list[TopKArm] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_arm_names(self) -> "EvaluationConfig":
        names = [arm.name for arm in [*self.bands, *self.top_k]]
        if len(set(names)) != len(names) or "intact" in names:
            raise ValueError("Arm names must be unique and may not be 'intact'")
        return self


class AblationRunConfig(EvaluationConfig):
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
    """HumanEval+: all 164 HumanEval problems with the original and the extended tests."""

    kind: Literal["humaneval_plus"] = "humaneval_plus"
    max_new_tokens: int = Field(512, gt=0)
    test_timeout: float = Field(60.0, gt=0, description="seconds per problem's tests")


class MbppPlus(BenchmarkSample):
    """MBPP+: 378 short Python tasks with the original and the extended tests, zero shot."""

    kind: Literal["mbpp_plus"] = "mbpp_plus"
    max_new_tokens: int = Field(512, gt=0)
    test_timeout: float = Field(60.0, gt=0, description="seconds per problem's tests")


class CruxEvalOutput(BenchmarkSample):
    """CRUXEval output prediction: the value a short function returns, answered directly."""

    kind: Literal["cruxeval_output"] = "cruxeval_output"
    max_new_tokens: int = Field(128, gt=0)


class Math500(BenchmarkSample):
    """MATH-500 with Minerva's 4-shot prompt, answers compared by `math_verify`."""

    kind: Literal["math500"] = "math500"
    max_new_tokens: int = Field(1024, gt=0)


BenchmarkConfig = Annotated[
    Mmlu | Arc | HellaSwag | WinoGrande | Gsm8k | HumanEval | HumanEvalPlus | MbppPlus | CruxEvalOutput | Math500,
    Field(discriminator="kind"),
]


class BenchmarkRunConfig(EvaluationConfig):
    benchmarks: list[BenchmarkConfig] = Field(min_length=1)


class CompletionKlConfig(EvaluationConfig):
    """Per-token KL(intact || ablated) along fixed texts: each problem's prompt followed by the intact completion."""

    problems: Path = Field(description="JSONL with task_id and prompt, in the same order as the completions.")
    completions: Path = Field(description="`<benchmark>_items.json` from scripts/benchmarks.py; its intact samples are used.")
    batch_size: int = Field(8, gt=0)


class LayerAtlasConfig(RunConfig):
    """Every neuron of one layer on general text and code, intact model, with examples per range of a gate."""

    layer: int = Field(ge=0)
    writer: Writer = "mlp"
    text: TextSample = Field(description="General text, cut into windows.")
    problems: Path = Field(description="HumanEval JSONL (task_id, prompt).")
    completions: Path = Field(description="`humaneval_items.json`; each prompt is followed by its intact completion.")
    gate: BandArm = Field(description="The gate whose ranges split the examples: below low, between, above high.")
    grid: Path = Field(description="`percentiles.safetensors` of the same writer, to read values as percentiles.")
    examples: int = Field(30, gt=0, description="Per neuron and range: this many most extreme and this many random tokens.")
    batch_size: int = Field(8, gt=0)


def load_run_config[Config: RunConfig](config_class: type[Config], argv: Sequence[str]) -> Config:
    """Use the YAML values as defaults, with explicit command-line flags on top."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--config", type=Path)
    known, _ = parser.parse_known_args(argv)
    values = yaml.safe_load(known.config.read_text()) if known.config else {}
    return config_class(_cli_parse_args=list(argv), **(values or {}))


class GateComparisonConfig(RunConfig):
    """Seed agreement and merged ranges of saved gates, on intact activations of held-out text."""

    layers: LayerRange
    text: TextSample
    runs: dict[str, Path] = Field(min_length=1, description="Run name to its thresholds.safetensors.")
    comparisons: list[tuple[str, str]] = Field(default_factory=list, description="Pairs of run names to compare.")
    two_tail: str | None = Field(None, description="The two-tail run in `runs` for the p75 readout.")
    min_pair_coverage: float = Field(0.01, ge=0, le=1, description="Share of tokens for 'meaningful' pair coverage.")

    @model_validator(mode="after")
    def check_names(self) -> "GateComparisonConfig":
        named = {name for pair in self.comparisons for name in pair} | ({self.two_tail} if self.two_tail else set())
        if missing := named - set(self.runs):
            raise ValueError(f"Comparisons name runs that are not in `runs`: {sorted(missing)}")
        return self
