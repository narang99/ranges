"""Benchmarks scored per item, on whatever model they are handed: intact, or with ablation hooks applied.

- Two kinds:
  - multiple choice (`multiple_choice`): MMLU, ARC, HellaSwag, WinoGrande, scored by log-likelihood;
  - generation (`gsm8k`, `humaneval`): greedy decoding, then answer extraction or unit tests.
- Prompts are raw text with no chat template, in lm-eval's formats.
- A new benchmark is a config class in the `BenchmarkConfig` union and one case in `benchmark_for`.
"""

from ..config import Arc, BenchmarkConfig, Gsm8k, HellaSwag, HumanEval, Mmlu, WinoGrande
from . import sources
from .base import Benchmark
from .gsm8k import Gsm8kBenchmark
from .humaneval import HumanEvalBenchmark
from .multiple_choice import MultipleChoice


def benchmark_for(cfg: BenchmarkConfig) -> Benchmark:
    match cfg:
        case Mmlu(shots=shots):
            return MultipleChoice("mmlu", lambda: sources.mmlu(shots), cfg)
        case Arc(subset=subset):
            return MultipleChoice(f"arc_{subset}", lambda: sources.arc(subset), cfg)
        case HellaSwag():
            return MultipleChoice("hellaswag", sources.hellaswag, cfg)
        case WinoGrande():
            return MultipleChoice("winogrande", sources.winogrande, cfg, normalized=False)
        case Gsm8k():
            return Gsm8kBenchmark(cfg)
        case HumanEval():
            return HumanEvalBenchmark(cfg)
