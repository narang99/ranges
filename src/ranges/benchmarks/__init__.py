"""Benchmarks scored per item, on whatever model they are handed: intact, or with ablation hooks applied.

- Two kinds:
  - multiple choice (`multiple_choice`): MMLU, ARC, HellaSwag, WinoGrande, scored by log-likelihood;
  - generation: greedy decoding, then answer extraction or the problem's tests. GSM8K and MATH-500 (`gsm8k`,
    `math500`), HumanEval, HumanEval+ and MBPP+ (`humaneval`, `evalplus`), CRUXEval output prediction (`cruxeval`).
- Prompts are raw text with no chat template, in lm-eval's formats.
- A new benchmark is a config class in the `BenchmarkConfig` union and one case in `benchmark_for`.
"""

from ..config import (
    Arc,
    BenchmarkConfig,
    CruxEvalOutput,
    Gsm8k,
    HellaSwag,
    HumanEval,
    HumanEvalPlus,
    Math500,
    MbppPlus,
    Mmlu,
    WinoGrande,
)
from . import sources
from .base import Benchmark
from .cruxeval import CruxEvalOutputBenchmark
from .evalplus import HumanEvalPlusBenchmark, MbppPlusBenchmark
from .gsm8k import Gsm8kBenchmark
from .humaneval import HumanEvalBenchmark
from .math500 import Math500Benchmark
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
        case HumanEvalPlus():
            return HumanEvalPlusBenchmark(cfg)
        case MbppPlus():
            return MbppPlusBenchmark(cfg)
        case CruxEvalOutput():
            return CruxEvalOutputBenchmark(cfg)
        case Math500():
            return Math500Benchmark(cfg)
