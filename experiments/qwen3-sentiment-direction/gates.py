"""Gates that replace several writers at once (MLP and attention), shared by this experiment's scripts."""

from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from ranges.ablation import MeanAblation, load_poles
from ranges.config import BandArm


class WriterGate(BaseModel):
    """One model arm: a band per writer, or none to leave that writer intact."""

    model_config = ConfigDict(extra="forbid")
    name: str
    mlp: BandArm | None = None
    attention: BandArm | None = None


class JointAblation:
    """The `MeanAblation`s of one arm, applied in the same forward pass."""

    def __init__(self, arm: WriterGate, layers: list[int], device):
        self.name = arm.name
        self.parts: dict[str, MeanAblation] = {}
        for writer, band in (("mlp", arm.mlp), ("attention", arm.attention)):
            if band is not None:
                poles = load_poles(Path(band.thresholds), band.low, band.high, device, band.replacement, writer)
                self.parts[writer] = MeanAblation(poles, layers)

    def set_tokens(self, tokens) -> None:
        for part in self.parts.values():
            part.tokens = tokens

    @contextmanager
    def applied(self, model, adapter) -> Iterator[None]:
        with ExitStack() as stack:
            for part in self.parts.values():
                stack.enter_context(part.applied(model, adapter))
            yield


def default_arms() -> list[WriterGate]:
    """Intact is implicit. p5/p95 on both writers, and the joint learned gate on MLP only, attention only, and both."""
    mlp_poles = BandArm(name="mlp p5/p95", thresholds="runs/qwen3-0.6b-poles/thresholds.safetensors", low="p5", high="p95", replacement="p50")
    attention_poles = BandArm(name="attention p5/p95", thresholds="runs/qwen3-0.6b-attention-poles/thresholds.safetensors", low="p5", high="p95", replacement="p50")
    mlp_learned = BandArm(name="mlp learned", thresholds="runs/qwen3-0.6b-joint-seed0/thresholds.safetensors")
    attention_learned = BandArm(name="attention learned", thresholds="runs/qwen3-0.6b-joint-seed0/attention_thresholds.safetensors")
    return [
        WriterGate(name="p5/p95 both", mlp=mlp_poles, attention=attention_poles),
        WriterGate(name="learned mlp only", mlp=mlp_learned),
        WriterGate(name="learned attention only", attention=attention_learned),
        WriterGate(name="learned both", mlp=mlp_learned, attention=attention_learned),
    ]
