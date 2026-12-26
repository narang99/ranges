import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from ranges.ablation import MeanAblation, Poles, compare, text_batches
from ranges.arm_metrics import arm_metrics
from ranges.config import Qwen3Model
from ranges.models import adapter_for
from ranges.topk import OutputMaps, TopKAblation

LAYERS, UNITS, WIDTH = [0, 1, 2], 24, 16
ADAPTER = adapter_for(Qwen3Model(dtype="float32"))
TEXTS = [[3, 7, 21, 3, 44, 9], [5, 1, 30, 12]]


@pytest.fixture
def model():
    torch.manual_seed(0)
    config = Qwen3Config(vocab_size=50, hidden_size=WIDTH, intermediate_size=UNITS, num_hidden_layers=3, head_dim=8,
                         num_attention_heads=2, num_key_value_heads=2, initializer_range=0.3)
    return Qwen3ForCausalLM(config).eval().requires_grad_(False)


def batches(model):
    return list(text_batches(TEXTS, 0, 2, 0, model.device))


def top_k(k: int, maps: OutputMaps | None = None) -> TopKAblation:
    return TopKAblation(k, LAYERS, torch.zeros(3, UNITS), maps=maps)


def test_keeping_everything_changes_nothing(model):
    metrics = arm_metrics(model, ADAPTER, {"all": top_k(UNITS)}, batches(model))["all"]
    assert metrics.kept == 1
    assert max(metrics.kl, metrics.local_fvu, metrics.in_context_fvu) < 1e-6


def test_kl_and_share_kept_are_those_of_the_heldout_evaluation(model):
    fill = torch.full((3, UNITS), 0.01)
    band = Poles(LAYERS, fill - 0.3, fill + 0.3, fill)
    metrics = arm_metrics(model, ADAPTER, {"band": MeanAblation(band, LAYERS), "top": top_k(5)}, batches(model))
    arms = {"band": MeanAblation(band, LAYERS), "top": top_k(5)}
    for (name, arm), total in zip(arms.items(), compare(model, ADAPTER, iter(batches(model)), list(arms.values()))):
        assert metrics[name].kl == pytest.approx(total.kl / total.positions, rel=1e-5)
        assert metrics[name].kept == pytest.approx(1 - sum(arm.ablated_fraction().values()) / 3, abs=1e-6)


def test_fvu_against_a_direct_calculation(model):
    """A map that doubles the output, with every neuron kept: the local error is the output itself."""
    maps = OutputMaps(3, WIDTH).requires_grad_(False)
    for weight in maps.weight:
        weight.mul_(2)
    outputs = {layer: [] for layer in LAYERS}
    handles = [model.model.layers[n].mlp.register_forward_hook(lambda _m, _a, y, n=n: outputs[n].append(y[0, 1:])) for n in LAYERS]
    for text in TEXTS:
        model(input_ids=torch.tensor([text]))
    for handle in handles:
        handle.remove()
    pooled = [torch.cat(outputs[layer]) for layer in LAYERS]
    expected = sum(float(y.pow(2).sum() / (y - y.mean(0)).pow(2).sum()) for y in pooled) / 3
    metrics = arm_metrics(model, ADAPTER, {"doubled": top_k(UNITS, maps)}, batches(model))["doubled"]
    assert metrics.local_fvu == pytest.approx(expected, rel=1e-4)
    assert metrics.in_context_fvu > 0
