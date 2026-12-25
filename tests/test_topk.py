"""Top-k selection, its fill and output maps, on a tiny random Qwen3 and on toy tensors."""

import pytest
import torch
from safetensors.torch import save_file
from transformers import Qwen3Config, Qwen3ForCausalLM

from ranges.ablation import ReadBatch
from ranges.config import Qwen3Model, TopKTraining
from ranges.models import adapter_for
from ranges.topk import (
    OutputMaps,
    TopKAblation,
    backward_batch,
    dropped_fill,
    dropped_mask,
    train_output_maps,
    unexplained_variance,
)

UNITS = 24


@pytest.fixture
def model():
    torch.manual_seed(0)
    config = Qwen3Config(vocab_size=50, hidden_size=16, intermediate_size=UNITS, num_hidden_layers=2, num_attention_heads=2,
                         num_key_value_heads=2, head_dim=8, initializer_range=0.3)
    return Qwen3ForCausalLM(config).eval().requires_grad_(False)


@pytest.fixture
def batch():
    ids = torch.randint(0, 50, (3, 12), generator=torch.Generator().manual_seed(1))
    mask = torch.ones_like(ids)
    mask[0, 8:] = 0
    read = mask.bool().clone()
    read[:, -1] = False
    read[0, 7] = False
    return ReadBatch(ids, mask, read)


ADAPTER = adapter_for(Qwen3Model(dtype="float32"))


def ablation(k: int, fill: float = 0.0, maps: OutputMaps | None = None) -> TopKAblation:
    return TopKAblation(k, [0, 1], torch.full((2, UNITS), fill), "mlp", maps)


def logits(model, batch):
    return model(input_ids=batch.input_ids, attention_mask=batch.attention_mask).logits


def test_keeps_the_largest_magnitudes_of_each_token():
    a = torch.tensor([[[0.1, -5.0, 2.0, 0.0]], [[3.0, 0.2, -0.3, -4.0]]])
    assert dropped_mask(a, 2).tolist() == [[[True, False, False, True]], [[False, True, True, False]]]
    assert (~dropped_mask(torch.zeros(5, 7), 3)).sum(-1).tolist() == [3] * 5  # ties


def test_all_units_kept_is_the_intact_model(model, batch):
    with ablation(UNITS, maps=OutputMaps(2, 16)).applied(model, ADAPTER):
        gated = logits(model, batch)
    assert torch.allclose(gated, logits(model, batch), atol=1e-5)


def test_hook_matches_a_manual_mlp(model, batch):
    """Layer 0's MLP output, with a fill of 0.7 and a known map, against the formula written out."""
    maps = OutputMaps(2, 16)
    with torch.no_grad():
        maps.weight[0].mul_(2.0)
        maps.bias[0].fill_(0.5)
    mlp, seen = model.model.layers[0].mlp, {}
    handle = mlp.register_forward_hook(lambda _m, args, out: seen.update(x=args[0], y=out))
    with torch.no_grad(), ablation(5, 0.7, maps).applied(model, ADAPTER):
        logits(model, batch)
    handle.remove()
    a = mlp.act_fn(mlp.gate_proj(seen["x"])) * mlp.up_proj(seen["x"])
    threshold = a.abs().sort(-1, descending=True).values[..., 4:5]
    kept = torch.where(a.abs() >= threshold, a, torch.tensor(0.7))
    assert torch.allclose(seen["y"], 2 * (kept @ mlp.down_proj.weight.T) + 0.5, atol=1e-5)


def test_kept_share_is_k_over_units(model, batch):
    arm = ablation(6)
    arm.tokens = batch.attention_mask.bool()
    with arm.applied(model, ADAPTER):
        logits(model, batch)
    assert list(arm.ablated_fraction().values()) == pytest.approx([0.75, 0.75])


def test_unexplained_variance():
    target = torch.randn(50, 4)
    assert unexplained_variance(target, target) == 0
    assert float(unexplained_variance(target.mean(0).expand(50, 4), target)) == pytest.approx(1.0)


def test_gradient_reaches_every_map_and_not_the_model(model, batch):
    maps = OutputMaps(2, 16)
    fvu, kl = backward_batch(model, ADAPTER, ablation(4, maps=maps), batch, 1.0, autocast=False)
    assert fvu > 0 and kl > 0
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in maps.parameters())
    assert all(p.grad is None for p in model.parameters())


def test_training_lowers_the_loss_and_saves_the_best_step(model, batch, tmp_path):
    maps = OutputMaps(2, 16)
    arm = ablation(6, maps=maps)
    before = backward_batch(model, ADAPTER, arm, batch, 1.0, autocast=False)
    cfg = TopKTraining(k=6, lr=0.003, warmup_steps=2, batches_per_step=1, validate_every=10, autocast=False)
    path = tmp_path / "maps.safetensors"
    _, validated = train_output_maps(model, ADAPTER, arm, [batch] * 60, [batch], cfg, lambda step, kl: maps.save(path, {}))
    after = backward_batch(model, ADAPTER, arm, batch, 1.0, autocast=False)
    assert after[0] < before[0] and after[1] < before[1]
    loaded = ablation(6, maps=OutputMaps.load(path).requires_grad_(False))
    from ranges.topk import validation_kl
    assert validation_kl(model, ADAPTER, loaded, [batch]) == pytest.approx(min(validated.values()), abs=1e-6)


def test_dropped_fill_takes_the_medians_of_the_asked_layers(model, tmp_path):
    medians = torch.arange(3.0 * UNITS).reshape(3, UNITS)
    save_file({"layers": torch.tensor([0, 1, 2]), "p50": medians}, str(tmp_path / "poles.safetensors"))
    assert torch.equal(dropped_fill(tmp_path / "poles.safetensors", model, [2, 0]), medians[[2, 0]])
    assert torch.equal(dropped_fill(None, model, [0, 1]), torch.zeros(2, UNITS))


def test_unit_loss_uses_the_fill(model, batch):
    """With identity maps, a fill of 0.7 gives the FVU of the MLP output rebuilt with 0.7 in the dropped units."""
    arm = ablation(5, 0.7, OutputMaps(2, 16))
    fvu, _ = backward_batch(model, ADAPTER, arm, batch, 1.0, autocast=False)
    expected = 0.0
    for layer in range(2):
        mlp, seen = model.model.layers[layer].mlp, {}
        handle = mlp.register_forward_hook(lambda _m, args, out: seen.update(x=args[0], y=out))
        with torch.no_grad():
            logits(model, batch)
        handle.remove()
        real = batch.attention_mask.bool()
        x, y = seen["x"][real], seen["y"][real]
        a = mlp.act_fn(mlp.gate_proj(x)) * mlp.up_proj(x)
        kept = torch.where(dropped_mask(a, 5), torch.tensor(0.7), a)
        expected += float(unexplained_variance(kept @ mlp.down_proj.weight.T, y)) / 2
    assert fvu == pytest.approx(expected, rel=1e-4)
