"""The trained output map: its hook against a hand-written MLP, its file, its loss and one short training run."""

import pytest
import torch

from ranges.ablation import TopKAblation, top_k_arm, zero_fill
from ranges.batching import text_batches
from ranges.config import OutputMapTraining, TopKArm
from ranges.map_training import train_output_maps, unexplained_variance
from ranges.metrics import next_token_log_probs
from ranges.output_map import OutputMaps


def top_k_with_map(model, maps=None, k=5):
    return TopKAblation(k, [0, 1], zero_fill(model, [0, 1], "mlp"), "mlp", maps)


def first_mlp_output(model, batch, arm):
    mlp, seen = model.model.layers[0].mlp, {}
    handle = mlp.register_forward_hook(lambda _module, args, out: seen.update(x=args[0], y=out))
    with arm.applied(model):
        model(input_ids=batch.input_ids, attention_mask=batch.attention_mask)
    handle.remove()
    return mlp.act_fn(mlp.gate_proj(seen["x"])) * mlp.up_proj(seen["x"]), seen["y"]


def test_an_untrained_map_is_the_plain_top_k_arm(model, batch):
    plain = top_k_with_map(model)
    mapped = top_k_with_map(model, OutputMaps([0, 1], 32))
    with plain.applied(model):
        expected = next_token_log_probs(model, batch)
    with mapped.applied(model):
        torch.testing.assert_close(next_token_log_probs(model, batch), expected)


def test_the_map_multiplies_the_top_k_output(model, batch):
    maps = OutputMaps([0, 1], 32)
    with torch.no_grad():
        maps.weight[0] = torch.randn(32, 32)
        maps.bias[0] = torch.randn(32)
    neurons, output = first_mlp_output(model, batch, top_k_with_map(model, maps))
    fifth_largest = neurons.abs().sort(-1, descending=True).values[..., 4:5]
    kept = torch.where(neurons.abs() >= fifth_largest, neurons, torch.tensor(0.0))
    expected = (kept @ model.model.layers[0].mlp.down_proj.weight.T) @ maps.weight[0] + maps.bias[0]
    torch.testing.assert_close(output, expected)


def test_a_saved_map_loads_into_a_top_k_arm(model, tmp_path):
    maps = OutputMaps([0, 1], 32)
    with torch.no_grad():
        for bias in maps.bias:
            bias.fill_(0.25)
    maps.save(tmp_path / "maps.safetensors", {"k": "5"})
    arm = top_k_arm(TopKArm(name="map", k=5, output_map=tmp_path / "maps.safetensors"), model, [0, 1], "mlp")
    assert arm.output_map.layers == [0, 1] and torch.equal(arm.output_map.bias[1], torch.full((32,), 0.25))


def test_a_map_of_other_layers_is_refused(model):
    with pytest.raises(ValueError, match="covers layers"):
        TopKAblation(5, [0, 1], zero_fill(model, [0, 1], "mlp"), "mlp", OutputMaps([1], 32))


def test_a_map_with_median_fill_is_refused():
    with pytest.raises(ValueError, match="zero fill"):
        TopKArm(name="map", k=5, medians="poles.safetensors", output_map="maps.safetensors")


def test_unexplained_variance_is_zero_for_a_copy_and_one_for_the_mean():
    target = torch.randn(10, 4)
    assert float(unexplained_variance(target, target)) == 0.0
    assert float(unexplained_variance(target.mean(0).expand(10, 4), target)) == pytest.approx(1.0)


def test_training_moves_the_map_and_keeps_the_best_validated_step(model, windows):
    batches = list(text_batches(windows * 4, pad_id=0, batch_size=2, device="cpu"))
    arm = top_k_with_map(model, OutputMaps([0, 1], 32), k=8)
    cfg = OutputMapTraining(k=8, lr=0.01, warmup_steps=1, batches_per_step=2, validate_every=2, autocast=False)
    best = []
    steps, validated = train_output_maps(model, arm, batches, batches[:2], cfg, lambda step, kl: best.append((step, kl)))
    assert len(steps) == 4 and sorted(validated) == [0, 2, 4]
    assert best[0][0] == 0 and best[-1][1] == min(validated.values())
    assert validated[4] < validated[0], "training should lower the KL on its own text"
    assert not torch.equal(arm.output_map.weight[0], torch.eye(32))
    assert not any(weight.requires_grad for weight in arm.output_map.weight)
