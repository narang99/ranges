"""The hooks of an arm against the same MLP written out by hand, and what the threshold files accept."""

import pytest
import torch
from safetensors.torch import save_file

from ranges.ablation import BandAblation, KeptCount, TopKAblation, outside_top_k, snapshot_arms, top_k_arm
from ranges.config import TopKArm
from ranges.metrics import next_token_log_probs
from ranges.thresholds import Bands, load_bands, load_poles, save_thresholds


def run_first_mlp(model, batch, arm):
    """(the MLP's neurons before the arm, its output under the arm), for layer 0."""
    mlp, seen = model.model.layers[0].mlp, {}
    handle = mlp.register_forward_hook(lambda _module, args, out: seen.update(x=args[0], y=out))
    with arm.applied(model):
        model(input_ids=batch.input_ids, attention_mask=batch.attention_mask)
    handle.remove()
    return mlp.act_fn(mlp.gate_proj(seen["x"])) * mlp.up_proj(seen["x"]), seen["y"]


def test_band_arm_matches_a_manual_mlp(model, batch, poles_of):
    poles = poles_of()
    neurons, output = run_first_mlp(model, batch, BandAblation(poles))
    replaced = (neurons > poles.low[0]) & (neurons < poles.high[0])
    assert replaced.any() and not replaced.all()
    expected = torch.where(replaced, poles.replacement[0], neurons) @ model.model.layers[0].mlp.down_proj.weight.T
    torch.testing.assert_close(output, expected)


def test_top_k_arm_matches_a_manual_mlp(model, batch):
    arm = TopKAblation(5, [0, 1], torch.full((2, 64), 0.7), "mlp")
    neurons, output = run_first_mlp(model, batch, arm)
    fifth_largest = neurons.abs().sort(-1, descending=True).values[..., 4:5]
    kept = torch.where(neurons.abs() >= fifth_largest, neurons, torch.tensor(0.7))
    torch.testing.assert_close(output, kept @ model.model.layers[0].mlp.down_proj.weight.T)


def test_top_k_keeps_the_largest_magnitudes_and_exactly_k_under_ties():
    values = torch.tensor([[[0.1, -5.0, 2.0, 0.0]], [[3.0, 0.2, -0.3, -4.0]]])
    assert outside_top_k(values, 2).tolist() == [[[True, False, False, True]], [[False, True, True, False]]]
    assert (~outside_top_k(torch.zeros(5, 7), 3)).sum(-1).tolist() == [3] * 5


def test_kept_share_counts_real_tokens_only(model, batch):
    arm = TopKAblation(16, [0, 1], torch.zeros(2, 64), "mlp")
    count = KeptCount(batch.real_tokens())
    with arm.applied(model, count):
        next_token_log_probs(model, batch)
    tokens = int(batch.attention_mask.sum())
    assert tokens < batch.input_ids.numel(), "the batch has no padding"
    assert {layer: int(kept) for layer, kept in count.kept.items()} == {0: 16 * tokens, 1: 16 * tokens}
    assert count.cells == {0: 64 * tokens, 1: 64 * tokens}


def test_hooks_are_removed_after_an_exception(model, batch):
    arm = TopKAblation(1, [0, 1], torch.zeros(2, 64), "mlp")
    before = next_token_log_probs(model, batch)
    with pytest.raises(RuntimeError), arm.applied(model):
        raise RuntimeError
    assert torch.equal(next_token_log_probs(model, batch), before)


@pytest.mark.parametrize(("writer", "units"), [("mlp", 64), ("attention", 32)])
def test_top_k_without_medians_fills_zeros_of_the_writers_size(model, writer, units):
    arm = top_k_arm(TopKArm(name="top", k=3), model, [1], writer)
    assert torch.equal(arm.replacement, torch.zeros(1, units))


def saved_poles(path, writer="mlp"):
    values = torch.arange(12.0).reshape(3, 4)
    save_thresholds({"p5": values - 1, "p50": values, "p95": values + 1}, [2, 5, 7], writer, path)
    return values


def test_select_takes_the_rows_of_the_asked_layers(tmp_path):
    values = saved_poles(tmp_path / "poles.safetensors")
    selected = load_poles(tmp_path / "poles.safetensors", "mlp", "cpu").select([7, 2])
    assert selected.layers == [7, 2] and torch.equal(selected.replacement, values[[2, 0]])
    with pytest.raises(ValueError, match=r"No thresholds for layers \[3\]"):
        selected.select([2, 3])


def test_loading_the_other_writers_thresholds_fails(tmp_path):
    saved_poles(tmp_path / "poles.safetensors", "attention")
    with pytest.raises(ValueError, match="contains attention thresholds"):
        load_poles(tmp_path / "poles.safetensors", "mlp", "cpu")


def test_a_gate_with_keep_intervals_is_refused(tmp_path):
    tensor = torch.zeros(1, 4)
    save_file({"layers": torch.tensor([0]), "lo": tensor, "hi": tensor.clone(), "pair_lo": tensor.clone()}, tmp_path / "x")
    with pytest.raises(ValueError, match="keep intervals"):
        load_bands(tmp_path / "x", "mlp", "cpu")


def test_snapshots_come_in_epoch_order(tmp_path):
    for epoch in (10, 2, 4):
        (tmp_path / f"thresholds_epoch{epoch}.safetensors").touch()
    (tmp_path / "thresholds.safetensors").touch()
    assert [arm.name for arm in snapshot_arms(tmp_path)] == ["epoch 2", "epoch 4", "epoch 10"]


def test_bands_default_to_the_mlp_writer():
    assert Bands([0], *torch.zeros(3, 1, 1)).writer == "mlp"
