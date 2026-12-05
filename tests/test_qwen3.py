import pytest
import torch
from safetensors.torch import save_file
from transformers import Qwen3Config, Qwen3ForCausalLM

from ranges.ablation import MeanAblation, load_poles, next_token_log_probs, text_batches
from ranges.benchmarks.multiple_choice import TokenizedOption, continuation_log_probs
from ranges.config import BandTraining, CorpusConfig, Qwen3Model, TextSample, Writer
from ranges.learned_bands import ActiveCount, LearnedBands, backward_batch, gated, save_thresholds, train
from ranges.models import adapter_for
from ranges.poles import layer_activations, quantiles_per_neuron


def tiny_qwen3() -> Qwen3ForCausalLM:
    cfg = Qwen3Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
    )
    return Qwen3ForCausalLM(cfg).eval()


@pytest.mark.parametrize(("writer", "channels"), [("mlp", 64), ("attention", 32)])
def test_trained_band_round_trips_on_qwen3(tmp_path, writer: Writer, channels: int):
    torch.manual_seed(0)
    model = tiny_qwen3()
    adapter = adapter_for(Qwen3Model())
    rows = torch.randint(1, 128, (4, 12)).tolist()
    text = TextSample(corpora=[CorpusConfig(name="unused", path="unused", tokens=48)])
    acts = layer_activations(model, adapter, rows, text, 1, pad_id=0, writer=writer)
    assert acts.shape == (48, channels)
    p5, p50, p95 = quantiles_per_neuron(acts, [0.05, 0.50, 0.95])
    starting = tmp_path / "starting.safetensors"
    save_file({"layers": torch.tensor([1]), "p5": p5[None], "p50": p50[None], "p95": p95[None]}, starting, {"writer": writer})
    poles = load_poles(starting, "p5", "p95", "cpu", "p50", writer)

    batches = list(text_batches(rows, pad_id=0, batch_size=2, skip_first=0, device="cpu"))
    cfg = BandTraining(start=1, sparsity_weight=2, eps=0.2)
    bands = LearnedBands(poles, [1], cfg.eps)
    train(model, adapter, bands, batches, cfg)
    assert not any(p.requires_grad for p in model.parameters())
    assert torch.count_nonzero(bands.d_lo) and torch.count_nonzero(bands.d_hi)

    path = tmp_path / "learned.safetensors"
    save_thresholds(bands, path)
    wrong_writer = "attention" if writer == "mlp" else "mlp"
    with pytest.raises(ValueError, match=f"contains {writer} thresholds"):
        load_poles(path, "lo", "hi", "cpu", "replacement", wrong_writer)
    reloaded = load_poles(path, "lo", "hi", "cpu", "replacement", writer)
    arm = MeanAblation(reloaded, [1])
    batch = batches[0]
    count = ActiveCount(batch.attention_mask.bool())
    with torch.no_grad(), gated(model, adapter, bands, count):
        trained = next_token_log_probs(model, batch)
    with torch.no_grad(), arm.applied(model, adapter):
        evaluated = next_token_log_probs(model, batch)
    torch.testing.assert_close(trained, evaluated, atol=0, rtol=0)


def test_benchmark_continuation_scores_match_manual_qwen3_pass():
    torch.manual_seed(0)
    model = tiny_qwen3()
    rows = [TokenizedOption([1, 2, 3], [4, 5]), TokenizedOption([1, 2, 3, 4], [8])]
    with torch.no_grad():
        expected = []
        for row in rows:
            ids = torch.tensor([row.context + row.continuation])
            logits = model(input_ids=ids).logits[0].log_softmax(-1)
            start = len(row.context) - 1
            expected.append(sum(float(logits[start + i, t]) for i, t in enumerate(row.continuation)))
    actual = continuation_log_probs(model, rows, pad_id=0, batch_size=2)
    torch.testing.assert_close(torch.tensor(actual), torch.tensor(expected))


def tiny_starting_band(tmp_path, model, adapter, rows):
    text = TextSample(corpora=[CorpusConfig(name="unused", path="unused", tokens=48)])
    acts = layer_activations(model, adapter, rows, text, 1, pad_id=0, writer="mlp")
    p5, p50, p95 = quantiles_per_neuron(acts, [0.05, 0.50, 0.95])
    starting = tmp_path / "starting.safetensors"
    save_file({"layers": torch.tensor([1]), "p5": p5[None], "p50": p50[None], "p95": p95[None]}, starting, {"writer": "mlp"})
    return load_poles(starting, "p5", "p95", "cpu", "p50", "mlp")


def test_trained_pairs_round_trip_on_qwen3(tmp_path):
    torch.manual_seed(0)
    model = tiny_qwen3()
    adapter = adapter_for(Qwen3Model())
    rows = torch.randint(1, 128, (4, 12)).tolist()
    poles = tiny_starting_band(tmp_path, model, adapter, rows)
    batches = list(text_batches(rows, pad_id=0, batch_size=2, skip_first=0, device="cpu"))
    cfg = BandTraining(start=1, sparsity_weight=2, eps=0.2, lr=0.05, epochs=3, pairs=4)
    bands = LearnedBands(poles, [1], cfg.eps, cfg.pairs, cfg.pair_start_width, init_seed=0)
    start_center = bands.pair_center.detach().clone()
    steps = train(model, adapter, bands, batches, cfg)
    assert not torch.equal(bands.pair_center, start_center)
    assert (bands.pair_half >= 0).all()
    assert all(step.closed_pairs is not None for step in steps)

    path = tmp_path / "learned.safetensors"
    save_thresholds(bands, path)
    reloaded = load_poles(path, "lo", "hi", "cpu", "replacement", "mlp")
    assert reloaded.pairs_low is not None and reloaded.pairs_low.shape == (4, 1, 64)
    arm = MeanAblation(reloaded, [1])
    batch = batches[0]
    count = ActiveCount(batch.attention_mask.bool())
    with torch.no_grad(), gated(model, adapter, bands, count):
        trained = next_token_log_probs(model, batch)
    with torch.no_grad(), arm.applied(model, adapter):
        evaluated = next_token_log_probs(model, batch)
    torch.testing.assert_close(trained, evaluated, atol=0, rtol=0)


@pytest.mark.parametrize("pairs", [0, 3])
def test_micro_batches_give_the_full_batch_gradient(tmp_path, pairs: int):
    torch.manual_seed(0)
    model = tiny_qwen3().requires_grad_(False)
    adapter = adapter_for(Qwen3Model())
    rows = [torch.randint(1, 128, (n,)).tolist() for n in (12, 9, 12, 7)]
    poles = tiny_starting_band(tmp_path, model, adapter, rows)
    batch = next(text_batches(rows, pad_id=0, batch_size=4, skip_first=0, device="cpu"))
    results = []
    for micro_batch in (None, 1):
        bands = LearnedBands(poles, [1], 0.2, pairs, init_seed=0)
        loss, kl, share = backward_batch(model, adapter, bands, batch, 2.0, micro_batch)
        results.append(([loss, kl, share], [p.grad for p in bands.parameters()]))
    (full_values, full_grads), (micro_values, micro_grads) = results
    for full, micro in zip(full_values, micro_values):
        torch.testing.assert_close(micro.float(), full.float(), atol=1e-5, rtol=1e-4)
    for full, micro in zip(full_grads, micro_grads):
        torch.testing.assert_close(micro, full, atol=1e-4, rtol=1e-3)
