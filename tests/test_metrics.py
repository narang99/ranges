"""`score_arms` against the same numbers computed one row at a time, without padding."""

import pytest
import torch

from ranges.ablation import BandAblation, TopKAblation
from ranges.batching import text_batches
from ranges.metrics import score_arms


def test_scores_match_a_manual_pass_over_unpadded_rows(model, windows, poles_of):
    arm = BandAblation(poles_of())
    kl, loss_change, positions = 0.0, 0.0, 0
    for window in windows:
        ids = torch.tensor([window])
        intact = model(input_ids=ids).logits[0, :-1].log_softmax(-1)
        with arm.applied(model):
            ablated = model(input_ids=ids).logits[0, :-1].log_softmax(-1)
        kl += float((intact.exp() * (intact - ablated)).sum())
        loss_change += float((intact - ablated)[torch.arange(len(window) - 1), ids[0, 1:]].sum())
        positions += len(window) - 1

    score = score_arms(model, text_batches(windows, 0, 3, "cpu"), {"band": arm})["band"]
    assert score.positions == positions
    assert score.kl == pytest.approx(kl / positions, rel=1e-4) and score.kl > 0
    assert score.loss_change == pytest.approx(loss_change / positions, rel=1e-3)


def test_an_arm_that_keeps_everything_scores_zero(model, windows):
    arms = {"all": TopKAblation(64, [0, 1], torch.zeros(2, 64), "mlp"), "some": TopKAblation(16, [1], torch.zeros(1, 64), "mlp")}
    scores = score_arms(model, text_batches(windows, 0, 2, "cpu"), arms)
    assert scores["all"].kl == pytest.approx(0, abs=1e-9) and scores["all"].kept_share == 1
    assert scores["some"].kept_share_per_layer == {1: 0.25} and scores["some"].kl > 0
