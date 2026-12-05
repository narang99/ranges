"""`lr_factor`: the schedules start at the full lr and end where they say, and the trainer's scheduler follows them."""

import math

import torch

from ranges.learned_bands import lr_factor


def test_constant_stays_at_one():
    assert [lr_factor("constant", s, 5) for s in range(5)] == [1.0] * 5


def test_linear_goes_from_one_to_zero():
    assert [lr_factor("linear", s, 5) for s in range(5)] == [1.0, 0.75, 0.5, 0.25, 0.0]


def test_cosine_goes_from_one_to_zero_through_one_half():
    values = [lr_factor("cosine", s, 5) for s in range(5)]
    assert math.isclose(values[0], 1.0) and math.isclose(values[2], 0.5) and math.isclose(values[4], 0.0, abs_tol=1e-12)


def test_lambda_lr_applies_the_factor_before_each_step():
    """LambdaLR sets lr = base * factor(step) for the step about to run, so step 0 runs at the full lr."""
    p = torch.nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.Adam([p], lr=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: lr_factor("linear", s, 5))
    seen = []
    for _ in range(5):
        seen.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()
    assert [round(v, 6) for v in seen] == [0.01, 0.0075, 0.005, 0.0025, 0.0]
