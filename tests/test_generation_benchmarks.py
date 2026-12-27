"""Answer extraction and scoring of the generation benchmarks, on hand-written replies. No model, no downloads."""

import pytest

from ranges.benchmarks.code_execution import before_fence, pass_each
from ranges.benchmarks.cruxeval import predicted_literal, same_literal
from ranges.benchmarks.evalplus import mbpp_program, mbpp_prompt
from ranges.benchmarks.math500 import final_answer, last_boxed, same_mathematics


def test_programs_pass_fail_and_time_out_in_order():
    sources = ["assert 1 + 1 == 2", "assert 1 + 1 == 3", "while True: pass", "x = 1\n```\n", "pass"]
    assert pass_each(sources, timeout=2) == [True, False, False, False, True]


def test_only_text_before_the_fence_is_kept():
    assert before_fence("    return 1\n```\nThis returns one.") == "    return 1\n"
    assert before_fence("    return 1\n") == "    return 1\n"


def test_mbpp_prompt_shows_the_first_test_and_program_runs():
    problem = {"prompt": "Write a function to add.", "test_list": ["assert add(1, 2) == 3", "assert add(0, 0) == 0"]}
    assert mbpp_prompt(problem) == '"""\nWrite a function to add.\nassert add(1, 2) == 3\n"""\n'
    tests = "\n".join(problem["test_list"])
    right, wrong = "def add(a, b):\n    return a + b", "def add(a, b):\n    return a - b"
    assert pass_each([mbpp_program(c, ["import math"], tests) for c in (right, wrong)], timeout=10) == [True, False]


@pytest.mark.parametrize(
    ("reply", "call", "expected", "correct"),
    [
        ("assert f('a') == \"b\"\n", "f('a')", "'b'", True),
        ("assert f('a==b') == 'a==b'", "f('a==b')", "'a==b'", True),
        ("[1, 2]", "f(1)", "[1, 2]", True),
        ("assert f(1) == [1, 3]", "f(1)", "[1, 2]", False),
        ("assert f(1) == f(1)", "f(1)", "2", False),
        ("assert f(1) == 1 + 1", "f(1)", "2", False),
    ],
)
def test_cruxeval_reply(reply, call, expected, correct):
    assert same_literal(predicted_literal(reply, call), expected) is correct


def test_final_answer_prefers_the_statement_then_the_last_box():
    assert (
        final_answer(r"so $\boxed{3}$. Final Answer: The final answer is $\frac{1}{2}$. I hope it is correct.") == r"\frac{1}{2}"
    )
    assert final_answer(r"$\boxed{1}$ and $\boxed{\frac{2}{3}}$") == r"\frac{2}{3}"
    assert final_answer("I keep going") is None
    assert last_boxed(r"\boxed{\frac{1}{") is None


@pytest.mark.parametrize(
    ("predicted", "expected", "same"),
    [
        (r"\frac12", "0.5", True),
        (r"\frac{1}{2}", r"\frac{2}{4}", True),
        ("[2,5)", "[2,5)", True),
        ("[2,5]", "[2,5)", False),
        ("16", "61", False),
    ],
)
def test_same_mathematics(predicted, expected, same):
    assert same_mathematics(predicted, expected) is same
