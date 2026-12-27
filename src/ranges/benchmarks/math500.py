"""MATH-500: 500 competition problems from the MATH test set (arXiv 2103.03874, subset of 2305.20050). Greedy, 4 shots.

- Prompt: the four worked problems of Minerva (arXiv 2206.14858), the usual base-model prompt for MATH. Each solution
  ends with `Final Answer: The final answer is $...$. I hope it is correct.`
- Generation stops when the model starts another `Problem:`.
- Answer: the text of the first `The final answer is $...$`, else the last `\\boxed{...}`, else wrong.
- `correct`: `math_verify` compares the two answers as mathematics, so `\\frac12` equals `0.5`.
- `finished`: a final answer was found at all. It separates wrong answers from replies that ran out or looped.
"""

import re

from datasets import load_dataset
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from ..config import Math500
from .base import ItemScores, encode, subsample
from .decoding import greedy_replies

DATASET = ("HuggingFaceH4/MATH-500", "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be")
STOP_STRINGS = ["Problem:"]
FINAL_ANSWER = re.compile(r"[Tt]he final answer is:?\s*\$(.+?)\$(?:\.|\s|$)", re.DOTALL)
SHOTS = r"""Problem:
Find the domain of the expression $\frac{\sqrt{x-2}}{\sqrt{5-x}}$.

Solution:
The expressions inside each square root must be non-negative. Therefore, $x-2 \ge 0$, so $x\ge2$, and $5 - x \ge 0$, so $x \le 5$. Also, the denominator cannot be equal to zero, so $5-x>0$, which gives $x<5$. Therefore, the domain of the expression is $\boxed{[2,5)}$.
Final Answer: The final answer is $[2,5)$. I hope it is correct.

Problem:
If $\det \mathbf{A} = 2$ and $\det \mathbf{B} = 12,$ then find $\det (\mathbf{A} \mathbf{B}).$

Solution:
We have that $\det (\mathbf{A} \mathbf{B}) = (\det \mathbf{A})(\det \mathbf{B}) = (2)(12) = \boxed{24}.$
Final Answer: The final answer is $24$. I hope it is correct.

Problem:
Terrell usually lifts two 20-pound weights 12 times. If he uses two 15-pound weights instead, how many times must Terrell lift them in order to lift the same total weight?

Solution:
If Terrell lifts two 20-pound weights 12 times, he lifts a total of $2\cdot 12\cdot20=480$ pounds of weight. If he lifts two 15-pound weights instead for $n$ times, he will lift a total of $2\cdot15\cdot n=30n$ pounds of weight. Equating this to 480 pounds, we can solve for $n$:
\begin{align*}
30n&=480\\
\Rightarrow\qquad n&=480/30=\boxed{16}
\end{align*}
Final Answer: The final answer is $16$. I hope it is correct.

Problem:
If the system of equations

\begin{align*}
6x-4y&=a,\\
6y-9x &=b.
\end{align*}has a solution $(x, y)$ where $x$ and $y$ are both nonzero, find $\frac{a}{b},$ assuming $b$ is nonzero.

Solution:
If we multiply the first equation by $-\frac{3}{2}$, we obtain

$$6y-9x=-\frac{3}{2}a.$$Since we also know that $6y-9x=b$, we have

$$-\frac{3}{2}a=b\Rightarrow\frac{a}{b}=\boxed{-\frac{2}{3}}.$$
Final Answer: The final answer is $-\frac{2}{3}$. I hope it is correct.

"""


def prompt(problem: str) -> str:
    return f"{SHOTS}Problem:\n{problem.strip()}\n\nSolution:\n"


def last_boxed(text: str) -> str | None:
    """The contents of the last `\\boxed{...}`. Braces nest, so they are counted."""
    start = text.rfind(r"\boxed{")
    if start < 0:
        return None
    begin = start + len(r"\boxed{")
    depth = 1
    for position in range(begin, len(text)):
        depth += {"{": 1, "}": -1}.get(text[position], 0)
        if depth == 0:
            return text[begin:position]
    return None


def final_answer(reply: str) -> str | None:
    match = FINAL_ANSWER.search(reply)
    return match.group(1).strip() if match else last_boxed(reply)


def same_mathematics(predicted: str, expected: str) -> bool:
    from math_verify import parse, verify

    return bool(verify(parse(f"${expected}$"), parse(f"${predicted}$")))


class Math500Benchmark:
    name = "math500"

    def __init__(self, cfg: Math500):
        self.cfg = cfg
        self.rows: list[dict] = []
        self.prompts: list[list[int]] = []

    def prepare(self, tokenizer: PreTrainedTokenizerBase) -> None:
        path, revision = DATASET
        self.rows = subsample(list(load_dataset(path, revision=revision, split="test")), self.cfg.n_items, self.cfg.seed)
        self.prompts = [encode(tokenizer, prompt(row["problem"])) for row in self.rows]
        print(f"[{self.name}] {len(self.rows)} problems, prompts up to {max(len(p) for p in self.prompts)} tokens")

    def score(self, replies: list[str]) -> ItemScores:
        answers = [final_answer(reply) for reply in replies]
        correct = [a is not None and same_mathematics(a, row["answer"]) for a, row in zip(answers, self.rows, strict=True)]
        return ItemScores(metrics={"correct": correct, "finished": [a is not None for a in answers]}, samples=replies)

    def evaluate(self, model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase) -> ItemScores:
        return self.score(
            greedy_replies(model, tokenizer, self.prompts, self.cfg.max_new_tokens, self.cfg.batch_size, STOP_STRINGS)
        )
