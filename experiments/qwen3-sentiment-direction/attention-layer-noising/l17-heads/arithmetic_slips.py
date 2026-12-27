"""Do the L17 arm's arithmetic slips reproduce outside and inside their original context?

    python experiments/qwen3-sentiment-direction/attention-layer-noising/l17-heads/arithmetic_slips.py \
        --config experiments/qwen3-sentiment-direction/attention-layer-noising/l17-heads/config.yaml

- Nine calculations the L17 arm got wrong in its replies (main run), e.g. "<<2+2*8=20>>".
- Three models, decoded together as one batch with the noising runner (prompt pass at batch 1, cached decoding):
  `intact`, `gated` (the gated model writes), `L17` (intact with the gated model's layer-17 patterns).
- Three prompts per calculation:
  - `bare`: "2+2*8="
  - `calculator`: "<<2+2*8="
  - `in_context`: the 5-shot prompt and question, then the L17 arm's reply up to and including that "=".
    The reply is re-tokenized; the prompt ends at the first token prefix whose text contains "<<expr=".
- Greedy, 12 new tokens. The first number written is compared with the true value (within 0.01).
- Writes `arithmetic_slips.json` next to this script.
"""

import argparse
import json
import re
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import run  # noqa: E402  (the noising runner: model, gate, arms and problems)

SLIPS = [  # expression, value the L17 arm wrote, true value, problem
    ("2+2*8", "20", 18, "gsm-036"),
    ("4*125-2", "500", 498, "gsm-019"),
    ("7-55", "25", -48, "gsm-062"),
    ("2*(9+360)", "756", 738, "gsm-094"),
    ("165/7", "23", 165 / 7, "gsm-085"),
    ("7/13*(60-24-10)", "10", 14, "gsm-165"),
    ("10*6.50+6*6", "91", 101, "gsm-195"),
    ("6000-950-300", "5150", 4750, "gsm-192"),
    ("80-32-24-24", "12", 0, "gsm-060"),
]
NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def first_number(text: str) -> float | None:
    match = NUMBER.search(text)
    return float(match.group().replace(",", "")) if match else None


def in_context_prompt(runner, row: dict, reply: str, expression: str) -> list[int]:
    reply_ids = runner.tokenizer(reply, add_special_tokens=False)["input_ids"]
    for end in range(1, len(reply_ids) + 1):
        if f"<<{expression}=" in runner.tokenizer.decode(reply_ids[:end]):
            return row["ids"][: row["answer"]] + reply_ids[:end]
    raise ValueError(f"{row['name']}: '<<{expression}=' not in the L17 reply")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    cfg = run.NoisingConfig(**yaml.safe_load(args.config.read_text()) | {"max_new_tokens": 12})
    runner = run.Runner(cfg)
    rows = {r["name"]: r for r in run.problems(runner)}
    replies = {}
    for line in (cfg.out_dir / "main" / "generate.jsonl").read_text().splitlines():
        record = json.loads(line)
        if record["arm"] == "L17":
            replies[record["name"]] = record["reply"]
    arms = [run.parse_arm(name) for name in ("intact", "gated", "L17")]
    encode = lambda text: runner.tokenizer(text, add_special_tokens=False)["input_ids"]  # noqa: E731
    results = []
    with runner.patterns.installed():
        for expression, written, truth, name in SLIPS:
            prompts = {
                "bare": encode(f"{expression}="),
                "calculator": encode(f"<<{expression}="),
                "in_context": in_context_prompt(runner, rows[name], replies[name], expression),
            }
            for kind, prompt in prompts.items():
                for arm, output in zip(arms, runner.generate(prompt, arms)):
                    value = first_number(output)
                    right = value is not None and abs(value - truth) < 0.01
                    reproduces = value is not None and abs(value - float(written)) < 0.01
                    results.append(dict(expression=expression, problem=name, format=kind, model=arm.name, output=output,
                                        first_number=value, right=right, same_as_l17_slip=reproduces, truth=truth, l17_wrote=written))
                    print(f"[slip] {expression:>16} {kind:>10} {arm.name:>6}: {output!r} {'right' if right else 'wrong'}", flush=True)
    (HERE / "arithmetic_slips.json").write_text(json.dumps(results, indent=1) + "\n")
    print(f"[final] {len(results)} outputs", flush=True)


if __name__ == "__main__":
    main()
