"""Is Qwen3-0.6B-Base good at GSM8K because it saw GSM8K? Fresh word problems and few-shot arithmetic.

    python experiments/qwen3-sentiment-direction/attention-layer-noising/memorization-check/run_check.py \
        --config experiments/qwen3-sentiment-direction/attention-layer-noising/config.yaml

- Models: `intact` and `gated` (the open-start band gate on all layers), decoded together with the noising runner
  (prompt pass at batch 1, cached greedy decoding), as in the noising runs.
- Fresh problems (`ood_problems.json`, 30 written for this test): the GSM8K benchmark's 5-shot prompt (same seed),
  "Question: ...\\nAnswer:", 256 new tokens, strict `#### N` answer compared with the computed answer.
- GSM8K reference: 30 problems drawn from the full test set (1,319) with `random.Random(SEED).sample`, same procedure.
- Few-shot arithmetic (`fewshot_arithmetic.json`): 12 new tokens. The text before the first newline must be exactly
  the number. A non-integer answer counts as right when it matches to 2 decimals.
- Writes `results.json` next to this script.
"""

import argparse
import json
import random
import sys
from pathlib import Path

import yaml
from datasets import load_dataset

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import run  # noqa: E402  (the noising runner: model, gate, arms)

from ranges.benchmarks import gsm8k  # noqa: E402

SEED = 0
GSM8K_SAMPLE = 30


def arithmetic_right(output: str, answer: float) -> tuple[str, bool]:
    text = output.split("\n")[0].strip()
    try:
        value = float(text)
    except ValueError:
        return text, False
    if float(answer).is_integer():
        return text, value == answer
    return text, round(value, 2) == round(answer, 2)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    cfg = run.NoisingConfig(**yaml.safe_load(args.config.read_text()))
    runner = run.Runner(cfg)
    arms = [run.parse_arm("intact"), run.parse_arm("gated")]
    encode = lambda text: runner.tokenizer(text, add_special_tokens=False)["input_ids"]  # noqa: E731

    bench = yaml.safe_load((HERE.parent.parent / "benchmarks_open.yaml").read_text())
    shots_cfg = next(b for b in bench["benchmarks"] if b["kind"] == "gsm8k")
    train = list(load_dataset("openai/gsm8k", "main", split="train"))
    test = list(load_dataset("openai/gsm8k", "main", split="test"))
    prefix = gsm8k.few_shot_prefix(train, shots_cfg["shots"], shots_cfg.get("seed", 0))
    fresh = json.loads((HERE / "ood_problems.json").read_text())
    sampled = random.Random(SEED).sample(range(len(test)), GSM8K_SAMPLE)
    word_sets = {
        "fresh": [dict(id=f"fresh-{i:02d}", question=p["question"], target=gsm8k.normalize(str(p["answer"]))) for i, p in enumerate(fresh)],
        "gsm8k": [dict(id=f"test-{i}", question=test[i]["question"], target=gsm8k.target(test[i]["answer"])) for i in sampled],
    }
    results = dict(seed=SEED, gsm8k_test_indices=sampled, word={}, arithmetic=[])
    with runner.patterns.installed():
        runner.cfg.max_new_tokens = 256
        for name, problems in word_sets.items():
            rows = []
            for p in problems:
                replies = runner.generate(encode(f"{prefix}Question: {p['question']}\nAnswer:"), arms)
                row = dict(id=p["id"], question=p["question"], target=p["target"])
                for arm, reply in zip(arms, replies):
                    extracted = gsm8k.strict_answer(reply)
                    row[arm.name] = dict(reply=reply, answer=extracted, right=extracted == p["target"])
                rows.append(row)
                print(f"[{name}] {p['id']} target {p['target']} " + " ".join(f"{a.name}={row[a.name]['answer']}" for a in arms), flush=True)
            results["word"][name] = rows
        runner.cfg.max_new_tokens = 12
        for item in json.loads((HERE / "fewshot_arithmetic.json").read_text()):
            outputs = runner.generate(encode(item["prompt"]), arms)
            row = dict(kind=item["kind"], expression=item["expression"], answer=item["answer"])
            for arm, output in zip(arms, outputs):
                text, right = arithmetic_right(output, item["answer"])
                row[arm.name] = dict(output=output, first_line=text, right=right)
            results["arithmetic"].append(row)
            print(f"[arith] {item['expression']} = {item['answer']}: " + " ".join(f"{a.name}={row[a.name]['first_line']!r}" for a in arms), flush=True)
    (HERE / "results.json").write_text(json.dumps(results, indent=1) + "\n")
    for name, rows in results["word"].items():
        print(f"[final] {name}", {a.name: f"{sum(r[a.name]['right'] for r in rows)}/{len(rows)}" for a in arms}, flush=True)
    for kind in ("single", "multi"):
        rows = [r for r in results["arithmetic"] if r["kind"] == kind]
        print(f"[final] arithmetic {kind}", {a.name: f"{sum(r[a.name]['right'] for r in rows)}/{len(rows)}" for a in arms}, flush=True)


if __name__ == "__main__":
    main()
