"""Grade a judge's detection answers against the hidden key from `judge_inputs.py`. No GPU.

    uv run python experiments/qwen3-small-generation/atlas/judge_score.py --neuron 1940 --tail above

- Reads `judge/<n>_<tail>_answers.txt`: the judge's reply, one `<number>: yes|no` per line.
- Prints accuracy (chance is 0.5 with the balanced test), precision and recall for "in the tail", and the misses
  with their values, then saves the summary to `judge/<n>_<tail>_grade.json`.
"""

import argparse
import json
import re
from pathlib import Path

HERE = Path(__file__).parent / "judge"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--neuron", type=int, required=True)
    parser.add_argument("--tail", choices=["below", "above"], required=True)
    args = parser.parse_args()
    stem = f"{args.neuron}_{args.tail}"
    key = json.loads((HERE / f"{stem}_key.json").read_text())
    said = {m.group(1): m.group(2).lower() == "yes"
            for m in re.finditer(r"^\s*(\d+)\s*[:.)-]\s*(yes|no)\b", (HERE / f"{stem}_answers.txt").read_text(), re.I | re.M)}
    missing = sorted(set(key) - set(said), key=int)
    assert not missing, f"no answer for {missing}"

    truth = {k: v["in_tail"] for k, v in key.items()}
    tp = sum(said[k] and truth[k] for k in key)
    fp = sum(said[k] and not truth[k] for k in key)
    fn = sum(not said[k] and truth[k] for k in key)
    grade = {
        "accuracy": sum(said[k] == truth[k] for k in key) / len(key),
        "precision": tp / max(tp + fp, 1),
        "recall": tp / max(tp + fn, 1),
        "n": len(key),
        "false_negatives": [(k, round(key[k]["value"], 3)) for k in key if truth[k] and not said[k]],
        "false_positives": [(k, round(key[k]["value"], 3)) for k in key if said[k] and not truth[k]],
    }
    (HERE / f"{stem}_grade.json").write_text(json.dumps(grade, indent=1) + "\n")
    print(json.dumps(grade, indent=1))


if __name__ == "__main__":
    main()
