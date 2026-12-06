"""Show what a small Qwen3 writes for one HumanEval problem, and whether it passes the tests.

    uv run python experiments/qwen3-small-generation/humaneval.py --task 0
    uv run python experiments/qwen3-small-generation/humaneval.py --task 10 --chat --model Qwen/Qwen3-0.6B

- Base model: the prompt is the function signature and docstring, and the model completes the body. This is how
  base models are scored on HumanEval/EvalPlus. Generation stops at the next top-level statement.
- Chat model: the same prompt wrapped in an instruction. In thinking mode the full reasoning is printed too.
- The completed program runs with the task's tests in a separate Python process, with a timeout.
"""

import argparse
import re
import subprocess
import sys
import tempfile

from datasets import load_dataset

from ranges.generation import generate, load_model

BASE_STOPS = ["\ndef ", "\nclass ", "\nif __name__", "\nprint(", "\n#"]


def chat_instruction(prompt: str) -> str:
    return f"Complete this Python function. Reply with the full function in one ```python code block.\n\n```python\n{prompt}```"


def code_from_reply(reply: str) -> str:
    blocks = re.findall(r"```(?:python)?\n(.*?)```", reply, flags=re.S)
    return blocks[-1] if blocks else reply


def passes(program: str, timeout: float = 10.0) -> tuple[bool, str]:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(program)
    try:
        run = subprocess.run([sys.executable, "-I", f.name], capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return False, "timeout"
    return run.returncode == 0, run.stderr.strip()[-800:]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=int, default=0)
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B-Base")
    parser.add_argument("--chat", action="store_true")
    parser.add_argument("--no-thinking", action="store_true")
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--temperature", type=float, default=0.0)
    args = parser.parse_args()

    task = load_dataset("openai/openai_humaneval", split="test")[args.task]
    model, tokenizer = load_model(args.model)
    if args.chat:
        out = generate(model, tokenizer, chat_instruction(task["prompt"]), chat=True, thinking=not args.no_thinking,
                       max_new_tokens=args.max_new_tokens, temperature=args.temperature)
        program = code_from_reply(out.answer)
    else:
        out = generate(model, tokenizer, task["prompt"], max_new_tokens=args.max_new_tokens,
                       temperature=args.temperature, stop=BASE_STOPS)
        program = task["prompt"] + out.completion
    ok, error = passes(f"{program}\n\n{task['test']}\ncheck({task['entry_point']})\n")

    print(f"=== {task['task_id']} ({args.model}{', chat' if args.chat else ''}) ===")
    print("=== prompt as the model saw it ===")
    print(out.prompt)
    if out.thinking is not None:
        print("=== thinking ===")
        print(out.thinking)
    print("=== model output ===")
    print(out.answer)
    print(f"=== tests: {'PASS' if ok else 'FAIL'} ({out.new_tokens} new tokens) ===")
    if not ok:
        print(error)


if __name__ == "__main__":
    main()
