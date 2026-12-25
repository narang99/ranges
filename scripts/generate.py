"""Generate from a Qwen3 model and print the full output. Runs on a Mac (MPS), a T4, or CPU.

    uv run python scripts/generate.py --model Qwen/Qwen3-0.6B-Base --prompt "def fibonacci(n):"
    uv run python scripts/generate.py --model Qwen/Qwen3-0.6B --chat --prompt "Why is the sky blue?"
    uv run python scripts/generate.py --model Qwen/Qwen3-0.6B --chat --no-thinking --prompt-file question.txt

See `ranges.generation` for base vs chat models and thinking mode.
"""

import argparse
from pathlib import Path

from ranges.config import ModelConfig
from ranges.generation import default_device, generate
from ranges.model import load_model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B-Base")
    parser.add_argument("--revision")
    parser.add_argument("--prompt")
    parser.add_argument("--prompt-file", type=Path)
    parser.add_argument("--chat", action="store_true", help="apply the chat template (chat models only)")
    parser.add_argument("--no-thinking", action="store_true", help="chat models: answer without <think> reasoning")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.0, help="0 is greedy")
    parser.add_argument("--stop", action="append", help="stop string; repeatable")
    parser.add_argument("--device")
    args = parser.parse_args()
    prompt = args.prompt_file.read_text() if args.prompt_file else args.prompt
    if prompt is None:
        parser.error("give --prompt or --prompt-file")

    model, tokenizer = load_model(ModelConfig(name=args.model, revision=args.revision), args.device or default_device())
    out = generate(
        model,
        tokenizer,
        prompt,
        chat=args.chat,
        thinking=not args.no_thinking,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        stop=args.stop,
    )
    print("=== prompt as the model saw it ===")
    print(out.prompt)
    if out.thinking is not None:
        print("=== thinking ===")
        print(out.thinking)
    print("=== answer ===" if out.thinking is not None else "=== completion ===")
    print(out.answer)
    print(f"=== {out.new_tokens} new tokens ===")


if __name__ == "__main__":
    main()
