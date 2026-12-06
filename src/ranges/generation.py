"""Text generation from a Qwen3 model, for looking at what a model actually writes.

- Base models (`Qwen/Qwen3-0.6B-Base`) only continue text: the prompt is fed as is.
- Chat models (`Qwen/Qwen3-0.6B`) get the chat template. With `thinking` on, Qwen3 first writes its reasoning inside
  `<think>...</think>` and then the answer; `Generation.thinking` and `Generation.answer` split the two.
- Decoding is greedy unless `temperature` > 0. Qwen recommends sampling (temperature 0.6, top-p 0.95) in thinking
  mode, because greedy decoding can loop.
"""

from dataclasses import dataclass

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from .config import Qwen3Model
from .models import adapter_for

THINK_END = "</think>"


@dataclass
class Generation:
    prompt: str
    """The exact text the model saw, after any chat template."""
    completion: str
    """Everything the model wrote, special tokens removed."""
    thinking: str | None
    """The reasoning inside <think>...</think>, for a chat model in thinking mode."""
    answer: str
    """The completion after the reasoning (all of it when there is none)."""
    new_tokens: int


def default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_model(name: str, revision: str | None = None, device: str | None = None) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    return adapter_for(Qwen3Model(name=name, revision=revision)).load(device or default_device())


def format_prompt(tokenizer: PreTrainedTokenizerBase, prompt: str, chat: bool, thinking: bool) -> str:
    if not chat:
        return prompt
    messages = [{"role": "user", "content": prompt}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=thinking)


def split_thinking(completion: str) -> tuple[str | None, str]:
    """(reasoning, answer). The template may already open <think>, so only the closing tag is looked for."""
    if THINK_END not in completion:
        return None, completion
    reasoning, answer = completion.split(THINK_END, 1)
    return reasoning.replace("<think>", "").strip(), answer.strip()


@torch.no_grad()
def generate(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    prompt: str,
    *,
    chat: bool = False,
    thinking: bool = True,
    max_new_tokens: int = 512,
    temperature: float = 0.0,
    stop: list[str] | None = None,
) -> Generation:
    """Generate one completion. `stop` strings end generation early (e.g. "\\ndef " for code completion)."""
    text = format_prompt(tokenizer, prompt, chat, thinking)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    sampling = dict(do_sample=True, temperature=temperature, top_p=0.95) if temperature > 0 else dict(do_sample=False)
    output = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        stop_strings=stop,
        tokenizer=tokenizer if stop else None,
        pad_token_id=tokenizer.pad_token_id,
        **sampling,
    )
    new = output[0, inputs["input_ids"].shape[1] :]
    completion = tokenizer.decode(new, skip_special_tokens=True)
    if stop:
        cut = min((completion.find(s) for s in stop if s in completion), default=len(completion))
        completion = completion[:cut]
    reasoning, answer = split_thinking(completion) if chat else (None, completion)
    return Generation(prompt=text, completion=completion, thinking=reasoning, answer=answer, new_tokens=len(new))
