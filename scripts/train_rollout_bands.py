"""Continue training band thresholds on generated continuations. GPU.

    python scripts/train_rollout_bands.py --config experiments/qwen3-sentiment-direction/train_rollout_gated_k256.yaml

- See `ranges.rollouts`. Starts from trained two-threshold gates (`start`), or with every value kept when the config has
  no `start`, and writes the same thresholds format.
- Writes results/<run_id>/thresholds.safetensors and training.json (config, every step, every validation check).
"""

import json
import random
import sys
import time

import torch

from ranges.ablation import load_poles
from ranges.config import RolloutTrainingRunConfig, load_run_config
from ranges.learned_bands import LearnedBands, save_thresholds
from ranges.models import adapter_for
from ranges.poles import collect_windows
from ranges.rollouts import continue_bands, train_on_rollouts


def main() -> None:
    cfg = load_run_config(RolloutTrainingRunConfig, sys.argv[1:])
    started = time.time()
    torch.manual_seed(cfg.seed)
    adapter = adapter_for(cfg.model)
    model, tokenizer = adapter.load(cfg.device)
    layers = cfg.training.layers(model.config.num_hidden_layers)
    poles = load_poles(cfg.thresholds, cfg.low, cfg.high, model.device, cfg.replacement, cfg.writer)
    if cfg.start is None:
        eps = cfg.training.eps_start or cfg.training.eps
        bands = LearnedBands(poles, layers, eps, start_open=True).to(model.device)
    else:
        trained = load_poles(cfg.start, "lo", "hi", model.device, "replacement", cfg.writer)
        bands = continue_bands(poles, trained, layers, cfg.training.eps).to(model.device)

    prompt = cfg.training.prompt_tokens
    length = prompt + cfg.training.rollout_tokens if cfg.training.writer_model == "corpus" else prompt
    windows = [w[:length] for w in collect_windows(cfg.text, tokenizer) if len(w) >= length]
    random.Random(cfg.seed).shuffle(windows)
    prompts = torch.tensor(windows, device=model.device)
    held_out = cfg.training.validation_prompts
    print(f"[text] {len(prompts) - held_out} training prompts, {held_out} held out", flush=True)
    steps, checks = train_on_rollouts(
        model, adapter, bands, prompts[held_out:], prompts[:held_out, :prompt], tokenizer.eos_token_id, cfg.training
    )

    cfg.result_dir.mkdir(parents=True, exist_ok=True)
    save_thresholds(bands, cfg.result_dir / "thresholds.safetensors")
    out = dict(
        config=cfg.model_dump(mode="json"),
        seconds=time.time() - started,
        steps=[s.model_dump() for s in steps],
        validation=[c.model_dump() for c in checks],
    )
    (cfg.result_dir / "training.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"[total] {time.time() - started:.0f}s, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")


if __name__ == "__main__":
    main()
