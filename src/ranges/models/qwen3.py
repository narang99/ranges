"""Load Qwen3 directly and locate its MLP and attention output projections."""

import torch
from torch import nn
from transformers import AutoTokenizer, PreTrainedTokenizerBase, Qwen3ForCausalLM

from ..config import Qwen3Model, Writer


class Qwen3Adapter:
    def __init__(self, config: Qwen3Model):
        self.config = config

    def load(self, device: str) -> tuple[Qwen3ForCausalLM, PreTrainedTokenizerBase]:
        cfg = self.config
        if cfg.dtype == "auto":
            dtype = torch.float32 if torch.device(device).type == "cpu" else torch.bfloat16
        else:
            dtype = getattr(torch, cfg.dtype)
        torch.set_float32_matmul_precision(cfg.matmul_precision)
        tokenizer = AutoTokenizer.from_pretrained(cfg.name, revision=cfg.revision)
        tokenizer.padding_side = "right"
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = Qwen3ForCausalLM.from_pretrained(cfg.name, revision=cfg.revision, dtype=dtype, device_map=device)
        return model.eval(), tokenizer

    def writer_projection(self, model: Qwen3ForCausalLM, layer: int, writer: Writer) -> nn.Module:
        block = model.model.layers[layer]
        match writer:
            case "mlp":
                return block.mlp.down_proj
            case "attention":
                return block.self_attn.o_proj
