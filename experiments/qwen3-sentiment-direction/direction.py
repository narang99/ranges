"""Sentiment difference-in-means direction in the intact and gated models, layer by layer. GPU.

    python experiments/qwen3-sentiment-direction/direction.py

Data (SST-2, `stanfordnlp/sst2`; the gates never trained on it):
- fit: 1,000 positive and 1,000 negative train sentences with at least 10 words (seed 0);
- test: the 872 validation sentences.
- Each sentence is read inside `Review: {sentence}\\nSentiment:` (sentence and suffix tokenized separately) at two tokens: the sentence's last token
  (`sentence end`) and the final `:` (`template end`).

Per arm (intact, then each `gates.default_arms()` gate), position and layer (residual stream after the block):
- direction d = mean(positive) - mean(negative) on fit;
- `cos to intact`: cosine of d with the intact model's d;
- `split-half cos`: cosine between directions fit on two random halves of fit (how stable d is at all);
- `auroc` and `d'` of the test projections on the arm's own unit direction;
- `auroc on intact d`: the arm's test activations projected on the intact model's direction (does it transfer);
- `|d|` relative to the intact |d|.
Behaviour at `template end`: logit(` positive`) - logit(` negative`) on test (accuracy at 0 and at the fit-set median),
and the mean KL(intact || arm) of the next-token distribution there.

Decomposition of the intact direction (fit set, intact model):
- The residual at layer L is the embedding plus every attention and MLP output of layers <= L, each linear in its
  writer units (o_proj and down_proj inputs). So the class-mean gap along the unit direction u_L splits exactly into
  units: gap = embed + sum_j [ (Delta mean of a_j) . (W_j^T u_L) ] over both writers.
- Each unit's value is a = m + (a - m)·[in band] + (a - m)·[in tail], m the learned gate's median (constant, so no
  class gap). The `band` term is what the learned gate would remove; the `tail` term is what it keeps.
- Baseline: the band's share of total |a - m| mass on the fit set (how much movement sits in the band at all).

Writes `direction.json`, `direction.md` and `directions.safetensors` (each arm's d per position and layer).
"""

import json
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import load_dataset
from safetensors.torch import save_file

from gates import JointAblation, default_arms, run_arguments
from ranges.ablation import load_poles
from ranges.config import Qwen3Model
from ranges.models import adapter_for, hooks

HERE = Path(__file__).parent
TEMPLATE = "Review: {}\nSentiment:"
POSITIONS = ("sentence end", "template end")
FIT_PER_CLASS = 1000
MIN_WORDS = 10
BATCH = 32
SEED = 0


def sst2() -> tuple[list[dict], list[dict]]:
    train = load_dataset("stanfordnlp/sst2", split="train")
    rng = random.Random(SEED)
    fit = []
    for label in (0, 1):
        pool = [r for r in train if r["label"] == label and len(r["sentence"].split()) >= MIN_WORDS]
        fit += rng.sample(pool, FIT_PER_CLASS)
    test = list(load_dataset("stanfordnlp/sst2", split="validation"))
    return ([{"sentence": r["sentence"].strip(), "label": r["label"]} for r in fit],
            [{"sentence": r["sentence"].strip(), "label": r["label"]} for r in test])


def encode(tokenizer, examples: list[dict]) -> list[dict]:
    """Token ids and the two read positions.

    The sentence part (`Review: {sentence}`) and the suffix (`\nSentiment:`) are tokenized separately and joined, so
    the sentence's last token is never merged with the newline (Qwen merges `.` and `\n` into one token otherwise).
    """
    suffix = tokenizer("\nSentiment:", add_special_tokens=False)["input_ids"]
    out = []
    for e in examples:
        prefix = tokenizer("Review: " + e["sentence"], add_special_tokens=False)["input_ids"]
        out.append({"ids": prefix + suffix, "reads": [len(prefix) - 1, len(prefix) + len(suffix) - 1], "label": e["label"]})
    return out


class Run:
    """One pass over a set of examples with or without a gate: residual streams at the read tokens, logits at
    `template end`, and (optionally) class sums of band and tail parts of every writer unit."""

    def __init__(self, model, adapter, bands: dict | None = None):
        self.model, self.adapter, self.bands = model, adapter, bands
        self.n_layers = model.config.num_hidden_layers

    @torch.no_grad()
    def __call__(self, examples: list[dict], pad_id: int, gate: JointAblation | None = None):
        model, n_layers = self.model, self.n_layers
        device = model.device
        streams, logits_end, labels = [], [], []
        sums = None
        if self.bands is not None:
            sums = {w: {"band": torch.zeros(2, 2, n_layers, b["lo"].shape[-1], device=device),
                        "tail": torch.zeros(2, 2, n_layers, b["lo"].shape[-1], device=device),
                        "band_mass": torch.zeros(2, n_layers, device=device),
                        "tail_mass": torch.zeros(2, n_layers, device=device)} for w, b in self.bands.items()}
            sums["embed"] = torch.zeros(2, 2, model.config.hidden_size, device=device)
        for start in range(0, len(examples), BATCH):
            chunk = examples[start : start + BATCH]
            width = max(len(e["ids"]) for e in chunk)
            ids = torch.full((len(chunk), width), pad_id, device=device)
            mask = torch.zeros_like(ids)
            for i, e in enumerate(chunk):
                ids[i, : len(e["ids"])] = torch.tensor(e["ids"], device=device)
                mask[i, : len(e["ids"])] = 1
            rows = torch.arange(len(chunk), device=device)[:, None]
            reads = torch.tensor([e["reads"] for e in chunk], device=device)  # [batch, position]
            label = torch.tensor([e["label"] for e in chunk], device=device)
            layer_out = [None] * n_layers

            def keep_layer(k):
                def hook(_module, _args, output):
                    h = output[0] if isinstance(output, tuple) else output
                    layer_out[k] = h[rows, reads].float()  # [batch, position, hidden]
                return hook

            handles = [model.model.layers[k].register_forward_hook(keep_layer(k)) for k in range(n_layers)]
            if sums is not None:
                handles += self.decomposition_hooks(sums, rows, reads, label)
            with hooks(handles):
                if gate is None:
                    out = model(input_ids=ids, attention_mask=mask, use_cache=False)
                else:
                    with gate.applied(model, self.adapter):
                        out = model(input_ids=ids, attention_mask=mask, use_cache=False)
            logits_end.append(out.logits[rows[:, 0], reads[:, 1]].float().cpu())
            streams.append(torch.stack(layer_out, 2).cpu())  # [batch, position, layer, hidden]
            labels.append(label.cpu())
            del out
        return torch.cat(streams), torch.cat(logits_end), torch.cat(labels), sums

    def decomposition_hooks(self, sums, rows, reads, label):
        model, adapter = self.model, self.adapter
        one_hot = F.one_hot(label, 2).float()  # [batch, class]

        def keep_units(writer, k):
            b = self.bands[writer]
            lo, hi, m = b["lo"][k], b["hi"][k], b["replacement"][k]

            def hook(_module, args):
                a = args[0][rows, reads].float()  # [batch, position, unit]
                in_band = (a > lo) & (a < hi)
                dev = a - m
                band, tail = dev * in_band, dev * ~in_band
                s = sums[writer]
                s["band"][:, :, k] += torch.einsum("bc,bpu->cpu", one_hot, band)
                s["tail"][:, :, k] += torch.einsum("bc,bpu->cpu", one_hot, tail)
                s["band_mass"][:, k] += band.abs().sum((0, 2))
                s["tail_mass"][:, k] += tail.abs().sum((0, 2))
            return hook

        def keep_embed(_module, _args, output):
            sums["embed"] += torch.einsum("bc,bph->cph", one_hot, output[rows, reads].float())

        handles = [model.model.embed_tokens.register_forward_hook(keep_embed)]
        for writer in self.bands:
            handles += [adapter.writer_projection(model, k, writer).register_forward_pre_hook(keep_units(writer, k))
                        for k in range(self.n_layers)]
        return handles


def auroc(scores: torch.Tensor, labels: torch.Tensor) -> float:
    """P(score of a random positive > score of a random negative), ties counted half."""
    pos, neg = scores[labels == 1], scores[labels == 0]
    greater = (pos[:, None] > neg[None, :]).float().mean()
    ties = (pos[:, None] == neg[None, :]).float().mean()
    return float(greater + 0.5 * ties)


def d_prime(scores: torch.Tensor, labels: torch.Tensor) -> float:
    pos, neg = scores[labels == 1], scores[labels == 0]
    return float((pos.mean() - neg.mean()) / torch.sqrt((pos.var() + neg.var()) / 2))


def class_gap(h: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """mean(positive) - mean(negative) over the first axis."""
    return h[labels == 1].mean(0) - h[labels == 0].mean(0)


def split_half_cos(h: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """[position, layer] cosine between directions fit on two random label-stratified halves."""
    g = torch.Generator().manual_seed(SEED)
    half = torch.zeros(len(labels), dtype=torch.bool)
    for c in (0, 1):
        idx = (labels == c).nonzero()[:, 0]
        half[idx[torch.randperm(len(idx), generator=g)[: len(idx) // 2]]] = True
    a, b = class_gap(h[half], labels[half]), class_gap(h[~half], labels[~half])
    return F.cosine_similarity(a, b, dim=-1)


def main() -> None:
    args = run_arguments()
    learned = {"mlp": f"runs/{args.joint}/thresholds.safetensors", "attention": f"runs/{args.joint}/attention_thresholds.safetensors"}
    adapter = adapter_for(Qwen3Model(name="Qwen/Qwen3-0.6B-Base", dtype="float32"))
    model, tokenizer = adapter.load("cuda")
    n_layers = model.config.num_hidden_layers
    layers = list(range(n_layers))
    fit_raw, test_raw = sst2()
    fit, test = encode(tokenizer, fit_raw), encode(tokenizer, test_raw)
    print(f"[data] fit {len(fit)} of {len(fit_raw)}, test {len(test)} of {len(test_raw)}", flush=True)
    word_ids = [tokenizer(w, add_special_tokens=False)["input_ids"] for w in (" positive", " negative")]
    assert all(len(w) == 1 for w in word_ids), word_ids
    positive_id, negative_id = word_ids[0][0], word_ids[1][0]

    bands = {}
    for writer, path in learned.items():
        poles = load_poles(Path(path), "lo", "hi", model.device, "replacement", writer)
        bands[writer] = {"lo": poles.low, "hi": poles.high, "replacement": poles.replacement}
    pad = tokenizer.pad_token_id
    h_fit, fit_logits_intact, y_fit, sums = Run(model, adapter, bands)(fit, pad)
    h_test, logits_intact, y_test, _ = Run(model, adapter)(test, pad)
    d_intact = class_gap(h_fit, y_fit)  # [position, layer, hidden]
    u_intact = F.normalize(d_intact, dim=-1)
    logp_intact = logits_intact.log_softmax(-1)

    def stats(name, h_fit_arm, h_test_arm, logits_arm, fit_logits_arm):
        d = class_gap(h_fit_arm, y_fit)
        u = F.normalize(d, dim=-1)
        half = split_half_cos(h_fit_arm, y_fit)
        own = torch.einsum("nplh,plh->npl", h_test_arm, u)
        transfer = torch.einsum("nplh,plh->npl", h_test_arm, u_intact)
        per = {}
        for p, position in enumerate(POSITIONS):
            per[position] = [{
                "layer": k,
                "cos_to_intact": float(F.cosine_similarity(d[p, k], d_intact[p, k], dim=0)),
                "split_half_cos": float(half[p, k]),
                "auroc": auroc(own[:, p, k], y_test),
                "d_prime": d_prime(own[:, p, k], y_test),
                "auroc_on_intact_d": auroc(transfer[:, p, k], y_test),
                "norm_ratio": float(d[p, k].norm() / d_intact[p, k].norm()),
            } for k in layers]
        margin = logits_arm[:, positive_id] - logits_arm[:, negative_id]
        fit_margin = fit_logits_arm[:, positive_id] - fit_logits_arm[:, negative_id]
        behaviour = {
            "accuracy_at_0": float(((margin > 0).long() == y_test).float().mean()),
            "accuracy_at_fit_median": float(((margin > fit_margin.median()).long() == y_test).float().mean()),
            "margin_auroc": auroc(margin, y_test),
            "kl_at_template_end": float(F.kl_div(logits_arm.log_softmax(-1), logp_intact, log_target=True, reduction="none").sum(-1).mean()),
        }
        print(f"[arm] {name}: {behaviour}", flush=True)
        return {"layers": per, "behaviour": behaviour}, d

    results, directions = {}, {}
    results["intact"], directions["intact"] = stats("intact", h_fit, h_test, logits_intact, fit_logits_intact)
    for arm in default_arms(args.joint, args.mlp):
        gate = JointAblation(arm, layers, model.device)
        hf, fl, _, _ = Run(model, adapter)(fit, pad, gate)
        ht, lt, _, _ = Run(model, adapter)(test, pad, gate)
        results[arm.name], directions[arm.name] = stats(arm.name, hf, ht, lt, fl)
        del hf, ht

    # Exact split of the intact class gap along u_L into embedding and writer units (band vs tail).
    counts = torch.bincount(y_fit, minlength=2).float().to(model.device)
    decomposition = {}
    for p, position in enumerate(POSITIONS):
        decomposition[position] = []
        for k in layers:
            u = u_intact[p, k].to(model.device)
            embed_mean = sums["embed"][:, p] / counts[:, None]
            row = {"layer": k, "gap": float(d_intact[p, k].norm()), "embed": float((embed_mean[1] - embed_mean[0]) @ u)}
            for writer in ("attention", "mlp"):
                for part in ("band", "tail"):
                    mean = sums[writer][part][:, p, : k + 1] / counts[:, None, None]  # [class, layer, unit]
                    gap = mean[1] - mean[0]
                    total = 0.0
                    for j in range(k + 1):
                        weight = adapter.writer_projection(model, j, writer).weight.float()  # [hidden, unit]
                        total += float(gap[j] @ (weight.T @ u))
                    row[f"{writer} {part}"] = total
                band_mass, tail_mass = sums[writer]["band_mass"][p, : k + 1].sum(), sums[writer]["tail_mass"][p, : k + 1].sum()
                row[f"{writer} band share of |a-m|"] = float(band_mass / (band_mass + tail_mass))
            row["rebuilt"] = row["embed"] + sum(row[f"{w} {q}"] for w in ("attention", "mlp") for q in ("band", "tail"))
            decomposition[position].append(row)

    save_file({f"{name}|{position}": d[p].contiguous() for name, d in directions.items() for p, position in enumerate(POSITIONS)},
              HERE / f"directions{args.tag}.safetensors")
    (HERE / f"direction{args.tag}.json").write_text(json.dumps({"fit": len(fit), "test": len(test), "arms": results,
                                                      "decomposition": decomposition}, indent=1) + "\n")
    report(results, decomposition, len(fit), len(test), args)


def report(results: dict, decomposition: dict, n_fit: int, n_test: int, args) -> None:
    shown = [0, 3, 6, 9, 12, 15, 18, 21, 24, 27]
    lines = [f"# Sentiment difference-in-means direction, intact vs gated (Qwen3-0.6B-Base, SST-2; joint {args.joint}, "
             f"MLP-only {args.mlp}; band/tail split by the joint gate)", "",
             f"Fit {n_fit} train sentences (balanced), test {n_test} validation sentences. Residual stream after each "
             "block. See `direction.py` for every column.", "", "## Behaviour at `template end` (test)", "",
             "| arm | accuracy (margin > 0) | accuracy (margin > fit median) | margin AUROC | KL vs intact |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for name, r in results.items():
        b = r["behaviour"]
        lines.append(f"| {name} | {b['accuracy_at_0']:.3f} | {b['accuracy_at_fit_median']:.3f} | {b['margin_auroc']:.3f} | {b['kl_at_template_end']:.4f} |")
    for position in POSITIONS:
        lines += ["", f"## Direction at `{position}`", "",
                  "| layer | arm | cos to intact | split-half cos | AUROC | d' | AUROC on intact d | \\|d\\| / intact |",
                  "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for k in shown:
            for name, r in results.items():
                s = r["layers"][position][k]
                lines.append(f"| {k} | {name} | {s['cos_to_intact']:.3f} | {s['split_half_cos']:.3f} | {s['auroc']:.3f} | "
                             f"{s['d_prime']:.2f} | {s['auroc_on_intact_d']:.3f} | {s['norm_ratio']:.2f} |")
        lines += ["", f"### Intact direction at `{position}`, split into band and tail parts (learned gate)", "",
                  "| layer | gap | embed | attention band | attention tail | MLP band | MLP tail | rebuilt | "
                  "attention band share of \\|a-m\\| | MLP band share of \\|a-m\\| |",
                  "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for k in shown:
            r = decomposition[position][k]
            lines.append(f"| {k} | {r['gap']:.2f} | {r['embed']:+.2f} | {r['attention band']:+.2f} | {r['attention tail']:+.2f} | "
                         f"{r['mlp band']:+.2f} | {r['mlp tail']:+.2f} | {r['rebuilt']:.2f} | "
                         f"{r['attention band share of |a-m|']:.2f} | {r['mlp band share of |a-m|']:.2f} |")
    (HERE / f"direction{args.tag}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
