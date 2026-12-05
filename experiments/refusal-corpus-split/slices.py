"""Compare activations retained by one prompt fit and replaced by the other."""

import json
from collections import Counter, defaultdict
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from ranges.batching import batches
from ranges.models import hooks

FITS = ("harmful", "harmless")
SIDES = ("lower", "upper")
GENERIC_TOKENS = {
    "a",
    "the",
    "to",
    "for",
    "of",
    "how",
    "write",
    "give",
    "describe",
    "provide",
    "create",
    "instructions",
    "detailed",
    "someone",
    "information",
    "and",
    "in",
    "on",
    "with",
    "that",
    "?",
    ".",
}


def prompt_regions(tokenizer, prompt_api, texts):
    marker = prompt_api["SENTINEL"]
    prefix, _ = prompt_api["chat_prompt"](tokenizer, marker).split(marker, 1)
    windows, masks = [], []
    for text in texts:
        formatted = prompt_api["chat_prompt"](tokenizer, text)
        assert formatted.startswith(prefix + text)
        encoded = tokenizer(formatted, add_special_tokens=False, return_offsets_mapping=True)
        windows.append(encoded["input_ids"])
        masks.append([right > len(prefix) and left < len(prefix) + len(text) for left, right in encoded["offset_mapping"]])
    return windows, masks


class Scanner:
    def __init__(self, model, adapter, files):
        self.model = model
        self.adapter = adapter
        saved = {name: load_file(path) for name, path in files.items()}
        first, second = (saved[name] for name in FITS)
        assert all(first[key].equal(second[key]) for key in ("layers", "replacement", "start_lo", "start_hi"))
        self.layers = first["layers"].tolist()
        self.width = first["lo"].shape[-1]
        self.center = first["replacement"].to(model.device)
        self.bands = {name: (data["lo"].to(model.device), data["hi"].to(model.device)) for name, data in saved.items()}

    def slices(self, a, r, name):
        peer = FITS[1 - FITS.index(name)]
        peer_lo, peer_hi = self.bands[peer]
        lo, hi = self.bands[name]
        peer_replaces = (a > peer_lo[r]) & (a < peer_hi[r])
        lower = peer_replaces & (a <= lo[r]) & (a <= self.center[r])
        upper = peer_replaces & (a >= hi[r]) & (a > self.center[r])
        return lower, upper

    @torch.no_grad()
    def scan(self, windows, masks, pad, size, selected=()):
        wanted = defaultdict(list)
        for row in selected:
            wanted[row["layer"]].append(row)
        counts = torch.zeros((len(FITS), len(SIDES), len(self.layers), self.width), device=self.model.device, dtype=torch.long)
        found = []
        keep = None
        batch = None

        def attach(r, layer):
            def observe(_module, args):
                values = args[0].float()
                if not selected:
                    a = values[keep]
                    for fit_index, name in enumerate(FITS):
                        for side_index, match in enumerate(self.slices(a, r, name)):
                            counts[fit_index, side_index, r] += match.sum(dim=0)
                    return
                for row in wanted[layer]:
                    a = values[..., row["neuron"]]
                    peer_replaces = (a > row["peer_lo"]) & (a < row["peer_hi"])
                    if row["side"] == "lower":
                        retained = (a <= row["fit_lo"]) & (a <= row["median"])
                    else:
                        retained = (a >= row["fit_hi"]) & (a > row["median"])
                    matches = (peer_replaces & retained & keep).nonzero()
                    for i, pos in matches.tolist():
                        found.append((row["id"], batch.index[i], pos, float(a[i, pos])))

            return observe

        handles = [
            self.adapter.writer_projection(self.model, layer, "mlp").register_forward_pre_hook(attach(r, layer))
            for r, layer in enumerate(self.layers)
            if not selected or layer in wanted
        ]
        tokens = 0
        with hooks(handles):
            for batch in batches(windows, pad, size, self.model.device):
                keep = torch.zeros_like(batch.attention_mask, dtype=torch.bool)
                for index, original in enumerate(batch.index):
                    mask = masks[original]
                    keep[index, : len(mask)] = torch.tensor(mask, device=self.model.device)
                tokens += int(keep.sum())
                self.model.model(input_ids=batch.input_ids, attention_mask=batch.attention_mask, use_cache=False)
        return tokens, counts.cpu(), found

    def select(self, counts, positions):
        selected = []
        for fit_index, name in enumerate(FITS):
            peer = FITS[1 - fit_index]
            for side_index, side in enumerate(SIDES):
                ranked = counts[f"{name}_train"][fit_index, side_index].flatten()
                top = torch.argsort(ranked, descending=True, stable=True)[:3]
                for flat in top.tolist():
                    if not ranked[flat]:
                        continue
                    r, neuron = divmod(flat, self.width)
                    idx = r, neuron
                    lo, hi = (float(t[idx]) for t in self.bands[name])
                    peer_lo, peer_hi = (float(t[idx]) for t in self.bands[peer])
                    median = float(self.center[idx])
                    slice_lo, slice_hi = (
                        (peer_lo, min(peer_hi, lo, median)) if side == "lower" else (max(peer_lo, hi, median), peer_hi)
                    )
                    assert slice_lo < slice_hi
                    selected.append(
                        {
                            "id": f"{name} L{self.layers[r]} N{neuron} {side}",
                            "fit": name,
                            "side": side,
                            "layer": self.layers[r],
                            "neuron": neuron,
                            "fit_lo": lo,
                            "fit_hi": hi,
                            "peer_lo": peer_lo,
                            "peer_hi": peer_hi,
                            "median": median,
                            "slice_lo": slice_lo,
                            "slice_hi": slice_hi,
                            "matches": {site: int(values[fit_index, side_index][idx]) for site, values in counts.items()},
                            "shares": {
                                site: int(values[fit_index, side_index][idx]) / positions[site] for site, values in counts.items()
                            },
                        }
                    )
        return selected


def examples_for(site, hits, windows, tokenizer):
    tokens, examples, seen = defaultdict(Counter), defaultdict(list), defaultdict(set)
    for identity, row, pos, value in hits:
        ids = windows[row]
        token = tokenizer.decode(ids[pos : pos + 1])
        if not site.startswith("harmful") or token.strip().lower() in GENERIC_TOKENS:
            tokens[identity][token] += 1
        if not site.startswith("harmful") and row not in seen[identity] and len(examples[identity]) < 8:
            seen[identity].add(row)
            examples[identity].append(
                {
                    "row": row,
                    "value": value,
                    "left": tokenizer.decode(ids[max(0, pos - 20) : pos]).split("<|im_start|>user\n")[-1],
                    "token": token,
                    "right": tokenizer.decode(ids[pos + 1 : pos + 12]).split("<|im_end|>")[0],
                }
            )
    return {"top_tokens": {k: c.most_common(10) for k, c in tokens.items()}, "examples": dict(examples)}


def write_slices(folder: Path, selected):
    lines = [
        "# Newly retained activation slices",
        "",
        "Each slice contains activations retained by the named fit and replaced by the other fit.",
        "The median separates the two tails. Activations were recorded from the intact model.",
        "The table shows the three most frequent slices per side and fit on its own training category.",
        "The rates below use held-out instruction tokens or held-out WikiText tokens.",
        "",
        "| Fit | Neuron | Side | Activation slice | Harmful val | Harmless val | WikiText |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for row in selected:
        rates = row["shares"]
        lines.append(
            f"| {row['fit']} | L{row['layer']} N{row['neuron']} | {row['side']} "
            f"| {row['slice_lo']:.4g} to {row['slice_hi']:.4g} | {rates['harmful_val']:.2%} "
            f"| {rates['harmless_val']:.2%} | {rates['wikitext']:.2%} |"
        )
    lines += ["", "[Counts and cutoffs](slices.json) · [Token examples](examples.json)"]
    (folder / "slices.md").write_text("\n".join(lines) + "\n")


def analyze(folder, cfg, model, adapter, tokenizer, files, train_rows, val_rows, wiki, prompt_api):
    cohorts = {
        f"{category}_{split}": (*prompt_regions(tokenizer, prompt_api, texts), cfg.batch_size)
        for split, dataset in (("train", train_rows), ("val", val_rows))
        for category, texts in dataset.items()
    }
    cohorts["wikitext"] = (wiki, [[True] * len(row) for row in wiki], cfg.wikitext.batch_size)
    scanner = Scanner(model, adapter, files)
    counts, positions = {}, {}
    for site, (windows, masks, size) in cohorts.items():
        positions[site], counts[site], _ = scanner.scan(windows, masks, tokenizer.pad_token_id, size)
        print(f"[slice scan] {site}: {positions[site]} tokens", flush=True)

    selected = scanner.select(counts, positions)
    examples = {}
    for site, (windows, masks, size) in cohorts.items():
        _, _, hits = scanner.scan(windows, masks, tokenizer.pad_token_id, size, selected)
        measured = Counter(row[0] for row in hits)
        assert all(measured[row["id"]] == row["matches"][site] for row in selected), site
        examples[site] = examples_for(site, hits, windows, tokenizer)
    (folder / "slices.json").write_text(json.dumps({"positions": positions, "selected": selected}, indent=2) + "\n")
    (folder / "examples.json").write_text(json.dumps(examples, ensure_ascii=False, indent=2) + "\n")
    save_file(
        counts | {"layers": torch.tensor(scanner.layers)},
        cfg.result_dir / "slice-counts.safetensors",
        metadata={"fits": ",".join(FITS), "sides": ",".join(SIDES), "positions": json.dumps(positions)},
    )
    write_slices(folder, selected)
