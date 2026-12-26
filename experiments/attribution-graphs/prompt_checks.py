"""Steps 0 and 1: the capital check and the Jimmy divergence. Writes the graph prompts that scripts/attribution_graphs.py reads.

Usage, from the repository root:
  python experiments/attribution-graphs/prompt_checks.py --config experiments/attribution-graphs/config.yaml

Writes to the experiment folder: capital_check.json, capital_check.md, jimmy_divergence.json.
Writes to <result_dir>: graph_prompts.json.
Every next-token reading is on the exact tokens the graph sees: a special token in front, eager attention, float32.
"""

import json
import sys
from contextlib import nullcontext
from pathlib import Path

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase, StoppingCriteriaList

sys.path.insert(0, "scripts")
from attribution_graphs import AttributionGraphsConfig, graph_tokens  # noqa: E402

from ranges.ablation import load_poles  # noqa: E402
from ranges.attribution_graphs import gated_forward  # noqa: E402
from ranges.benchmarks.gsm8k import Gsm8kBenchmark, StopOnStrings, cut_at_stop, end_token_ids  # noqa: E402
from ranges.config import load_run_config  # noqa: E402
from ranges.models import adapter_for  # noqa: E402

HERE = Path(__file__).parent


@torch.no_grad()
def next_token_reading(model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, ids: list[int], watch: list[int]) -> dict:
    """Top 5 next tokens with probabilities, and the probability of each watched token."""
    logits = model(input_ids=torch.tensor([ids], device=model.device)).logits[0, -1].float()
    probabilities = logits.softmax(-1)
    top = probabilities.topk(5)
    return {
        "top5": [[tokenizer.decode([token]), round(float(p), 4)] for p, token in zip(top.values.tolist(), top.indices.tolist())],
        "top1_id": int(top.indices[0]),
        "watched": {tokenizer.decode([token]): round(float(probabilities[token]), 4) for token in watch},
    }


def first_token(tokenizer: PreTrainedTokenizerBase, word: str) -> int:
    return tokenizer(" " + word, add_special_tokens=False).input_ids[0]


def capital_check(cfg, model, tokenizer, adapter, poles) -> tuple[list[dict], dict]:
    rows = []
    for template_name, template in cfg.capital_templates.items():
        for question in cfg.capitals:
            text = template.format(city=question.city, state=question.state)
            if "{state}" in template and any(row["text"] == text for row in rows):
                continue  # the single-hop template repeats for cities in the same state
            ids = graph_tokens(tokenizer, tokenizer(text, add_special_tokens=False).input_ids)
            answer = first_token(tokenizer, question.capital)
            row = {"template": template_name, "city": question.city, "state": question.state, "capital": question.capital,
                   "text": text, "answer_id": answer}
            for arm in ("intact", "gate"):
                with gated_forward(model, adapter, poles) if arm == "gate" else nullcontext():
                    reading = next_token_reading(model, tokenizer, ids, [answer])
                row[arm] = {"top5": reading["top5"], "p_capital": reading["watched"][tokenizer.decode([answer])],
                            "top1_is_capital": reading["top1_id"] == answer, "top1_id": reading["top1_id"]}
            rows.append(row)
            print(f"[capital] {template_name} {question.city}: intact {row['intact']['top5'][:2]} p={row['intact']['p_capital']} | "
                  f"gate {row['gate']['top5'][:2]} p={row['gate']['p_capital']}", flush=True)
    chosen = None
    for template_name, city in cfg.capital_graph_order:
        match = [row for row in rows if row["template"] == template_name and row["city"] == city]
        if match and match[0]["intact"]["top1_is_capital"]:
            chosen = match[0]
            break
    if chosen is None:
        raise RuntimeError("The intact model answers none of the preferred capital prompts")
    ids = tokenizer(chosen["text"], add_special_tokens=False).input_ids
    targets = list(dict.fromkeys([chosen["answer_id"], chosen["intact"]["top1_id"], chosen["gate"]["top1_id"]]))
    prompt = {"text": chosen["text"], "graph_tokens": graph_tokens(tokenizer, ids), "target_ids": targets,
              "targets": [tokenizer.decode([t]) for t in targets], "choice": f"{chosen['template']} / {chosen['city']}"}
    return rows, prompt


def capital_table(rows: list[dict]) -> str:
    lines = ["| Template | Asked about | Capital | Intact top 1 | Intact p(capital) | Gate top 1 | Gate p(capital) |",
             "|---|---|---|---|---:|---|---:|"]
    for row in rows:
        subject = row["state"] if row["template"].startswith("single_hop") else row["city"]
        lines.append(f"| {row['template']} | {subject} | {row['capital']} | {row['intact']['top5'][0][0]!r} "
                     f"{row['intact']['top5'][0][1]:.2f} | {row['intact']['p_capital']:.3f} | {row['gate']['top5'][0][0]!r} "
                     f"{row['gate']['top5'][0][1]:.2f} | {row['gate']['p_capital']:.3f} |")
    return "\n".join(lines) + "\n"


def greedy_ids(model, tokenizer, prompt: list[int], max_new_tokens: int) -> tuple[list[int], str]:
    """The benchmark's greedy reply for one prompt (as `batch_replies` makes it), and its generated token ids."""
    ids = torch.tensor([prompt], device=model.device)
    out = model.generate(
        input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_new_tokens, do_sample=False,
        pad_token_id=tokenizer.pad_token_id, eos_token_id=end_token_ids(tokenizer),
        stopping_criteria=StoppingCriteriaList([StopOnStrings(tokenizer, len(prompt))]),
    )
    generated = out[0, len(prompt) :].tolist()
    kept = [token for token in generated if token not in end_token_ids(tokenizer)]
    return generated, cut_at_stop(tokenizer.decode(kept))


def jimmy_divergence(cfg, model, tokenizer, adapter, poles) -> tuple[dict, dict]:
    benchmark = Gsm8kBenchmark(cfg.gsm8k)
    benchmark.prepare(tokenizer)
    (item,) = [index for index, ids in enumerate(benchmark.prompts) if cfg.gsm8k_question in tokenizer.decode(ids)]
    prompt = benchmark.prompts[item]
    stored = json.loads((HERE / "stored_jimmy_completions.json").read_text())
    replies, generated = {}, {}
    for arm in ("intact", "gate"):
        with gated_forward(model, adapter, poles) if arm == "gate" else nullcontext():
            generated[arm], replies[arm] = greedy_ids(model, tokenizer, prompt, cfg.max_new_tokens)
    shared = 0
    while generated["intact"][shared] == generated["gate"][shared]:
        shared += 1
    intact_next, gate_next = generated["intact"][shared], generated["gate"][shared]
    found = {
        "item": item, "benchmark_prompt_tokens": len(prompt),
        "replies": replies, "match_stored": {arm: replies[arm] == stored[arm] for arm in replies},
        "shared_prefix_tokens": shared, "shared_prefix": tokenizer.decode(generated["intact"][:shared]),
        "intact_next": tokenizer.decode([intact_next]), "gate_next": tokenizer.decode([gate_next]), "shots": {},
    }
    print(f"[jimmy] item {item}, match stored {found['match_stored']}, diverge after {shared} tokens: "
          f"intact {found['intact_next']!r} vs gate {found['gate_next']!r}", flush=True)

    question = tokenizer.decode(prompt).split("Question: ")[-1]
    shots = tokenizer.decode(prompt).split("Question: ")[1:-1]
    for subset in cfg.shot_subsets:
        key = ",".join(map(str, subset)) or "none"
        text = "".join(f"Question: {shots[index]}" for index in subset) + f"Question: {question}"
        ids = tokenizer(text, add_special_tokens=False).input_ids + generated["intact"][:shared]
        if subset == list(range(len(shots))):
            assert ids[: len(prompt)] == prompt, "the full-shot prompt must be the benchmark's"
        tokens = graph_tokens(tokenizer, ids)
        readings = {}
        for arm in ("intact", "gate"):
            with gated_forward(model, adapter, poles) if arm == "gate" else nullcontext():
                readings[arm] = next_token_reading(model, tokenizer, tokens, [intact_next, gate_next])
        reproduces = readings["intact"]["top1_id"] == intact_next and readings["gate"]["top1_id"] == gate_next
        found["shots"][key] = {"shots": subset, "tokens": len(tokens), "reproduces": reproduces, "text": text, "graph_tokens": tokens,
                               **{arm: {k: readings[arm][k] for k in ("top5", "watched")} for arm in readings}}
        print(f"[jimmy] shots {key}, {len(tokens)} tokens: reproduces {reproduces}; intact {readings['intact']['top5'][:2]}, "
              f"gate {readings['gate']['top5'][:2]}", flush=True)
    working = [key for key, reading in found["shots"].items() if reading["reproduces"]]
    if not working:
        raise RuntimeError("No shot subset reproduces the divergence")
    shortest = min(working, key=lambda key: found["shots"][key]["tokens"])
    chosen = found["shots"][shortest]
    targets = [intact_next, gate_next]
    graph_prompt = {"text": chosen["text"], "graph_tokens": chosen["graph_tokens"], "target_ids": targets,
                    "targets": [tokenizer.decode([t]) for t in targets], "choice": f"shots {shortest} of the benchmark's 5",
                    "question_start": len(graph_tokens(tokenizer, tokenizer(chosen["text"].rsplit("Question: ", 1)[0], add_special_tokens=False).input_ids))}
    found["graph_shots"] = shortest
    found["full_shots"] = ",".join(map(str, range(len(shots))))
    return found, graph_prompt


def main() -> None:
    cfg = load_run_config(AttributionGraphsConfig, sys.argv[1:])
    adapter = adapter_for(cfg.model)
    model, tokenizer = adapter.load(cfg.device)
    model.set_attn_implementation("eager")
    model.requires_grad_(False)
    poles = load_poles(cfg.gate.thresholds, cfg.gate.low, cfg.gate.high, model.device, cfg.gate.replacement)

    rows, capital_prompt = capital_check(cfg, model, tokenizer, adapter, poles)
    (HERE / "capital_check.json").write_text(json.dumps({"rows": rows, "graph_prompt": capital_prompt}, indent=2) + "\n")
    (HERE / "capital_check.md").write_text(capital_table(rows))
    print(f"[capital] graph prompt: {capital_prompt['choice']}, targets {capital_prompt['targets']}", flush=True)

    found, jimmy_prompt = jimmy_divergence(cfg, model, tokenizer, adapter, poles)
    (HERE / "jimmy_divergence.json").write_text(json.dumps(found, indent=2) + "\n")
    cfg.result_dir.mkdir(parents=True, exist_ok=True)
    cfg.prompts_path.write_text(json.dumps({"capital": capital_prompt, "jimmy": jimmy_prompt}, indent=2) + "\n")
    print(f"[jimmy] graph prompt: {jimmy_prompt['choice']}, {len(jimmy_prompt['graph_tokens'])} tokens", flush=True)
    print("prompt checks done", flush=True)


if __name__ == "__main__":
    main()
