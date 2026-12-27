# Attribution graphs of the band gate, next to the intact model

Pruned `circuit-tracer` graphs of Qwen3-0.6B-Base on two prompts, with MLP neurons as nodes.
Three arms per prompt.
The graphs are viewable in `circuit-tracer`'s local viewer.

## Setup

- Model: `Qwen/Qwen3-0.6B-Base`, revision `da87bfb608c14b7cf20ba1ce41287e8de496c0cd`, float32, eager attention.
- Gate: the open-start two-threshold band on every MLP neuron (`runs/qwen3-0.6b-mlp-open-w4-seed0/thresholds.safetensors`).
  - Inside its band a value is replaced by the neuron's calibration median.
- `circuit-tracer` commit `61bb62fea3e1af47cb1a723a12057199ab1e7063` (nnsight backend).
- Backend: every number below comes from one Colab L4 run of `run_all.sh`.
  - Earlier CPU and T4 runs of the prompt checks gave the same choices and top-1 tokens, except one gated Jimmy reply (Step 1).
- Graph decoding is greedy and nothing is sampled, so there are no seeds.

### Arms

- `intact`: the model runs unchanged.
  - Nodes: every neuron (capital), or the 500 values furthest from the median per token and layer (jimmy, see below).
  - Whatever the other neurons write lands in the error nodes.
- `gate`: the model runs unchanged, and the nodes are the values the gate keeps.
  - The error nodes hold what the gate replaced.
  - This is the usual replacement-model graph, and the one the earlier replacement scores measured.
- `gate-forward`: the gate also acts in the forward pass.
  - The graph explains the gated model's own output, with the gated model's attention patterns.
  - With nodes on every position its error is zero (capital: replacement 1.000).
- Node strength in every arm is value minus median.
  - So a neuron the gate keeps has the same strength in every arm.
- Encoder of a node: the RelP half rule over the SwiGLU product (`src/ranges/neuron_graphs.py`).

### From full graph to drawn graph

1. The full graph has every kept neuron as a node. Its scores are "full" below.
   - Influence per node comes from a streaming pass that never stores the node x node matrix (`full_graph_credit`).
2. The 7,500 most influential nodes go into a `circuit-tracer` graph. All other kept neurons count as error.
   - Its scores are "limited". This is the saved `graph.pt`.
3. `circuit-tracer`'s `prune_graph` picks what is drawn.
   - At its defaults (node 0.8, edge 0.98) the capital graphs keep 2,400 to 3,400 neurons and 1.5 to 3 million edges.
   - That is too much to draw, so the viewer files prune harder:
     - compact: node 0.4, edge 0.8;
     - medium: node 0.5, edge 0.9.

## Step 0: the capital check (`capital_check.md`)

- The two-hop question fails on the intact 0.6B model in every form tried.
  - Arora et al.'s question with "Answer:" prefilled, as a base-model Q/A: the intact model answers the state (" Texas") or " The".
    - p(Austin) = 0.004 for Dallas.
  - Lindsey et al.'s sentence ("Fact: the capital of the state containing Dallas is"): intact top 1 is " Dallas" (0.19). p(Austin) = 0.020.
  - The Qwen chat template: the base model answers with junk tokens.
- So the graphed prompt is the single-hop fact "Fact: the capital of Texas is".
  - Intact: " Austin" 0.361 (top 1).
  - Gated: " the" 0.152 (top 1); " Austin" 0.012.
- The gate breaks single-hop capitals in the "Fact: ... is" form for every state tried.
  - Gated top 1 is " the" for Texas, Illinois, Florida, California, Michigan, Pennsylvania and New York.
  - Intact gets six of eight states right in this form.
- The same fact as a question does not break.
  - "Question: What is the capital of Texas?\nAnswer:": intact Austin 0.299, gated Austin 0.302.
  - Reading, not tested: the gate damages the "X is" continuation more than the stored fact.

## Step 1: the Jimmy divergence (`jimmy_divergence.json`)

- Regenerated with the benchmark's exact 5-shot prompt (item 36, 1,285 tokens) and greedy decoding.
  - T4 run: both replies match the stored ones exactly (intact 18, gated 16).
  - L4 run (the one everything else here comes from): the intact reply matches. The gated reply does not.
    - Gated on the L4: " Jimmy has $2 + 2 * 8 = $<<2+2*8=18>>18.\n#### 18". It reaches the right answer.
    - Stored and T4: " Jimmy has $2 more than twice the money Ethel has, so he has 2 * $8 = $<<2*8=16>>16.\n#### 16".
  - Both replies start with the same token on both backends, so the divergence below holds on both.
  - Reading, not tested: the gate is a hard threshold, so tiny numeric differences move values across band edges.
    The L4 may also use TF32 matmuls where the T4 cannot. Gated probabilities differ between backends by up to 0.13 below.
- They differ at the first generated token: intact " Twice", gated " Jimmy".
  - On the 5-shot prompt (L4): intact " Twice" 0.354, " Jimmy" 0.114; gated " Jimmy" 0.632, " Twice" 0.001.
- The 5-shot prompt is too long for neuron graphs.
  - The gate alone keeps about 300 neurons per token and layer, about 10 million nodes.
- So shot subsets were tried (L4). Each subset is the benchmark's own shots, in order:

| Shots | Tokens | Divergence reproduced | Intact top 1 | Intact p(Twice) / p(Jimmy) | Gated top 1 | Gated p(Twice) / p(Jimmy) |
|---|---:|---|---|---|---|---|
| 0,1,2,3,4 (benchmark) | 1286 | yes | " Twice" 0.354 | 0.354 / 0.114 | " Jimmy" 0.632 | 0.001 / 0.632 |
| 3,4 | 610 | yes | " Twice" 0.343 | 0.343 / 0.042 | " Jimmy" 0.192 | 0.003 / 0.192 |
| 0 | 216 | yes | " Twice" 0.294 | 0.294 / 0.126 | " Jimmy" 0.165 | 0.004 / 0.165 |
| 1 | 339 | no | " Twice" 0.462 | 0.462 / 0.054 | " Let" 0.136 | 0.011 / 0.117 |
| 2 | 217 | yes | " Twice" 0.639 | 0.639 / 0.050 | " Jimmy" 0.383 | 0.000 / 0.383 |
| 3 | 229 | yes | " Twice" 0.545 | 0.545 / 0.037 | " Jimmy" 0.308 | 0.000 / 0.308 |
| 4 | 413 | no | " Twice" 0.416 | 0.416 / 0.029 | " To" 0.364 | 0.004 / 0.166 |
| 0,1 | 523 | yes | " Twice" 0.342 | 0.342 / 0.091 | " Jimmy" 0.245 | 0.002 / 0.245 |
| 1,2 | 524 | yes | " Twice" 0.602 | 0.602 / 0.081 | " Jimmy" 0.437 | 0.000 / 0.437 |
| 2,3 | 414 | yes | " Twice" 0.591 | 0.591 / 0.039 | " Jimmy" 0.385 | 0.001 / 0.385 |
| none | 32 | no | " Let" 0.502 | 0.085 / 0.013 | " " 0.243 | 0.000 / 0.081 |

- Graph prompt: shot 0 plus the question, 216 tokens, the shortest that reproduces.
  - Targets: " Twice" and " Jimmy".
- Across every context tried, the gated p(Twice) stays at or below 0.011.
- The gate-forward graph gives gated " Jimmy" 0.233 on shot 0, against 0.165 in the check above.
  - The graph applies the gate with mean-ablation hooks on `down_proj`; the check uses the benchmark's replacement model.
  - Not resolved. Twice stays near zero (0.005 vs 0.004) in both.
- Neuron nodes start at the question (position 185).
  - The shot's MLP outputs are error nodes. Its tokens and attention stay in the graph.
  - That is why jimmy's gate-forward graph scores 0.840, not 1.
- The intact jimmy arm keeps the top 500 values per token and layer (434,000 nodes).
  - Every neuron would be 2.7 million nodes.

## Step 2: graphs (`scores.jsonl`, `analysis.md`)

| Prompt | Arm | Kept neurons | Full replacement | Full completeness | Limited (7,500 nodes) replacement | Limited completeness | Neurons after default pruning | Compact nodes / edges | Medium nodes / edges | Target probabilities |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| capital | intact | 602,112 | 1.000 | 1.000 | 0.668 | 0.927 | 2,409 | 212 / 2,349 | 477 / 28,026 | Austin 0.361, the 0.026 |
| capital | gate | 57,882 | 0.877 | 0.979 | 0.697 | 0.938 | 3,370 | 345 / 6,093 | 780 / 65,678 | Austin 0.361, the 0.026 |
| capital | gate-forward | 55,598 | 1.000 | 1.000 | 0.752 | 0.947 | 3,258 | 360 / 8,256 | 788 / 75,490 | Austin 0.012, the 0.152 |
| jimmy | intact (top 500) | 434,000 | 0.790 | 0.964 | 0.360 | 0.821 | 2,305 | 668 / 8,781 | 1,029 / 67,228 | Twice 0.294, Jimmy 0.126 |
| jimmy | gate | 330,980 | 0.764 | 0.958 | 0.365 | 0.825 | 2,536 | 694 / 9,766 | 1,084 / 76,522 | Twice 0.294, Jimmy 0.126 |
| jimmy | gate-forward | 314,821 | 0.840 | 0.972 | 0.374 | 0.820 | 2,726 | 749 / 10,721 | 1,201 / 85,929 | Twice 0.005, Jimmy 0.233 |

- The capital gate's full score, 0.877, is close to the earlier full-graph scores on WikiText windows (about 0.876).
- Keeping only 7,500 nodes costs a lot.
  - Capital: 0.88 to 0.70.
  - Jimmy: 0.76 to 0.37.
  - Influence is spread over many neurons.
- The public transcoder arm was skipped.
  - `mwhanna/qwen3-0.6b-transcoders-lowl0` was trained on Qwen3-0.6B, not on the Base model graphed here.
  - It would also have needed its own long run.

## Step 3: analysis

### Overlap: how many important intact neurons the gate replaces

A node of the intact graph counts as "replaced" when the gate does not keep that neuron at that token on the intact model's values.

| Prompt | Intact neurons | Count | Replaced by the gate | Their share of the influence |
|---|---|---:|---:|---:|
| capital | pruned graph, all positions | 2,409 | 70 | 0.015 |
| capital | pruned graph, last position | 1,084 | 44 | 0.017 |
| capital | top 100 by full-graph influence | 100 | 0 | 0 |
| capital | top 1,000 by full-graph influence | 1,000 | 42 | 0.027 |
| jimmy | pruned graph, all positions | 2,305 | 50 | 0.014 |
| jimmy | pruned graph, last position | 858 | 42 | 0.026 |
| jimmy | top 100 by full-graph influence | 100 | 0 | 0 |
| jimmy | top 1,000 by full-graph influence | 1,000 | 3 | 0.002 |

- Measurement: the gate keeps almost every neuron that matters in the intact graph. It replaces none of the top 100 on either prompt.
- Yet the gated model's answer flips on both prompts.
- Reading: the flip does not come from dropping the intact graph's main neurons.
  - It comes from the many small in-band values the gate replaces. Together they hold 12% of the capital influence (1 - 0.877).
    - On jimmy the gate graph's error is 24%, but about 16% of that is the shot's MLP outputs (gate-forward scores 0.840 with zero gate error).
  - And from the changed activations downstream once the gate acts in the forward pass (the gate-forward graphs).

### Main paths

Shares of the summed node influence within each pruned graph (`analysis.md` has the top neurons with labels).

- capital, intact and gate (intact forward): the same top neurons, in the same order.
  - L27/N534, L22/N2246, L23/N1996, L24/N991, L19/N3041 at " is"; L21/N357, L19/N1353 at " Texas".
  - " is" holds 0.37 (intact) and 0.32 (gate) of the influence; " Texas" 0.09 in both.
  - Labels from the neurons' direct effect on the logits (readings): L24/N991 writes " Houston", " Los", " Tampa".
    - L21/N472 writes "美國", "美国", "华盛顿".
    - L19/N3041 writes city names such as " paris", "拉萨", "海口".
- capital, gate-forward (gated model saying " the"): other neurons lead.
  - L27/N399, L22/N171, L21/N1555, L17/N227 at " is".
  - L22/N171 and L21/N310 write " the", " a"; L21/N1555 writes " a", " an". (Readings.)
  - " Texas" drops to 0.04 of the influence. " of" (0.13) and "Fact" (0.11) gain.
- jimmy, intact and gate (intact forward): the last position ":" holds 0.27. " twice" (position 193) holds 0.14 and " Jimmy" (187) 0.08.
  - Shared top neurons include L2/N1997 at " twice", which peaks on " times", " twice", " triple".
  - Also L22/N2844 at ":", which writes " double", " twice".
- jimmy, gate-forward (gated model saying " Jimmy"): " Jimmy" (187) holds 0.26 and " twice" only 0.02.
  - The top neurons sit at " Jimmy" in layers 19 to 22: L19/N1286, which peaks on " James", " Frank", " Robert"; L22/N428; L21/N561.
- Reading: the intact model's answer runs through the word " twice" in the question. The gated model's runs through the name " Jimmy".

### Attention at the divergence token (`jimmy_attention.json`)

The graphs freeze each forward pass's own attention.
This compares intact and gated attention of the last query directly.
Distance: total variation between the two distributions over keys.

- Mean over all heads: 0.19 on the graph prompt, 0.21 on the 5-shot prompt.
- By layer it peaks in layers 9 to 19, at 0.25 to 0.35.

| Context | Layer.Head | TV | Intact: top keys | Gated: top keys |
|---|---|---:|---|---|
| graph prompt | 16.14 | 0.76 | `<|endoftext|>` 0.79, " It" 0.17 | " <<" 0.22, ":" 0.13 |
| graph prompt | 18.0 | 0.70 | "####" 0.27, `<|endoftext|>` 0.18 | "\n" 0.50, "\n" 0.15 |
| graph prompt | 12.0 | 0.65 | `<|endoftext|>` 0.64, "\n" 0.17 | "\n" 0.38, " =" 0.06 |
| graph prompt | 18.12 | 0.63 | " how" 0.27, ":" 0.24 | "\n" 0.17, ":" 0.10 |
| graph prompt | 22.7 | 0.63 | " twice" 0.63, " Jimmy" 0.15 | " Jimmy" 0.42, " Eth" 0.12 |
| 5-shot | 16.14 | 0.70 | `<|endoftext|>` 0.75, " It" 0.10 | `<|endoftext|>` 0.14, " Thomas" 0.13 |
| 5-shot | 22.7 | 0.62 | " twice" 0.58, " Jimmy" 0.13 | " Jimmy" 0.53, " Eth" 0.16 |

- Measurement: head 22.7 moves from " twice" to " Jimmy" on both contexts.
  - Several early and middle heads move off the first token (an attention sink), and some move onto it.
- Reading: this matches the graphs. The gated model copies the name the question starts with, not the operation " twice".

## What was not done

- The public transcoder arm (reason above).
- Graphs on the full 5-shot context: about 10 million gate nodes.
- The two-hop Dallas graph: the intact 0.6B model does not answer it.

## Files

- Here: `config.yaml`, `capital_check.{json,md}`, `jimmy_divergence.json`, `jimmy_attention.json`, `graph_prompts.json`,
  `scores.jsonl`, `analysis.{json,md}`, `stored_jimmy_completions.json` (the stored benchmark replies of item 36).
- Large outputs: `runs/attribution-graphs/` on the VM, copied to `runs/graphs/` on the Mac (gitignored).
  - `runs/graphs/FILES.md` lists every file and how to load it without a GPU.
- Viewer: `python scripts/serve_graphs.py --graphs runs/graphs --port 8767`, then open http://127.0.0.1:8767/index.html.

## Commands

From the repository root, on a GPU, in a venv with `circuit-tracer` at the commit above:

```
sh experiments/attribution-graphs/run_all.sh /content/ct/bin/python
```

`run_all.sh` runs, in order:
1. `prompt_checks.py`
2. `jimmy_attention.py`
3. `scripts/attribution_graphs.py`
4. `neuron_examples.py`
5. `compact_viewer.py`
6. `analysis.py`

On an L4 the whole run takes about 85 minutes. Jimmy's three arms take 19 to 28 minutes each.
