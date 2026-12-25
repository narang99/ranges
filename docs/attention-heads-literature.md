# What attention heads do: literature

One literature search, finished 2026-12-26.
No model was run for this review.
We do not plan to act on it now.

How much of each paper was read:

- [read]: most or all of the text.
- [part]: the sections that matter here.
- [abstract]: only the abstract.
- [search]: only a search result or a title.

## Summary

- **The remembered paper is found.** It is "Fine-Tuning Enhances Existing Mechanisms" by Prakash et al., ICLR 2024. https://arxiv.org/abs/2402.14811
  - It has the boxes task, Llama-7B and Goat-7B.
  - Goat was **not** trained with RL. It was ordinary supervised fine-tuning on arithmetic. https://arxiv.org/abs/2305.14201
- **Its trick has three parts.**
  - Find the heads with path patching, from the answer backwards.
  - Name each group by what it carries, with prompts that change one thing.
  - Move head outputs from the tuned model into the base model on the same text.
- **Swapping patterns between two models is rare, but not new.**
  - Chhabra et al. do it one head at a time in GPT-2. https://arxiv.org/abs/2503.01896
  - We found no paper that swaps all patterns of a pruned model during generation.
- **The most useful test for "wrong token fetched"** is in Oh and Demberg, EMNLP 2026. https://arxiv.org/abs/2606.08644
  - They patch only the attention pattern, with a content control and a pointer test.
- **A close match to our failure:** pruning GPT-2's MLP neurons left the circuit heads whole, but some then attended to the wrong name. https://arxiv.org/abs/2610.37126
- **What our swap shows:** the attention patterns carry much of the damage. It does not show which head, which token, or why.
- **Do 026 and 010 fetch the wrong token?**
  - 026 fits. The model gives Amy's "20 more" to Lily.
  - 010 is less clear. It looks like a wrong plan, and its first subtraction is a valid step.
  - Problems 102, 125 and 035 are better first examples. Gated patterns alone make the intact model repeat the same mistake.
- **The current labels are too coarse for a dataset.** 78 of 111 mistakes share one label.
- **Recommended path:** keep stable failures, find the token where the answer turns wrong, label blind, swap patterns from coarse to fine with controls, then use minimal pairs to name the heads.

## 1. The remembered paper

**Fine-Tuning Enhances Existing Mechanisms: A Case Study on Entity Tracking.** Prakash, Shaham, Haklay, Belinkov, Bau, ICLR 2024. [read]

- Paper: https://arxiv.org/abs/2402.14811
- Code and data: https://finetuning.baulab.info

### Was it RL?

- No. The four models are:

| Model | Training | Task accuracy |
|---|---|---|
| Llama-7B | base | 0.66 |
| Vicuna-7B | fine-tuned on user conversations | 0.67 |
| Goat-7B | LoRA fine-tuning on synthetic arithmetic | 0.82 |
| FLoat-7B | full fine-tuning on the same arithmetic data | 0.82 |

- Chance is 0.14, because there are seven boxes.
- The Goat paper says it used supervised fine-tuning alone. https://arxiv.org/abs/2305.14201 [part]
- A keyword search of the Goat paper found no reinforcement learning.
- So arithmetic training helped a task with no arithmetic in it. That part of the memory is right.

### The method, step by step

1. **Pick a small task.**
   - Example: "The apple is in box F, ... Box F contains the" and the answer is "apple".
   - The task is adapted from Kim and Schuster. https://arxiv.org/abs/2305.02363 [abstract]
   - Each object is one token.
   - The object comes before the box, so the model cannot just copy a matching phrase.
2. **Make a clean and a corrupted prompt.**
   - The corrupted prompt has other objects, other box labels and another question.
   - They use 300 examples.
3. **Find the last heads first, with path patching.**
   - Run both prompts and save every head output.
   - Take one head's output from the corrupted run. Put it into the clean run.
   - Let it affect only the chosen target. Hold the other heads fixed.
   - Measure how much the probability of the right answer drops.
   - A large drop means that this head feeds the target.
4. **Walk backwards.**
   - First the target is the final output. This gives Group A.
   - Then the target is the query of Group A. This gives Group B.
   - Then the target is the value of Group B. This gives Group C.
   - Then the target is the value of Group C. This gives Group D.
5. **Name the groups.**

| Group | Name | Heads kept | What it does |
|---|---|---|---|
| A | Value Fetcher | 40 | reads the right object and writes it to the output |
| B | Position Transmitter | 7 | tells Group A which position to read |
| C | Position Detector | 20 | finds the position of the asked box |
| D | Structure Reader | 5 | feeds Group C; its exact function was not found |

6. **Test what a group carries.**
   - The method is Desiderata-based Component Masking (DCM). https://arxiv.org/abs/2307.03637 [part]
   - Each example is a triple: original prompt, changed prompt, expected answer.
   - One set changes the object, one the box label, one the position.
   - They learn a small mask over heads that gives the expected answer.
   - Group A carries the object. About 70% of B and C carry position.
   - They repeat the patch on 500 new samples.
7. **Check the circuit.**
   - *Faithfulness:* does the circuit alone do the task? All other heads get their average output.
     - Llama 1.00, Vicuna 0.97, Goat 0.89, FLoat 0.88 of full accuracy. Random circuits get about 0.
   - *Completeness:* remove a part from the circuit and from the full model. Do both drop equally?
     - Not fully. The gap is about 0.2 for groups A and B. The authors point to backup heads.
   - *Minimality:* does each head matter? This cut 90 heads to 72.
8. **Move activations between models.**
   - They call it cross-model activation patching (CMAP).
   - Both models read the same text. One head's output goes from Goat into Llama.
   - Moving the Value Fetchers recovers the full gain of fine-tuning.
   - Moving the Position Transmitters also gives a large gain.
   - Their conclusion: fine-tuning made an existing mechanism stronger. It did not build a new one.

### How it differs from our swap

| | Prakash et al. | Ours |
|---|---|---|
| What moves | whole head output | attention pattern only |
| Which heads | chosen groups | all 448 |
| Positions | chosen token positions | every position |
| Text | one short synthetic prompt | full generated answers |
| Donor and receiver | better tuned model into base | intact into gated, and the reverse |

### Follow-up work on entity tracking and binding

"Binding" means tying a property to its owner, such as "50 friends" to "Lily".

- **Binding IDs.** Feng and Steinhardt. https://arxiv.org/abs/2310.17191 [part]
  - Models add a shared tag vector to an entity and to its attribute.
  - The tag was found in every large enough Pythia and LLaMA model tested. It is not the only binding method.
- **Propositional probes.** Feng, Russell, Steinhardt. https://arxiv.org/abs/2406.19501 [abstract]
  - A model can hold the right facts inside and still write an unfaithful answer.
  - So a wrong answer does not prove that the fact was lost.
- **Ordering ID.** Dai et al. https://arxiv.org/abs/2409.05448 [abstract]
  - A low-rank part of the activation holds the order of entities. Editing it changes which attribute is bound.
- **Lookbacks and beliefs.** Prakash et al., ICLR 2026. https://arxiv.org/abs/2505.14685 [part]
  - Two copies of a tag are made. One stays with the fact. One goes to the later token.
  - The later token uses its copy to look back and fetch the fact.
  - The routing part (query and key) and the content part (value) are tested apart.
- **Mixing mechanisms.** Gur-Arieh, Geva, Geiger, ICLR 2026. https://arxiv.org/abs/2510.06182 [part]
  - Models mix three ways to find a fact: by position, by the linked word, and by a direct pointer.
  - Position is weak for facts in the middle of a long list.
  - Their pairs make each mechanism predict a different answer. This is a good design to copy.
- **State tracking.** Li, Guo, Andreas. https://arxiv.org/abs/2503.02854 [abstract]
- **Slot Machines.** Bogdan and Lindsey, 2026. https://arxiv.org/abs/2604.21139 [part]
  - One token can hold a "current entity" slot and a "prior entity" slot.
  - Information that a probe can read is not always used by the model.
- **Rebinding circuit.** Oh and Demberg, EMNLP 2026. https://arxiv.org/abs/2606.08644 [part]
  - The closest follow-up for us. See section 3.

## 2. Patching methods

### Main methods

| Method | What it does | Best use | Source |
|---|---|---|---|
| Causal mediation | swaps one part between two inputs | the base idea | https://arxiv.org/abs/2004.12265 [abstract] |
| Causal tracing | noises the input, then restores one state | where a fact is held | https://arxiv.org/abs/2202.05262 [abstract] |
| Activation patching | copies one activation between runs | first coarse map | https://arxiv.org/abs/2309.16042 [part] |
| Path patching | patches one route, sender to receiver | how heads connect | https://arxiv.org/abs/2304.05969 [part] |
| Attention knockout | blocks chosen token-to-token edges | which token is read | https://arxiv.org/abs/2304.14767 [part] |
| Attribution patching | gradient estimate of patching | fast search over many parts | https://arxiv.org/abs/2310.10348 [abstract] |
| AtP* | fixes gradient errors in queries and keys | fast search with attention | https://arxiv.org/abs/2403.00745 [part] |
| EAP-IG | integrated gradients over edges | circuits that stay faithful | https://arxiv.org/abs/2403.17806 [abstract] |
| ACDC | prunes edges one by one | automatic circuits | https://arxiv.org/abs/2304.14997 [abstract] |
| DAS | finds a direction that holds a variable | what a state means | https://arxiv.org/abs/2303.02536 [abstract] |
| Causal head gating | learns a soft gate per head | any dataset, no templates | https://arxiv.org/abs/2505.13737 [part] |

- The theory behind these swaps is causal abstraction. https://arxiv.org/abs/2106.02997 [abstract]
- MIB compares many of these methods on shared tasks. https://arxiv.org/abs/2504.13151 [abstract]

### Two directions, two questions

Source: Heimersheim and Nanda. https://arxiv.org/abs/2404.15255 [part]

| Direction | Action | Question | Our version |
|---|---|---|---|
| Denoising | put clean parts into the bad run | is this enough to fix it? | gated with intact patterns, 21 to 83 |
| Noising | put bad parts into the clean run | does this break it? | intact with gated patterns, 132 to 33 |

- These are not mirror images.
- If two parts are both needed, denoising one shows nothing. Noising one shows it.
- If either part is enough, noising one shows nothing. Denoising one shows it.
- So run both directions.

### Good practice

- **Change words, not noise.**
  - Zhang and Nanda advise a like-for-like token swap of equal length, not random noise. https://arxiv.org/abs/2309.16042 [part]
- **Use the logit difference** between the right and the wrong token.
  - It is continuous. It can also show heads that push against the answer.
  - Plain probability can miss those heads.
- **Scale the score.** 0 is the bad run and 1 is the clean run.
- **Go from coarse to fine.** Then test paths.
- **Keep fresh examples** for the final check.

### Pitfalls

| Pitfall | What happens | Guard |
|---|---|---|
| Self-repair | later heads make up for a removed head | patch groups, and use both directions |
| Wrong baseline | circuit scores change with the kind of ablation | report more than one kind |
| Strange mixtures | patched states may never occur in normal runs | compare with swaps from other inputs |
| Donor leak | the donor has already done part of the work | content and shuffled-donor controls |
| Saturated attention | gradients miss real effects | recompute the softmax |
| Many tests | some of 448 heads look good by luck | random heads and held-out problems |

- Self-repair:
  - The Hydra effect. https://arxiv.org/abs/2307.15771 [abstract]
  - Rushing and Nanda find that self-repair is real, partial and noisy. https://arxiv.org/abs/2402.15390 [abstract]
- Ablation choice: Miller et al. https://arxiv.org/abs/2407.08734 [abstract]
- Strange mixtures: Grant et al. say that patched states often drift from natural ones. Some drift is harmless and some is not. https://arxiv.org/abs/2511.04638 [search]
- Misleading subspaces:
  - Makelov et al. show that a subspace patch can act through a path that is normally unused. https://arxiv.org/abs/2311.17030 [abstract]
  - A reply disputes how to read this. https://arxiv.org/abs/2401.12631 [search]

## 3. Patching the attention pattern alone

### What a pattern swap separates

- An attention head has two jobs:
  - The query and key choose **where** to read. This is the pattern.
  - The value and output decide **what** is copied.
- Swapping the pattern changes only "where".
- Swapping the whole head output changes both.
- Swapping only the query or only the key shows **why** the pattern changed.

| Swap | Question |
|---|---|
| Pattern | is the head reading the wrong place? |
| Value, pattern fixed | is the right place holding bad content? |
| Whole output | does this head matter at all? |
| Query only | is the current token asking for the wrong thing? |
| Key only | are the earlier tokens labelled wrongly? |

### Who patches patterns only

- **Rebinding circuit.** Oh and Demberg. https://arxiv.org/abs/2606.08644 [part]
  - The task moves objects between boxes. The main model is Gemma2-9B.
  - They find 38 of 672 heads with path patching. The circuit scores 0.89, against 1.00 for the full model and 0.34 for random heads.
  - They then patch only the pattern, with two kinds of donor prompt:
    - *Content control:* other objects in the same positions. The answer should not move.
    - *Pointer test:* other order. The answer should move to the object at the donor's position.
  - Their Group B moves by +6.79 on the pointer test and +0.26 on the control.
  - So these heads say where to read, not what is there.
- **Cross-model pattern patching.** Chhabra, Zhu, Khalili. https://arxiv.org/abs/2503.01896 [part]
  - **The closest work to our swap.**
  - They move one head's pattern from a tuned GPT-2 into the original, on the same text.
  - The changes from training sit mostly in heads that were already in the circuit.
  - It uses one synthetic task and one next token. It does not generate long answers.
- **Circuit reuse.** Merullo, Eickhoff, Pavlick, ICLR 2024. https://arxiv.org/abs/2310.08744 [part]
  - They force the patterns of four heads in GPT-2 Medium to look at the wrong colour options. These heads push down what they look at.
  - Accuracy goes from 49.6% to 93.7%, with no new mistakes.
  - So a few patterns can fix many errors. Note that they set the patterns by hand, from a theory.
- **Attention knockout.** Geva et al. https://arxiv.org/abs/2304.14767 [part]
  - They block chosen edges over a window of layers. This shows when a token is read.
- **Average patterns (PAPA).** Hassid et al. https://arxiv.org/abs/2211.03495 [part]
  - They replace each pattern with its average over many inputs.
  - Scores on six tasks fall by only 8% on average. Better models lose more.
  - So "a donor pattern helps" needs an average-pattern baseline.
- **Attention transfer in vision.** Li et al., NeurIPS 2024. https://arxiv.org/abs/2411.09702 [part]
  - A new student trained with a teacher's patterns reaches 85.1%. Training from scratch gives 83.0%. Fine-tuning gives 85.7%.
  - The teacher runs in full to make the patterns. So the patterns hold much of its work.
  - This is a warning for us. A donor pattern is not only simple routing.

### What a pattern cannot tell you

- **A pattern alone does not prove a role.** Xu, 2026. https://arxiv.org/abs/2606.05378 [part]
  - Heads chosen by their pattern were tested by ablation, on 4 tasks and 3 models.
  - Some caused the answer, some did nothing, and some worked against it.
- **Frozen patterns hide a question.** Anthropic, 2025. https://transformer-circuits.pub/2025/attention-qk/index.html [part]
  - Freezing the pattern shows what moved. It hides why the head looked there.
  - They trace the query and key features to answer that.
  - Their attribution graphs also freeze patterns. https://transformer-circuits.pub/2025/attribution-graphs/methods.html [part]
- **Signals behind one edge (ACC++).** It finds what made a head look at a token, from one forward pass. https://arxiv.org/abs/2602.13483 [abstract]
- **Attribution patching works well for patterns,** but badly for whole residual states. https://www.neelnanda.io/mechanistic-interpretability/attribution-patching [part]

## 4. Patching between two models

| Work | Pair | What moves | Finding |
|---|---|---|---|
| Prakash et al. https://arxiv.org/abs/2402.14811 [read] | tuned, base | head outputs | same circuit, made stronger |
| Chhabra et al. https://arxiv.org/abs/2503.01896 [part] | tuned or corrupted, base | patterns | damage sits in circuit heads |
| Safety neurons https://arxiv.org/abs/2406.14144 [part] | aligned, base | MLP neurons, during generation | about 5% of neurons give over 90% of the safety effect |
| Pruning failures https://arxiv.org/abs/2610.37126 [read] | pruned, full | compares circuits | MLP pruning flips healthy heads |
| Jain et al. https://arxiv.org/abs/2311.12786 [abstract] | tuned, base | probes and pruning | tuning often adds a thin wrapper |
| Thinking Sparks https://arxiv.org/abs/2509.25758 [abstract] | reasoning-tuned, base | compares circuits | new heads appear after training |

### The pruning paper in detail

**Mechanistic Failure Modes of Weight Pruning.** Faumi and Sumanathilaka, October 2026. https://arxiv.org/abs/2610.37126 [read]

- They prune GPT-2 small and look at the known IOI circuit.
- Removing 30% of the MLP neurons leaves all 26 circuit heads in place.
- But the answer flips to the wrong name. Accuracy falls to 17.7%.
- The heads that should copy the right name now attend to the wrong name, with confidence.
- Total attention entropy does not show the problem. Neither does perplexity.
- **Why it matters to us:** our gate also changes only MLP values. Our heads have intact weights but damaged inputs.
- **Limits:** one small model, short synthetic prompts, and weight pruning, not a per-value gate.

### Compression used as a tool

- Sparse attention after training makes circuits smaller. https://arxiv.org/abs/2512.05865 [part]
- Pruning can speed up path patching. Pruning alone does not give a minimal circuit. https://arxiv.org/abs/2511.05442 [abstract]

## 5. Named attention heads

### Catalogue

| Name | What it does | How it was found | Source |
|---|---|---|---|
| Previous token | reads the token before | pattern score | https://arxiv.org/abs/2211.00593 [part] |
| Duplicate token | reads an earlier copy of this token | pattern score, patching | https://arxiv.org/abs/2211.00593 [part] |
| Induction | sees "A B ... A", then copies B | repeated random tokens | https://arxiv.org/abs/2209.11895 [abstract] |
| Concept induction | copies a whole word or meaning | patching | https://arxiv.org/abs/2504.03022 [abstract] |
| Name mover | copies the chosen name to the output | path patching | https://arxiv.org/abs/2211.00593 [part] |
| S-inhibition | tells name movers what not to read | path patching into queries | https://arxiv.org/abs/2211.00593 [part] |
| Backup name mover | acts when name movers are removed | ablation | https://arxiv.org/abs/2211.00593 [part] |
| Copy suppression | lowers a token already seen | weights and ablation | https://arxiv.org/abs/2310.04625 [abstract] |
| Successor | maps "Monday" to "Tuesday" | weights | https://arxiv.org/abs/2312.09230 [abstract] |
| Retrieval | copies facts from a long text | retrieval score | https://arxiv.org/abs/2404.15574 [part] |
| Function vector | carries the task of the examples | average output, patching | https://arxiv.org/abs/2310.15213 [abstract] |
| Correct letter | picks the letter in multiple choice | patching | https://arxiv.org/abs/2307.09458 [abstract] |
| Value fetcher | fetches the bound object | path patching, DCM | https://arxiv.org/abs/2402.14811 [read] |
| Position transmitter | passes on the position to read | path patching, DCM | https://arxiv.org/abs/2402.14811 [read] |
| Dereferencer | tells the last heads where the answer is | path and pattern patching | https://arxiv.org/abs/2606.08644 [part] |
| Consistency | checks if two numbers agree | circuit search | https://arxiv.org/abs/2502.11771 [abstract] |

- **Retrieval score:** how often the head's most-read token is a needed fact and is also the token being written. It needs no corrupted prompt, so it is cheap to adapt.
- **How the IOI paper proved a position signal:** https://arxiv.org/abs/2211.00593 [part]
  - They changed only the names, then only the positions.
  - Changing positions caused most of the drop. Changing names caused almost none.
- **A survey** sorts heads into four stages: recall, find in context, reason, prepare the output. https://arxiv.org/abs/2409.03752 [abstract]
- **Function vector heads and induction heads** overlap, but do different work. https://arxiv.org/abs/2502.14010 [abstract]
- **Heads talk through small channels** of the residual stream. https://arxiv.org/abs/2406.09519 [abstract]

### Automatic ways to sort heads

- **From the weights:** MAPS. https://arxiv.org/abs/2412.11965 [part]
  - It studies what a head writes. It does not study where the head reads. So it cannot explain a wrong fetch.
- **From learned gates:** Causal Head Gating. https://arxiv.org/abs/2505.13737 [part]
  - Each head becomes helpful, harmful or irrelevant for a dataset.
  - It needs no paired prompts. It was tested on maths.
  - Roles change with the other heads that are on. So a head has no fixed label.
- **From probes:** Cognitive Mirrors. https://arxiv.org/abs/2512.10978 [abstract]
- **Smallest enough set:** K-MSHC. Word problems used early and late heads of Gemma-9B. https://arxiv.org/abs/2505.12268 [part]
- **Splitting heads into cleaner parts:** Lorsa. https://arxiv.org/abs/2504.20938 [abstract]

### Arithmetic and word problems

- **Attention brings the numbers and MLPs compute.** Stolfo et al. https://arxiv.org/abs/2305.15054 [part]
  - Their number retrieval task is a useful control: "Paul has n1 e1 and n2 e2. How many e1 does Paul have?"
- **Arithmetic uses many small MLP rules.** https://arxiv.org/abs/2410.21272 [abstract]
- **A few heads matter for arithmetic.** Tuning 32 of 1,024 heads in Llama-2-7B matched full tuning on GSM8K. https://arxiv.org/abs/2409.01659 [part]
- **The model picks the operation first, then computes.** Cheng et al. https://arxiv.org/abs/2505.23701 [part]
- **Reasoning steps use several parallel paths.** https://arxiv.org/abs/2402.18312 [abstract]
- **Four stages of a word problem.** Qu and Gomes, EMNLP Findings 2026. https://arxiv.org/abs/2609.17804 [read]
  - Order: read the structure, choose the operation, bind the numbers, compute.
  - Pairs differ only in the operation, or only in the numbers. Lengths match.
  - This separates "wrong plan" from "wrong number".
  - Two blind labellers mark real failures. A label counts only if they agree.
  - The main model is Llama-3.3-70B. We do not know if a 0.6B model has the same stages.
- **Constructive Circuit Amplification.** Prakash et al. https://arxiv.org/abs/2512.16914 [read]
  - It starts from **real errors** on GSM-Symbolic problems.
  - It finds the token that turns the answer wrong. It stores the text before it, the good token and the bad token.
  - It then finds a few heads and neurons with DCM and makes them stronger.
  - **This is the best model for our dataset.**
- **Fragile Reasoning.** Han, Rizk, Santosh. https://arxiv.org/abs/2604.01639 [read]
  - They use 677 GSM8K pairs with changed names or number formats.
  - Patching repaired 43 of 60 failures in Llama-3, 3 of 60 in Mistral and **0 of 60 in Qwen2.5-7B**.
  - So Qwen failures may not sit in a few places.

## 6. Datasets of minimal pairs

| Dataset | How it is made | Use for us |
|---|---|---|
| Boxes https://arxiv.org/abs/2402.14811 [read] | template; changes object, label or position | tests binding |
| CausalToM https://arxiv.org/abs/2505.14685 [part] | templates about characters and objects | tests owner and property |
| Mixing mechanisms https://arxiv.org/abs/2510.06182 [part] | each theory predicts another answer | separates position from name |
| GSM-Symbolic https://arxiv.org/abs/2410.05229 [part] | 100 templates, 50 versions each | new names and numbers |
| GSM-Plus https://arxiv.org/abs/2402.19255 [part] | 1,319 problems, 8 changes each | many kinds of change |
| GSM-IC https://arxiv.org/abs/2302.00093 [abstract] | adds one useless sentence | tests distraction |
| MathGAP https://arxiv.org/abs/2410.13502 [abstract] | made from proof trees | controls depth and order |
| Fragile Reasoning pairs https://arxiv.org/abs/2604.01639 [read] | changes name or number format | GSM8K problems |
| Four-stage pairs https://arxiv.org/abs/2609.17804 [read] | changes one operation or the numbers | plan against number |

- **Watch the numbers.** A 2026 check of GSM-Symbolic says that larger numbers explain part of the drop. https://arxiv.org/abs/2605.28700 [part]
- **Natural errors and minimal pairs do different jobs.**
  - Natural errors show what really fails. They differ in many ways at once.
  - Minimal pairs show the cause. They may miss the real failure.
  - Use both. Take the type from a real error, then write pairs of that type.

### Published error types

- Wei et al. use calculator error, symbol mapping error, one step missing, and meaning error. https://arxiv.org/abs/2201.11903 [part]
- Li et al. use nine types. A missing step is the hardest to classify. https://arxiv.org/abs/2406.00755 [part]
- Sun et al. report that broad fixed categories give low agreement. https://arxiv.org/abs/2501.15581 [part]
- MR-GSM8K marks the first wrong step. https://arxiv.org/abs/2312.17080 [search]
- Opedal et al. split solving into understanding, planning and doing. https://arxiv.org/abs/2401.18070 [abstract]

## 7. What our whole-model swap shows

### The results we have

| Run | GSM8K problems solved, of 132 |
|---|---|
| Intact | 132 |
| Gated | 21 |
| Gated with intact patterns | 83 |
| Intact with gated patterns | 33 |

A new count from `runs/swap-examples/data.json`, over the 111 gated mistakes:

| | Intact with gated patterns: wrong | right |
|---|---|---|
| Fixed by intact patterns | 49 | 15 |
| Not fixed by intact patterns | 41 | 6 |

- The 49 problems in the first cell are the best place to start.
  - For them, good patterns repair the answer and bad patterns break it.
- The 15 problems include 026 and 061. There, bad patterns alone do not cause the mistake.

### What it can show

- Patterns are a real cause. The effect appears in both directions.
- With the right patterns, the damaged values are often good enough.
- The heads' weights are intact. So the damage must reach the patterns through the heads' inputs.

### What it cannot show

- **Which** heads, layers or positions matter.
- That a head is "broken".
- That the wrong token was read. No one has yet looked at the token.
- Whether the query or the key went wrong.
- A clean split such as "56% attention, 44% MLP". The two effects interact.
- That routing alone was repaired.
  - The donor is the full intact model. It reads the text again at every step.
  - It may already know the next number, and simply point to it.
  - This leak is the main limit of the result.
- That the swapped model is in a natural state. Its patterns and values come from different models.

### Noise in our own data

- The research log says that a second run with another batch size solved 21 problems, not 28. Many problems changed sides.
- An earlier search for a minimal set of heads gave noise. Random single heads flipped the token about 17% of the time.
- So one flip on one problem is not evidence.

## 8. A recipe for gated against intact

1. **Freeze the setup.**
   - Fix the batch size and the padding.
   - Keep only problems that fail in repeated runs.
2. **Find the pivotal token.**
   - Extend the wrong answer one token at a time.
   - After each token, let the intact model finish.
   - The pivotal token is the first one after which the final answer turns wrong.
   - This is the branching method. https://arxiv.org/abs/2512.16914
   - Do not use the first different token. The two answers may only use different words.
3. **Store one row per failure:** the text before the token, the good token, the bad token.
4. **Label the first error.** See section 9.
5. **Score with the logit difference,** good token minus bad token.
6. **Swap patterns from coarse to fine.**
   - All layers, then bands of layers, then single layers, then groups of heads, then single heads.
   - Then only the last position. Then only edges to the question.
   - Do each in both directions.
7. **Add controls:**

| Control | What it rules out |
|---|---|
| The model's own patterns | a bug in the hook; we already have this one |
| Random heads from the same layers | luck |
| Average pattern | any sensible pattern helps |
| Donor reads other numbers, same positions | the donor leaks the content |
| Donor reads another problem of equal length | any intact pattern helps |

8. **Split the causes.** Swap the pattern, the value and the whole output. Then swap the query and the key.
9. **Name the heads with minimal pairs.** Use the content control and the pointer test of Oh and Demberg.
10. **Check the set on new problems.** Test faithfulness, completeness and minimality.
11. **Check in free generation.** A better next token may still not give a better answer.

- **Stop rule:** if groups of heads do not beat random groups on new problems, stop. Report that the damage is spread out.
- **Our code is close.** `attention_swap.py` already records and forces patterns. It needs a choice of layer, head and position.

## 9. Turning the mistakes into a dataset

### Problems with the four current labels

| Label | Count | Problem |
|---|---|---|
| M, about the question | 78 | mixes lost numbers, wrong owners, wrong relations, wrong plans and unit errors |
| R, repeats | 13 | describes a symptom; 009 and 089 have a wrong fact before the loop |
| A, arithmetic | 11 | 162 is a missed condition (whole packs); 054 only says an answer |
| S, stops early | 9 | mixes a missing last step with answering about the wrong thing (222, 233) |

- One reader made the labels. No second reader checked them.
- A script checked the written calculations of the form `<<a=b>>`.
  - 13 of the 78 M answers contain a false calculation.
  - Only 6 of the 11 A answers contain one that the script can read.
  - Some false results are copying slips or rounding. So this is a flag, not a label.

### Proposed types

Label the **first** error. Apply the tests from top to bottom.

| Type | Clear test | Examples |
|---|---|---|
| Wrong arithmetic | the expression is right; its result is false | 019, 149, 249 |
| Wrong number copied | a number differs from its source in the question | 047 ($15000 becomes $1500) |
| Wrong fraction or unit | the number is read, but its size or unit is wrong | 066, 102, 062 |
| Reversed direction | right two things, right number, relation turned round | 091, 125 |
| Wrong entity | right number and relation, given to the wrong owner | 026, 079 |
| Wrong relation | right numbers and owners, wrong operation | 055, 060 |
| Dropped fact | a needed number or condition is never used | 035, 061, 144 |
| Lost own result | a correct result is written, then not used | 098, 007 |
| Wrong plan | the facts are right, but the steps cannot give the answer | 010 |
| Wrong target | the right value is there; the answer is for something else | 222, 233 |
| Missing last step | all steps are right, but one is left | 105, 244 |
| Other | none of the tests fits, or two fit equally | |

- Keep these as separate fields:
  - symptom, such as "loops" or "repeats the question";
  - type of the first error;
  - the place of the first error;
  - the words in the question that should have been read;
  - the wrong words, if known;
  - bucket after the swap.
- **"Wrong token fetched" is not a label.** It is a theory to test. A dropped fact, a wrong entity and a reversed direction could each come from it.

### A rough first relabel

I sorted the 78 M answers once, to see if finer types are worth it.
**I knew the swap result, so this is not blind. Do not cite these counts.**

| Rough type | Count | Fixed by swap |
|---|---|---|
| Dropped fact or lost result | 33 | 19 |
| Wrong entity or number | 21 | 12 |
| Wrong relation, operation or fraction | 9 | 5 |
| Wrong unit or coin value | 4 | 1 |
| False calculation comes first | 4 | 1 |
| Wrong plan | 3 | 2 |
| Reversed direction | 2 | 2 |
| Wrong number copied | 2 | 1 |

- The two large types are fixed at about the same rate, near 57%.
- So the rough types do not yet explain what the swap repairs.
- Most types are too small to study alone. New pairs are needed.

### How to label reliably

1. Write the rules and two examples per type before you start.
2. Use two labellers. Hide the swap result and the source model.
3. Show the question, the correct solution and the wrong answer.
4. Each labeller marks the first wrong step and its type.
5. Report agreement with Cohen's kappa, per type.
6. Merge types that people cannot tell apart.
7. Use a script only to flag false calculations and unused numbers.
8. Check the intact answer too. Some reach the right number with doubtful steps (003, 068).

### How to make clean and corrupted pairs

- Change one fact. Keep the token count equal.
- Make sure that the correct answer changes. Give each likely mistake its own answer.
- Keep the first tokens of the good and bad answers different.
  - The Qwen tokenizer splits numbers into digits. "70" is "7" then "0".
  - So use pairs such as 70 and 50, not 70 and 75.
- Keep only pairs that the intact model solves on both sides.
- Make many versions per template, with new names and numbers.
- Split training and test by template, not by row.
- Published path patching runs used about 300 pairs. We have far fewer real errors per type.

## 10. Worked examples

- Answers come from `runs/swap-examples/data.json`.
- "Reverse swap" means the intact model with gated patterns.
- Token counts were checked with the Qwen3-0.6B-Base tokenizer. No model was run, so we do not know if the intact model solves the changed questions.

### Problem 026: wrong entity (fixed)

> Amy made 20 more friends than Lily. If Lily made 50 friends, how many friends do Lily and Amy have together?

- **Gated:** "Lily made 50 friends, so she has 50 + 20 = 70." Then Amy gets 90, and the total is 160.
- **Intact patterns:** Amy has 70 and the total is 120. Correct.
- **Reverse swap:** correct.
- **Reading:** the model copies Lily's number correctly. It then gives Amy's "20 more" to Lily.
- **The user's suspicion fits here.** But gated patterns alone do not cause the error. The damaged values also matter.
- **Pivotal place:** probably after "Lily made 50 friends, so she has". To be tested.
- **Pair:** swap the two names in both facts.
  - "Lily made 20 more friends than Amy. If Amy made 50 friends, ..."
  - Both have 35 tokens. Three tokens change.
  - The total stays 120, so do not score the final answer.
  - Score the next number after "Amy made a total of": 70 against 50.
- **Heads to look for:** from Lily's position, do they read "20 more" when they should not?

### Problem 010: wrong plan (fixed)

> Gretchen has 110 coins. There are 30 more gold coins than silver coins. How many gold coins does Gretchen have?

- **Gated:** "Gretchen has 110 - 30 = 80 gold coins."
- **Intact patterns:** sets up x + (x + 30) = 110 and gets 70. Correct.
- **Reverse swap:** writes "x = 30 + y" with the names turned round, then loops.
- **Reading:**
  - 110 - 30 = 80 is a valid first step. Half of 80 is the silver count.
  - The error is to call 80 the gold coins and stop.
  - The model may read "30 more" as "30 silver coins". Or it may choose a wrong plan. The text cannot tell us which.
- **So this is a weak example of a wrong fetch.** The user also noted that it never starts with the right method.
- **A trap:** the two answers differ at the first token, "Let" against "Gretchen". That is a style choice, not the error.
- **Pair:** change "30 more" to "30 fewer".
  - The correct answer goes from 70 to 40. One token changes.
  - This tests the direction. It does not test the plan.
- **Second pair for the plan:** "There are 30 silver coins and the rest are gold." The answer is 80, the same as the mistake.
  - It is one token longer, so it needs new wording before use.

### Problem 125: reversed direction (fixed)

> Paisley ran 4 miles. Reggie ran 5 times what Paisley ran and 3 miles farther than Lynn. How many miles did Lynn run?

- **Gated:** "Lynn ran 3 miles farther than Paisley, so she ran 20 + 3 = 23."
- **Intact patterns:** 20 - 3 = 17. Correct.
- **Reverse swap:** writes the same wrong sentence as the gated model.
- **Reading:** the damaged patterns are enough to cause this exact mistake. **This is the cleanest example of the five.**
- **Pair:** change "farther" to "less". One token changes, and both have 41 tokens.
  - The correct answer becomes 23, which is the gated mistake.
  - Score "-" against "+" after "Lynn ran 20".

### Problems 102 and 066: same mistake, different result

> 102: Jana has 27 puppies. Two thirds of Jana's puppies are Pomeranians. One third of the Pomeranians are girls.
>
> 066: A bakery produces 60 loaves of bread each day. Two-thirds of the loaves are sold in the morning ...

| | 102 | 066 |
|---|---|---|
| Gated | 27/3 = 9 | 60/3 = 20 |
| Intact patterns | 27 * 2/3 = 18, correct | 60/3 = 20, still wrong |
| Reverse swap | "2/3 of them", then 27/3 = 9 | uses "half", wrong |

- **Reading:** both treat two thirds as one third.
  - In 102 the model may read the later "One third". In 066 there is no later "one third" to read.
  - So 102 could be a wrong fetch, and 066 could be damaged content. This is a guess to test.
  - In the reverse swap of 102, the text says "2/3" and still divides by 3. So the fact was read, but not used.
- **Pair:** change "Two thirds" to "One third". Two tokens change and the length stays equal.
  - The new correct answers are 3 and 20. These are the gated mistakes.

### Problem 019: arithmetic control (not fixed)

> Grace weighs 125 pounds. Alex weighs 2 pounds less than 4 times what Grace weighs.

- **Gated:** 4 * 125 - 2 = 50.
- **Intact patterns:** 4 * 125 - 2 = 488. Still wrong.
- **Reverse swap:** 498. Correct.
- **Reading:** the right numbers were read. The calculation failed. This fits the finding that MLPs do the computing. https://arxiv.org/abs/2305.15054
- **Use it as a control.** Heads that fix wrong fetches should not fix this.
- **Pair:** change 125 to 135. One token changes.

### Two more worth keeping

- **035, dropped fact (fixed):**
  - The gated model leaves out the CD burner at €74. The reverse swap leaves out the same item.
  - It also gets the subtraction wrong. So it has two errors. Score only the place where €74 should appear.
- **061, dropped fact (fixed):**
  - "Her brother is twice her age." The gated model skips "twice". The reverse swap does not.
  - Pair: change "twice" to "triple". One token changes, and the answer goes from 21 to 30.

## 11. Code we can adapt

Licences were checked on GitHub on 2026-12-26.
Prefer these to writing the methods again.

| Tool | Use | Licence |
|---|---|---|
| TransformerLens https://github.com/TransformerLensOrg/TransformerLens | patches patterns by head, position and edge; lists Qwen3-0.6B-Base | MIT |
| nnsight https://github.com/ndif-team/nnsight | patches Hugging Face models | MIT |
| nnterp https://github.com/ndif-team/nnterp | common names for model parts on top of nnsight | MIT |
| pyvene https://github.com/stanfordnlp/pyvene | interventions and DAS | Apache-2.0 |
| EAP-IG https://github.com/hannamw/EAP-IG | fast circuit search | MIT |
| causal_head_gating https://github.com/andrewnam/causal_head_gating | sorts heads with learned gates | MIT |
| mixing-mechs https://github.com/yoavgur/mixing-mechs | binding tasks and pairs | MIT |
| llm-reasoning-decomposed https://github.com/deliaqu/llm-reasoning-decomposed | word problem pairs | MIT |
| lm-arithmetic https://github.com/alestolfo/lm-arithmetic | arithmetic patching | MIT |
| grade-school-math https://github.com/openai/grade-school-math | GSM8K data | MIT |
| ml-constructive-circuit-amplification https://github.com/apple/ml-constructive-circuit-amplification | pivotal tokens and DCM on maths errors | Apple's own terms |
| ml-gsm-symbolic https://github.com/apple/ml-gsm-symbolic | templates | Apple's own terms |
| CircuitKIT https://github.com/Lexsi-Labs/CircuitKIT | circuit search and checks | custom, not read |

- **No licence file was found** for these. Read them, but ask before you copy code:
  - the boxes paper: https://github.com/Nix07/finetuning
  - the rebinding circuit: https://github.com/sori424/dynamicET
  - path_patching: https://github.com/callummcdougall/path_patching
  - MAPS: https://github.com/amitelhelo/MAPS
  - causalab: https://github.com/goodfire-ai/causalab
  - retrieval heads: https://github.com/nightdessert/Retrieval_Head
  - GSM-Plus: https://github.com/qtli/GSM-Plus
- **Suggested start:**
  - Extend our own `attention_swap.py` for layer, head and position choices. It already matches our gate.
  - Check it against the TransformerLens pattern patching on the intact model.
  - The gate itself must be added as a hook in any outside library. We have not tested this.

## 12. Open questions and risks

- **Is the damage in a few heads?** Our log shows no single head that stands out. The Qwen2.5-7B result above also warns of this.
- **Does the swap repair routing, or leak the answer?** The content control should come first.
- **Query or key?** Our gate damages every position. So earlier tokens may be labelled wrongly, and the current token may ask wrongly.
- **Do the solved examples in the prompt matter?** A head may read a number from them and not from the question. Check this too.
- **Is a small model stable enough?** Qwen3-0.6B may not have a clean circuit for word problems.
- **Do intact heads take on the same roles in the gated model?** Roles can change when other parts change.
- **Will synthetic pairs fail in the same way?** First check that the gated model makes the expected mistake on them.
- **Is the pivotal token unique?** Some answers have two errors, such as 035.

### Smallest useful first study, when we return to this

1. Take the 49 problems where both directions agree.
2. Keep those that are stable across runs.
3. Find the pivotal tokens.
4. Swap patterns by bands of layers, with the content control and random heads.
5. Go on to single heads only if a band beats the controls.

## 13. What was checked

- **Verified:**
  - the identity of the remembered paper, its models, method and scores;
  - that Goat used supervised fine-tuning;
  - label and bucket counts, and all quoted answers, from our files;
  - token counts of the pairs in section 10;
  - licences in section 11.
- **Inferred by me:**
  - the reading of each worked example;
  - the link between the pruning paper and our gate;
  - the proposed types and their order;
  - that no paper does our exact swap. The search could have missed one.
- **Not opened or not checked:**
  - items marked [abstract] or [search] beyond that level;
  - the full terms of the Apple, CircuitKIT and unlicensed code;
  - whether each library runs our gated model;
  - whether the intact model solves the proposed pairs.
