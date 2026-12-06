# Reading list: methods used or proposed in this folder

## Direct logit attribution and the residual stream

- Elhage et al. 2021, "A Mathematical Framework for Transformer Circuits" (Anthropic, transformer-circuits.pub).
  The residual stream as a sum of component outputs; reading each component through the unembedding; a head's OV
  circuit. The basis of our neuron and head DLA, and of folding a head into the readout.
- nostalgebraist 2020, "interpreting GPT: the logit lens" (LessWrong). Reading intermediate residual streams through
  the unembedding.

## Finding important components

- Wang et al. 2022, "Interpretability in the Wild: a Circuit for Indirect Object Identification in GPT-2 small"
  (arXiv 2211.00593). Logit difference as the metric, per-head DLA, path patching, name mover and S-inhibition heads,
  faithfulness / completeness / minimality.
- Meng et al. 2022, "Locating and Editing Factual Associations in GPT" (ROME, arXiv 2202.05262). Causal tracing.
- Zhang and Nanda 2023, "Towards Best Practices of Activation Patching in Language Models: Metrics and Methods"
  (arXiv 2309.16042). Choice of metric (logit difference vs probability) and of corruption.
- Heimersheim and Nanda 2024, "How to use and interpret activation patching" (arXiv 2404.15255).
- Goldowsky-Dill et al. 2023, "Localizing Model Behavior with Path Patching" (arXiv 2304.05969).
- Conmy et al. 2023, "Towards Automated Circuit Discovery for Mechanistic Interpretability" (ACDC, arXiv 2304.14997).
- Nanda 2023, "Attribution Patching: Activation Patching At Industrial Scale" (blog, neelnanda.io).
- Syed et al. 2023, "Attribution Patching Outperforms Automated Circuit Discovery" (edge attribution patching,
  arXiv 2310.10348).
- Ameisen et al. 2025, "Circuit Tracing: Revealing Computational Graphs in Language Models", and Lindsey et al. 2025,
  "On the Biology of a Large Language Model" (Anthropic, transformer-circuits.pub). Attribution graphs with
  transcoders, frozen attention and norms. Open-source tool: circuit-tracer.

## Attention heads

- Michel et al. 2019, "Are Sixteen Heads Really Better than One?" (arXiv 1905.10650). Gradient importance of heads.
- Voita et al. 2019, "Analyzing Multi-Head Self-Attention: Specialized Heads Do the Heavy Lifting, the Rest Can Be
  Pruned" (arXiv 1905.09418).
- Xiao et al. 2023, "Efficient Streaming Language Models with Attention Sinks" (arXiv 2309.17453). Why heads put
  weight on the first token.

## Explaining neurons

- Bills et al. 2023, "Language models can explain neurons in language models" (OpenAI). Explain-then-simulate scoring,
  the model for our Haiku explain-then-detect judges.

## Tools

- TransformerLens (DLA helpers, hooked models; check Qwen3 support).
- nnsight (wraps Hugging Face models; patching and gradients).
- circuit-tracer (attribution graphs; needs transcoders for the model).
