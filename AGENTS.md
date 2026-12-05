# ranges

## Code

- Prefer readability over conciseness. Name functions and variables for what they represent.
- Keep functions focused. Extract a helper when its name makes the caller easier to read.
- Explain non-obvious behavior and decisions in docstrings. Leave the signature to the code.
- Type function inputs and outputs. Use `jaxtyping` to name tensor axes, `einops` for named-axis rearrangements and reductions, and Pydantic for structured run configs.
- Put reusable logic in `src/ranges/`. Keep entry points in `scripts/` focused on reading configuration, calling the library, and saving outputs.
- Share model loading, batching, and tensor I/O across experiments as those needs recur.

## Experiments

- Give each experiment a descriptive folder under `experiments/`.
- Keep its README, run configs, small outputs, and experiment-specific plots together. Record the commands that produced the results and the findings they support.
- Use YAML for run settings. Validate settings at the entry point and allow explicit CLI overrides.
- Record model revisions, data splits, seeds, and other settings needed to reproduce a result. Keep large artifacts in a gitignored `runs/` directory.
- Carry the key measurements in experiment commit messages.

## Tests

- Keep tests in `tests/`. For numerical code, check exact identities where possible and use explicit tolerances for floating-point comparisons.
- Use small inputs and direct reference calculations. For example, compare an activation hook with a manual forward pass or quantiles with a sorted toy tensor.

## Prose

- Write one thought per sentence. Use short paragraphs and bullets where they help the reader scan.
- Prefer simple wording. Avoid em dashes.
