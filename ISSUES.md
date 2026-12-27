# Flagged issues

Problems found during the refactor of 2026-12-28. Each says what was wrong, what it affected, and what was done.

## In the post

1. **The "36 held-out windows" row was not a held-out evaluation.**
   - The 8B value (0.169) comes from `near_gate_flips.py`, a side check of how far small nudges move the gated model.
     Its 36 windows are 12 each of WikiText, Python and maths. Which 0.6B gate gave 0.316 is not recorded.
   - Done: `post/numbers.md` replaces the row with KL on held-out Python, which both models have as a proper run.
     The 8B training text contained Python and the 0.6B training text did not, so the row carries that note.
2. **Two different 0.6B gates in one benchmark figure.**
   - MATH-500, MBPP+, CRUXEval and HumanEval+ came from a rerun of the gate on an H200. The other six benchmarks came
     from the original gate. The two solve 22 and 24 of the first 92 HumanEval problems.
   - Done: one gate now produces every 0.6B benchmark, so the caption's note about the rerun can go.
3. **Two WikiText samples.**
   - The post's 0.6B numbers use 24,023 WikiText positions, from the code before the 2026-12-25 refactor. The current
     code takes 23,916 positions from the same split, the sample the 8B numbers use.
   - Done: the regenerated numbers use the current sample for both models.

## In the code

4. **HumanEval+ loads the original HumanEval tests without a pinned revision** (`src/ranges/benchmarks/evalplus.py`).
   Every other dataset of the benchmarks is pinned. Low risk, since that dataset has not changed in years.
