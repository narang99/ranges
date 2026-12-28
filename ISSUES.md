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
3. **The WikiText sample depends on the environment.**
   - The same config gave 23,916 positions in one environment (the 8B runs, the 2026-12-25 code) and 24,023 in another
     (the post's 0.6B runs, and this rerun). Streaming the dataset orders documents differently across `datasets`
     versions.
   - Effect: small. The post states both counts. A fixed local copy of the held-out text would remove it.
   - The held-out Python text changed too: `scripts/prepare_text.py` now gives 23,990 positions, against 23,888 in the
     post. The fixed p5/p95 band moves most on it (KL 0.833 to 0.793). The learned band moves by 0.008.

4. **The 8B swap figure mixes baselines.** Only its GSM8K learned-band count comes from the swap run's own plain run;
   the other plain counts come from the benchmark runs, with other batch sizes and attention kernels. The figure note
   now says so. The new 0.6B swap run scores its own baselines.
5. **"Lost X% of the problems" is a net drop.** It is (intact solved - gated solved) / intact solved, so problems the
   gate newly solves offset lost ones. `post/numbers.md` now calls it a net drop.
6. **The appendix "How we arrived at the recipe" still shows the old gate.** Its tables give the open start 0.305 KL,
   HumanEval 26.1 and GSM8K 14.5 (two edges, final). The rerun gate gives 0.303, 21.7 and 10.9. Those tables compare
   older runs with each other, so they were left as they are. A note under them would make the gap clear.

## In the code

7. **HumanEval+ loads the original HumanEval tests without a pinned revision** (`src/ranges/benchmarks/evalplus.py`).
   Every other dataset of the benchmarks is pinned. Low risk, since that dataset has not changed in years.
8. **`scripts/prepare_text.py` imported a name the refactor had removed** (found by review, before any run). Fixed, and
   `tests/test_scripts.py` now imports every script.
9. **Parallel test runs could time out correct programs.** The code runner started 24 programs at once whatever the
   number of CPU cores, so on a small machine an infinite loop could starve a correct program into its timeout. This
   affected HumanEval+ and MBPP+ on the 8B branch (60 s timeouts make it unlikely there). It now starts at most one
   program per core.
10. **Old trained-map files have no `layers` key.** `OutputMaps.load` now assumes every layer from 0 for them.
11. **MATH-500 at batch 48 does not fit a 24 GB GPU in float32** (the 8B branch ran it on an H200). The config now
    uses 16, and 8 in the swap config, whose batches are doubled. Batch size changes single answers (see REPRODUCE.md).
