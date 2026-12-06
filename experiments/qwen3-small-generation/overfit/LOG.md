# Log: what drives kept neurons (HumanEval/2, intact model, learned overfit gate)

- **Writer share: which upstream MLP neurons drive a kept neuron's input?** Kept writers punch far above their count.
  - Deviation = (a - median) x reach: the part of a writer's push that median replacement removes.
  - 40 random kept targets (layers 14 and 27, ` return` and ` number`): replaced writers are 89-91% of neurons but
    53-68% of |deviation| mass.
  - The kept writers' net push is bigger in 12-19 of 20 targets per group.
  - Files: `mlp_writer_share.py`, `mlp_writer_share_HumanEval-2.md`.
- **937 at ` return` (value -1.48, p1.1) needs its replaced writers.**
  - Replaced writers' deviation: gate +0.97, up -0.62; kept: gate +2.00, up -0.97.
  - Direct path, replaced writers set to median: 937 goes to -0.19 (p31). Kept writers to median: +0.05 (p85).
  - 937 at ` number` (p99.5) is carried by kept writers: replaced to median leaves it at p99.5.
  - 915 at ` return` is driven by attention and embedding (gate +2.78, up +2.44); MLP writers push against it.
- **Where 937's replaced-writer deviation sits:** in the band's shoulders, not near the median.
  - Gate: p10-25 gives +0.52 and p75-90 gives +0.31 (23% of |deviation| mass each); p40-60 gives 3% of mass.
  - Half the mass sits in 8% of replaced writers.
  - Gate net +0.97 against a random-sign scale of 0.41 (2.4x): more than independent signs give.
  - Up net -0.62 against 0.62 (1.0x): what independent signs give.
  - One writer, MLP 25.11 (value -30.4 at p11, median +7.4), gives +0.24 of the gate net. Percentile bands do not see
    raw size: an in-band value can be a large write.
  - Kept push comes from the extreme tails: gate p0-1 +1.03, up p99-100 -1.00.
  - Files: `writer_detail.py`, `writer_spread.py`, `writer_spread_HumanEval-2_L27_937_return.md`.
- **Open:** the random-sign null over many targets, and the share of kept targets whose tail value leaves the tail
  when only replaced writers go to the median.
