# Test 2b and random-undo control at HumanEval/2

S in the intact model: 182554 cells; share of the learned band per layer 0.008 to 0.047. Every run is the learned gate with some replacements undone.

| run | mean KL(intact \|\| run) over the completion | KL at ' return' | p(' number') | top at ' return' |
| --- | ---: | ---: | ---: | --- |
| learned (nothing undone) | 0.0240 | 0.0388 | 0.825 | ' number' |
| S (runtime), own values: test 2 | 0.1424 | 0.4774 | 0.326 | ' number' |
| S (runtime), intact values: test 2b | 0.0901 | 0.1166 | 0.564 | ' number' |
| S (fixed from intact), intact values | 0.0917 | 0.0748 | 0.658 | ' number' |
| random, own values (3 draws) | 0.0293 / 0.0357 / 0.0238 | 0.0194 / 0.0274 / 0.0372 | 0.772 / 0.766 / 0.701 | ' number' / ' number' / ' number' |
| random, intact values (3 draws) | 0.0288 / 0.0308 / 0.0304 | 0.0351 / 0.0352 / 0.0289 | 0.736 / 0.813 / 0.724 | ' number' / ' number' / ' number' |
