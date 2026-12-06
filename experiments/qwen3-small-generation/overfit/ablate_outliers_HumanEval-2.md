# Replaced-set outliers set to the median, intact model, HumanEval/2 ' return' (token 81)

Ablated: neurons the learned gate would replace at that token (between its lo and hi) whose intact value is below p10 or above p90, set to the gate's replacement value (median). Mask fixed from intact values.

| rank | intact | ablate at ' return' only (10926 neuron values) | ablate at every token (868997 neuron values over 82 tokens) |
| ---: | --- | --- | --- |
| 1 | ' number' +24.64 (0.757) | ' number' +25.22 (0.781) | ' number' +24.96 (0.752) |
| 2 | ' float' +21.98 (0.053) | ' float' +22.92 (0.078) | ' float' +22.68 (0.077) |
| 3 | ' round' +21.51 (0.033) | ' round' +21.56 (0.020) | ' abs' +21.60 (0.026) |
| 4 | ' (' +20.84 (0.017) | ' abs' +21.42 (0.017) | ' round' +21.42 (0.022) |
| 5 | ' abs' +20.62 (0.014) | ' (' +20.86 (0.010) | ' (' +20.91 (0.013) |
| 6 | ' ' +20.49 (0.012) | ' truncate' +20.69 (0.008) | ' ' +20.89 (0.013) |
| 7 | ' truncate' +20.25 (0.009) | ' trunc' +20.61 (0.008) | ' math' +20.65 (0.010) |
| 8 | ' trunc' +20.24 (0.009) | ' ' +20.55 (0.007) | ' trunc' +20.32 (0.007) |
| 9 | ' math' +20.09 (0.008) | ' num' +20.40 (0.006) | ' truncate' +20.05 (0.006) |
| 10 | ' num' +19.87 (0.006) | ' math' +20.10 (0.005) | ' int' +19.86 (0.005) |
