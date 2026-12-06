# Replaced writers of 27.937 at ' return' (intact model, HumanEval/2)

Target value -1.477; gate input +1.464, up input -1.242. Deviation = (a - median) * reach: what replacing the writer removes (direct path). Writers binned by their own percentile.

## gate input

| writer percentile | replaced: n | replaced: net deviation | replaced: share of replaced \|dev\| | kept: n | kept: net deviation |
| --- | ---: | ---: | ---: | ---: | ---: |
| p0-1 | 8 | +0.002 | 0.00 | 1623 | +1.027 |
| p1-2.5 | 90 | +0.002 | 0.00 | 1399 | +0.054 |
| p2.5-5 | 943 | +0.075 | 0.03 | 1301 | -0.027 |
| p5-10 | 4201 | -0.080 | 0.12 | 166 | +0.180 |
| p10-25 | 12315 | +0.518 | 0.23 | 14 | +0.049 |
| p25-40 | 11601 | -0.000 | 0.09 | 0 | +0.000 |
| p40-60 | 15287 | +0.025 | 0.03 | 0 | +0.000 |
| p60-75 | 11801 | +0.128 | 0.10 | 0 | +0.000 |
| p75-90 | 12426 | +0.314 | 0.23 | 18 | +0.018 |
| p90-95 | 4311 | +0.027 | 0.12 | 186 | -0.022 |
| p95-97.5 | 943 | -0.032 | 0.03 | 1320 | +0.175 |
| p97.5-99 | 64 | -0.015 | 0.00 | 1351 | +0.147 |
| p99-100 | 9 | +0.007 | 0.00 | 1567 | +0.398 |
| all | 73999 | +0.971 | 1.00 | 8945 | +1.999 |

- Half of the replaced writers' |deviation| mass sits in the top 6148 of 73999 (8.3%); their net +1.129, the rest -0.157.
- Net +0.971 against a random-sign scale of 0.410 (sqrt of the sum of squares): +2.4 times. About 1 in size is what independent signs would give.
- Net deviation of replaced writers by layer: 16: +0.06, 19: -0.07, 21: +0.14, 22: +0.12, 23: +0.11, 24: -0.15, 25: +0.56, 26: +0.27

Top 10 replaced writers by |deviation|:

| writer | value (percentile) | median | deviation |
| --- | --- | ---: | ---: |
| 25.11 | -30.414 (p11.1) | +7.426 | +0.244 |
| 26.50 | +1.428 (p83.1) | -5.887 | +0.056 |
| 24.20 | -4.133 (p9.9) | -0.506 | -0.039 |
| 22.18 | -10.449 (p9.6) | -3.439 | +0.037 |
| 25.203 | +10.706 (p81.2) | +4.680 | +0.035 |
| 21.4 | -5.364 (p21.0) | -1.196 | +0.032 |
| 22.13 | -2.563 (p89.5) | -10.719 | +0.031 |
| 26.46 | +1.133 (p8.5) | +9.492 | -0.030 |
| 25.8 | +6.051 (p94.7) | -1.341 | +0.030 |
| 25.94 | -7.844 (p3.7) | +0.059 | +0.030 |

## up input

| writer percentile | replaced: n | replaced: net deviation | replaced: share of replaced \|dev\| | kept: n | kept: net deviation |
| --- | ---: | ---: | ---: | ---: | ---: |
| p0-1 | 8 | -0.007 | 0.00 | 1623 | +0.028 |
| p1-2.5 | 90 | +0.032 | 0.00 | 1399 | -0.045 |
| p2.5-5 | 943 | -0.239 | 0.04 | 1301 | +0.081 |
| p5-10 | 4201 | +0.015 | 0.12 | 166 | +0.132 |
| p10-25 | 12315 | +0.361 | 0.23 | 14 | +0.054 |
| p25-40 | 11601 | -0.043 | 0.10 | 0 | +0.000 |
| p40-60 | 15287 | +0.015 | 0.03 | 0 | +0.000 |
| p60-75 | 11801 | +0.025 | 0.10 | 0 | +0.000 |
| p75-90 | 12426 | -0.547 | 0.22 | 18 | -0.006 |
| p90-95 | 4311 | -0.089 | 0.12 | 186 | -0.050 |
| p95-97.5 | 943 | -0.101 | 0.03 | 1320 | +0.227 |
| p97.5-99 | 64 | -0.045 | 0.00 | 1351 | -0.395 |
| p99-100 | 9 | +0.002 | 0.00 | 1567 | -0.999 |
| all | 73999 | -0.621 | 1.00 | 8945 | -0.973 |

- Half of the replaced writers' |deviation| mass sits in the top 5965 of 73999 (8.1%); their net -0.459, the rest -0.162.
- Net -0.621 against a random-sign scale of 0.620 (sqrt of the sum of squares): -1.0 times. About 1 in size is what independent signs would give.
- Net deviation of replaced writers by layer: 7: -0.05, 16: -0.06, 18: -0.07, 19: -0.09, 21: -0.08, 22: -0.10, 23: -0.06, 24: -0.13, 25: +0.23, 26: -0.21

Top 10 replaced writers by |deviation|:

| writer | value (percentile) | median | deviation |
| --- | --- | ---: | ---: |
| 25.11 | -30.414 (p11.1) | +7.426 | +0.483 |
| 26.2 | +34.289 (p60.8) | +29.672 | +0.064 |
| 26.159 | +1.485 (p73.1) | -1.663 | +0.054 |
| 26.0 | +22.284 (p75.9) | +11.852 | -0.053 |
| 22.32 | -9.142 (p2.9) | -0.685 | -0.052 |
| 24.34 | -4.135 (p12.2) | +1.229 | -0.046 |
| 25.203 | +10.706 (p81.2) | +4.680 | -0.046 |
| 22.35 | -5.735 (p6.4) | +1.968 | -0.045 |
| 26.44 | +1.162 (p13.5) | +10.258 | -0.042 |
| 22.114 | -4.520 (p6.8) | +0.373 | +0.042 |
