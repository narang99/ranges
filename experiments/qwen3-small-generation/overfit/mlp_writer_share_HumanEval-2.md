# MLP writers of kept neurons in the intact model, by the learned gate's decision on the writers (HumanEval/2)

Target: a neuron outside its learned band at the token. Rows: its gate or up input, split into upstream MLP neurons the learned gate would replace vs keep. `raw` = a * reach; `dev` = (a - median) * reach, what replacement would remove. `other` = embedding + attention. Shares: replaced writers' share of |dev| mass and of neuron count.

## Named neurons

| token | neuron | half | input | other | MLP raw: replaced / kept | MLP dev: replaced / kept | replaced share of \|dev\| | of count |
| --- | --- | --- | ---: | ---: | --- | --- | ---: | ---: |
| return | 27.937 | gate | +1.464 | -2.030 | +1.626 / +1.869 | +0.971 / +1.999 | 0.56 | 0.89 |
| return | 27.937 | up | -1.242 | -0.353 | -0.083 / -0.806 | -0.621 / -0.973 | 0.57 | 0.89 |
| return | 27.915 | gate | +2.552 | +2.783 | +0.559 / -0.790 | +0.224 / -0.759 | 0.58 | 0.89 |
| return | 27.915 | up | +1.617 | +2.439 | -0.202 / -0.621 | -0.547 / -0.680 | 0.58 | 0.89 |
| number | 27.937 | gate | +3.012 | -1.293 | +1.724 / +2.581 | +1.179 / +2.583 | 0.53 | 0.90 |
| number | 27.937 | up | +1.331 | -0.888 | +0.870 / +1.348 | +0.146 / +1.342 | 0.53 | 0.90 |

## Random kept neurons (median over targets, [p10, p90])

| token | layer | half | n | replaced share of \|dev\| | of count | dev replaced | dev kept | \|dev replaced\| > \|dev kept\| |
| --- | ---: | --- | ---: | --- | --- | --- | --- | ---: |
| return | 27 | gate | 20 | 0.58 [0.56, 0.59] | 0.89 [0.89, 0.89] | 0.30 [-0.08, 0.68] | 0.43 [-0.85, 2.13] | 3/20 |
| return | 27 | up | 20 | 0.58 [0.57, 0.59] | 0.89 [0.89, 0.89] | 0.00 [-0.51, 0.55] | -0.08 [-1.60, 0.96] | 7/20 |
| return | 14 | gate | 20 | 0.64 [0.64, 0.65] | 0.89 [0.89, 0.89] | -0.18 [-0.76, 0.56] | 0.67 [-0.71, 1.27] | 5/20 |
| return | 14 | up | 20 | 0.64 [0.64, 0.65] | 0.89 [0.89, 0.89] | -0.01 [-0.71, 0.65] | -0.00 [-1.55, 1.31] | 6/20 |
| number | 27 | gate | 20 | 0.53 [0.51, 0.55] | 0.90 [0.90, 0.90] | 0.29 [-0.60, 0.78] | 1.08 [-1.58, 2.66] | 1/20 |
| number | 27 | up | 20 | 0.53 [0.52, 0.54] | 0.90 [0.90, 0.90] | 0.12 [-1.47, 1.47] | -0.65 [-2.86, 1.41] | 4/20 |
| number | 14 | gate | 20 | 0.68 [0.67, 0.68] | 0.91 [0.91, 0.91] | -0.04 [-0.62, 0.43] | 0.32 [-0.62, 0.72] | 7/20 |
| number | 14 | up | 20 | 0.68 [0.67, 0.68] | 0.91 [0.91, 0.91] | -0.18 [-0.60, 0.59] | -0.13 [-1.31, 0.51] | 8/20 |
