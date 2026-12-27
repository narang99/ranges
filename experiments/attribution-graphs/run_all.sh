#!/bin/sh
# Every step of the experiment, in order. From the repository root, in an environment with circuit-tracer:
#   sh experiments/attribution-graphs/run_all.sh /content/ct/bin/python
set -e
python="${1:-python}"
config=experiments/attribution-graphs/config.yaml
$python experiments/attribution-graphs/prompt_checks.py --config $config
$python experiments/attribution-graphs/jimmy_attention.py --config $config
$python scripts/attribution_graphs.py --config $config
$python experiments/attribution-graphs/neuron_examples.py --config $config
$python experiments/attribution-graphs/compact_viewer.py --config $config
$python experiments/attribution-graphs/analysis.py --config $config
echo "all steps done"
