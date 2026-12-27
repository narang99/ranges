"""Smaller viewer files from the saved graphs, with stricter pruning. Loads no model (only the tokenizer).

Usage, from the repository root, after scripts/attribution_graphs.py and neuron_examples.py:
  python experiments/attribution-graphs/compact_viewer.py --config experiments/attribution-graphs/config.yaml

At `circuit-tracer`'s default thresholds (node 0.8, edge 0.98) the neuron graphs keep thousands of nodes, because the
influence is spread over many neurons. These files keep the nodes and edges that carry the first half (node 0.5) and
90% (edge 0.9) of the influence. They are written beside the full ones as `<prompt>--<arm>--compact.json`, with the
labels of the full files.
"""

import json
import sys
from pathlib import Path

from circuit_tracer.graph import Graph

sys.path.insert(0, "scripts")
from attribution_graphs import AttributionGraphsConfig  # noqa: E402

from ranges.attribution_graphs import write_viewer_files  # noqa: E402
from ranges.config import load_run_config  # noqa: E402

NODE_THRESHOLD, EDGE_THRESHOLD = 0.5, 0.9


def main() -> None:
    cfg = load_run_config(AttributionGraphsConfig, sys.argv[1:])
    viewer = cfg.result_dir / "viewer"
    labels_path = Path(__file__).parent / "neuron_labels.json"
    labels = json.loads(labels_path.read_text()) if labels_path.exists() else {}
    for graph_path in sorted((cfg.result_dir / "graphs").glob("*/*/graph.pt")):
        prompt, arm = graph_path.parent.parent.name, graph_path.parent.name
        slug = f"{prompt}--{arm}--compact"
        write_viewer_files(Graph.from_pt(str(graph_path)), slug, viewer, "./neuron-features", NODE_THRESHOLD, EDGE_THRESHOLD)
        written = viewer / f"{slug}.json"
        graph = json.loads(written.read_text())
        for node in graph["nodes"]:
            if node["feature_type"] == "cross layer transcoder":
                layer, neuron = int(node["layer"]), int(node["node_id"].split("_")[1])
                node["clerp"] = labels.get(f"{layer}/{neuron}", f"L{layer}/N{neuron}")
        written.write_text(json.dumps(graph))
        print(f"[compact] {slug}: {len(graph['nodes'])} nodes, {len(graph['links'])} edges", flush=True)
    print("compact done", flush=True)


if __name__ == "__main__":
    main()
