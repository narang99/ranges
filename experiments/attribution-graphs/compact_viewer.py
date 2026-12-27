"""Viewer files from saved graphs at the config's `viewer_variants`. Loads no model (only the tokenizer).

The first capital graphs were written at circuit-tracer's default thresholds before `scripts/attribution_graphs.py` wrote
the variants itself. This rebuilds the variants for every saved graph and moves default-threshold files aside.

Usage, from the repository root, after scripts/attribution_graphs.py and neuron_examples.py:
  python experiments/attribution-graphs/compact_viewer.py --config experiments/attribution-graphs/config.yaml

At `circuit-tracer`'s default thresholds (node 0.8, edge 0.98) the neuron graphs keep 2,500 to 3,500 nodes and 1.5 to 3
million edges on the capital prompt: 150 to 300 MB of JSON, too much for the browser. So:
- `<prompt>--<arm>--compact.json`: node threshold 0.4, edge 0.8 (about 200 to 400 nodes, a few thousand edges).
- `<prompt>--<arm>--medium.json`: node threshold 0.5, edge 0.9 (about 500 to 800 nodes, tens of thousands of edges).
- The default-threshold files move to `viewer-full/`, out of the viewer's list. They stay for analysis.
Labels are copied from the neuron examples.
"""

import json
import sys
from pathlib import Path

from circuit_tracer.graph import Graph

sys.path.insert(0, "scripts")
from attribution_graphs import AttributionGraphsConfig  # noqa: E402

from ranges.attribution_graphs import write_viewer_files  # noqa: E402
from ranges.config import load_run_config  # noqa: E402


def main() -> None:
    cfg = load_run_config(AttributionGraphsConfig, sys.argv[1:])
    viewer = cfg.result_dir / "viewer"
    labels_path = Path(__file__).parent / "neuron_labels.json"
    labels = json.loads(labels_path.read_text()) if labels_path.exists() else {}
    full = cfg.result_dir / "viewer-full"
    full.mkdir(exist_ok=True)
    metadata_path = viewer / "graph-metadata.json"
    for graph_path in sorted((cfg.result_dir / "graphs").glob("*/*/graph.pt")):
        prompt, arm = graph_path.parent.parent.name, graph_path.parent.name
        graph_object = Graph.from_pt(str(graph_path))
        for variant, (node_threshold, edge_threshold) in cfg.viewer_variants.items():
            slug = f"{prompt}--{arm}--{variant}"
            write_viewer_files(graph_object, slug, viewer, "./neuron-features", node_threshold, edge_threshold)
            written = viewer / f"{slug}.json"
            graph = json.loads(written.read_text())
            for node in graph["nodes"]:
                if node["feature_type"] == "cross layer transcoder":
                    layer, neuron = int(node["layer"]), int(node["node_id"].split("_")[1])
                    node["clerp"] = labels.get(f"{layer}/{neuron}", f"L{layer}/N{neuron}")
            written.write_text(json.dumps(graph))
            print(f"[compact] {slug}: {len(graph['nodes'])} nodes, {len(graph['links'])} edges", flush=True)
        default = viewer / f"{prompt}--{arm}.json"
        if default.exists():
            default.rename(full / default.name)
    metadata = json.loads(metadata_path.read_text())
    metadata["graphs"] = sorted((g for g in metadata["graphs"] if (viewer / f"{g['slug']}.json").exists()), key=lambda g: g["slug"])
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    print("compact done", flush=True)


if __name__ == "__main__":
    main()
