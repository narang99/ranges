"""Serve saved attribution graphs in `circuit-tracer`'s viewer, on this machine only. Loads no model.

Usage: python scripts/serve_graphs.py --graphs runs/graphs --port 8767
- `<graphs>/viewer/`: the graph JSON files and `graph-metadata.json` from `scripts/attribution_graphs.py`.
- `<graphs>/features/neurons/`: the neuron feature files from `experiments/attribution-graphs/neuron_examples.py`, if any.

Uses the library's request handler and frontend, but binds to 127.0.0.1 (the library's `serve` listens on every interface).
The graphs name their feature source "./neuron-features". The frontend fetches such a source from its own folder, so the
frontend is copied to `<graphs>/frontend/` with a link `neuron-features` to the feature files. (A source starting with
"./features/" would be fetched from a remote CloudFront address instead.)
"""

import argparse
import functools
import shutil
from pathlib import Path

from circuit_tracer.frontend.local_server import DEFAULT_FRONTEND_DIR, CircuitGraphHandler, ReusableTCPServer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--graphs", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8767)
    args = parser.parse_args()
    frontend = args.graphs / "frontend"
    if not frontend.exists():
        shutil.copytree(str(DEFAULT_FRONTEND_DIR), frontend)
    link = frontend / "neuron-features"
    if not link.exists():
        link.symlink_to(Path("..") / "features" / "neurons")
    handler = functools.partial(CircuitGraphHandler, frontend_dir=frontend, data_dir=str(args.graphs / "viewer"), features_dir=None)
    with ReusableTCPServer(("127.0.0.1", args.port), handler) as server:
        print(f"Serving {args.graphs} at http://127.0.0.1:{args.port}/index.html", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
