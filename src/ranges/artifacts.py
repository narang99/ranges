"""Run outputs at fixed paths relative to the repository root. Scripts run from the root.

Large outputs (calibrations, gates, maps) go to `runs/<run_id>/`, which is gitignored. Small results go to the
`results/` folder of their experiment and are committed.
"""

import json
from pathlib import Path

RUNS = Path("runs")


def required(path: Path) -> Path:
    """`path`, or an error that says where to look for the command that writes it."""
    if path.exists():
        return path
    raise FileNotFoundError(
        f"{path} not found. Run scripts from the repository root. REPRODUCE.md names the command that writes each file."
    )


def write_json(path: Path, content: dict) -> None:
    """Replaces the file in one move, so an interrupted run never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(content, indent=1) + "\n")
    pending.replace(path)
    print(f"[saved] {path}", flush=True)


def update_json_entry(path: Path, section: str, key: str, value: dict, header: dict) -> None:
    """Set `content[section][key]`, keeping every other entry of the file, and `header` at the top level.

    The file is read right before the write, so two runs that fill different keys of one file do not undo each other.
    """
    content = json.loads(path.read_text()) if path.exists() else {}
    content |= header
    content[section] = content.get(section, {}) | {key: value}
    write_json(path, content)
