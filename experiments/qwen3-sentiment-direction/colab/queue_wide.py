"""Wide gradient window + high penalty, on every layer and from layer 4 on, with fixed-band baselines. Run on the VM."""

import subprocess

EXP = "experiments/qwen3-sentiment-direction"
KL = f"python {EXP}/gate_kl.py"
START_BANDS = "--thresholds runs/qwen3-0.6b-start-bands/mlp.safetensors"
ALL_LAYERS = "qwen3-0.6b-mlp-p20p80-w4-wide-seed0"
FROM_4 = "qwen3-0.6b-mlp-from4-p20p80-w4-wide-seed0"


def train_and_score(run: str, config: str, layer_start: int) -> str:
    return (
        f"python scripts/train_bands.py --config {EXP}/{config} && {KL} --run {run} --layer-start {layer_start}"
    )


jobs = {
    f"qwen3-0.6b-mlp-from4-fixed-{low}{high}": (
        f"{KL} --run qwen3-0.6b-mlp-from4-fixed-{low}{high} {START_BANDS} --low {low} --high {high} --layer-start 4"
    )
    for low, high in [("p5", "p95"), ("p10", "p90"), ("p15", "p85"), ("p20", "p80")]
}
jobs[ALL_LAYERS] = train_and_score(ALL_LAYERS, "train_mlp_p20p80_w4_wide.yaml", 0)
jobs[f"{ALL_LAYERS}-applied-from4"] = f"{KL} --run {ALL_LAYERS}-applied-from4 --gate {ALL_LAYERS} --layer-start 4"
jobs[FROM_4] = train_and_score(FROM_4, "train_mlp_from4_p20p80_w4_wide.yaml", 4)

lines = ["cd /content/ranges", "export PYTHONUNBUFFERED=1"]
for run, command in jobs.items():
    lines += [
        f"echo START {run} $(date +%T) >> /content/queue.log",
        f"( {command} ) > /content/{run}.log 2>&1; echo END {run} rc=$? $(date +%T) >> /content/queue.log",
        f"grep '\\[heldout\\]' /content/{run}.log >> /content/queue.log",
    ]
lines.append("echo QUEUE_WIDE_DONE >> /content/queue.log")
with open("/content/queue_wide.sh", "w") as script:
    script.write("\n".join(lines) + "\n")
subprocess.Popen(
    ["bash", "/content/queue_wide.sh"],
    stdin=subprocess.DEVNULL,
    stdout=open("/content/queue_wide.out", "w"),
    stderr=subprocess.STDOUT,
    start_new_session=True,
)
print("queued", list(jobs))
