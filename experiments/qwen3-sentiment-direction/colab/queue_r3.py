import json, subprocess
G = "experiments/qwen3-sentiment-direction/gate_kl.py"
T = "python scripts/train_bands.py"
MLP_CFG = "--config experiments/qwen3-sentiment-direction/train_mlp_w0.25.yaml --training.micro-batch 4"
JOINT_CFG = "--config experiments/qwen3-sentiment-direction/train_joint_w0.25.yaml"
SB = "runs/qwen3-0.6b-start-bands"
P1090 = f"--thresholds {SB}/mlp.safetensors --low p10 --high p90"
JOBS = [
    ("qwen3-0.6b-mlp-fixed-p5p95", f"python {G} --run qwen3-0.6b-mlp-fixed-p5p95 --thresholds runs/qwen3-0.6b-poles/thresholds.safetensors --low p5 --high p95"),
    ("qwen3-0.6b-mlp-fixed-p10p90", f"python {G} --run qwen3-0.6b-mlp-fixed-p10p90 {P1090}"),
    ("qwen3-0.6b-mlp-fixed-p25p75", f"python {G} --run qwen3-0.6b-mlp-fixed-p25p75 --thresholds {SB}/mlp.safetensors --low p25 --high p75"),
    ("qwen3-0.6b-joint-fixed-p10p90", f"python {G} --run qwen3-0.6b-joint-fixed-p10p90 {P1090} --attention-thresholds {SB}/attention.safetensors"),
]
TRAIN = [
    ("qwen3-0.6b-mlp-p10p90-w0.25-seed1", f"{MLP_CFG} {P1090} --seed 1"),
    ("qwen3-0.6b-mlp-p10p90-w0.25-lr0.01-seed0", f"{MLP_CFG} {P1090} --training.lr 0.01"),
    ("qwen3-0.6b-joint-p10p90-w0.25-seed0", f"{JOINT_CFG} {P1090} --attention-thresholds {SB}/attention.safetensors"),
]
for run, args in TRAIN:
    JOBS.append((run, f"{T} {args} --run-id {run} && python {G} --run {run}"))
lines = ["cd /content/ranges", "export PYTHONUNBUFFERED=1",
         "until grep -q QUEUE_DONE /content/queue.log; do sleep 60; done",
         "git pull -q origin docs/multi-interval-handoff >> /content/queue.log 2>&1"]
for run, cmd in JOBS:
    lines.append(f"echo START {run} $(date +%T) >> /content/queue.log")
    lines.append(f"( {cmd} ) > /content/{run}.log 2>&1; echo END {run} rc=$? $(date +%T) >> /content/queue.log; "
                 f"grep '\\[heldout\\]' /content/{run}.log >> /content/queue.log")
lines.append("echo QUEUE3_DONE >> /content/queue.log")
open("/content/queue3.sh", "w").write("\n".join(lines) + "\n")
subprocess.Popen("nohup bash /content/queue3.sh > /content/queue3.out 2>&1 &", shell=True)
print("queued", [j[0] for j in JOBS])
