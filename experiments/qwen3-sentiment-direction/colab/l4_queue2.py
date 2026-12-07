import subprocess
G = "experiments/qwen3-sentiment-direction/gate_kl.py"
CFG = "--config experiments/qwen3-sentiment-direction/train_mlp_w0.25.yaml --training.micro-batch 8 --model.dtype float16"
SB = "--thresholds runs/qwen3-0.6b-start-bands/mlp.safetensors"
WIDE = ("--training.sparsity-weight 4 --training.lr 0.01 --training.warmup-epochs 1 --training.eps-start 1.0 "
        "--training.eps-anneal-epochs 5 --training.early-batches 4 --training.early-epochs 3")
JOBS = [
    ("qwen3-0.6b-mlp-random-w0.25-fp16-seed0", f"{CFG} {SB} --low random_lo --high random_hi"),
    ("qwen3-0.6b-mlp-p20p80-w4-wide-fp16-seed0", f"{CFG} {SB} --low p20 --high p80 {WIDE}"),
]
def log(r): return f"echo END {r} rc=$? $(date +%T) >> /content/queue.log; grep '\\[heldout\\]' /content/{r}.log >> /content/queue.log"
lines = ["cd /content/ranges", "export PYTHONUNBUFFERED=1", "git pull -q origin docs/multi-interval-handoff >> /content/queue.log 2>&1",
         "git log --oneline -1 >> /content/queue.log"]
for run, args in JOBS:
    lines.append(f"echo START {run} $(date +%T) >> /content/queue.log")
    lines.append(f"python scripts/train_bands.py {args} --run-id {run} > /content/{run}.log 2>&1 && python {G} --run {run} >> /content/{run}.log 2>&1; {log(run)}")
lines.append("echo L4Q2_DONE >> /content/queue.log")
open("/content/l4_queue2.sh", "w").write("\n".join(lines) + "\n")
subprocess.Popen("nohup bash /content/l4_queue2.sh > /content/l4_queue2.out 2>&1 &", shell=True)
print("queued", [j[0] for j in JOBS])
