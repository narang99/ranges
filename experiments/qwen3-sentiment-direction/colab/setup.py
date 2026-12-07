import subprocess, sys, os

def sh(cmd, cwd=None):
    r = subprocess.run(cmd, shell=True, cwd=cwd, capture_output=True, text=True)
    print(f"$ {cmd}\n{r.stdout[-1500:]}{r.stderr[-1500:]}")
    assert r.returncode == 0, cmd

import torch, transformers
print("before:", torch.__version__, transformers.__version__)
sh("pip install -q uv")
if not os.path.exists("/content/ranges"):
    sh("git clone -q https://github.com/narang99/ranges /content/ranges")
sh("git fetch -q origin && git checkout -q docs/multi-interval-handoff && git pull -q", cwd="/content/ranges")
sh("uv pip install --system -q --no-deps -e .", cwd="/content/ranges")
sh("uv pip install --system -q pydantic-settings jaxtyping einops")
if int(transformers.__version__.split(".")[0]) < 5:
    sh("uv pip install --system -q --no-deps 'transformers>=5.0,<6' 'huggingface_hub>=1.0' tokenizers safetensors")
out = subprocess.run([sys.executable, "-c", "import torch, transformers, ranges; print(torch.__version__, transformers.__version__, torch.cuda.is_available())"], capture_output=True, text=True)
print("after:", out.stdout, out.stderr[-2000:])
assert "+cu" in torch.__version__ and torch.cuda.is_available()
os.makedirs("/content/ranges/runs/qwen3-0.6b-poles", exist_ok=True)
os.makedirs("/content/ranges/runs/qwen3-0.6b-two-tail-overfit-humaneval2", exist_ok=True)
print(subprocess.run("git log --oneline -1", shell=True, cwd="/content/ranges", capture_output=True, text=True).stdout)
