import subprocess
print(subprocess.run("cat /content/queue.log 2>/dev/null; for f in /content/qwen3-*.log; do echo \"$f: $(grep '\\[train\\]' $f | tail -1 | cut -c1-120)\"; done; grep -l Traceback /content/qwen3-*.log 2>/dev/null", shell=True, capture_output=True, text=True).stdout)
