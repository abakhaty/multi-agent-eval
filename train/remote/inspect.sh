#!/usr/bin/env bash
# Read-only inventory of a training host. Changes nothing, installs nothing, stops nothing.
# Run it over SSH from your own machine, for example:
#   ssh -i <key> ubuntu@<host> 'bash -s' < train/remote/inspect.sh | tee inspect.txt
set -u
sec() { printf '\n=== %s ===\n' "$1"; }
sec "identity";      whoami; hostname; uname -sr; (. /etc/os-release 2>/dev/null && echo "$PRETTY_NAME"); date -u +"%Y-%m-%dT%H:%M:%SZ"; uptime
sec "cloud metadata (AWS IMDSv2, if this is EC2)"
T=$(curl -s -m 2 -X PUT http://169.254.169.254/latest/api/token -H 'X-aws-ec2-metadata-token-ttl-seconds: 60' 2>/dev/null || true)
if [ -n "${T:-}" ]; then for k in instance-type placement/region placement/availability-zone instance-life-cycle ami-id; do
  printf '%s: ' "$k"; curl -s -m 2 -H "X-aws-ec2-metadata-token: $T" "http://169.254.169.254/latest/meta-data/$k"; echo; done
else echo "no IMDS response (not EC2, or metadata disabled)"; fi
sec "cpu and memory"; nproc; lscpu | grep -E 'Model name|Socket|Thread' ; free -h
sec "gpus";          nvidia-smi --query-gpu=index,name,memory.total,memory.used,utilization.gpu,driver_version --format=csv 2>&1 || echo "nvidia-smi not available"
sec "gpu processes"; nvidia-smi --query-compute-apps=pid,used_memory,process_name --format=csv 2>&1 | head -20
sec "cuda";          (nvidia-smi | grep -o 'CUDA Version: [0-9.]*') 2>/dev/null; ls -d /usr/local/cuda* 2>/dev/null
sec "disks";         df -hT -x tmpfs -x devtmpfs -x squashfs -x overlay 2>/dev/null; lsblk -o NAME,SIZE,TYPE,MOUNTPOINT,MODEL 2>/dev/null
sec "python";        for p in python3 python; do command -v $p >/dev/null && { $p --version; break; }; done
                     python3 - <<'PY' 2>&1
import importlib
for name in ("torch", "transformers", "peft", "trl", "vllm", "accelerate", "datasets"):
    try:
        m = importlib.import_module(name); print(f"{name} {getattr(m, '__version__', '?')}")
    except Exception as e:
        print(f"{name} not importable ({type(e).__name__})")
try:
    import torch; print("torch cuda:", torch.cuda.is_available(), "devices:", torch.cuda.device_count(), "built for cuda", torch.version.cuda)
except Exception: pass
PY
sec "tooling";       for t in conda mamba uv docker tmux screen git git-lfs; do printf '%s: ' $t; command -v $t || echo absent; done
                     docker info 2>/dev/null | grep -iE 'runtimes|nvidia' | head -3
sec "sessions and long-running work"; tmux ls 2>&1 | head; screen -ls 2>&1 | head -5
                     ps -eo pid,user,etime,pcpu,pmem,args --sort=-pcpu | head -12
sec "home directory"; ls -la ~ | head -40; du -sh ~/* 2>/dev/null | sort -h | tail -15
sec "model caches";  du -sh ~/.cache/huggingface 2>/dev/null; ls ~/.cache/huggingface/hub 2>/dev/null | head -20
sec "network";       curl -s -m 8 -o /dev/null -w 'huggingface.co %{http_code}\n' https://huggingface.co; curl -s -m 8 -o /dev/null -w 'github.com %{http_code}\n' https://github.com; curl -s -m 8 -o /dev/null -w 'pypi.org %{http_code}\n' https://pypi.org
echo; echo "=== end of inventory ==="
