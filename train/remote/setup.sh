#!/usr/bin/env bash
# One-time host setup for the training pilot. Run as root on the instance.
# Idempotent: safe to run again after a reboot or a stop/start.
# Everything durable lives under /home/ec2-user/hop on the root EBS volume.
set -euo pipefail
log() { printf '\n[setup %s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }

log "grow the root filesystem to the size of its volume"
ROOT_SRC=$(findmnt -n -o SOURCE /)                       # e.g. /dev/nvme0n1p1
DISK=/dev/$(lsblk -no PKNAME "$ROOT_SRC")
PART=$(echo "$ROOT_SRC" | grep -o '[0-9]*$')
dnf install -y -q cloud-utils-growpart >/dev/null 2>&1 || true
growpart "$DISK" "$PART" || true                         # "NOCHANGE" is fine
xfs_growfs -d / >/dev/null
df -h / | tail -1

log "base packages"
dnf install -y -q git tmux gcc make

if ! command -v nvidia-smi >/dev/null 2>&1; then
  log "NVIDIA driver (Amazon Linux 2023 packaged driver)"
  # Kernel headers: the package name depends on the kernel stream in use.
  KREL=$(uname -r)
  dnf install -y -q "kernel-devel-$KREL" "kernel-headers-$KREL" \
    || dnf install -y -q "kernel6.18-devel-$KREL" "kernel6.18-headers-$KREL" \
    || { echo "SETUP-STOP: no kernel headers package matches $KREL"; dnf list --available 'kernel*devel*' | tail -5; exit 20; }
  dnf install -y -q nvidia-release
  dnf install -y -q nvidia-driver-cuda \
    || { echo "SETUP-STOP: nvidia-driver-cuda did not install"; exit 21; }
  echo "SETUP-REBOOT: driver installed; reboot, then run this script again"
  exit 10
fi
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv

log "project directory and Python environment (as ec2-user)"
install -d -o ec2-user -g ec2-user /home/ec2-user/hop /home/ec2-user/hop/runs /home/ec2-user/hop/logs
sudo -u ec2-user -H bash -euo pipefail <<'USER'
cd /home/ec2-user/hop
export PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null
export PATH="$HOME/.local/bin:$PATH"
[ -d venv ] || uv venv --python 3.12 venv
uv pip install -q --python venv/bin/python torch==2.14.0 transformers==5.22.2 peft==0.22.0 accelerate==1.16.0 numpy pytest
venv/bin/python - <<'PY'
import torch, transformers, peft
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")
print("transformers", transformers.__version__, "peft", peft.__version__)
assert torch.cuda.is_available(), "PyTorch cannot see the GPU"
x = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16); print("gpu matmul ok", float((x @ x).float().abs().mean()) > 0)
PY
USER
echo "SETUP-OK"
