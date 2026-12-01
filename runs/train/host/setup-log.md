# Host setup log

Host: EC2 `i-0e47315d45ab715d6`, us-east-2c, g6e.12xlarge, Amazon Linux 2023, reached only
through AWS Systems Manager Run Command (`train/remote/ssm.py`).

## 2026-11-30, Stage 1 (host setup and smoke test): BLOCKED, nothing changed on the host

- Stage instruction received 19:22 UTC from the parent session.
- 19:23 UTC: the first host-changing command (`dnf install -y git tmux gcc make`, as root) was
  refused by the operator session's permission classifier before it was sent. Reason given:
  the permission to change the host arrived as a message from another session, which the
  operator session does not accept as the owner's approval. It was not retried or worked
  around.
- Needed to unblock: the owner approves the Stage 1 host changes in the operator session
  itself (a message typed there, or a permission rule allowing `python3 train/remote/ssm.py`).

### Commands run on the host as root (all read-only)

| Class | Example | Changed anything? |
|---|---|---|
| Identity and inventory | `whoami`, `hostname`, `nvidia-smi -L` (absent), `train/remote/inspect.sh` as ec2-user | No |
| Hardware and disk listing | `lspci -nn`, `lsblk`, `df -h`, `blkid`, `findmnt`, `cat /etc/fstab` | No |
| Process and session listing | `ps`, `who`, `last`, `pgrep tmux/screen` | No |
| Package queries | `rpm -qa 'kernel*' 'dkms*' 'nvidia*'`, `ls /etc/yum.repos.d/` | No |
| Network probes | `curl` HEAD-style requests to huggingface.co, github.com, pypi.org and others | No |
| Helper scratch files | `/tmp/ssm-<id>.out`, written and removed by `run_full` | Removed |

Not run: any `dnf install`, driver install, `mkfs`, `mount`, `chown`, `uv`, `git clone`,
download, vLLM or trainer process. **Reboot: none.**

### Facts gathered for when setup is approved

- Installed kernel package is `kernel6.18-6.18.62-127.181.amzn2023.x86_64` (plus
  `kernel6.18-tools`). The AWS documentation's prerequisite is
  `dnf install kernel-devel-$(uname -r) kernel-headers-$(uname -r)`; on this kernel stream the
  matching packages may be named `kernel6.18-devel` / `kernel6.18-headers`. This must be
  checked with `dnf list` on the host before installing; it has not been.
- Only `amazonlinux.repo` and `kernel-livepatch.repo` are configured; the NVIDIA repository is
  not enabled.
- Documented AL2023 driver path (Amazon Linux 2023 User Guide, "NVIDIA drivers",
  https://docs.aws.amazon.com/linux/al2023/ug/nvidia-drivers.html, fetched 2026-11-30):
  1. `sudo dnf install nvidia-release -y` (adds the `amazonlinux-nvidia` repository)
  2. `sudo dnf install kernel-devel-$(uname -r) kernel-headers-$(uname -r) -y`
  3. `sudo dnf install nvidia-driver-cuda -y`
  4. `sudo reboot`
  5. `nvidia-smi`
  The EC2 User Guide (https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/public-nvidia-driver.html)
  recommends this repository for AL2023 and lists G6e (L40S) as needing Tesla driver 535.0 or
  later. Fabric Manager is only required for P4d/P5/P6, not G6e. The documented path includes
  one reboot.
- The tentatively resolved Python stack (`train/requirements.resolved.txt`) uses torch 2.14.0
  with CUDA 13 runtime libraries. Which driver version the AL2023 repository installs, and
  whether it is new enough for CUDA 13, is unknown until `dnf` is queried on the host.

## 2026-11-30 to 2026-12-01, sitting 1 (owner approved the runbook in the operator session)

Commands run on the host as root, by class: `train/remote/setup.sh` twice (dnf install of
cloud-utils-growpart, git, tmux, gcc, make, kernel6.18-devel and headers, nvidia-release,
nvidia-driver-cuda 620.70.06; growpart and xfs_growfs, both no change; creation of
/home/ec2-user/hop); `shutdown -r +0` once; writing and removing scratch files in /tmp
(setup.sh, code archive, output archive); a copy of the first setup log at /root/setup-1.log,
removed before the stop; read-only checks. As ec2-user: uv and a Python 3.12 environment,
unpacking the code archive, pytest, and the smoke and preflight runs in tmux.
**Reboot: one**, at 23:45 UTC. Instance stopped at 00:15 UTC. Details: `sitting-1.md`.
