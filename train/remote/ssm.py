"""Run shell commands on the training host through AWS Systems Manager Run Command.

SSH is not reachable from cloud sessions; SSM over HTTPS is the only channel.
Credentials come from the environment (AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY,
AWS_DEFAULT_REGION) and are never printed or stored by this module.

    from ssm import run, run_full
    r = run("nvidia-smi -L", user="ubuntu", timeout=60)
    print(r.status, r.stdout, r.stderr)

CLI:  python train/remote/ssm.py [--user ubuntu] [--timeout 120] [--full] 'command'

SSM runs as root. With user=..., the command runs as `sudo -u <user> -H bash`.
SSM returns at most 24,000 characters of stdout per invocation; `run` reports
`truncated=True` when that limit was hit, and `run_full` works around it by writing
the output to a file under /tmp on the host and fetching it in slices.
"""
from __future__ import annotations

import argparse
import base64
import os
import sys
import time
import uuid
from dataclasses import dataclass

import boto3

INSTANCE_ID = os.environ.get("TRAIN_INSTANCE_ID", "i-0e47315d45ab715d6")
REGION = os.environ.get("AWS_DEFAULT_REGION", "us-east-2")
SSM_LIMIT = 24000
_DONE = {"Success", "Failed", "Cancelled", "TimedOut", "DeliveryTimedOut", "ExecutionTimedOut"}
_client = None


@dataclass
class Result:
    status: str
    exit_code: int
    stdout: str
    stderr: str
    seconds: float
    command_id: str
    truncated: bool = False

    @property
    def ok(self) -> bool:
        return self.status == "Success"


def client():
    global _client
    if _client is None:
        _client = boto3.client("ssm", region_name=REGION)
    return _client


def _wrap(cmd: str, user: str | None) -> str:
    """Base64 the command so quoting survives, and optionally drop to a login user."""
    b64 = base64.b64encode(cmd.encode()).decode()
    shell = f"sudo -u {user} -H bash" if user else "bash"
    return f"echo {b64} | base64 -d | {shell}"


def run(cmd: str, user: str | None = None, timeout: int = 120, poll: float = 1.0) -> Result:
    """Send one command, wait for it to finish, return status, stdout and stderr."""
    t0 = time.time()
    sent = client().send_command(
        InstanceIds=[INSTANCE_ID],
        DocumentName="AWS-RunShellScript",
        Parameters={"commands": [_wrap(cmd, user)], "executionTimeout": [str(max(timeout, 30))]},
        TimeoutSeconds=max(30, min(timeout, 2592000)),
    )
    cid = sent["Command"]["CommandId"]
    deadline = t0 + timeout + 60
    inv = {"Status": "Pending"}
    while time.time() < deadline:
        time.sleep(poll)
        try:
            inv = client().get_command_invocation(CommandId=cid, InstanceId=INSTANCE_ID)
        except client().exceptions.InvocationDoesNotExist:
            continue  # not registered yet
        if inv["Status"] in _DONE:
            break
    else:
        inv = dict(inv, Status="PollTimedOut")
    out = inv.get("StandardOutputContent", "")
    return Result(
        status=inv["Status"],
        exit_code=inv.get("ResponseCode", -1),
        stdout=out,
        stderr=inv.get("StandardErrorContent", ""),
        seconds=round(time.time() - t0, 1),
        command_id=cid,
        truncated=len(out) >= SSM_LIMIT or "--output truncated--" in out,
    )


def run_full(cmd: str, user: str | None = None, timeout: int = 120, chunk: int = 15000) -> Result:
    """Like run, but returns the complete stdout however long (stderr merged into it).

    Output goes to /tmp/ssm-<id>.out on the host, is fetched base64-encoded in slices,
    and the file is removed afterwards.
    """
    path = f"/tmp/ssm-{uuid.uuid4().hex[:12]}.out"
    first = run(f"{{ {_wrap(cmd, user)} ; }} > {path} 2>&1; rc=$?; wc -c < {path}; exit $rc", timeout=timeout)
    try:
        size = int(first.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return first
    data = b""
    for off in range(0, size, chunk):
        part = run(f"tail -c +{off + 1} {path} | head -c {chunk} | base64 -w0", timeout=60)
        if not part.ok:
            return Result(part.status, part.exit_code, data.decode(errors="replace"), part.stderr,
                          first.seconds, first.command_id, truncated=True)
        data += base64.b64decode(part.stdout)
    run(f"rm -f {path}", timeout=30)
    return Result(first.status, first.exit_code, data.decode(errors="replace"), first.stderr,
                  first.seconds, first.command_id)


def main() -> int:
    ap = argparse.ArgumentParser(description="Run a command on the training host via SSM.")
    ap.add_argument("command")
    ap.add_argument("--user")
    ap.add_argument("--timeout", type=int, default=120)
    ap.add_argument("--full", action="store_true", help="fetch complete output past the 24k limit")
    a = ap.parse_args()
    r = (run_full if a.full else run)(a.command, user=a.user, timeout=a.timeout)
    sys.stdout.write(r.stdout)
    if r.stderr:
        sys.stderr.write(r.stderr)
    sys.stderr.write(f"\n[ssm] status={r.status} exit={r.exit_code} seconds={r.seconds}"
                     f"{' TRUNCATED' if r.truncated else ''}\n")
    return 0 if r.ok else 1


if __name__ == "__main__":
    sys.exit(main())
