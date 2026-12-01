"""Start, stop and resize the one training instance, and nothing else.

    python train/remote/ec2.py status
    python train/remote/ec2.py start      # tries each allowed size in turn; cheapest first
    python train/remote/ec2.py stop
    python train/remote/ec2.py wait running|stopped

Needs boto3 and AWS credentials in the environment. The credentials used for this
project can act on this instance only. Never prints credentials.
"""

from __future__ import annotations

import json
import os
import sys
import time

import boto3
from botocore.exceptions import ClientError

INSTANCE = os.environ.get("TRAIN_INSTANCE_ID", "i-0e47315d45ab715d6")
# The owner's price ceiling (set 2026-11-30): single-GPU L40S sizes up to 4xlarge.
ALLOWED_TYPES = ["g6e.xlarge", "g6e.2xlarge", "g6e.4xlarge"]
NO_CAPACITY = ("InsufficientInstanceCapacity", "Server.InsufficientInstanceCapacity")


def _ec2():
    return boto3.client("ec2")


def status() -> dict:
    inst = _ec2().describe_instances(InstanceIds=[INSTANCE])["Reservations"][0]["Instances"][0]
    return {
        "state": inst["State"]["Name"],
        "type": inst["InstanceType"],
        "zone": inst["Placement"]["AvailabilityZone"],
        "launch_time": str(inst.get("LaunchTime")),
        "state_reason": (inst.get("StateReason") or {}).get("Code"),
    }


def wait(target: str, timeout: int = 600) -> dict:
    deadline = time.time() + timeout
    while True:
        now = status()
        if now["state"] == target or time.time() > deadline:
            return now
        # A start that fails for capacity goes pending and falls back to stopped.
        if target == "running" and now["state"] == "stopped":
            return now
        time.sleep(10)


def start() -> dict:
    """Try to start the instance on each allowed size, cheapest first. Changes the
    instance type only while it is stopped. Returns what happened; never raises on a
    capacity shortage."""
    first = status()
    if first["state"] != "stopped":
        return {"started": False, "reason": f"instance is {first['state']}, not stopped", **first}
    attempts = []
    for kind in ALLOWED_TYPES:
        if status()["type"] != kind:
            _ec2().modify_instance_attribute(InstanceId=INSTANCE, InstanceType={"Value": kind})
        try:
            _ec2().start_instances(InstanceIds=[INSTANCE])
        except ClientError as error:
            code = error.response["Error"]["Code"]
            attempts.append({"type": kind, "result": code})
            if code not in NO_CAPACITY:
                return {"started": False, "reason": code, "attempts": attempts}
            continue
        after = wait("running", timeout=300)
        if after["state"] == "running":
            attempts.append({"type": kind, "result": "running"})
            return {"started": True, "type": kind, "attempts": attempts, **after}
        attempts.append({"type": kind, "result": after.get("state_reason") or after["state"]})
        if after["state"] != "stopped":
            return {"started": False, "reason": f"unexpected state {after['state']}", "attempts": attempts}
    return {"started": False, "reason": "no capacity on any allowed size", "attempts": attempts}


def stop() -> dict:
    _ec2().stop_instances(InstanceIds=[INSTANCE])
    return wait("stopped", timeout=600)


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "status"
    if command == "start" and len(sys.argv) > 2:  # e.g. `start g6e.4xlarge`: try only these sizes
        wanted = [t for t in sys.argv[2:] if t in ALLOWED_TYPES]
        if not wanted:
            raise SystemExit(f"sizes must be among {ALLOWED_TYPES}")
        ALLOWED_TYPES[:] = wanted
    result = {"status": status, "start": start, "stop": stop}.get(command, lambda: wait(sys.argv[2]))()
    print(json.dumps(result, indent=2))
