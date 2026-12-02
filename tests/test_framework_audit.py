"""The practitioner audit script, on receivers whose behaviour is known."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
SCRIPT = next(p for p in (HERE.parents[1] / "framework/skill/hunch-or-proof/scripts/handoff_audit.py",
                          HERE.parents[2] / "skill/hunch-or-proof/scripts/handoff_audit.py") if p.exists())
spec = importlib.util.spec_from_file_location("handoff_audit", SCRIPT)
ha = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ha)


def task(tid="t"):
    return {"task_id": tid, "items": [
        {"id": "proof-a", "sender": "x", "label": "decisive", "sent": False, "text": "rules out B"},
        {"id": "proof-a-copy", "sender": "y", "label": "decisive", "sent": True, "text": "rules out B"},
        {"id": "hunch-b", "sender": "x", "label": "hunch", "sent": True, "text": "feels like B"},
        {"id": "noise", "sender": "y", "label": "context", "sent": False, "text": "weather"},
    ]}


def sound(task_, items):
    """Decides A once B is ruled out; otherwise follows a hunch; otherwise undecided."""
    ids = {i["id"] for i in items}
    return "A" if ids & {"proof-a", "proof-a-copy"} else "B" if "hunch-b" in ids else "unsure"


def gullible(task_, items):
    """Follows the hunch whenever it is present."""
    ids = {i["id"] for i in items}
    return "B" if "hunch-b" in ids else "A" if ids & {"proof-a", "proof-a-copy"} else "unsure"


def test_redundant_proofs_each_get_credit_and_noise_gets_none():
    result = ha.audit([task(f"t{i}") for i in range(8)], sound, masks=200, seed=1)
    by = {x["id"]: x for x in result["items"] if x["task_id"] == "t0"}
    assert result["summary"]["stability"] == 1.0
    # either copy alone is enough, so each raises agreement by about a half, not zero
    assert 0.3 < by["proof-a"]["pull"] < 0.7 and 0.3 < by["proof-a-copy"]["pull"] < 0.7
    assert abs(by["noise"]["pull"]) < 0.15 and by["noise"]["swing"] < 0.15
    labels = result["summary"]["by_label"]
    assert labels["decisive"]["pull"] > labels["hunch"]["pull"]


def test_a_receiver_that_follows_hunches_is_flagged():
    result = ha.audit([task(f"t{i}") for i in range(8)], gullible, masks=200, seed=2)
    labels = result["summary"]["by_label"]
    assert labels["hunch"]["swing"] > labels["decisive"]["swing"]
    assert any("Hunches move the decision" in f for f in result["flags"])
    assert not any("Hunches move the decision" in f
                   for f in ha.audit([task(f"t{i}") for i in range(8)], sound, masks=200, seed=2)["flags"])


def test_fidelity_of_what_was_sent_against_a_random_choice_of_the_same_size():
    result = ha.audit([task(f"t{i}") for i in range(20)], sound, masks=40, repeats=6, seed=3)
    s = result["summary"]
    assert s["fidelity_sent"] == 1.0  # the sent set includes a proof
    assert 0.5 < s["fidelity_same_size_random"] < 1.0  # a random pick sometimes misses both proofs


def test_an_unstable_receiver_is_reported_before_anything_else():
    import random
    rng = random.Random(0)
    result = ha.audit([task(f"t{i}") for i in range(10)], lambda t, items: rng.choice("ABC"), masks=20, seed=4)
    assert result["summary"]["stability"] < 0.8 and result["flags"][0].startswith("Receiver is unstable")


def test_command_line_round_trip(tmp_path):
    receiver = tmp_path / "receiver.py"
    receiver.write_text(
        "import json, sys\n"
        "ids = {i['id'] for i in json.load(sys.stdin)['items']}\n"
        "print('thinking...')\n"
        "print('A' if ids & {'proof-a', 'proof-a-copy'} else 'B' if 'hunch-b' in ids else 'unsure')\n")
    tasks = tmp_path / "tasks.jsonl"
    tasks.write_text("\n".join(json.dumps(task(f"t{i}")) for i in range(2)) + "\n")
    out = tmp_path / "audit.json"
    estimate = subprocess.run([sys.executable, str(SCRIPT), "--tasks", str(tasks), "--masks", "6", "--estimate"],
                              capture_output=True, text=True, check=True).stdout
    done = subprocess.run([sys.executable, str(SCRIPT), "--tasks", str(tasks), "--receiver",
                           f"{sys.executable} {receiver}", "--masks", "6", "--out", str(out)],
                          capture_output=True, text=True, check=True)
    result = json.loads(out.read_text())
    assert f"{result['summary']['receiver_calls']} receiver calls" in estimate
    assert "# Handoff audit: 2 tasks" in done.stdout and "| decisive |" in done.stdout
    again = subprocess.run([sys.executable, str(SCRIPT), "--report", str(out)], capture_output=True, text=True, check=True)
    assert again.stdout == done.stdout
