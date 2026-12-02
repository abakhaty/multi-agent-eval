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


def test_random_subsets_do_not_change_when_what_was_sent_changes():
    a = task("t")
    b = {**a, "items": [{**i, "sent": not i["sent"]} for i in a["items"]]}
    random_calls = lambda t: [c for c in ha.plan(t, 24, 3, seed=5) if c[0] == "random"]
    assert random_calls(a) == random_calls(b)
    assert random_calls(a) != [c for c in ha.plan(a, 24, 3, seed=6) if c[0] == "random"]


def test_a_run_that_dies_resumes_from_its_journal(tmp_path):
    journal, calls = str(tmp_path / "j.jsonl"), []

    def flaky(task_, items):
        calls.append(1)
        if len(calls) == 20:
            raise RuntimeError("receiver crashed")
        return sound(task_, items)

    tasks = [task(f"t{i}") for i in range(3)]
    try:
        ha.audit(tasks, flaky, masks=10, seed=1, journal=journal)
        raise AssertionError("expected the crash")
    except RuntimeError:
        pass
    saved = len(open(journal).read().splitlines())
    assert saved == 19
    calls.clear()
    result = ha.audit(tasks, sound if False else (lambda t, i: (calls.append(1), sound(t, i))[1]), masks=10, seed=1, journal=journal)
    assert len(calls) == result["summary"]["receiver_calls"] - saved  # only the missing calls were made
    assert result == ha.audit(tasks, sound, masks=10, seed=1)  # and the result is the same as an unbroken run
    assert len(result["calls"]) == result["summary"]["receiver_calls"]


def test_known_outcomes_are_reported_but_never_shown_to_the_receiver(tmp_path):
    seen = []
    tasks = [{**task(f"t{i}"), "known_decision": "A" if i < 4 else "B"} for i in range(8)]
    receiver = tmp_path / "receiver.py"
    receiver.write_text("import json, sys\np = json.load(sys.stdin)\nassert 'known_decision' not in p['task']\n"
                        "ids = {i['id'] for i in p['items']}\nprint('A' if ids & {'proof-a', 'proof-a-copy'} else 'B')\n")
    result = ha.audit(tasks, ha.command_receiver(f"{sys.executable} {receiver}"), masks=4, seed=0)
    known = result["summary"]["known_outcomes"]
    assert known["tasks"] == 8 and known["full"] == 0.5
    assert any("right only 50%" in f for f in result["flags"])


def test_missing_decisions_are_counted_and_flagged():
    result = ha.audit([task(f"t{i}") for i in range(4)], lambda t, items: "no decision" if len(items) < 2 else "A", masks=20, seed=0)
    assert result["summary"]["undecided"] > 0.05 and result["flags"][0].startswith("The receiver gave no usable decision")


def test_rule_sender_marks_decisive_first_and_never_a_hunch(tmp_path):
    spec2 = importlib.util.spec_from_file_location("rule_sender", SCRIPT.parent / "rule_sender.py")
    rs = importlib.util.module_from_spec(spec2)
    spec2.loader.exec_module(rs)
    out = rs.apply_rule(task(), per_sender=1)
    sent = {i["id"] for i in out["items"] if i["sent"]}
    assert sent == {"proof-a", "proof-a-copy"}  # one per sender; the hunch and the context item are never chosen
