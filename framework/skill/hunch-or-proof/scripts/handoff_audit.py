#!/usr/bin/env python3
"""Handoff audit: which passed-on items actually move the receiving agent's decision?

Works on any multi-agent system where one agent (the receiver) decides from items that
other agents hand it. Needs no ground truth. It replays the receiver on random subsets
of the items and compares each decision with the one it makes when given everything.

    python handoff_audit.py --tasks tasks.jsonl --receiver "python my_receiver.py" --out audit.json
    python handoff_audit.py --report audit.json

tasks.jsonl, one task per line:
    {"task_id": "t1", "context": "...anything your receiver needs...",
     "items": [{"id": "a1", "sender": "researcher", "label": "decisive", "sent": true, "text": "..."}]}
  label  optional: decisive | conditional | hunch | context (see the handoff contract)
  sent   optional: true for items the sender actually passed on in production
  known_decision  optional, per task: the right decision where you happen to know it.
                  Reported separately as a check on the audit; never used to score items.

The receiver command gets one JSON object on stdin, {"task": {...}, "items": [...]},
and must print its decision as the last non-empty line of stdout. A decision is a short
label: a chosen option, an approve/reject, a category. Free text will not compare.

Standard library only. From Python: `audit(tasks, decide)` where `decide(task, items)`
returns the decision.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

LABELS = ("decisive", "conditional", "hunch", "context")


def _norm(decision) -> str:
    return " ".join(str(decision).strip().lower().split())


def _share(decisions: list[str], value: str) -> float | None:
    return sum(d == value for d in decisions) / len(decisions) if decisions else None


def _swing(a: list[str], b: list[str]) -> float | None:
    """Total variation distance between two sets of decisions: 0 same mix, 1 disjoint."""
    if not a or not b:
        return None
    ca, cb = Counter(a), Counter(b)
    return 0.5 * sum(abs(ca[k] / len(a) - cb[k] / len(b)) for k in set(ca) | set(cb))


def plan(task: dict, masks: int, repeats: int, seed: int) -> list[tuple[str, tuple[int, ...]]]:
    """The receiver calls for one task: (kind, indices of the items included). The
    random subsets depend only on the seed and the task id, so they stay the same when
    `sent` changes and two audits of the same tasks can be compared."""
    n = len(task["items"])
    everything = tuple(range(n))
    rng = random.Random(f"{seed}:{task['task_id']}:subsets")
    calls = [("full", everything)] * repeats
    # Random subsets, each item in or out by a fair coin. Not leave-one-out: removing one
    # of two redundant items changes nothing, so leave-one-out scores both as worthless.
    calls += [("random", tuple(i for i in everything if rng.random() < 0.5)) for _ in range(masks)]
    sent = tuple(i for i, item in enumerate(task["items"]) if item.get("sent"))
    if sent and len(sent) < n:
        calls += [("sent", sent)] * repeats
        by_sender = defaultdict(list)
        for i, item in enumerate(task["items"]):
            by_sender[item.get("sender", "")].append(i)
        quota = Counter(task["items"][i].get("sender", "") for i in sent)
        rng = random.Random(f"{seed}:{task['task_id']}:same-size")
        for _ in range(max(repeats, 6)):  # same number of items per sender, chosen at random
            pick = [i for sender, k in quota.items() for i in rng.sample(by_sender[sender], k)]
            calls.append(("same_size_random", tuple(sorted(pick))))
    return calls


UNDECIDED = ("no decision", "")


def audit(tasks: list[dict], decide, masks: int = 24, repeats: int = 3, seed: int = 0, workers: int = 1,
          journal: str | None = None) -> dict:
    """`journal`, if given, is a JSONL file that every finished receiver call is
    appended to. A rerun with the same file skips the calls already in it, so a run that
    dies part way loses nothing."""
    jobs = [(t, kind, subset) for t in tasks for kind, subset in plan(t, masks, repeats, seed)]
    occurrence: Counter = Counter()
    keys = []
    for task, kind, subset in jobs:  # repeats of the same call are told apart by a counter
        base = (task["task_id"], kind, subset)
        keys.append(json.dumps([*base[:2], list(subset), occurrence[base]]))
        occurrence[base] += 1
    done: dict[str, str] = {}
    if journal:
        try:
            for line in open(journal):
                row = json.loads(line)
                done[row["key"]] = row["decision"]
        except FileNotFoundError:
            pass
    log = open(journal, "a") if journal else None
    lock = __import__("threading").Lock()

    def run(indexed):
        key, (task, _, subset) = indexed
        if key in done:
            return done[key]
        decision = _norm(decide(task, [task["items"][i] for i in subset]))
        if log:
            with lock:
                log.write(json.dumps({"key": key, "decision": decision}) + "\n")
                log.flush()
        return decision

    if workers > 1:
        with ThreadPoolExecutor(workers) as pool:
            decisions = list(pool.map(run, zip(keys, jobs)))
    else:
        decisions = [run(x) for x in zip(keys, jobs)]
    if log:
        log.close()

    per_task: dict = defaultdict(lambda: defaultdict(list))
    for (task, kind, subset), decision in zip(jobs, decisions):
        per_task[task["task_id"]][kind].append((set(subset), decision))

    items, task_rows = [], []
    for task in tasks:
        got = per_task[task["task_id"]]
        full = [d for _, d in got["full"]]
        reference = Counter(full).most_common(1)[0][0]
        row = {"task_id": task["task_id"], "reference_decision": reference,
               "stability": _share(full, reference), "calls": sum(len(v) for v in got.values())}
        if got["sent"]:
            row["fidelity_sent"] = _share([d for _, d in got["sent"]], reference)
            row["fidelity_same_size_random"] = _share([d for _, d in got["same_size_random"]], reference)
        if task.get("known_decision") is not None:
            known = _norm(task["known_decision"])
            row["known"] = {"full": _share(full, known), "sent": _share([d for _, d in got["sent"]], known),
                            "same_size_random": _share([d for _, d in got["same_size_random"]], known)}
        task_rows.append(row)
        for i, item in enumerate(task["items"]):
            with_it = [d for s, d in got["random"] if i in s]
            without = [d for s, d in got["random"] if i not in s]
            a, b = _share(with_it, reference), _share(without, reference)
            items.append({
                "task_id": task["task_id"], "id": item.get("id", str(i)), "sender": item.get("sender"),
                "label": item.get("label"), "sent": bool(item.get("sent")),
                "pull": None if a is None or b is None else a - b,  # toward the full-information decision
                "swing": _swing(with_it, without),  # how much it changes the decision at all
                "n_with": len(with_it), "n_without": len(without),
            })

    def mean(values):
        values = [v for v in values if v is not None]
        return sum(values) / len(values) if values else None

    def group(key):
        out = {}
        for name in sorted({str(x[key]) for x in items if x[key] is not None}):
            rows = [x for x in items if str(x[key]) == name]
            out[name] = {"items": len(rows), "pull": mean(x["pull"] for x in rows), "swing": mean(x["swing"] for x in rows),
                         "sent_rate": mean(float(x["sent"]) for x in rows) if any(x["sent"] for x in items) else None}
        return out

    known_rows = [r["known"] for r in task_rows if "known" in r]
    summary = {
        "tasks": len(tasks), "receiver_calls": len(jobs),
        "undecided": sum(d in UNDECIDED for d in decisions) / max(1, len(decisions)),
        "known_outcomes": {"tasks": len(known_rows), **{k: mean(r[k] for r in known_rows) for k in ("full", "sent", "same_size_random")}}
        if known_rows else None,
        "stability": mean(r["stability"] for r in task_rows),
        "fidelity_sent": mean(r.get("fidelity_sent") for r in task_rows),
        "fidelity_same_size_random": mean(r.get("fidelity_same_size_random") for r in task_rows),
        "by_label": group("label"), "by_sender": group("sender"),
    }
    calls = [{"task_id": t["task_id"], "kind": kind, "items": [t["items"][i].get("id", str(i)) for i in subset], "decision": d}
             for (t, kind, subset), d in zip(jobs, decisions)]
    return {"settings": {"masks": masks, "repeats": repeats, "seed": seed}, "summary": summary,
            "flags": flags(summary, items), "tasks": task_rows, "items": items, "calls": calls}


def flags(summary: dict, items: list[dict]) -> list[str]:
    out = []
    if summary.get("undecided", 0) > 0.05:
        out.append(f"The receiver gave no usable decision in {summary['undecided']:.0%} of calls. Check its output "
                   "format and length limit before reading anything else.")
    known = summary.get("known_outcomes")
    if known and known["full"] is not None and known["full"] < 0.7:
        out.append(f"On the {known['tasks']} tasks with a known outcome, the receiver is right only {known['full']:.0%} of "
                   "the time even with everything. Agreement with its full-information decision is then a poor "
                   "stand-in for being right; fix the receiver or the evidence first.")
    stability = summary["stability"]
    if stability is not None and stability < 0.8:
        out.append(f"Receiver is unstable: given everything, it repeats its own decision {stability:.0%} of the time. "
                   "Fix that first; item scores below are mostly noise.")
    labels = summary["by_label"]
    hunch, decisive = labels.get("hunch"), labels.get("decisive")
    if hunch and decisive and hunch["swing"] is not None and decisive["swing"] is not None and hunch["swing"] >= decisive["swing"]:
        out.append(f"Hunches move the decision as much as decisive items (swing {hunch['swing']:.2f} against "
                   f"{decisive['swing']:.2f}). The receiver is not discounting unverified content.")
    if hunch and hunch["pull"] is not None and hunch["pull"] < -0.02:
        out.append(f"Hunches pull the decision away from the full-information one (pull {hunch['pull']:+.2f}).")
    if hunch and decisive and hunch.get("sent_rate") is not None and decisive.get("sent_rate") is not None \
            and hunch["sent_rate"] >= decisive["sent_rate"]:
        out.append(f"Senders pass on hunches at least as often as decisive items ({hunch['sent_rate']:.0%} against "
                   f"{decisive['sent_rate']:.0%}). Give them the selection rule.")
    sent, rand = summary["fidelity_sent"], summary["fidelity_same_size_random"]
    if sent is not None and rand is not None and sent - rand < 0.05:
        out.append(f"What senders chose preserves the full-information decision {sent:.0%} of the time; a random "
                   f"choice of the same size manages {rand:.0%}. The selection is adding little.")
    quiet = [x for x in items if x["swing"] is not None]
    if quiet and sum(x["swing"] < 0.05 for x in quiet) / len(quiet) > 0.8:
        out.append("Over 80% of items leave the decision unchanged whether present or not. Either the receiver "
                   "ignores its inputs or the decision is settled before the handoff.")
    return out


def render(result: dict) -> str:
    s, pct = result["summary"], lambda x: "n/a" if x is None else f"{x:.0%}"
    num = lambda x: "n/a" if x is None else f"{x:+.2f}"
    lines = [f"# Handoff audit: {s['tasks']} tasks, {s['receiver_calls']} receiver calls", "",
             f"- Receiver repeats its own full-information decision: {pct(s['stability'])}"]
    if s.get("known_outcomes"):
        k = s["known_outcomes"]
        lines.append(f"- On {k['tasks']} tasks with a known outcome, right with everything: {pct(k['full'])}; "
                     f"with what was sent: {pct(k['sent'])}; with a random pick: {pct(k['same_size_random'])}")
    if s["fidelity_sent"] is not None:
        lines += [f"- Decision from what was actually sent matches the full-information decision: {pct(s['fidelity_sent'])}",
                  f"- Same number of items chosen at random: {pct(s['fidelity_same_size_random'])}"]
    for title, key in (("By label", "by_label"), ("By sender", "by_sender")):
        if s[key]:
            lines += ["", f"## {title}", "", "| | Items | Pull | Swing | Sent |", "|---|---|---|---|---|"]
            lines += [f"| {name} | {g['items']} | {num(g['pull'])} | {'n/a' if g['swing'] is None else format(g['swing'], '.2f')} | {pct(g['sent_rate'])} |"
                      for name, g in s[key].items()]
    lines += ["", "Pull: how much including the item raises agreement with the full-information decision "
              "(negative: it pulls away). Swing: how much the decision changes at all, 0 to 1.", "", "## Flags", ""]
    lines += [f"- {f}" for f in result["flags"]] or ["- None raised."]
    return "\n".join(lines)


def command_receiver(command: str, timeout: int = 300, retries: int = 2):
    def decide(task: dict, items: list[dict]) -> str:
        # the receiver never sees the known outcome
        payload = json.dumps({"task": {k: v for k, v in task.items() if k not in ("items", "known_decision")}, "items": items})
        problem = ""
        for _ in range(retries + 1):
            try:
                done = subprocess.run(command, shell=True, input=payload, capture_output=True, text=True, timeout=timeout)
            except subprocess.TimeoutExpired:
                problem = f"timed out after {timeout} seconds"
                continue
            lines = [line for line in done.stdout.splitlines() if line.strip()]
            if done.returncode == 0 and lines:
                return lines[-1]
            problem = done.stderr.strip()[-600:] or "printed no decision"  # the end of a traceback is the useful part
        raise RuntimeError(f"receiver failed {retries + 1} times on task {task['task_id']}: {problem}")
    return decide


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tasks", help="JSONL file of tasks")
    parser.add_argument("--receiver", help="command that reads a task on stdin and prints the decision")
    parser.add_argument("--masks", type=int, default=24, help="random subsets per task")
    parser.add_argument("--repeats", type=int, default=3, help="repeats of the full and as-sent runs")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", default="audit.json")
    parser.add_argument("--retries", type=int, default=2, help="retries of a failed receiver call")
    parser.add_argument("--report", help="print the summary of an earlier audit.json and exit")
    parser.add_argument("--estimate", action="store_true", help="print the number of receiver calls and exit")
    args = parser.parse_args()
    if args.report:
        print(render(json.load(open(args.report))))
        return
    tasks = [json.loads(line) for line in open(args.tasks) if line.strip()]
    if args.estimate:
        print(sum(len(plan(t, args.masks, args.repeats, args.seed)) for t in tasks), "receiver calls")
        return
    # Finished calls are kept beside the output, so a rerun after a failure continues.
    result = audit(tasks, command_receiver(args.receiver, retries=args.retries), args.masks, args.repeats, args.seed,
                   args.workers, journal=args.out + ".calls.jsonl")
    json.dump(result, open(args.out, "w"), indent=2)
    print(render(result))


if __name__ == "__main__":
    main()
