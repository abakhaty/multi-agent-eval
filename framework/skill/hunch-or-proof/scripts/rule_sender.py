#!/usr/bin/env python3
"""A rule-based sender, as a baseline for handoff_audit.py.

Reads tasks.jsonl and writes a copy in which `sent` is set by rule instead of by your
agents: for each sender, decisive items first, then conditional ones, never a hunch,
up to N items. Run the audit on both files and compare the "sent" lines. If your agents
do not beat this, improve their prompt or use the rule.

    python rule_sender.py --tasks tasks.jsonl --per-sender 2 --out tasks-rule.jsonl

Order within a status follows the optional numeric field `weight` (higher first),
otherwise the order in the file. Items need a `label`.
"""

import argparse
import json
from collections import defaultdict

ORDER = {"decisive": 0, "conditional": 1}


def apply_rule(task: dict, per_sender: int) -> dict:
    by_sender = defaultdict(list)
    for index, item in enumerate(task["items"]):
        by_sender[item.get("sender", "")].append(index)
    chosen = set()
    for indices in by_sender.values():
        eligible = [i for i in indices if task["items"][i].get("label") in ORDER]
        eligible.sort(key=lambda i: (ORDER[task["items"][i]["label"]], -float(task["items"][i].get("weight", 0)), i))
        chosen.update(eligible[:per_sender])
    return {**task, "items": [{**item, "sent": i in chosen} for i, item in enumerate(task["items"])]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tasks", required=True)
    parser.add_argument("--per-sender", type=int, default=2)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    with open(args.out, "w") as out:
        for line in open(args.tasks):
            if line.strip():
                out.write(json.dumps(apply_rule(json.loads(line), args.per_sender)) + "\n")


if __name__ == "__main__":
    main()
