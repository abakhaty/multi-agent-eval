"""Pilot gates (protocol section 11). Deliberately limited to the registered gates and
cost: the pilot is for tuning, so it does not compute any hypothesis quantity.
"""

from __future__ import annotations

import random
from collections import defaultdict

from .structure import N_CAUSES
from .task import Task, cause_id


def correct(record: dict, task: Task) -> float:
    """Invalid or refused outputs count as incorrect."""
    if not record["valid"]:
        return 0.0
    return float(record["parsed"]["cause"] == cause_id(task.structure.c_true))


def by_task(records, tasks: dict[str, Task], condition: str) -> dict[str, float]:
    """Mean accuracy per task for one condition."""
    scores = defaultdict(list)
    for r in records:
        key = r["key"]
        if key.get("condition") == condition and key["task"] in tasks:
            scores[key["task"]].append(correct(r, tasks[key["task"]]))
    return {t: sum(v) / len(v) for t, v in scores.items()}


def cluster_interval(per_task: list[float], draws: int = 10000, seed: int = 0):
    """Mean and 95% interval, resampling whole tasks."""
    if not per_task:
        return float("nan"), float("nan"), float("nan")
    rng = random.Random(seed)
    n = len(per_task)
    means = sorted(sum(rng.choices(per_task, k=n)) / n for _ in range(draws))
    return sum(per_task) / n, means[int(0.025 * draws)], means[int(0.975 * draws) - 1]


def leak_test(records, tasks: dict[str, Task], draws: int = 20000, seed: int = 0):
    """Does the Lead with no findings pick the true cause more often than its own
    habits explain? Shuffle which task has which true cause and see how often the
    shuffled accuracy reaches the observed one. A position default or a favourite kind
    of cause cannot produce a small p-value; text that gives the answer away can."""
    picks = defaultdict(list)
    for r in records:
        if r["key"].get("condition") == "none" and r["key"]["task"] in tasks and r["valid"]:
            picks[r["key"]["task"]].append(r["parsed"]["cause"])
    ids = sorted(picks)
    if not ids:
        return float("nan")
    truth = [cause_id(tasks[t].structure.c_true) for t in ids]

    def accuracy(labels):
        return sum(picks[t].count(c) / len(picks[t]) for t, c in zip(ids, labels)) / len(ids)

    observed, rng, reached = accuracy(truth), random.Random(seed), 0
    for _ in range(draws):
        shuffled = truth[:]
        rng.shuffle(shuffled)
        reached += accuracy(shuffled) >= observed - 1e-12
    return reached / draws


def evaluate(records: list[dict], tasks: dict[str, Task]) -> dict:
    acc = {
        name: by_task(records, tasks, name)
        for name in ("none", "full", "oracle", "solo_all", "solo_half_A", "solo_half_B")
    }
    half = {
        t: (acc["solo_half_A"][t] + acc["solo_half_B"][t]) / 2
        for t in acc["solo_half_A"]
        if t in acc["solo_half_B"]
    }

    def mean(d):
        return sum(d.values()) / len(d) if d else float("nan")

    def paired(a, b):
        return cluster_interval([a[t] - b[t] for t in a if t in b])

    study = [r for r in records if r["key"]["role"] in ("lead", "solo", "sender", "reader")]
    invalid = sum(not r["valid"] for r in study) / len(study) if study else float("nan")
    signal, room = paired(acc["full"], half), paired(acc["oracle"], acc["none"])
    leak_p = leak_test(records, tasks)
    gates = {
        "leak": {
            "value": mean(acc["none"]),
            "chance": 1 / N_CAUSES,
            "p_value": leak_p,
            "passed": leak_p >= 0.05,
            "rule": "Lead with no findings does not find the true cause more often than "
            "its own habits explain (label-shuffle test, p at least 0.05)",
        },
        "signal": {
            "value": signal[0],
            "interval": signal[1:],
            "passed": signal[0] >= 0.20,
            "rule": "Full sharing beats one agent with half by at least 20 points",
        },
        "headroom": {
            "value": mean(acc["solo_all"]),
            "passed": 0.70 <= mean(acc["solo_all"]) <= 0.95,
            "rule": "One agent with everything scores between 70% and 95%",
        },
        "room_to_fail": {
            "value": room[0],
            "interval": room[1:],
            "passed": room[0] >= 0.20,
            "rule": "Oracle sharing beats no sharing by at least 20 points",
        },
        "harness": {
            "value": invalid,
            "passed": invalid < 0.02,
            "rule": "Unparseable or refused outputs under 2%",
        },
    }
    tokens = defaultdict(lambda: [0, 0, 0, 0.0])
    for r in records:
        t = tokens[r["key"]["role"]]
        t[0] += 1
        t[1] += r["input_tokens"]
        t[2] += r["output_tokens"]
        t[3] += r["cost_usd"]
    return {
        "tasks": len(tasks),
        "tasks_with_results": len(acc["full"]),
        "accuracy_by_family": {
            family: {
                name: mean({t: v for t, v in d.items() if tasks[t].structure.family == family})
                for name, d in acc.items()
            }
            for family in sorted({t.structure.family for t in tasks.values()})
        },
        "accuracy": {name: mean(d) for name, d in acc.items()},
        "gates": gates,
        "usage_by_role": {
            role: {"calls": c, "input_tokens": i, "output_tokens": o, "cost_usd": round(usd, 4)}
            for role, (c, i, o, usd) in tokens.items()
        },
        "total_cost_usd": round(sum(r["cost_usd"] for r in records), 4),
    }
