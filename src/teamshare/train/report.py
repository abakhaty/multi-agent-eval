"""Paired comparisons between conditions of a finished run, from its episode records.

    python -m teamshare.train.report runs/train/pilot-team-s0

Every condition is scored on the same held-out cases, so differences are taken case by
case. "Pooled" averages a case's familiar and redistributed versions before resampling,
so the case stays the unit. Intervals are 95% bootstrap intervals over cases. Nothing
here corrects for looking at several comparisons.
"""

from __future__ import annotations

import json
import random
import sys
from collections import defaultdict
from pathlib import Path

PAIRS = [
    ("team_trained_adapter", "team_base_model"),
    ("team_trained_adapter", "team_base_model_with_guidance"),
    ("team_base_model_with_guidance", "team_base_model"),
    ("team_trained_adapter_with_guidance", "team_base_model_with_guidance"),
    ("team_trained_adapter", "note_rule"),
    ("oracle_reference", "team_trained_adapter"),
]


def bootstrap(values: list[float], draws: int = 10000, seed: int = 1) -> dict:
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(rng.choices(values, k=n)) / n for _ in range(draws))
    return {"n": n, "mean": sum(values) / n, "low": means[int(0.025 * draws)], "high": means[int(0.975 * draws)]}


def load(run_dir) -> dict:
    by: dict = defaultdict(dict)
    for path in sorted(Path(run_dir).glob("episodes-*.jsonl")):
        if "structural" in path.name:
            continue
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if "variant" in row and "steps" in row or row.get("condition") in ("none", "note_rule", "oracle_reference"):
                by[(row["condition"], row["variant"])][row["case_id"]] = row
    return by


def compare(run_dir) -> dict:
    by = load(run_dir)
    variants = sorted({v for _, v in by})
    out: dict = {"run": str(run_dir), "comparisons": {}}
    for a, b in PAIRS:
        if not all((c, v) in by for c in (a, b) for v in variants):
            continue
        entry: dict = {}
        for key, label in (("reward", "accuracy"), ("reference_value", "value_of_posts")):
            for v in variants:
                ids = sorted(set(by[(a, v)]) & set(by[(b, v)]))
                entry[f"{label}/{v}"] = bootstrap([by[(a, v)][i][key] - by[(b, v)][i][key] for i in ids])
                closed = [i for i in ids if not by[(a, v)][i]["open"]]
                if key == "reward":
                    entry[f"{label}/{v}/closed"] = bootstrap([by[(a, v)][i][key] - by[(b, v)][i][key] for i in closed])
            ids = sorted(set.intersection(*(set(by[(c, v)]) for c in (a, b) for v in variants)))
            entry[f"{label}/pooled"] = bootstrap(
                [sum(by[(a, v)][i][key] - by[(b, v)][i][key] for v in variants) / len(variants) for i in ids])
        out["comparisons"][f"{a} minus {b}"] = entry
    # does the trained adapter lose more than the base model when evidence is redistributed?
    if all((c, v) in by for c in ("team_trained_adapter", "team_base_model") for v in ("familiar", "redistributed")):
        ids = sorted(set(by[("team_trained_adapter", "familiar")]) & set(by[("team_trained_adapter", "redistributed")]))
        drop = lambda c: [by[(c, "familiar")][i]["reward"] - by[(c, "redistributed")][i]["reward"] for i in ids]
        out["drop_under_redistribution"] = {
            "trained": bootstrap(drop("team_trained_adapter")), "base": bootstrap(drop("team_base_model")),
            "trained_minus_base": bootstrap([t - b for t, b in zip(drop("team_trained_adapter"), drop("team_base_model"))]),
        }
    return out


if __name__ == "__main__":
    result = compare(sys.argv[1])
    Path(sys.argv[1], "comparisons.json").write_text(json.dumps(result, indent=2))
    for name, entry in result["comparisons"].items():
        p = entry["accuracy/pooled"]
        print(f"{name}: {100 * p['mean']:+.1f} points ({100 * p['low']:+.1f} to {100 * p['high']:+.1f}), n={p['n']}")
    if "drop_under_redistribution" in result:
        d = result["drop_under_redistribution"]["trained_minus_base"]
        print(f"extra drop under redistribution, trained minus base: {100 * d['mean']:+.1f} ({100 * d['low']:+.1f} to {100 * d['high']:+.1f})")
