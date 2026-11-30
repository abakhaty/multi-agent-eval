"""Read and write cases as JSON lines."""

from __future__ import annotations

import json
import random
from dataclasses import asdict
from pathlib import Path

from .cases import Case, Item, Limits, generate_case, redistribute


def case_to_dict(case: Case) -> dict:
    data = asdict(case)
    for held in data["holdings"]:
        for item in held:
            item["rules_out"] = sorted(item["rules_out"])
    return data


def case_from_dict(data: dict) -> Case:
    holdings = tuple(
        tuple(
            Item(**{**item, "rules_out": frozenset(item["rules_out"]),
                    "note_rules_out": tuple(item["note_rules_out"])})
            for item in held
        )
        for held in data["holdings"]
    )
    return Case(**{**data, "causes": tuple(data["causes"]), "cause_types": tuple(data["cause_types"]),
                   "holdings": holdings, "limits": Limits(**data["limits"])})


def save_cases(cases, path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as handle:
        for case in cases:
            handle.write(json.dumps(case_to_dict(case)) + "\n")


def load_cases(path) -> list[Case]:
    return [case_from_dict(json.loads(line)) for line in Path(path).read_text().splitlines() if line]


def build_split(split: str, count: int, n_agents: int, seed: int) -> list[Case]:
    """Fresh cases for one split. The seed namespace includes the split and team size,
    so training, validation and test cases can never coincide."""
    return [
        generate_case(random.Random(f"{seed}:{split}:{n_agents}:{i}"), f"{split}-{n_agents}a-{i:05d}",
                      n_agents=n_agents, split=split)
        for i in range(count)
    ]


def paired_redistribution(cases: list[Case], seed: int) -> list[Case]:
    """For each (already annotated) case, the same evidence dealt differently."""
    return [redistribute(c, random.Random(f"{seed}:redistribute:{c.case_id}")) for c in cases]


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Generate cases for one split.")
    parser.add_argument("--split", required=True, choices=["train", "val", "test"])
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--agents", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    save_cases(build_split(args.split, args.count, args.agents, args.seed), args.out)
    print(f"wrote {args.count} {args.split} cases for {args.agents} investigators to {args.out}")


if __name__ == "__main__":
    main()
