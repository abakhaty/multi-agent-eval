"""Pilot: generate a few tasks, run every condition, report the gates.

    python -m teamshare.pilot --tasks 20 --out runs/pilot --budget 5
    python -m teamshare.pilot --tasks 20 --dry-run        # plan only, no model calls

Pilot tasks are discarded afterwards and are never used to test a hypothesis.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
from pathlib import Path

from .gates import evaluate
from .llm import BudgetExceeded, Caller
from .runner import RunConfig, planned_calls, run_task
from .structure import FAMILIES, N_CAUSES, sample_structure
from .surface import generate_task
from .task import Task


async def main_async(args) -> None:
    out = Path(args.out)
    cfg = RunConfig(model=args.model, effort=args.effort, k=args.k, seed=args.seed)
    if args.dry_run:
        per_task = planned_calls(cfg)
        print(f"{args.tasks} tasks x {per_task} study calls = {args.tasks * per_task} calls")
        print("plus about 9 generation and probe calls per attempt, up to 3 attempts per task")
        return

    caller = Caller(out / "calls.jsonl", budget_usd=args.budget, concurrency=args.concurrency)
    tasks_path = out / "tasks.jsonl"
    tasks: dict[str, Task] = {}
    if tasks_path.exists():
        for line in tasks_path.read_text().splitlines():
            task = Task.from_dict(json.loads(line))
            tasks[task.task_id] = task

    rejected = []
    try:
        for index in range(len(tasks), args.tasks):
            # Families and true-cause positions both cycle, so positions are balanced.
            family = FAMILIES[index % len(FAMILIES)]
            rng = random.Random(f"{args.seed}:pilot:{index}")
            structure = sample_structure(family, rng, c_true=index % N_CAUSES)
            task, history = await generate_task(
                caller, structure, f"pilot-{index:03d}", rng, cfg.model, cfg.effort
            )
            rejected += [{"index": index, "family": family, **h} for h in history]
            if task is None:
                print(f"task {index} ({family}): no valid text after 3 attempts")
                continue
            tasks[task.task_id] = task
            with tasks_path.open("a") as handle:
                handle.write(json.dumps(task.to_dict()) + "\n")
        results = await asyncio.gather(*(run_task(caller, t, cfg) for t in tasks.values()))
        failed = [t for t, ok in zip(tasks, results) if not ok]
        if failed:
            print(f"reader extraction failed for: {failed}")
    except BudgetExceeded as stop:
        print(f"stopped at the spending limit: {stop}")

    (out / "rejected.json").write_text(json.dumps(rejected, indent=2))
    report = evaluate(list(caller.records.values()), tasks)
    report["rejected_generation_attempts"] = len(rejected)
    (out / "gates.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tasks", type=int, default=20)
    parser.add_argument("--out", default="runs/pilot")
    parser.add_argument("--budget", type=float, default=5.0, help="hard stop, US dollars")
    parser.add_argument("--model", default="claude-haiku-5-5")
    parser.add_argument("--effort", default=None)
    parser.add_argument("--k", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--dry-run", action="store_true")
    asyncio.run(main_async(parser.parse_args()))


if __name__ == "__main__":
    main()
