"""Main run: generate fresh tasks, run every condition, write the analysis report.

    python -m teamshare.main --standard 120 --audit 50 --out runs/main --budget 45
    python -m teamshare.main --standard 120 --audit 50 --dry-run

Resumable: rerun the same command. Tasks and calls already on disk are not repeated.
Audit tasks run every sharing pattern; standard tasks run a random sample of patterns.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
from pathlib import Path

from .analysis import report
from .llm import BudgetExceeded, Caller
from .runner import RunConfig, planned_calls, run_task
from .structure import FAMILIES, N_CAUSES, sample_structure
from .surface import generate_task
from .task import Task

KEEP_PROMPTS = ("generator", "reader", "sender")


def plan(standard: int, audit: int) -> list[tuple[str, str, int]]:
    """(task name, family, position of the true cause) for every task. Families and
    positions both cycle within each kind, so both are balanced."""
    rows = []
    for kind, count in (("audit", audit), ("std", standard)):
        for index in range(count):
            rows.append((f"{kind}-{index:03d}", FAMILIES[index % len(FAMILIES)], index % N_CAUSES))
    return rows


async def main_async(args, client=None) -> None:
    out = Path(args.out)
    std_cfg = RunConfig(model=args.model, effort=args.effort, k=args.k, seed=args.seed)
    audit_cfg = RunConfig(
        model=args.model, effort=args.effort, k=args.k, seed=args.seed, exhaustive=True
    )
    rows = plan(args.standard, args.audit)
    if args.dry_run:
        calls = args.standard * planned_calls(std_cfg) + args.audit * planned_calls(audit_cfg)
        print(f"{args.standard} standard tasks x {planned_calls(std_cfg)} calls")
        print(f"{args.audit} audit tasks x {planned_calls(audit_cfg)} calls")
        print(f"{calls} study calls, plus generation and probes for {len(rows)} tasks")
        return

    caller = Caller(
        out / "calls.jsonl",
        budget_usd=args.budget,
        concurrency=args.concurrency,
        keep_prompts_for=KEEP_PROMPTS,
        client=client,
    )
    tasks_path, rejected_path = out / "tasks.jsonl", out / "rejected.jsonl"
    tasks: dict[str, Task] = {}
    if tasks_path.exists():
        for line in tasks_path.read_text().splitlines():
            task = Task.from_dict(json.loads(line))
            tasks[task.task_id.rsplit(".", 1)[0]] = task
    given_up = set()
    if rejected_path.exists():
        for line in rejected_path.read_text().splitlines():
            entry = json.loads(line)
            if entry.get("gave_up"):
                given_up.add(entry["name"])

    async def build(name: str, family: str, position: int) -> None:
        rng = random.Random(f"{args.seed}:main:{name}")
        structure = sample_structure(family, rng, c_true=position)
        task, history = await generate_task(caller, structure, name, rng, args.model, args.effort)
        with rejected_path.open("a") as handle:
            for item in history:
                handle.write(json.dumps({"name": name, "family": family, **item}) + "\n")
            if task is None:
                handle.write(json.dumps({"name": name, "family": family, "gave_up": True}) + "\n")
        if task is not None:
            tasks[name] = task
            with tasks_path.open("a") as handle:
                handle.write(json.dumps(task.to_dict()) + "\n")

    try:
        todo = [row for row in rows if row[0] not in tasks and row[0] not in given_up]
        await asyncio.gather(*(build(*row) for row in todo))
        print(f"tasks with valid text: {len(tasks)} of {len(rows)}")
        jobs = [
            run_task(caller, task, audit_cfg if name.startswith("audit") else std_cfg)
            for name, task in tasks.items()
        ]
        results = await asyncio.gather(*jobs)
        failed = [name for name, ok in zip(tasks, results) if not ok]
        if failed:
            print(f"reader extraction failed for: {failed}")
    except BudgetExceeded as stop:
        print(f"stopped at the spending limit: {stop}")
        return

    print(f"spent ${caller.spent_usd:.2f}")
    result = report(out, args.k, repeats=args.audit_repeats)
    (out / "report.json").write_text(json.dumps(result, indent=2))
    print(f"wrote {out / 'report.json'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--standard", type=int, default=120)
    parser.add_argument("--audit", type=int, default=50)
    parser.add_argument("--out", default="runs/main")
    parser.add_argument("--budget", type=float, default=45.0, help="hard stop, US dollars")
    parser.add_argument("--model", default="claude-haiku-5-5")
    parser.add_argument("--effort", default=None)
    parser.add_argument("--k", type=int, default=2)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--audit-repeats", type=int, default=200)
    parser.add_argument("--dry-run", action="store_true")
    asyncio.run(main_async(parser.parse_args()))


if __name__ == "__main__":
    main()
