"""Diagnostic for the frozen-model study, requested by review on 2026-11-30.

    python -m teamshare.diagnostic --run runs/main --dry-run        # cost estimate only
    python -m teamshare.diagnostic --run runs/main --out runs/diagnostic --budget 6

In the main study the sender saw its findings as text only: the causes the reader had
said each finding rules out were dropped at the handoff, and were not passed to the
lead either. The rule-based benchmark, by contrast, read each finding's true role and
elimination set from the task plan. This diagnostic asks how much of the gap between
them comes from that difference in information, and how much from instruction.

It reuses the main run's cases and its frozen reader findings, so every comparison is
paired within a case. Two things are varied separately:

  annotations   off: as in the main study.
                on:  the reader's own "rules out" list is shown to the sender beside
                     each finding, and travels with each forwarded finding to the lead.
  instruction   neutral:  the main study's wording.
                explicit: adds a decision rule (decisive findings first; a finding that
                          rules nothing out only if it could matter in combination).

All four cells are run fresh, including the original cell, so the comparison does not
depend on a hosted model being unchanged since the main run.

STATUS: reused-case analysis. Exploratory. Nothing here is a pre-specified test.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
from collections import defaultdict
from pathlib import Path

from . import agents
from .analysis import bootstrap, load
from .gates import correct
from .llm import PRICES, BudgetExceeded, Caller
from .structure import READERS, DISTRACTOR
from .task import Task, cause_id

MODEL = "claude-haiku-5-5"
EXPLICIT = (
    "\n\nHow to choose: a finding that rules causes out is decisive. A finding that only "
    "suggests a cause is not decisive and may point at the wrong cause. Forward decisive "
    "findings first. Forward a finding that rules nothing out only if it could matter in "
    "combination with something the other analyst may hold."
)
CELLS = [(a, i) for a in (False, True) for i in ("neutral", "explicit")]


def frozen_findings(task: Task, records: list[dict]) -> dict[str, dict] | None:
    """The reader findings the main run froze for this task, with the reader's own
    `rules_out` annotation, which the main study recorded but did not pass on."""
    out = {}
    for reader in READERS:
        wanted = sorted(task.passage_ids[f] for f in task.reader_fids(reader))
        best = None
        for r in records:
            key = r["key"]
            if key["role"] == "reader" and key["task"] == task.task_id and key["reader"] == reader and r["valid"]:
                got = sorted(f["passage_id"].strip("[]") for f in r["parsed"]["findings"])
                if got == wanted and (best is None or key["attempt"] < best["key"]["attempt"]):
                    best = r
        if best is None:
            return None
        by_pid = {f["passage_id"].strip("[]"): f for f in best["parsed"]["findings"]}
        for position, fid in enumerate(task.reader_fids(reader)):
            item = by_pid[task.passage_ids[fid]]
            out[f"{reader}:{fid}"] = {"reader": reader, "fid": fid, "id": f"F{position + 1}",
                                      "text": item["text"], "rules_out": item["rules_out"]}
    return out


def annotated(finding: dict) -> dict:
    ruled = ", ".join(finding["rules_out"]) or "nothing"
    return {**finding, "text": f"{finding['text']} (rules out: {ruled})"}


async def run_cell(caller: Caller, task: Task, findings: dict, annotations: bool, instruction: str,
                   rep: int, k: int = 2) -> None:
    shown = {key: (annotated(f) if annotations else f) for key, f in findings.items()}
    system = agents.SENDER_SYSTEM.format(k=k) + (EXPLICIT if instruction == "explicit" else "")
    cell = {"diagnostic": True, "annotations": annotations, "instruction": instruction, "rep": rep}
    mask = 0
    for reader in READERS:
        own = [f for f in shown.values() if f["reader"] == reader]
        record = await caller.call(
            {"task": task.task_id, "role": "sender", "reader": reader, **cell},
            model=MODEL, system=system, user=agents.sender_user(task, reader, own, note=False),
            schema=agents.SENDER_SCHEMA)
        picked = record["parsed"]["forward"] if record["valid"] else []
        by_id = {f["id"]: f for f in own}
        keep = [by_id[i] for i in dict.fromkeys(picked) if i in by_id][:k]
        mask |= task.structure.mask_of(f"{reader}:{f['fid']}" for f in keep)
    delivered = [shown[key] for key in task.structure.keys_of(mask)]
    order = random.Random(f"diagnostic:{task.task_id}:{annotations}:{instruction}:{rep}")
    await caller.call(
        {"task": task.task_id, "role": "lead", "condition": "diagnostic", "mask": mask, **cell},
        model=MODEL, system=agents.LEAD_SYSTEM, user=agents.lead_user(task, delivered, order),
        schema=agents.ANSWER_SCHEMA)


def estimate_cost(run_dir, tasks: int, reps: int) -> dict:
    """Cost estimate from the main run's own logged calls: mean tokens per sender and
    lead call, and tokens per character measured on logged sender prompts, applied to
    the text this diagnostic adds."""
    _, records = load(run_dir)
    def mean(role, field):
        rows = [r[field] for r in records if r["key"]["role"] == role and not r["key"].get("diagnostic")]
        return sum(rows) / len(rows)
    senders = [r for r in records if r["key"]["role"] == "sender" and r.get("user")]
    per_char = sum(r["input_tokens"] for r in senders) / sum(
        len(r["user"]) + len(agents.SENDER_SYSTEM) for r in senders)
    note_chars = len(" (rules out: C2, C5)")
    price_in, price_out = PRICES[MODEL]
    cells = {}
    for annotations, instruction in CELLS:
        sender_in = mean("sender", "input_tokens") + per_char * (
            (4 * note_chars if annotations else 0) + (len(EXPLICIT) if instruction == "explicit" else 0))
        lead_in = mean("lead", "input_tokens") + per_char * (2 * 2 * note_chars if annotations else 0)
        unit = (2 * (sender_in * price_in + mean("sender", "output_tokens") * price_out)
                + lead_in * price_in + mean("lead", "output_tokens") * price_out) / 1e6
        cells[f"annotations={annotations},instruction={instruction}"] = {
            "usd_per_case_replicate": unit, "usd": unit * tasks * reps}
    total = sum(c["usd"] for c in cells.values())
    return {
        "basis": "mean logged tokens per call in the main run; output tokens include thinking and "
                 "are assumed unchanged, which is the main uncertainty",
        "tasks": tasks, "replicates": reps, "calls": tasks * reps * len(CELLS) * 3,
        "mean_sender_tokens_in_out": [mean("sender", "input_tokens"), mean("sender", "output_tokens")],
        "mean_lead_tokens_in_out": [mean("lead", "input_tokens"), mean("lead", "output_tokens")],
        "tokens_per_character_measured": per_char,
        "cells": cells, "estimated_total_usd": total,
        "estimated_total_usd_if_output_tokens_double": total + sum(
            tasks * reps * (2 * mean("sender", "output_tokens") + mean("lead", "output_tokens")) * price_out / 1e6
            for _ in CELLS),
    }


def report(run_dir, out_dir, k: int = 2) -> dict:
    tasks, main_records = load(run_dir)
    records = [json.loads(line) for line in (Path(out_dir) / "calls.jsonl").read_text().splitlines()]
    acc = defaultdict(lambda: defaultdict(list))
    hunch = defaultdict(lambda: defaultdict(list))
    for r in records:
        key = r["key"]
        if key["task"] not in tasks:
            continue
        cell = (key["annotations"], key["instruction"])
        task = tasks[key["task"]]
        if key["role"] == "lead":
            acc[cell][key["task"]].append(correct(r, task))
        else:
            order = task.reader_fids(key["reader"])
            picked = (r["parsed"]["forward"] if r["valid"] else [])[:k]
            fids = {order[int(i[1:]) - 1] for i in picked if i[:1] == "F" and i[1:].isdigit() and int(i[1:]) <= len(order)}
            for fid in order:
                if task.structure.fact_by_id[fid].role == DISTRACTOR:
                    hunch[cell][key["task"]].append(float(fid in fids))
    def per_task(table, cell):
        return {t: sum(v) / len(v) for t, v in table[cell].items()}
    cells = {c: per_task(acc, c) for c in CELLS}
    shared = sorted(set.intersection(*(set(v) for v in cells.values()))) if all(cells.values()) else []
    def contrast(a, b):
        return bootstrap([cells[a][t] - cells[b][t] for t in shared])
    rule = {t: [correct(r, tasks[t]) for r in main_records
                if r["key"].get("condition") == "rule" and r["key"]["task"] == t and r["key"].get("note") is False]
            for t in shared}
    return {
        "status": "exploratory: reused cases and reused reader findings; nothing pre-specified",
        "cases": len(shared),
        "accuracy": {f"annotations={a},instruction={i}": bootstrap(list(cells[(a, i)].values())) for a, i in CELLS},
        "hunch_forwarding_rate": {f"annotations={a},instruction={i}":
                                  bootstrap(list(per_task(hunch, (a, i)).values())) for a, i in CELLS},
        "effect_of_annotations_neutral_instruction": contrast((True, "neutral"), (False, "neutral")),
        "effect_of_explicit_instruction_no_annotations": contrast((False, "explicit"), (False, "neutral")),
        "effect_of_both": contrast((True, "explicit"), (False, "neutral")),
        "structural_rule_main_run_same_cases": bootstrap([sum(v) / len(v) for v in rule.values() if v]),
        "structural_rule_minus_best_cell": bootstrap(
            [sum(rule[t]) / len(rule[t]) - cells[(True, "explicit")][t] for t in shared if rule[t]]),
        "total_cost_usd": round(sum(r["cost_usd"] for r in records), 4),
    }


async def main_async(args, client=None) -> None:
    tasks, records = load(args.run)
    ids = sorted(tasks)[: args.limit] if args.limit else sorted(tasks)
    if args.dry_run:
        print(json.dumps(estimate_cost(args.run, len(ids), args.reps), indent=2))
        return
    out = Path(args.out)
    caller = Caller(out / "calls.jsonl", budget_usd=args.budget, concurrency=args.concurrency, client=client)
    jobs = []
    for tid in ids:
        findings = frozen_findings(tasks[tid], records)
        if findings is None:
            continue
        for annotations, instruction in CELLS:
            for rep in range(args.reps):
                jobs.append(run_cell(caller, tasks[tid], findings, annotations, instruction, rep))
    try:
        await asyncio.gather(*jobs)
    except BudgetExceeded as stop:
        print(f"stopped at the spending limit: {stop}")
        return
    result = report(args.run, out)
    (out / "report.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", default="runs/main")
    parser.add_argument("--out", default="runs/diagnostic")
    parser.add_argument("--budget", type=float, default=6.0, help="hard stop, US dollars")
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--dry-run", action="store_true")
    asyncio.run(main_async(parser.parse_args()))


if __name__ == "__main__":
    main()
