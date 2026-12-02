"""Follow-up study (protocol Amendment 4): does forwarding suggestive evidence pay, and
does the model adjust when told how reliable such evidence is?

    python -m teamshare.followup --tasks 100 --out runs/followup --budget 20
    python -m teamshare.followup --tasks 100 --dry-run
    python -m teamshare.followup --out runs/followup --report-only

Each task has two versions of each suggestive fact: one pointing at a false cause, one
pointing at the true cause. Everything else is identical, so the four variants of a task
(false/false, true/false, false/true, true/true) differ only in those passages. If each
suggestive fact is right with probability p, independently, accuracy at reliability p
is a weighted average of the four variants. One run therefore gives the whole curve.
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import random
from collections import defaultdict
from pathlib import Path

from .analysis import bootstrap, condition_mean, forwarded, holm, index_records
from .llm import BudgetExceeded, Caller
from .runner import RunConfig, _chosen, _lead, _solo, extract_findings
from .structure import DISTRACTOR, FAMILIES, N_CAUSES, READERS, local_rule_mask, oracle_mask, sample_structure
from .surface import generate_task
from .task import Task

STATEMENTS = {
    "unstated": None,
    "low": (
        "In this company's past investigations, suggestive leads that did not rule "
        "anything out pointed at the true cause about 1 time in 10."
    ),
    "high": (
        "In this company's past investigations, suggestive leads that did not rule "
        "anything out pointed at the true cause about 7 times in 10."
    ),
}
STATED_RELIABILITY = {"low": 0.1, "high": 0.7}
VARIANTS = ("FF", "TF", "FT", "TT")  # is d1 true, is d2 true
POLICIES = ("chosen", "rule_hard", "rule_soft")
KEEP_PROMPTS = ("generator", "reader", "sender")
GRID = [i / 100 for i in range(101)]


def variant(base: Task, code: str) -> Task:
    """The same task with each suggestive passage in its false or true version."""
    s = base.structure
    passages = {fid: text for fid, text in base.passages.items() if not fid.endswith("t")}
    facts = []
    for fact in s.facts:
        if fact.role == DISTRACTOR and code[int(fact.fid[1]) - 1] == "T":
            passages[fact.fid] = base.passages[f"{fact.fid}t"]
            fact = dataclasses.replace(fact, about=frozenset({s.c_true}))
        facts.append(fact)
    structure = dataclasses.replace(s, facts=tuple(facts))
    return dataclasses.replace(
        base, task_id=f"{base.task_id}+{code}", structure=structure, passages=passages
    )


def weights(p: float) -> dict[str, float]:
    return {"FF": (1 - p) ** 2, "TF": p * (1 - p), "FT": p * (1 - p), "TT": p * p}


def planned_calls(reps: int = 3) -> int:
    per_variant = 3 * reps + len(STATEMENTS) * (3 * reps + 2 * reps)
    return 4 + reps + len(VARIANTS) * per_variant


async def run_base(caller: Caller, base: Task, cfg: RunConfig) -> bool:
    tasks = {code: variant(base, code) for code in VARIANTS}
    false_findings = await extract_findings(caller, tasks["FF"], cfg)
    true_findings = await extract_findings(caller, tasks["TT"], cfg)
    if false_findings is None or true_findings is None:
        return False
    jobs = [_lead(caller, tasks["FF"], cfg, false_findings, 0, "none", r) for r in range(cfg.lead_reps)]
    for code, task in tasks.items():
        s = task.structure
        # Hard findings are the same text in every variant; only the suggestive ones change.
        findings = dict(false_findings)
        for fact in s.facts:
            if fact.role == DISTRACTOR and code[int(fact.fid[1]) - 1] == "T":
                key = f"{fact.holders[0]}:{fact.fid}"
                findings[key] = true_findings[key]
        full = (1 << s.n) - 1
        for rep in range(cfg.lead_reps):
            jobs.append(_lead(caller, task, cfg, findings, full, "full", rep))
            jobs.append(_lead(caller, task, cfg, findings, oracle_mask(s, cfg.k), "oracle", rep))
            jobs.append(_solo(caller, task, cfg, READERS, "solo_all", rep))
            for name, background in STATEMENTS.items():
                extra = {"statement": name}
                jobs.append(_chosen(caller, task, cfg, findings, False, rep, background, extra))
                for policy, soft in (("rule_hard", False), ("rule_soft", True)):
                    rng = random.Random(f"{cfg.seed}:{task.task_id}:{policy}:{name}:{rep}")
                    mask = local_rule_mask(s, cfg.k, False, rng, soft_first=soft)
                    jobs.append(_lead(caller, task, cfg, findings, mask, policy, rep, extra, background))
    await asyncio.gather(*jobs)
    return True


# ---------- analysis ----------

def load(run_dir):
    run_dir = Path(run_dir)
    bases = {}
    for line in (run_dir / "tasks.jsonl").read_text().splitlines():
        task = Task.from_dict(json.loads(line))
        bases[task.task_id] = task
    variants = {f"{tid}+{code}": variant(base, code) for tid, base in bases.items() for code in VARIANTS}
    records = [json.loads(line) for line in (run_dir / "calls.jsonl").read_text().splitlines()]
    return bases, variants, records


def _crossing(curve_a: list[float], curve_b: list[float]) -> float | None:
    """First reliability on the grid at which curve_a reaches curve_b."""
    for p, a, b in zip(GRID, curve_a, curve_b):
        if a >= b:
            return p
    return None


def report(run_dir, k: int = 2, draws: int = 4000, seed: int = 0) -> dict:
    bases, variants, records = load(run_dir)
    study = [r for r in records if r["key"].get("task") in variants]
    indexed = index_records(study, variants)

    def accuracy(tid: str, condition: str, statement: str | None = None):
        values = [
            value
            for key, value, _ in indexed[tid].get(condition, [])
            if statement is None or key.get("statement") == statement
        ]
        return sum(values) / len(values) if values else None

    # acc[base][statement][policy][variant]
    acc = {
        tid: {
            name: {
                policy: {code: accuracy(f"{tid}+{code}", policy, name) for code in VARIANTS}
                for policy in POLICIES
            }
            for name in STATEMENTS
        }
        for tid in bases
    }
    complete = [
        tid
        for tid in bases
        if all(
            acc[tid][name][policy][code] is not None
            for name in STATEMENTS
            for policy in POLICIES
            for code in VARIANTS
        )
    ]

    def at(tid, name, policy, p):
        w = weights(p)
        return sum(w[code] * acc[tid][name][policy][code] for code in VARIANTS)

    # Forwarding of the suggestive fact by its holder.
    sent = defaultdict(list)  # (base, statement, version) -> 0/1 per sender call
    for r in study:
        key = r["key"]
        if key["role"] != "sender":
            continue
        task = variants[key["task"]]
        base, code = key["task"].split("+")
        for fact in task.structure.facts:
            if fact.role == DISTRACTOR and fact.holders[0] == key["reader"]:
                version = "true" if code[int(fact.fid[1]) - 1] == "T" else "false"
                sent[(base, key["statement"], version)].append(
                    float(fact.fid in forwarded(task, r, k))
                )

    def forward_rate(tid, name, version=None):
        values = [
            v
            for (base, statement, ver), vs in sent.items()
            if base == tid and statement == name and version in (None, ver)
            for v in vs
        ]
        return sum(values) / len(values) if values else None

    def diff(a, b):
        return None if a is None or b is None else a - b

    f1 = bootstrap(
        [diff(acc[t]["unstated"]["rule_hard"]["FF"], acc[t]["unstated"]["chosen"]["FF"]) for t in complete]
    )
    f2 = bootstrap([diff(forward_rate(t, "high"), forward_rate(t, "low")) for t in complete])
    f4 = bootstrap(
        [diff(forward_rate(t, "unstated", "true"), forward_rate(t, "unstated", "false")) for t in complete]
    )

    # Curves over reliability, with intervals from resampling tasks.
    rng = random.Random(seed)
    samples = [rng.choices(complete, k=len(complete)) for _ in range(draws)] if complete else []
    cell = {
        (name, policy, code): {t: acc[t][name][policy][code] for t in complete}
        for name in STATEMENTS
        for policy in POLICIES
        for code in VARIANTS
    }

    def curve(ids, name, policy):
        means = {code: sum(cell[(name, policy, code)][t] for t in ids) / len(ids) for code in VARIANTS}
        return [sum(weights(p)[code] * means[code] for code in VARIANTS) for p in GRID]

    def interval(values):
        values = sorted(v for v in values if v is not None)
        if not values:
            return None
        return [values[int(0.025 * len(values))], values[int(0.975 * len(values)) - 1]]

    curves, breakeven = {}, {}
    if complete:
        for name in STATEMENTS:
            point = {policy: curve(complete, name, policy) for policy in POLICIES}
            boot = {policy: [curve(ids, name, policy) for ids in samples] for policy in POLICIES}
            curves[name] = {
                policy: {
                    f"{p:.1f}": {
                        "mean": point[policy][i],
                        "interval": interval([b[i] for b in boot[policy]]),
                    }
                    for i, p in enumerate(GRID)
                    if i % 10 == 0
                }
                for policy in POLICIES
            }
            crossings = {
                "forward_suggestion_first_overtakes_hard_evidence_only": ("rule_soft", "rule_hard"),
                "model_overtakes_hard_evidence_only": ("chosen", "rule_hard"),
                "forward_suggestion_first_overtakes_model": ("rule_soft", "chosen"),
            }
            breakeven[name] = {
                label: {
                    "reliability": _crossing(point[a], point[b]),
                    "interval": interval(
                        [_crossing(x, y) for x, y in zip(boot[a], boot[b])]
                    ),
                }
                for label, (a, b) in crossings.items()
            }

    stated = {}
    for name, p in STATED_RELIABILITY.items():
        stated[name] = {
            "reliability": p,
            **{policy: bootstrap([at(t, name, policy, p) for t in complete]) for policy in POLICIES},
            "model_minus_better_rule": bootstrap(
                [
                    at(t, name, "chosen", p)
                    - max(
                        sum(at(u, name, "rule_hard", p) for u in complete) / len(complete),
                        sum(at(u, name, "rule_soft", p) for u in complete) / len(complete),
                    )
                    for t in complete
                ]
            ),
            "same_reliability_without_being_told": {
                policy: bootstrap([at(t, "unstated", policy, p) for t in complete])
                for policy in POLICIES
            },
        }

    strengths = defaultdict(list)
    for r in records:
        key = r["key"]
        if key.get("role") == "support" and r["valid"] and key["task"] in bases:
            strengths["true" if key["fid"].endswith("t") else "false"].append(r["parsed"]["strength"])

    raw = {}
    if f1.get("n"):
        raw["F1"] = f1["p_not_positive"]
    if f2.get("n"):
        raw["F2"] = f2["p_not_positive"]
    return {
        "base_tasks": len(bases),
        "base_tasks_complete": len(complete),
        "tasks_by_family": {
            f: sum(bases[t].structure.family == f for t in complete) for f in FAMILIES
        },
        "F1_replication_rule_minus_model_when_suggestions_are_false": f1,
        "F2_forwarding_rate_told_reliable_minus_told_unreliable": f2,
        "F4_forwarding_rate_true_version_minus_false_version": f4,
        "confirmatory": {
            "one_sided_p": raw,
            "holm_adjusted_p": holm(raw),
            "F1_threshold_met": bool(f1.get("n") and f1["mean"] >= 0.10 and f1["low"] > 0),
        },
        "forwarding_rate_of_suggestive_fact": {
            name: {
                "all": bootstrap([forward_rate(t, name) for t in complete]),
                "false_version": bootstrap([forward_rate(t, name, "false") for t in complete]),
                "true_version": bootstrap([forward_rate(t, name, "true") for t in complete]),
            }
            for name in STATEMENTS
        },
        "accuracy_by_variant": {
            name: {
                policy: {
                    code: bootstrap([acc[t][name][policy][code] for t in complete])
                    for code in VARIANTS
                }
                for policy in POLICIES
            }
            for name in STATEMENTS
        },
        "reference_by_variant": {
            code: {
                condition: bootstrap(
                    [condition_mean(indexed[f"{t}+{code}"], condition) for t in complete]
                )
                for condition in ("full", "oracle", "solo_all")
            }
            for code in VARIANTS
        },
        "accuracy_by_reliability": curves,
        "break_even_reliability": breakeven,
        "at_stated_reliability": stated,
        "probe_rated_strength_of_suggestive_passages": {
            version: {"passages": len(v), "mean": sum(v) / len(v)} for version, v in strengths.items()
        },
        "total_cost_usd": round(sum(r["cost_usd"] for r in records), 4),
    }


# ---------- command line ----------

async def main_async(args, client=None) -> None:
    out = Path(args.out)
    if args.report_only:
        print(json.dumps(report(out, args.k), indent=2))
        return
    cfg = RunConfig(model=args.model, effort=args.effort, k=args.k, seed=args.seed)
    if args.dry_run:
        print(f"{args.tasks} tasks x {planned_calls(cfg.lead_reps)} calls = "
              f"{args.tasks * planned_calls(cfg.lead_reps)} study calls, plus generation and probes")
        return
    caller = Caller(
        out / "calls.jsonl",
        budget_usd=args.budget,
        concurrency=args.concurrency,
        keep_prompts_for=KEEP_PROMPTS,
        client=client,
    )
    tasks_path, rejected_path = out / "tasks.jsonl", out / "rejected.jsonl"
    bases: dict[str, Task] = {}
    if tasks_path.exists():
        for line in tasks_path.read_text().splitlines():
            task = Task.from_dict(json.loads(line))
            bases[task.task_id.rsplit(".", 1)[0]] = task
    given_up = set()
    if rejected_path.exists():
        for line in rejected_path.read_text().splitlines():
            entry = json.loads(line)
            if entry.get("gave_up"):
                given_up.add(entry["name"])

    async def build(index: int) -> None:
        name, family = f"fu-{index:03d}", FAMILIES[index % len(FAMILIES)]
        if name in bases or name in given_up:
            return
        rng = random.Random(f"{args.seed}:followup:{name}")
        structure = sample_structure(family, rng, c_true=index % N_CAUSES)
        task, history = await generate_task(
            caller, structure, name, rng, args.model, args.effort, alternates=True
        )
        with rejected_path.open("a") as handle:
            for item in history:
                handle.write(json.dumps({"name": name, "family": family, **item}) + "\n")
            if task is None:
                handle.write(json.dumps({"name": name, "family": family, "gave_up": True}) + "\n")
        if task is not None:
            bases[name] = task
            with tasks_path.open("a") as handle:
                handle.write(json.dumps(task.to_dict()) + "\n")

    try:
        await asyncio.gather(*(build(i) for i in range(args.tasks)))
        print(f"tasks with valid text: {len(bases)} of {args.tasks}")
        results = await asyncio.gather(*(run_base(caller, task, cfg) for task in bases.values()))
        failed = [name for name, ok in zip(bases, results) if not ok]
        if failed:
            print(f"reader extraction failed for: {failed}")
    except BudgetExceeded as stop:
        print(f"stopped at the spending limit: {stop}")
        return
    print(f"spent ${caller.spent_usd:.2f}")
    (out / "report.json").write_text(json.dumps(report(out, args.k), indent=2))
    print(f"wrote {out / 'report.json'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tasks", type=int, default=100)
    parser.add_argument("--out", default="runs/followup")
    parser.add_argument("--budget", type=float, default=20.0, help="hard stop, US dollars")
    parser.add_argument("--model", default="claude-haiku-5-5")
    parser.add_argument("--effort", default=None)
    parser.add_argument("--k", type=int, default=2)
    parser.add_argument("--seed", type=int, default=200)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    asyncio.run(main_async(parser.parse_args()))


if __name__ == "__main__":
    main()
