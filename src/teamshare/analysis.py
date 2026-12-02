"""Estimands and tests from the protocol (sections 6, 7, 9 and the amendments).

    python -m teamshare.analysis runs/main            # full report as JSON
    python -m teamshare.analysis runs/pilot2 --widths # interval half-widths only

Every interval resamples whole tasks. `--widths` prints precision without any estimate,
so a pilot can size the main run without showing a hypothesis quantity.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from . import credit
from .gates import correct
from .structure import COMMON, DISTRACTOR, READERS, UNIQUE, Structure, feasible_masks
from .task import Task, cause_id

BUDGETS = (9, 18, 36, 72, 144)
CONFIRMATORY_BUDGET = 36


# ---------- loading ----------

def load(run_dir) -> tuple[dict[str, Task], list[dict]]:
    run_dir = Path(run_dir)
    tasks = {}
    for line in (run_dir / "tasks.jsonl").read_text().splitlines():
        task = Task.from_dict(json.loads(line))
        tasks[task.task_id] = task
    records = []
    for path in sorted(run_dir.glob("calls*.jsonl")):
        records += [json.loads(line) for line in path.read_text().splitlines()]
    return tasks, [r for r in records if r["key"].get("task") in tasks]


def index_records(records, tasks):
    """task -> condition -> list of (key, correct)."""
    out = defaultdict(lambda: defaultdict(list))
    for r in records:
        key = r["key"]
        if key["role"] in ("lead", "solo"):
            out[key["task"]][key["condition"]].append((key, correct(r, tasks[key["task"]]), r))
    return out


# ---------- statistics ----------

def bootstrap(values: list[float], draws: int = 10000, seed: int = 0) -> dict:
    """Mean, 95% interval and one-sided p-value (share of resampled means at or below
    zero) for a list with one value per task."""
    values = [v for v in values if v is not None]
    if not values:
        return {"n": 0}
    rng, n = random.Random(seed), len(values)
    means = sorted(sum(rng.choices(values, k=n)) / n for _ in range(draws))
    return {
        "n": n,
        "mean": sum(values) / n,
        "low": means[int(0.025 * draws)],
        "high": means[int(0.975 * draws) - 1],
        "p_not_positive": sum(m <= 0 for m in means) / draws,
    }


def holm(p_values: dict[str, float]) -> dict[str, float]:
    ordered = sorted(p_values.items(), key=lambda item: item[1])
    adjusted, running = {}, 0.0
    for rank, (name, p) in enumerate(ordered):
        running = max(running, min(1.0, p * (len(ordered) - rank)))
        adjusted[name] = running
    return adjusted


# ---------- E1, E2, E3: effects of sharing, from randomized patterns ----------

def group_of(structure: Structure, bit: int) -> str:
    fact = structure.fact_by_id[structure.findings[bit].fid]
    if fact.role == UNIQUE:
        return {"": "unique", "substitute": "substitute", "dominated": "unique_dominated"}[fact.note]
    if fact.role == COMMON:
        return "common_dominated" if fact.note == "dominated" else "common"
    return fact.role


def pattern_outcomes(by_condition) -> list[tuple[int, float]]:
    """One (pattern, mean accuracy) per random draw; for audit tasks, one per pattern."""
    cells = defaultdict(list)
    for key, value, _ in by_condition.get("randomized", []):
        cells[(key["mask"], key.get("draw"))].append(value)
    return [(mask, sum(v) / len(v)) for (mask, _), v in cells.items()]


def _mean(values):
    return sum(values) / len(values) if values else None


def effect(outcomes, bit: int) -> float | None:
    """Mean accuracy with the finding delivered minus mean accuracy without it. The
    other findings are in or out by independent fair coin flips in both groups, so this
    is unbiased for E1. None if one group is empty."""
    inside = _mean([y for m, y in outcomes if m >> bit & 1])
    outside = _mean([y for m, y in outcomes if not m >> bit & 1])
    return None if inside is None or outside is None else inside - outside


def interaction(outcomes, i: int, j: int) -> float | None:
    """Both, minus each alone, plus neither, from the four cell means (E2)."""
    cells = {(a, b): [] for a in (0, 1) for b in (0, 1)}
    for m, y in outcomes:
        cells[(m >> i & 1, m >> j & 1)].append(y)
    means = {key: _mean(values) for key, values in cells.items()}
    if None in means.values():
        return None
    return means[(1, 1)] - means[(1, 0)] - means[(0, 1)] + means[(0, 0)]


def bit_of(structure: Structure, fid: str, reader: str | None = None) -> int:
    return next(
        i
        for i, f in enumerate(structure.findings)
        if f.fid == fid and (reader is None or f.reader == reader)
    )


PAIRS = {  # family -> label -> the two findings whose interaction is pre-specified
    "SUB": ("substitutes", ("u2", None), ("v2", None)),
    "COM": ("common_copies", ("c", "A"), ("c", "B")),
    "PAIR": ("pair_halves", ("k1", None), ("k2", None)),
    "CONF": ("misleading_and_resolver", ("x", None), ("r", None)),
    "AND": ("complementary_uniques", ("u2", None), ("v1", None)),
}


def distractor_effect_when_refuted(structure: Structure, outcomes, bit: int) -> float | None:
    """Effect of delivering a distractor, among patterns where the other delivered
    findings already rule out the cause it suggests. Ideal value: zero."""
    fact = structure.fact_by_id[structure.findings[bit].fid]
    inside, outside = [], []
    for mask, y in outcomes:
        others = {f.fid for i, f in enumerate(structure.findings) if mask >> i & 1 and i != bit}
        if fact.about & structure.remaining(others):
            continue  # the suggested cause is still open
        (inside if mask >> bit & 1 else outside).append(y)
    if not inside or not outside:
        return None
    return sum(inside) / len(inside) - sum(outside) / len(outside)


def sharing_effects(tasks, indexed) -> dict:
    by_group, by_pair, refuted, by_value = (defaultdict(list) for _ in range(4))
    ideal_gap = []
    for tid, task in tasks.items():
        s, outcomes = task.structure, pattern_outcomes(indexed[tid])
        if not outcomes:
            continue
        per_group = defaultdict(list)
        for bit in range(s.n):
            value = effect(outcomes, bit)
            if value is not None:
                per_group[group_of(s, bit)].append(value)
        for group, values in per_group.items():
            by_group[group].append(sum(values) / len(values))
        label, (fa, ra), (fb, rb) = PAIRS[s.family]
        by_pair[label].append(interaction(outcomes, bit_of(s, fa, ra), bit_of(s, fb, rb)))
        found = [
            distractor_effect_when_refuted(s, outcomes, bit)
            for bit in range(s.n)
            if s.fact_by_id[s.findings[bit].fid].role == DISTRACTOR
        ]
        found = [v for v in found if v is not None]
        refuted["distractor"].append(sum(found) / len(found) if found else None)
        for mask, y in outcomes:
            by_value[round(s.v_star(mask), 3)].append(y)
        ideal_gap.append(sum(y - s.v_star(m) for m, y in outcomes) / len(outcomes))
    return {
        "E1_effect_of_sharing_by_role": {g: bootstrap(v) for g, v in sorted(by_group.items())},
        "E2_interactions": {g: bootstrap(v) for g, v in sorted(by_pair.items())},
        "distractor_effect_when_suggested_cause_already_ruled_out": bootstrap(refuted["distractor"]),
        "E3_actual_minus_ideal": bootstrap(ideal_gap),
        "E3_accuracy_by_ideal_value": {
            str(v): {"patterns": len(ys), "accuracy": sum(ys) / len(ys)}
            for v, ys in sorted(by_value.items())
        },
    }


# ---------- E4: what the model chooses to share ----------

def condition_mean(by_condition, name: str, note=None) -> float | None:
    values = [v for key, v, _ in by_condition.get(name, []) if note is None or key.get("note") == note]
    return sum(values) / len(values) if values else None


def diff(a, b):
    return None if a is None or b is None else a - b


def forwarded(task: Task, record: dict, k: int) -> list[str]:
    """Facts a sender forwarded, applying the same rules as the runner."""
    reader = record["key"]["reader"]
    order = task.reader_fids(reader)
    by_id = {f"F{i + 1}": fid for i, fid in enumerate(order)}
    picked = record["parsed"]["forward"] if record["valid"] else []
    return [by_id[i] for i in dict.fromkeys(picked) if i in by_id][:k]


def sharing_choices(tasks, records, indexed, k: int) -> dict:
    out: dict = {}
    families = sorted({t.structure.family for t in tasks.values()})
    for label, note in (("without_note", False), ("with_note", True)):
        rows = {
            tid: {
                "chosen": condition_mean(indexed[tid], "chosen", note),
                "rule": condition_mean(indexed[tid], "rule", note),
                "oracle": condition_mean(indexed[tid], "oracle"),
            }
            for tid in tasks
        }

        def summary(ids):
            return {
                "accuracy_model_chosen": bootstrap([rows[t]["chosen"] for t in ids]),
                "accuracy_rule_based": bootstrap([rows[t]["rule"] for t in ids]),
                "choice_gap_rule_minus_model": bootstrap(
                    [diff(rows[t]["rule"], rows[t]["chosen"]) for t in ids]
                ),
                "information_gap_oracle_minus_rule": bootstrap(
                    [diff(rows[t]["oracle"], rows[t]["rule"]) for t in ids]
                ),
                "E4_oracle_minus_model": bootstrap(
                    [diff(rows[t]["oracle"], rows[t]["chosen"]) for t in ids]
                ),
            }

        out[label] = {"all": summary(list(tasks))}
        for family in families:
            out[label][family] = summary([t for t in tasks if tasks[t].structure.family == family])

    # What senders forwarded, and how often both forwarded the common fact.
    slots = {False: Counter(), True: Counter()}
    sent = defaultdict(dict)
    for r in records:
        key = r["key"]
        if key["role"] != "sender":
            continue
        task = tasks[key["task"]]
        fids = forwarded(task, r, k)
        sent[(key["task"], key["note"], key["rep"])][key["reader"]] = fids
        for fid in fids:
            bit = bit_of(task.structure, fid, key["reader"])
            slots[key["note"]][group_of(task.structure, bit)] += 1
        slots[key["note"]]["(slot left empty)"] += k - len(fids)
    duplicate = {False: defaultdict(list), True: defaultdict(list)}
    for (tid, note, _), per_reader in sent.items():
        if any(f.role == COMMON for f in tasks[tid].structure.facts) and len(per_reader) == 2:
            duplicate[note][tid].append(float(all("c" in fids for fids in per_reader.values())))
    for label, note in (("without_note", False), ("with_note", True)):
        total = sum(slots[note].values()) or 1
        out[label]["share_of_slots_by_role"] = {g: n / total for g, n in sorted(slots[note].items())}
        out[label]["both_readers_forward_common_fact"] = bootstrap(
            [sum(v) / len(v) for v in duplicate[note].values()]
        )
    shared = [t for t in duplicate[False] if t in duplicate[True]]
    out["H2b_note_reduces_duplicate_sends"] = bootstrap(
        [
            sum(duplicate[False][t]) / len(duplicate[False][t])
            - sum(duplicate[True][t]) / len(duplicate[True][t])
            for t in shared
        ]
    )
    return out


# ---------- reference conditions ----------

def baselines(tasks, indexed) -> dict:
    rows = defaultdict(list)
    for tid, task in tasks.items():
        cond = indexed[tid]
        for name in ("none", "full", "oracle", "solo_all"):
            rows[name].append(condition_mean(cond, name))
        halves = [condition_mean(cond, f"solo_half_{r}") for r in READERS]
        rows["solo_half"].append(None if None in halves else sum(halves) / 2)
        # Token-matched single agent: majority answer of the repeated full-document runs.
        answers = [r["parsed"]["cause"] for _, _, r in cond.get("solo_all", []) if r["valid"]]
        if answers:
            top = Counter(answers).most_common(1)[0][0]
            rows["solo_all_majority"].append(float(top == cause_id(task.structure.c_true)))
        # Independent agents: each reader answers alone; take the more confident answer.
        by_rep = defaultdict(dict)
        for reader in READERS:
            for key, value, r in cond.get(f"solo_half_{reader}", []):
                confidence = r["parsed"]["confidence"] if r["valid"] else -1.0
                by_rep[key["rep"]][reader] = (confidence, value)
        picks = []
        for per_reader in by_rep.values():
            if len(per_reader) == 2:
                (ca, va), (cb, vb) = per_reader["A"], per_reader["B"]
                picks.append(va if ca > cb else vb if cb > ca else (va + vb) / 2)
        rows["independent_agents_combined"].append(sum(picks) / len(picks) if picks else None)
    return {name: bootstrap(values) for name, values in rows.items()}


# ---------- E5: estimator audit on tasks where every pattern was run ----------

def audit_tables(by_condition, n: int):
    """Split replicates: the first half feeds estimators, the second half scores them."""
    cells = defaultdict(dict)
    for key, value, _ in by_condition.get("randomized", []):
        if key.get("draw") is None:
            cells[key["mask"]][key["rep"]] = value
    if len(cells) < 1 << n:
        return None
    reps = sorted(cells[0])
    first, second = reps[: len(reps) // 2], reps[len(reps) // 2 :]
    pool = [[cells[m][r] for r in first if r in cells[m]] for m in range(1 << n)]
    reference = [
        sum(cells[m][r] for r in second if r in cells[m]) / max(1, sum(r in cells[m] for r in second))
        for m in range(1 << n)
    ]
    return pool, reference


def audit_values(tasks, indexed, k: int, repeats: int = 200, seed: int = 0):
    """Reference accuracy achieved by each estimator at each budget, per audit task.
    Returns (estimator -> budget -> task -> value, task -> family)."""
    achieved = defaultdict(lambda: defaultdict(dict))
    families = {}
    for tid, task in tasks.items():
        s = task.structure
        tables = audit_tables(indexed[tid], s.n)
        if tables is None:
            continue
        pool, reference = tables
        families[tid] = s.family
        reader_bits = [s.reader_bits(r) for r in READERS]
        allowed = feasible_masks(s, k)
        rng = random.Random(f"{seed}:{tid}")

        def draw(mask):
            return rng.choice(pool[mask])

        for budget in BUDGETS:
            for name, estimator in credit.SCORE_ESTIMATORS.items():
                total = 0.0
                for _ in range(repeats):
                    scores = estimator(draw, s.n, budget, rng)
                    total += reference[credit.select_by_scores(scores, reader_bits, k, rng)]
                achieved[name][budget][tid] = total / repeats
            total = 0.0
            for _ in range(max(1, repeats // 4)):  # slower; fewer repeats
                predict = credit.random_pairwise(draw, s.n, budget, rng)
                total += reference[credit.select_by_function(predict, allowed)]
            achieved["random_pairwise"][budget][tid] = total / max(1, repeats // 4)
        achieved["best_possible_under_limit"][0][tid] = max(reference[m] for m in allowed)
    return achieved, families


def estimator_audit(tasks, indexed, k: int, repeats: int = 200, seed: int = 0) -> dict:
    achieved, families = audit_values(tasks, indexed, k, repeats, seed)

    def contrast(a: str, b: str, family: str, budget: int = CONFIRMATORY_BUDGET):
        ids = [t for t, f in families.items() if f == family]
        return bootstrap([achieved[a][budget][t] - achieved[b][budget][t] for t in ids])

    curves = {
        name: {
            str(budget): bootstrap(list(per_task.values())) for budget, per_task in by_budget.items()
        }
        for name, by_budget in achieved.items()
    }
    return {
        "audit_tasks": len(families),
        "H3a_SUB_random_main_effects_minus_leave_one_out": contrast(
            "random_main_effects", "leave_one_out", "SUB"
        ),
        "H3b_AND_leave_one_out_minus_random_main_effects": contrast(
            "leave_one_out", "random_main_effects", "AND"
        ),
        "H3d_PAIR_leave_one_out_minus_add_one_in": contrast("leave_one_out", "add_one_in", "PAIR"),
        "H3c_reference_accuracy_by_budget": curves,
    }


# ---------- report ----------

def report(run_dir, k: int = 2, repeats: int = 200) -> dict:
    tasks, records = load(run_dir)
    indexed = index_records(records, tasks)
    effects = sharing_effects(tasks, indexed)
    choices = sharing_choices(tasks, records, indexed, k)
    audit = estimator_audit(tasks, indexed, k, repeats=repeats)
    h1b = effects["E1_effect_of_sharing_by_role"].get("distractor", {})
    h2a = choices["without_note"]["all"]["choice_gap_rule_minus_model"]
    h3a = audit["H3a_SUB_random_main_effects_minus_leave_one_out"]
    raw = {}
    if h1b.get("n"):  # predicted negative, so test the mirrored bootstrap tail
        raw["H1b"] = 1.0 - h1b["p_not_positive"] if h1b["mean"] < 0 else 1.0
    if h2a.get("n"):
        raw["H2a"] = h2a["p_not_positive"]
    if h3a.get("n"):
        raw["H3a"] = h3a["p_not_positive"]
    usage = defaultdict(lambda: [0, 0, 0, 0.0])
    for r in records:
        u = usage[r["key"]["role"]]
        u[0] += 1
        u[1] += r["input_tokens"]
        u[2] += r["output_tokens"]
        u[3] += r["cost_usd"]
    return {
        "tasks": len(tasks),
        "tasks_by_family": dict(Counter(t.structure.family for t in tasks.values())),
        "reference_conditions": baselines(tasks, indexed),
        "effects_of_sharing": effects,
        "sharing_choices": choices,
        "estimator_audit": audit,
        "confirmatory": {
            "one_sided_p": raw,
            "holm_adjusted_p": holm(raw),
            "H2a_threshold_met": bool(
                h2a.get("n") and h2a["mean"] >= 0.10 and h2a["low"] > 0
            ),
        },
        "usage_by_role": {
            role: {"calls": c, "input_tokens": i, "output_tokens": o, "cost_usd": round(usd, 4)}
            for role, (c, i, o, usd) in usage.items()
        },
        "total_cost_usd": round(sum(r["cost_usd"] for r in records), 4),
    }


def widths(run_dir) -> dict:
    """Half-widths of the 95% intervals on E1 by role, with no estimates."""
    tasks, records = load(run_dir)
    effects = sharing_effects(tasks, index_records(records, tasks))
    return {
        group: {"tasks": b["n"], "half_width": (b["high"] - b["low"]) / 2}
        for group, b in effects["E1_effect_of_sharing_by_role"].items()
        if b.get("n")
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir")
    parser.add_argument("--widths", action="store_true")
    parser.add_argument("--exploratory", action="store_true")
    parser.add_argument("--k", type=int, default=2)
    args = parser.parse_args()
    if args.exploratory:
        result = exploratory(args.run_dir, args.k)
    elif args.widths:
        result = widths(args.run_dir)
    else:
        result = report(args.run_dir, args.k)
    print(json.dumps(result, indent=2))



# ---------- exploratory: not pre-specified, written after the main run ----------

def exploratory(run_dir, k: int = 2) -> dict:
    """Descriptive follow-ups written after seeing the main-run report. Nothing here was
    pre-specified; treat every number as a lead to check, not a test."""
    from .gates import leak_test

    tasks, records = load(run_dir)
    indexed = index_records(records, tasks)
    tasks = {tid: task for tid, task in tasks.items() if indexed[tid]}
    families = sorted({t.structure.family for t in tasks.values()})

    sent = defaultdict(dict)  # (task, note, rep) -> reader -> forwarded facts
    holders, forwards = Counter(), Counter()
    for r in records:
        key = r["key"]
        if key["role"] != "sender" or key["task"] not in tasks:
            continue
        task = tasks[key["task"]]
        s = task.structure
        fids = forwarded(task, r, k)
        sent[(key["task"], key["note"], key["rep"])][key["reader"]] = fids
        for fid in task.reader_fids(key["reader"]):
            cell = (s.family, key["note"], group_of(s, bit_of(s, fid, key["reader"])))
            holders[cell] += 1
            forwards[cell] += fid in fids
    forward_rate = defaultdict(dict)
    for (family, note, group), n in sorted(holders.items()):
        label = f"{family}_{'with' if note else 'without'}_note"
        forward_rate[label][group] = forwards[(family, note, group)] / n

    lead_correct = {}
    for tid in tasks:
        for key, value, _ in indexed[tid].get("chosen", []):
            lead_correct[(tid, key["note"], key["rep"])] = value
    by_distractors = defaultdict(list)
    common_reached, halves = defaultdict(list), defaultdict(list)
    for (tid, note, rep), per_reader in sent.items():
        if len(per_reader) < 2 or (tid, note, rep) not in lead_correct:
            continue
        s = tasks[tid].structure
        both = [fid for fids in per_reader.values() for fid in fids]
        count = sum(s.fact_by_id[fid].role == DISTRACTOR for fid in both)
        by_distractors[(note, count)].append(lead_correct[(tid, note, rep)])
        if s.family == "COM":
            common_reached[note].append(float("c" in both))
        if s.family == "PAIR":
            halves[note].append(sum(fid.startswith("k") for fid in both))

    def paired(first, second, ids):
        return bootstrap([diff(first(t), second(t)) for t in ids])

    note_effect = {}
    for family in ["all"] + families:
        ids = [t for t in tasks if family == "all" or tasks[t].structure.family == family]
        note_effect[family] = paired(
            lambda t: condition_mean(indexed[t], "chosen", True),
            lambda t: condition_mean(indexed[t], "chosen", False),
            ids,
        )

    usage = defaultdict(lambda: [0, 0, 0])
    for r in records:
        u = usage[r["key"]["role"]]
        u[0] += 1
        u[1] += r["input_tokens"]
        u[2] += r["output_tokens"]
    per_call = {role: ((i + o) / c, r_cost(i, o) / c) for role, (c, i, o) in usage.items()}

    def answer(roles: dict[str, int]):
        if any(role not in per_call for role in roles):
            return None
        return {
            "tokens": round(sum(per_call[role][0] * n for role, n in roles.items())),
            "usd": sum(per_call[role][1] * n for role, n in roles.items()),
        }

    ids = list(tasks)
    return {
        "note": "Exploratory. Not pre-specified. Written after the main-run report was read.",
        "tasks": len(tasks),
        "leak_test_p": leak_test(records, tasks),
        "reference_conditions_by_family": {
            family: {
                name: bootstrap(
                    [
                        condition_mean(indexed[t], name)
                        for t in ids
                        if tasks[t].structure.family == family
                    ]
                )["mean"]
                for name in ("none", "full", "oracle", "solo_all")
            }
            for family in families
        },
        "full_sharing_minus_one_agent_with_everything": paired(
            lambda t: condition_mean(indexed[t], "full"),
            lambda t: condition_mean(indexed[t], "solo_all"),
            ids,
        ),
        "share_of_holders_who_forward_each_kind_of_finding": forward_rate,
        "model_chosen_accuracy_by_distractors_forwarded": {
            f"{'with' if note else 'without'}_note_{count}_distractors": {
                "team_runs": len(values),
                "accuracy": sum(values) / len(values),
            }
            for (note, count), values in sorted(by_distractors.items())
        },
        "COM_common_fact_reaches_lead": {
            ("with_note" if note else "without_note"): sum(v) / len(v)
            for note, v in sorted(common_reached.items())
        },
        "PAIR_halves_forwarded_0_1_2": {
            ("with_note" if note else "without_note"): [v.count(n) / len(v) for n in (0, 1, 2)]
            for note, v in sorted(halves.items())
        },
        "coverage_note_effect_on_model_chosen_accuracy": note_effect,
        "per_answer": {
            "one_agent_with_everything": answer({"solo": 1}),
            "team_full_sharing": answer({"reader": 2, "lead": 1}),
            "team_model_chosen": answer({"reader": 2, "sender": 2, "lead": 1}),
        },
    }


def r_cost(input_tokens: int, output_tokens: int, model: str = "claude-haiku-5-5") -> float:
    from .llm import PRICES

    price_in, price_out = PRICES[model]
    return (input_tokens * price_in + output_tokens * price_out) / 1e6


if __name__ == "__main__":
    main()


# ---------- follow-up checks requested by review, 2026-11-30 (exploratory) ----------

def audit_baselines(run_dir, k: int = 2) -> dict:
    """Offline baselines on the audit cases, from stored outcomes only. No model calls.

    Convention: each audit case has every sharing pattern run six times. Replicates 0-2
    are the ESTIMATOR half; replicates 3-5 are the REFERENCE half. Every accuracy below
    is a pattern's mean over the reference half, so nothing is scored on outcomes that
    were used to choose it.

    Budgets in the estimator audit are RESAMPLED OUTCOME DRAWS: an estimator "spending"
    a call draws, with replacement, one of the three stored estimator-half outcomes for
    that pattern. No new model observation is acquired at any budget."""
    import itertools

    from .structure import local_rule_mask, oracle_mask

    tasks, records = load(run_dir)
    indexed = index_records(records, tasks)
    rows = {}
    for tid, task in tasks.items():
        s = task.structure
        tables = audit_tables(indexed[tid], s.n)
        if tables is None:
            continue
        pool, reference = tables
        estimate = [sum(p) / len(p) for p in pool]
        bits = [s.reader_bits(r) for r in READERS]
        exactly_two = [sum(1 << b for b in a) | sum(1 << b for b in c)
                       for a in itertools.combinations(bits[0], 2) for c in itertools.combinations(bits[1], 2)]
        at_most_two = feasible_masks(s, k)

        def chosen_masks(note):
            return [key["mask"] for key, _, _ in indexed[tid].get("chosen", []) if key.get("note") == note]

        def rule_masks(note):
            return [key["mask"] for key, _, _ in indexed[tid].get("rule", []) if key.get("note") == note]

        def ref(masks):
            return sum(reference[m] for m in masks) / len(masks) if masks else None

        rows[tid] = {
            "family": s.family,
            "none": reference[0],
            "everything": reference[(1 << s.n) - 1],
            "random_exactly_two_each": ref(exactly_two),
            "model_chosen_without_note": ref(chosen_masks(False)),
            "model_chosen_with_note": ref(chosen_masks(True)),
            "structural_rule_without_note": ref(rule_masks(False)),
            "structural_rule_with_note": ref(rule_masks(True)),
            "structural_oracle": reference[oracle_mask(s, k)],
            # Chosen on the estimator half, scored on the reference half: unbiased.
            "empirical_selector_exactly_two": reference[max(exactly_two, key=lambda m: (estimate[m], -m))],
            "empirical_selector_at_most_two": reference[max(at_most_two, key=lambda m: (estimate[m], -bin(m).count("1"), -m))],
            # Chosen and scored on the SAME reference half: biased upward by selection.
            "retrospective_max_at_most_two": max(reference[m] for m in at_most_two),
            "retrospective_max_exactly_two": max(reference[m] for m in exactly_two),
            # The same conditions as separately recorded (three lead calls each), for comparison.
            "recorded_model_chosen_without_note": condition_mean(indexed[tid], "chosen", False),
            "recorded_structural_rule_without_note": condition_mean(indexed[tid], "rule", False),
            "recorded_structural_oracle": condition_mean(indexed[tid], "oracle"),
        }
    names = [n for n in next(iter(rows.values())) if n != "family"]
    families = sorted({r["family"] for r in rows.values()})

    def table(ids):
        return {name: bootstrap([rows[t][name] for t in ids]) for name in names}

    ids = list(rows)
    return {
        "note": "Exploratory follow-up, 2026-11-30. Stored outcomes only; reference half = replicates 3-5.",
        "audit_cases": len(rows),
        "patterns_exactly_two_each": 36,
        "patterns_at_most_two_each": 121,
        "all": table(ids),
        "by_family": {f: table([t for t in ids if rows[t]["family"] == f]) for f in families},
        "contrasts_all": {
            "model_chosen_minus_random": bootstrap([rows[t]["model_chosen_without_note"] - rows[t]["random_exactly_two_each"] for t in ids]),
            "structural_rule_minus_model_chosen": bootstrap([rows[t]["structural_rule_without_note"] - rows[t]["model_chosen_without_note"] for t in ids]),
            "retrospective_max_minus_empirical_selector": bootstrap([rows[t]["retrospective_max_at_most_two"] - rows[t]["empirical_selector_at_most_two"] for t in ids]),
            "retrospective_max_minus_structural_oracle": bootstrap([rows[t]["retrospective_max_at_most_two"] - rows[t]["structural_oracle"] for t in ids]),
        },
    }


def reader_output_counts(run_dir) -> dict:
    """How the same model, as reader, annotated each kind of finding, counting exactly
    one accepted extraction per task and reader (retried attempts are excluded)."""
    tasks, records = load(run_dir)
    accepted = {}
    for r in records:
        key = r["key"]
        if key["role"] != "reader" or not r["valid"]:
            continue
        task = tasks[key["task"]]
        wanted = sorted(task.passage_ids[f] for f in task.reader_fids(key["reader"]))
        got = sorted(f["passage_id"].strip("[]") for f in r["parsed"]["findings"])
        slot = (key["task"], key["reader"])
        if got == wanted and (slot not in accepted or key["attempt"] < accepted[slot]["key"]["attempt"]):
            accepted[slot] = r
    counts = defaultdict(lambda: {"findings": 0, "matches_plan": 0, "says_rules_out_nothing": 0})
    for (tid, _), r in accepted.items():
        task = tasks[tid]
        for finding in r["parsed"]["findings"]:
            fid = task.fid_of_passage(finding["passage_id"].strip("[]"))
            fact = task.structure.fact_by_id[fid]
            c = counts[fact.role]
            c["findings"] += 1
            c["matches_plan"] += set(finding["rules_out"]) == {cause_id(x) for x in fact.elim}
            c["says_rules_out_nothing"] += not finding["rules_out"]
    reader_records = sum(1 for r in records if r["key"]["role"] == "reader")
    return {"tasks": len(tasks), "reader_slots": len(accepted), "reader_records_including_retries": reader_records,
            "by_role": {role: dict(c) for role, c in sorted(counts.items())}}
