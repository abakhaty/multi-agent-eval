"""Build the public demo from recorded runs.

    python -m teamshare.export_demo

Reads runs/main and runs/followup, writes site/data.json, and injects that data into
site/template.html to produce two files with identical content:
  site/index.html     a complete page for any static host
  site/artifact.html  the same page without the outer document tags

Nothing here calls a model. Every number on the page comes from the logs.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from . import analysis as A
from . import followup as F
from .structure import DISTRACTOR, READERS, local_rule_mask, oracle_mask
from .task import cause_id

ROOT = Path(__file__).resolve().parents[2]
SITE = ROOT / "site"

# Plain-language names for kinds of finding. The two "adds nothing new" groups from the
# analysis are merged here.
KINDS = {
    "unique": "Decisive and needed",
    "substitute": "Decisive, and the other analyst holds an equivalent",
    "common": "Decisive, needed, and held by both analysts",
    "pair": "Half of a pair: rules something out only with the other half",
    "resolver": "Corrects a misleading fact the other analyst holds",
    "redundant": "Decisive but adds nothing new",
    "distractor": "A hunch: suggests a cause, rules nothing out",
    "misleading": "Misleading: appears to rule out the true cause",
}
FAMILY_LABELS = {
    "AND": "Every decisive fact is needed",
    "SUB": "Two analysts hold equivalent facts",
    "COM": "A needed fact is held by both",
    "CONF": "One fact is misleading",
    "PAIR": "Two facts only work together",
}
ESTIMATORS = {
    "leave_one_out": "Leave one out",
    "add_one_in": "One at a time",
    "random_difference": "Random patterns",
    "random_pairwise": "Random patterns with pair terms",
    "random_main_effects": "Random patterns, regression",
    "shapley_permutations": "Sampled orderings (Shapley)",
}


def kind_of(structure, bit: int) -> str:
    group = A.group_of(structure, bit)
    return "redundant" if group in ("unique_dominated", "common_dominated") else group


def stat(b: dict) -> dict:
    return {"mean": b["mean"], "low": b["low"], "high": b["high"], "n": b["n"]}


def case_export(task, records, indexed, k: int) -> dict:
    """Everything needed to replay one audit task: every pattern's recorded answers."""
    s, tid = task.structure, task.task_id
    findings = {}
    for r in records:
        key = r["key"]
        if key["role"] == "reader" and key["task"] == tid and r["valid"]:
            by_pid = {f["passage_id"].strip("[]"): f for f in r["parsed"]["findings"]}
            wanted = {task.passage_ids[f] for f in task.reader_fids(key["reader"])}
            if set(by_pid) != wanted:
                continue  # a failed attempt; the runner retried
            for fid in task.reader_fids(key["reader"]):
                findings[f"{key['reader']}:{fid}"] = by_pid[task.passage_ids[fid]]
    out_findings = []
    for bit, finding in enumerate(s.findings):
        fact = s.fact_by_id[finding.fid]
        written = findings[finding.key]
        doc = "common" if len(fact.holders) > 1 else finding.reader
        out_findings.append(
            {
                "key": finding.key,
                "reader": finding.reader,
                "kind": kind_of(s, bit),
                "text": written["text"],
                "passage": task.passages[finding.fid],
                "doc": task.doc_titles[doc],
                "rulesOut": sorted(fact.elim),
                "about": sorted(fact.about),
                "readerSaid": sorted(int(c[1:]) - 1 for c in written["rules_out"]),
            }
        )
    # Order findings as each analyst saw them.
    order = {f"{r}:{fid}": i for r in READERS for i, fid in enumerate(task.reader_fids(r))}
    answers = defaultdict(dict)
    for key, _, r in indexed[tid].get("randomized", []):
        answers[key["mask"]][key["rep"]] = int(r["parsed"]["cause"][1:]) if r["valid"] else 0
    patterns = ["".join(str(answers[m].get(rep, 0)) for rep in range(6)) for m in range(1 << s.n)]
    remaining = []
    for mask in range(1 << s.n):
        fids = {f.fid for i, f in enumerate(s.findings) if mask >> i & 1}
        remaining.append(sum(1 << c for c in s.remaining(fids)))

    def runs(condition: str, note: bool):
        rows = sorted(
            (key["rep"], key["mask"], int(r["parsed"]["cause"][1:]) if r["valid"] else 0)
            for key, _, r in indexed[tid].get(condition, [])
            if key.get("note") == note
        )
        return [{"mask": mask, "answer": answer} for _, mask, answer in rows]

    return {
        "id": tid,
        "family": s.family,
        "label": FAMILY_LABELS[s.family],
        "company": task.company,
        "situation": task.situation,
        "question": task.question,
        "causes": task.causes,
        "truth": s.c_true,
        "findings": out_findings,
        "order": [order[f["key"]] for f in out_findings],
        "patterns": patterns,
        "remaining": remaining,
        "oracle": oracle_mask(s, k),
        "chosen": {"without": runs("chosen", False), "with": runs("chosen", True)},
        "rule": {"without": runs("rule", False), "with": runs("rule", True)},
    }


def kinds_export(tasks, records, indexed, k: int) -> list[dict]:
    """For each kind of finding: what delivering it is worth, and how often its holder
    forwarded it."""
    worth = defaultdict(list)
    for tid, task in tasks.items():
        outcomes = A.pattern_outcomes(indexed[tid])
        per = defaultdict(list)
        for bit in range(task.structure.n):
            value = A.effect(outcomes, bit)
            if value is not None:
                per[kind_of(task.structure, bit)].append(value)
        for kind, values in per.items():
            worth[kind].append(sum(values) / len(values))
    sent = {False: defaultdict(lambda: defaultdict(list)), True: defaultdict(lambda: defaultdict(list))}
    for r in records:
        key = r["key"]
        if key["role"] != "sender":
            continue
        task = tasks[key["task"]]
        s = task.structure
        fids = A.forwarded(task, r, k)
        for fid in task.reader_fids(key["reader"]):
            kind = kind_of(s, A.bit_of(s, fid, key["reader"]))
            sent[key["note"]][kind][key["task"]].append(float(fid in fids))
    rows = []
    for kind, label in KINDS.items():
        rows.append(
            {
                "kind": kind,
                "label": label,
                "worth": stat(A.bootstrap(worth[kind])),
                "sent": {
                    name: stat(A.bootstrap([sum(v) / len(v) for v in sent[note][kind].values()]))
                    for name, note in (("without", False), ("with", True))
                },
            }
        )
    return rows


def reader_marked() -> list[int]:
    """[hunch findings the reader marked as ruling nothing out, hunch findings], counting
    one accepted reading per case and analyst (retried reader calls are excluded)."""
    counts = A.reader_output_counts(ROOT / "runs/main")["by_role"]["distractor"]
    return [counts["says_rules_out_nothing"], counts["findings"]]


def audit_rows() -> dict:
    """Offline baselines on the fully-run cases (follow-up of 2026-11-30)."""
    b = A.audit_baselines(ROOT / "runs/main")
    labels = [
        ("none", "No findings reach the lead", "none"),
        ("random", "Two findings each, chosen at random (36 patterns)", "random_exactly_two_each"),
        ("model", "The model's own choice", "model_chosen_without_note"),
        ("rule", "Benchmark rule, with privileged annotations", "structural_rule_without_note"),
        ("selector", "Best set, chosen on half the outcomes and scored on the other half", "empirical_selector_at_most_two"),
        ("oracle", "Best set by the case's plan", "structural_oracle"),
        ("hindsight", "Best set in hindsight (chosen and scored on the same outcomes)", "retrospective_max_at_most_two"),
    ]
    return {"cases": b["audit_cases"],
            "rows": [{"id": i, "label": label, **stat(b["all"][key])} for i, label, key in labels]}


def bland_rate() -> float:
    """Share of holders who forwarded a distractor in pilot 1, where distractors were
    neutral. Exploratory, from 19 discarded tasks."""
    extra = json.loads((ROOT / "runs/pilot/exploratory.json").read_text())
    rates = [
        v["distractor"]
        for v in extra["share_of_holders_who_forward_each_kind_of_finding"].values()
        if "distractor" in v
    ]
    return sum(rates) / len(rates)


def build_data(k: int = 2) -> dict:
    tasks, records = A.load(ROOT / "runs/main")
    indexed = A.index_records(records, tasks)
    report = json.loads((ROOT / "runs/main/report.json").read_text())
    extra = json.loads((ROOT / "runs/main/exploratory.json").read_text())
    follow = json.loads((ROOT / "runs/followup/report.json").read_text())

    # Showcase cases: the first audit task of each family by index. Not hand-picked.
    cases = []
    for name in sorted(t for t in tasks if t.startswith("audit")):
        family = tasks[name].structure.family
        if family not in {c["family"] for c in cases}:
            cases.append(case_export(tasks[name], records, indexed, k))

    ref = report["reference_conditions"]
    choice = report["sharing_choices"]
    conditions = [
        ("none", "No findings reach the lead", ref["none"]),
        ("independent", "Each analyst answers alone; the more confident answer wins", ref["independent_agents_combined"]),
        ("half", "One agent with half the documents", ref["solo_half"]),
        ("chosen", "Analysts choose two findings each (the model's own choice)", choice["without_note"]["all"]["accuracy_model_chosen"]),
        ("rule", "Benchmark rule: decisive facts first, never a hunch (privileged annotations)", choice["without_note"]["all"]["accuracy_rule_based"]),
        ("solo", "One agent with every document", ref["solo_all"]),
        ("full", "Every finding reaches the lead", ref["full"]),
        ("oracle", "Best two findings each by the case's plan (oracle)", ref["oracle"]),
    ]

    achieved, families = A.audit_values(tasks, indexed, k)
    estimators = {}
    for scope in ["All"] + sorted(set(families.values())):
        ids = [t for t, f in families.items() if scope in ("All", f)]
        estimators[scope] = {
            "tasks": len(ids),
            "best": sum(achieved["best_possible_under_limit"][0][t] for t in ids) / len(ids),
            "series": {
                name: [sum(achieved[name][b][t] for t in ids) / len(ids) for b in A.BUDGETS]
                for name in ESTIMATORS
            },
        }

    statements = {}
    for name in F.STATEMENTS:
        curves = follow["accuracy_by_reliability"][name]
        statements[name] = {
            "forward": {
                key: stat(value)
                for key, value in follow["forwarding_rate_of_suggestive_fact"][name].items()
            },
            "curves": {
                policy: [
                    {"p": float(p), "mean": v["mean"], "low": v["interval"][0], "high": v["interval"][1]}
                    for p, v in sorted(curves[policy].items(), key=lambda item: float(item[0]))
                ]
                for policy in F.POLICIES
            },
            "breakeven": follow["break_even_reliability"][name][
                "forward_suggestion_first_overtakes_hard_evidence_only"
            ],
        }

    by_family = {
        family: {
            name: {
                "chosen": stat(choice[name][family]["accuracy_model_chosen"]),
                "rule": stat(choice[name][family]["accuracy_rule_based"]),
            }
            for name in ("without_note", "with_note")
        }
        for family in FAMILY_LABELS
    }
    distractor = sum(1 for t in tasks.values() for f in t.structure.facts if f.role == DISTRACTOR)
    return {
        "meta": {
            "tasks": report["tasks"],
            "followupTasks": follow["base_tasks_complete"],
            "calls": sum(
                sum(1 for _ in open(ROOT / run / "calls.jsonl")) for run in ("runs/main", "runs/followup")
            ),
            "readerMarkedHunch": reader_marked(),
            "blandForwardRate": bland_rate(),
            "distractorPassages": distractor,
            "leakP": extra["leak_test_p"],
        },
        "causeIds": [cause_id(i) for i in range(6)],
        "kindLabels": KINDS,
        "familyLabels": FAMILY_LABELS,
        "cases": cases,
        "conditions": [{"id": i, "label": label, **stat(b)} for i, label, b in conditions],
        "kinds": kinds_export(tasks, records, indexed, k),
        "byFamily": by_family,
        "gap": {
            "choice": stat(choice["without_note"]["all"]["choice_gap_rule_minus_model"]),
            "information": stat(choice["without_note"]["all"]["information_gap_oracle_minus_rule"]),
            "noteCOM": stat(extra["coverage_note_effect_on_model_chosen_accuracy"]["COM"]),
            "comReach": extra["COM_common_fact_reaches_lead"],
            "pairHalves": extra["PAIR_halves_forwarded_0_1_2"],
        },
        "followup": {
            "statements": statements,
            "f1": stat(follow["F1_replication_rule_minus_model_when_suggestions_are_false"]),
            "f2": stat(follow["F2_forwarding_rate_told_reliable_minus_told_unreliable"]),
            "f4": stat(follow["F4_forwarding_rate_true_version_minus_false_version"]),
            "stated": {
                name: {
                    "reliability": d["reliability"],
                    "chosen": stat(d["chosen"]),
                    "rule_hard": stat(d["rule_hard"]),
                    "rule_soft": stat(d["rule_soft"]),
                    "untold": d["same_reliability_without_being_told"]["chosen"]["mean"],
                }
                for name, d in follow["at_stated_reliability"].items()
            },
        },
        "estimators": {"budgets": list(A.BUDGETS), "labels": ESTIMATORS, "scopes": estimators},
        "auditBaselines": audit_rows(),
        "tests": {
            "h1e": stat(
                report["effects_of_sharing"]["distractor_effect_when_suggested_cause_already_ruled_out"]
            ),
            "h3a": stat(report["estimator_audit"]["H3a_SUB_random_main_effects_minus_leave_one_out"]),
            "h3d": stat(report["estimator_audit"]["H3d_PAIR_leave_one_out_minus_add_one_in"]),
        },
        "e2": {k2: stat(v) for k2, v in report["effects_of_sharing"]["E2_interactions"].items()},
        "e3": report["effects_of_sharing"]["E3_accuracy_by_ideal_value"],
    }


def main() -> None:
    import sys

    SITE.mkdir(exist_ok=True)
    if "--page-only" in sys.argv:  # reuse site/data.json; only rebuild the HTML
        text = (SITE / "data.json").read_text()
        data = json.loads(text)
    else:
        data = build_data()
        text = json.dumps(data, separators=(",", ":"))
        (SITE / "data.json").write_text(text)
    # The training section is rebuilt on every run: it reads only small episode files.
    from . import export_training

    if (export_training.TEAM / "report.json").exists() and (export_training.CF / "report.json").exists():
        data["training"] = export_training.build()
        text = json.dumps(data, separators=(",", ":"))
        (SITE / "data.json").write_text(text)
    doc = lambda head, body: (
        '<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n'
        + head + "</head>\n<body>\n" + body + "\n</body>\n</html>\n")
    # The detailed page is the appendix. It is a complete document, served beside the
    # overview both as an artifact file and from the repository.
    template = SITE / "template.html"
    if template.exists():
        head, body = template.read_text().split("<!--BODY-->")
        body = body.replace("/*DATA*/null", text.replace("</", "<\\/"))
        (SITE / "appendix.html").write_text(doc(head, body))
    # The overview page: artifact.html is published as the artifact, index.html is the
    # same page as a complete document.
    main_template = SITE / "main.template.html"
    if main_template.exists():
        from . import export_summary

        summary = json.dumps(export_summary.build(data), separators=(",", ":")).replace("</", "<\\/")
        head, body = main_template.read_text().split("<!--BODY-->")
        body = body.replace("/*SUMMARY*/null", summary)
        (SITE / "artifact.html").write_text(head + body)
        (SITE / "index.html").write_text(doc(head, body))
    print(f"data.json: {len(text) / 1024:.0f} KB, {len(data['cases'])} cases")


if __name__ == "__main__":
    main()
