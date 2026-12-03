"""Data for the demo's training section, built only from recorded runs.

Everything here is read from `runs/train/pilot-team-s0` and `runs/train/pilot-cf-s0`:
episode records written by the evaluator on the GPU host, and the two run reports. No
number is typed in by hand.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from .train.report import NEW_STRUCTURES, bootstrap

ROOT = Path(__file__).resolve().parents[2]
TEAM, CF = ROOT / "runs/train/pilot-team-s0", ROOT / "runs/train/pilot-cf-s0"
VARIANTS = ("familiar", "redistributed")
SUITE_LABELS = {
    "familiar": "Training structure, fresh cases",
    "familiar-new-types": "Training structure, new cause types",
    "triple": "New: one item rules out three causes",
    "no-pair": "New: no pair at all",
    "conflict": "New: a misleading source and its correction",
    "dual": "New: two pairs",
    "four-investigators": "Four investigators",
}
KIND_LABELS = {
    "eliminator": "Decisive: rules causes out by itself",
    "pair": "Half of a pair: rules a cause out only with its other half",
    "hunch": "A hunch: suggests a cause, rules nothing out",
    "neutral": "Irrelevant",
    "misleading": "Misleading: appears to rule out the true cause",
    "resolver": "Correction to the misleading source",
}


def rows_of(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line] if path.exists() else []


def table_of(rows: list[dict]) -> dict:
    """condition -> (suite, variant, case) -> episode record."""
    out: dict = defaultdict(dict)
    for row in rows:
        if "variant" not in row:
            continue
        suite, _, condition = row["condition"].rpartition("/")
        out[condition][(suite or "test", row["variant"], row["case_id"])] = row
    return out


def stat(values: list[float]) -> dict:
    b = bootstrap(values)
    return {"mean": b["mean"], "low": b["low"], "high": b["high"], "n": b["n"]}


def by_variant(table: dict, suites) -> dict:
    return {v: stat([r["reward"] for (s, vv, _), r in sorted(table.items()) if vv == v and s in suites]) for v in VARIANTS}


def paired(a: dict, b: dict, suites) -> dict:
    """a minus b, a case's two allocations averaged first so the case is the unit."""
    cases = defaultdict(list)
    for key, row in a.items():
        if key[0] in suites and key in b:
            cases[(key[0], key[2])].append(row["reward"] - b[key]["reward"])
    return stat([sum(v) / len(v) for _, v in sorted(cases.items())])


def describe(step: dict) -> dict:
    who, action = f"I{step['agent'] + 1}", step["action"]
    if not step["valid"]:
        return {"who": who, "kind": "invalid", "text": f"Invalid action, turn lost ({step['error']})."}
    kind = action["action"]
    if kind == "inspect":
        text = f"Reads source {action['source']}."
    elif kind == "send":
        ruled = ", ".join(action["rules_out"]) or "nothing"
        text = f"Posts from {action['source']}: “{action['finding']}” Says it rules out: {ruled}."
    elif kind == "request":
        text = f"Asks {action['to']} what they hold about {action['about']}."
    elif kind == "reply":
        said = action.get("finding") or "nothing relevant"
        text = f"Replies privately to {action['request']}: “{said}”"
    else:
        text = "Passes."
    return {"who": who, "kind": kind, "text": text}


def answer_of(text: str) -> str | None:
    from .train.env import parse_answer

    return parse_answer(text)


def build() -> dict:
    base_file = table_of(rows_of(TEAM / "episodes-test-adapter-best.jsonl"))
    prompted = table_of(rows_of(TEAM / "episodes-prompted-adapter-best.jsonl"))
    test = {
        "none": base_file["none"], "base": base_file["team_base_model"],
        "guided": prompted["team_base_model_with_guidance"], "rule": base_file["note_rule"],
        "team_best": base_file["team_trained_adapter"],
        "team": table_of(rows_of(TEAM / "episodes-test-adapter-last-only.jsonl"))["team_trained_adapter"],
        "cf_best": table_of(rows_of(CF / "episodes-test-adapter-best.jsonl"))["team_trained_adapter"],
        "cf": table_of(rows_of(CF / "episodes-test-adapter-last-only.jsonl"))["team_trained_adapter"],
        "oracle": base_file["oracle_reference"],
    }
    s_team = table_of(rows_of(TEAM / "episodes-structural-adapter-best.jsonl"))
    structural = {
        "base": s_team["team_base_model"], "rule": s_team["note_rule"], "team": s_team["team_trained_adapter"],
        "cf": table_of(rows_of(CF / "episodes-structural-adapter-best-only.jsonl"))["team_trained_adapter"],
        "oracle": s_team["oracle_reference"],
    }
    labels = {
        "none": "No findings posted", "base": "Untrained model",
        "guided": "Untrained model, told how to choose (five sentences)",
        "rule": "Simple rule: post what the reader notes say is decisive",
        "team": "Trained with a shared team reward", "cf": "Trained with counterfactual credit",
        "oracle": "Reference that knows the case plan",
    }
    order = ["none", "base", "guided", "rule", "team", "cf", "oracle"]

    def dataset(tables, suites, note):
        return {"note": note, "cases": len({(k[0], k[2]) for k in tables["base"] if k[0] in suites}),
                "rows": [{"id": i, "label": labels[i], **by_variant(tables[i], suites)} for i in order if i in tables]}

    reports = {name: json.loads((run / "report.json").read_text()) for name, run in (("team", TEAM), ("cf", CF))}
    compute = lambda key: [reports[r]["compute"][key] for r in ("team", "cf")]
    cases = {c["case_id"]: c for c in rows_of(TEAM / "cases-test.jsonl")}

    # Six test cases for the viewer, chosen by outcome pattern so the page can show
    # agreement and disagreement. This is a hand-picked set, not a sample.
    right = lambda t, cid: test[t][("test", "familiar", cid)]["reward"] == 1.0
    ids = sorted(cid for (_, v, cid) in test["base"] if v == "familiar")
    patterns = [
        ("Training helped", lambda c: not cases[c]["open"] and not right("base", c) and right("team", c) and right("cf", c)),
        ("Everyone right", lambda c: not cases[c]["open"] and right("base", c) and right("team", c) and right("cf", c)),
        ("Only the reference got it", lambda c: not cases[c]["open"] and not any(right(t, c) for t in ("base", "team", "cf")) and right("oracle", c)),
        ("Training hurt", lambda c: not cases[c]["open"] and right("base", c) and not right("team", c)),
        ("The two methods disagree", lambda c: not cases[c]["open"] and right("team", c) != right("cf", c)),
        ("Not enough evidence to be sure", lambda c: cases[c]["open"] and right("team", c) != right("base", c)),
    ]
    chosen: list[tuple[str, str]] = []
    for title, rule in patterns:
        pick = next((c for c in ids if rule(c) and c not in {x for _, x in chosen}), None)
        if pick:
            chosen.append((title, pick))
    viewer_policies = [("base", "Untrained model"), ("team", "Team reward"), ("cf", "Counterfactual credit"),
                       ("rule", "Simple rule"), ("oracle", "Reference")]

    def case_view(title: str, cid: str) -> dict:
        case = cases[cid]
        name = lambda i: f"H{i + 1}"
        investigators = [[{
            "source": f"S{i + 1}", "text": item["text"], "note": item["note"],
            "noteRulesOut": [name(c) for c in item["note_rules_out"]],
            "plan": KIND_LABELS[item["kind"]] + (
                "" if item["suggests"] is None else
                " (here it points at the true cause)" if item["suggests"] == case["truth"] else " (here it points at a false cause)"),
        } for i, item in enumerate(held)] for held in case["holdings"]]
        runs = {}
        for pid, _ in viewer_policies:
            ep = test[pid][("test", "familiar", cid)]
            runs[pid] = {
                "steps": [describe(s) for s in ep["steps"]],
                "board": [{"who": f"I{p['agent'] + 1}", "source": p["source"], "finding": p["finding"],
                           "rulesOut": p["rules_out"]} for p in ep["board"]],
                "lead": ep["lead_output"].strip(), "answer": answer_of(ep["lead_output"]), "correct": ep["reward"] == 1.0,
            }
        return {"id": cid, "title": title, "situation": case["situation"],
                "causes": [{"id": name(i), "text": t} for i, t in enumerate(case["causes"])],
                "truth": name(case["truth"]), "open": case["open"], "limits": case["limits"],
                "investigators": investigators, "runs": runs}

    new = set(NEW_STRUCTURES)
    all_suites = set(SUITE_LABELS)
    return {
        "meta": {
            "model": reports["team"]["config"]["model"], "reader": "Claude Haiku 5.5",
            "trainable": reports["team"]["trainable_parameters"], "frozen": reports["team"]["base_parameters_frozen"],
            "hours": reports["team"]["config"]["time_limit_s"] / 3600,
        },
        "datasets": {
            "test": dataset(test, {"test"}, "150 held-out cases of the kind seen in training. Trained rows are the final checkpoints."),
            "structures": dataset(structural, new, "160 cases built on four logical structures never seen in training. "
                                  "Trained rows are the checkpoints picked on validation cases; the prompted model was not run here."),
        },
        "differences": [
            {"label": "Counterfactual minus team reward, test cases, final checkpoints", **paired(test["cf"], test["team"], {"test"})},
            {"label": "Counterfactual minus team reward, test cases, checkpoints picked on validation (the comparison fixed in advance)",
             **paired(test["cf_best"], test["team_best"], {"test"})},
            {"label": "Counterfactual minus team reward, new structures", **paired(structural["cf"], structural["team"], new)},
            {"label": "Team reward minus untrained, test cases", **paired(test["team"], test["base"], {"test"})},
            {"label": "Counterfactual minus untrained, test cases", **paired(test["cf"], test["base"], {"test"})},
            {"label": "Team reward minus untrained, new structures", **paired(structural["team"], structural["base"], new)},
            {"label": "Counterfactual minus untrained, new structures", **paired(structural["cf"], structural["base"], new)},
            {"label": "Untrained model told how to choose minus untrained, test cases", **paired(test["guided"], test["base"], {"test"})},
            {"label": "Team reward minus untrained model told how to choose, test cases", **paired(test["team"], test["guided"], {"test"})},
            {"label": "Counterfactual minus untrained model told how to choose, test cases", **paired(test["cf"], test["guided"], {"test"})},
            {"label": "Team reward minus simple rule, new structures", **paired(structural["team"], structural["rule"], new)},
            {"label": "Counterfactual minus simple rule, new structures", **paired(structural["cf"], structural["rule"], new)},
        ],
        "compute": [
            ["Training steps completed", *[reports[r]["steps_done"] for r in ("team", "cf")]],
            ["Optimizer updates", *compute("updates")],
            ["Full episodes played", *compute("episodes")],
            ["Replayed branches", *compute("branches")],
            ["Investigator turns generated", *compute("agent_turns")],
            ["Decisions trained on", *compute("trained_decisions")],
            ["Seconds generating", *[round(x) for x in compute("rollout_s")]],
            ["Seconds optimising", *[round(x) for x in compute("optimizer_s")]],
        ],
        "suites": [{"id": s, "label": SUITE_LABELS[s],
                    "cases": len({k[2] for k in structural["base"] if k[0] == s}),
                    **{pid: by_variant(structural[pid], {s}) for pid in ("base", "rule", "team", "cf", "oracle")}}
                   for s in SUITE_LABELS if s in all_suites],
        "viewer": {"policies": [{"id": i, "label": l} for i, l in viewer_policies],
                   "cases": [case_view(title, cid) for title, cid in chosen]},
    }


if __name__ == "__main__":
    data = build()
    print(json.dumps({k: (v if k in ("meta", "compute") else None) for k, v in data.items()}, indent=1)[:900])
    for d in data["differences"]:
        print(f"{100 * d['mean']:+.1f} ({100 * d['low']:+.1f} to {100 * d['high']:+.1f}) n={d['n']}  {d['label']}")
    print([(c["title"], c["id"], {p: r["correct"] for p, r in c["runs"].items()}) for c in data["viewer"]["cases"]])
    print(len(json.dumps(data)) // 1024, "KB")
