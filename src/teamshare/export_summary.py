"""The few figures the demo's overview page shows, each read from a recorded result."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPO_URL = "https://github.com/abakhaty/hunch-or-proof-multi-agent-framework"
RESEARCH_REPO_URL = "https://github.com/abakhaty/multi-agent-eval"


def build(data: dict) -> dict:
    cond = {c["id"]: c for c in data["conditions"]}
    kinds = {k["kind"]: k for k in data["kinds"]}
    diag = json.loads((ROOT / "runs/diagnostic/report.json").read_text())
    told = "annotations=False,instruction=explicit"
    keep = lambda b: {k: b[k] for k in ("mean", "low", "high")}
    out = {
        "repo": REPO_URL, "researchRepo": RESEARCH_REPO_URL,
        "study1": {
            "cases": data["meta"]["tasks"], "followupCases": data["meta"]["followupTasks"],
            "calls": data["meta"]["calls"],
            "rows": [
                {"id": "none", "label": "Nothing passed on", **keep(cond["none"])},
                {"id": "chosen", "label": "Agents choose what to pass on", **keep(cond["chosen"])},
                {"id": "told", "label": "Agents choose, after four sentences on how", **keep(diag["accuracy"][told])},
                {"id": "rule", "label": "A simple rule chooses: checked facts first, never a guess", **keep(cond["rule"])},
                {"id": "full", "label": "Everything passed on (no limit)", **keep(cond["full"])},
            ],
            "hunchSent": kinds["distractor"]["sent"]["without"]["mean"],
            "hunchSentTold": diag["hunch_forwarding_rate"][told]["mean"],
            "readerMarked": data["meta"]["readerMarkedHunch"],
            "annotations": keep(diag["effect_of_annotations_neutral_instruction"]),
            "instruction": keep(diag["effect_of_explicit_instruction_no_annotations"]),
            "breakeven": data["followup"]["statements"]["unstated"]["breakeven"],
            "sharedDocReach": data["gap"]["comReach"],
        },
    }
    training = data.get("training")
    if training:
        rows = {r["id"]: r for r in training["datasets"]["test"]["rows"]}
        diffs = {d["label"]: d for d in training["differences"]}
        pick = lambda label: keep(diffs[label])
        out["study2"] = {
            "model": training["meta"]["model"].split("/")[-1],
            "rows": [{"id": i, "label": label, **keep(rows[i]["familiar"])} for i, label in (
                ("base", "Untrained"), ("guided", "Untrained, told how to choose"),
                ("team", "Trained with a shared team reward"), ("cf", "Trained with counterfactual credit"),
                ("oracle", "Reference that knows the answer key"))],
            "teamVsUntrained": pick("Team reward minus untrained, test cases"),
            "cfVsUntrained": pick("Counterfactual minus untrained, test cases"),
            "cfVsTeam": pick("Counterfactual minus team reward, test cases, final checkpoints"),
            "cfVsTeamSelected": pick("Counterfactual minus team reward, test cases, checkpoints picked on validation (the comparison fixed in advance)"),
            "teamVsTold": pick("Team reward minus untrained model told how to choose, test cases"),
            "newStructures": pick("Team reward minus untrained, new structures"),
            "toldVsUntrained": pick("Untrained model told how to choose minus untrained, test cases"),
            "decisions": dict((r[0], r[1:]) for r in training["compute"])["Decisions trained on"],
        }
    replay = next((p for p in (ROOT / "framework/validation/first_study_replay.json",
                               ROOT.parent / "validation/first_study_replay.json") if p.exists()), None)
    if replay:
        out["audit"] = json.loads(replay.read_text())
    return out
