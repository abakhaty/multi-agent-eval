"""Evaluate fixed policies on annotated cases through a local model server.

    python -m teamshare.train.baseline --cases val.jsonl --out runs/train/baseline-val \\
        --base-url http://localhost:8000/v1 --lead-model Qwen/Qwen3-4B-Instruct-2507 \\
        --policy-model Qwen/Qwen3-4B-Instruct-2507

Conditions, each on the familiar allocation and on the same evidence redistributed:
  full_evidence  one agent reads every item and answers. A competence check: failures
                 of communication mean nothing if this is low.
  none           the lead with an empty board.
  team           model investigators (the policy under test) and the fixed lead.
  note_rule      a rule that posts by the frozen reader notes; same inputs as the model.
  oracle         ORACLE REFERENCE: best posts chosen with full knowledge of the case.

`--policy-model` may name a served LoRA adapter. The name is written into every record,
so a result can be tied to the weights that produced it.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

from .cases import Case
from .env import ANSWER_FORMAT, Episode
from .io import load_cases, paired_redistribution
from .llm import Chat, parallel
from .policies import note_rule_policy, oracle_policy

FULL_SYSTEM = (
    "You are an investigator. Decide which candidate cause is true using the evidence "
    "below. Some evidence rules causes out; some only suggests a cause. " + ANSWER_FORMAT
)


def full_evidence_prompt(case: Case) -> list[dict]:
    causes = "\n".join(f"H{i + 1}: {text}" for i, text in enumerate(case.causes))
    items = sorted(case.items(), key=lambda x: int(x.eid[1:]))
    def line(x):
        ruled = ", ".join(f"H{c + 1}" for c in x.note_rules_out) or "nothing"
        return f"- {x.eid}: {x.text}\n  Reader note: {x.note} (rules out: {ruled})"

    evidence = "\n".join(line(x) for x in items)
    user = f"{case.situation}\n\nCandidate causes (exactly one is true):\n{causes}\n\nEvidence:\n{evidence}"
    return [{"role": "system", "content": FULL_SYSTEM}, {"role": "user", "content": user}]


def run_condition(case: Case, condition: str, policy_chat, lead_chat, seed: int) -> dict:
    episode = Episode(case, seed)
    tag = {"case": case.case_id, "variant": case.variant, "condition": condition}
    if condition == "full_evidence":
        answer = lead_chat(full_evidence_prompt(case), tag={**tag, "role": "solo"})
        return {**tag, "reward": episode.score(answer), "open": case.open}
    policy = {
        "team": lambda messages, ep: policy_chat(messages, tag={**tag, "role": "investigator", "turn": ep.turn}),
        "note_rule": note_rule_policy,
        "oracle": oracle_policy,
        "none": lambda messages, ep: '{"action": "pass"}',
    }[condition]
    while not episode.done:
        episode.act(policy(episode.observe(), episode))
    answer = lead_chat(episode.lead_prompt(), tag={**tag, "role": "lead"})
    record = episode.record()
    actions = Counter(step["action"]["action"] for step in record["steps"])
    return {
        **tag, "reward": episode.score(answer), "open": case.open, "lead_output": answer,
        "valid": sum(s["valid"] for s in record["steps"]) / len(record["steps"]),
        "actions": dict(actions), "posts": len(record["board"]),
        "reference_value": record["reference_value"], "record": record,
    }


def summarize(rows: list[dict]) -> dict:
    out: dict = {}
    for row in rows:
        key = f"{row['condition']}/{row['variant']}"
        cell = out.setdefault(key, {"n": 0, "reward": 0.0, "valid": 0.0, "reference": 0.0, "posts": 0,
                                    "closed_n": 0, "closed_reward": 0.0, "actions": Counter()})
        cell["n"] += 1
        cell["reward"] += row["reward"]
        cell["valid"] += row.get("valid", 1.0)
        cell["reference"] += row.get("reference_value", 0.0)
        cell["posts"] += row.get("posts", 0)
        cell["actions"].update(row.get("actions", {}))
        if not row["open"]:
            cell["closed_n"] += 1
            cell["closed_reward"] += row["reward"]
    return {
        key: {
            "episodes": c["n"],
            "accuracy": c["reward"] / c["n"],
            "accuracy_closed_cases": c["closed_reward"] / c["closed_n"] if c["closed_n"] else None,
            "valid_action_rate": c["valid"] / c["n"],
            "reference_value_of_posts": c["reference"] / c["n"],
            "posts_per_episode": c["posts"] / c["n"],
            "action_mix": dict(c["actions"]),
        }
        for key, c in sorted(out.items())
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cases", required=True, help="annotated cases (familiar allocation)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--lead-model", required=True)
    parser.add_argument("--policy-model", required=True)
    parser.add_argument("--conditions", default="full_evidence,none,team,note_rule,oracle")
    parser.add_argument("--policy-temperature", type=float, default=0.0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=48)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cases = load_cases(args.cases)
    cases = cases[: args.limit] if args.limit else cases
    both = cases + paired_redistribution(cases, args.seed)
    lead = Chat(args.base_url, args.lead_model, out / "calls.jsonl", temperature=0.0, max_tokens=60)
    policy = Chat(args.base_url, args.policy_model, out / "calls.jsonl",
                  temperature=args.policy_temperature, max_tokens=220)
    jobs = [(case, condition) for condition in args.conditions.split(",") for case in both]
    started = time.time()
    rows = parallel(lambda job: run_condition(job[0], job[1], policy, lead, args.seed), jobs, args.workers)
    seconds = time.time() - started
    with (out / "episodes.jsonl").open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    summary = {
        "cases": len(cases), "lead_model": args.lead_model, "policy_model": args.policy_model,
        "policy_temperature": args.policy_temperature, "seconds": round(seconds, 1),
        "episodes_per_second": round(len(rows) / seconds, 2),
        "calls": lead.calls + policy.calls,
        "prompt_tokens": lead.prompt_tokens + policy.prompt_tokens,
        "completion_tokens": lead.completion_tokens + policy.completion_tokens,
        "conditions": summarize(rows),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
