"""Does the label-free audit point the same way as the ground truth?

The first study ran 50 cases under every one of 256 sharing patterns, six times each,
and knows the true cause of each. This script feeds those RECORDED lead answers to the
practitioner audit (which never sees the true cause) and sets its output beside the
truth-based figures. No model is called.

    python framework/validation/replay_first_study.py     (validation/... in the public repository)

It needs the study's raw model-call logs (runs/main/calls.jsonl), which the public
repository leaves out for size. The result of the run is in first_study_replay.json.
"""

import importlib.util
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve()
# this repository: framework/validation/, code at the top; public repository: validation/, code under research/
ROOT, SKILL = next((r, s) for r, s in ((HERE.parents[2], HERE.parents[1] / "skill"),
                                       (HERE.parents[1] / "research", HERE.parents[1] / "skill")) if s.exists())
sys.path.insert(0, str(ROOT / "src"))
spec = importlib.util.spec_from_file_location("handoff_audit", SKILL / "hunch-or-proof/scripts/handoff_audit.py")
ha = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ha)

from teamshare import analysis as A  # noqa: E402
from teamshare.structure import READERS  # noqa: E402

LABEL = {"unique": "decisive", "substitute": "decisive", "unique_dominated": "decisive", "common": "decisive",
         "common_dominated": "decisive", "misleading": "decisive", "pair": "conditional", "resolver": "conditional",
         "distractor": "hunch"}


def main() -> None:
    if not (ROOT / "runs/main/calls.jsonl").exists():
        sys.exit("runs/main/calls.jsonl is not here; see first_study_replay.json for the recorded result")
    tasks, records = A.load(ROOT / "runs/main")
    indexed = A.index_records(records, tasks)
    sent_by: dict = defaultdict(set)
    for r in records:
        key = r["key"]
        if key.get("role") == "sender" and key.get("note") is False and key.get("rep", 0) == 0 and key["task"] in tasks:
            for fid in A.forwarded(tasks[key["task"]], r, 2):
                sent_by[key["task"]].add(A.bit_of(tasks[key["task"]].structure, fid, key["reader"]))
    answers: dict = defaultdict(lambda: defaultdict(list))  # task -> mask -> recorded lead answers
    truth: dict = defaultdict(lambda: defaultdict(list))
    for tid, by_condition in indexed.items():
        for key, correct, record in by_condition.get("randomized", []):
            if key.get("draw") is None and record["valid"]:
                answers[tid][key["mask"]].append(record["parsed"]["cause"])
                truth[tid][key["mask"]].append(correct)
    audit_tasks, bits = [], {}
    for tid in sorted(answers):
        s = tasks[tid].structure
        if len(answers[tid]) < 1 << s.n or not sent_by[tid]:
            continue
        items = [{"id": f"{tid}:{bit}", "sender": next(r for r in READERS if bit in s.reader_bits(r)),
                  "label": LABEL[A.group_of(s, bit)], "role": A.group_of(s, bit), "sent": bit in sent_by[tid]}
                 for bit in range(s.n)]
        audit_tasks.append({"task_id": tid, "items": items})
        bits[tid] = {item["id"]: bit for bit, item in enumerate(items)}
    rng = random.Random(0)

    def decide(task, items):
        mask = sum(1 << bits[task["task_id"]][i["id"]] for i in items)
        return rng.choice(answers[task["task_id"]][mask])

    result = ha.audit(audit_tasks, decide, masks=24, repeats=3, seed=0)

    # The same quantities computed WITH the truth, from the same recorded answers.
    def accuracy(tid, mask):
        return sum(truth[tid][mask]) / len(truth[tid][mask])

    true_worth = defaultdict(list)
    per_item = []
    for t in audit_tasks:
        tid, n = t["task_id"], len(t["items"])
        for bit, item in enumerate(t["items"]):
            on = [accuracy(tid, m) for m in range(1 << n) if m >> bit & 1]
            off = [accuracy(tid, m) for m in range(1 << n) if not m >> bit & 1]
            worth = sum(on) / len(on) - sum(off) / len(off)
            true_worth[item["label"]].append(worth)
            per_item.append((next(x["pull"] for x in result["items"] if x["id"] == item["id"]), worth))
    sent_mask = {t["task_id"]: sum(1 << b for b in sent_by[t["task_id"]]) for t in audit_tasks}
    mean = lambda v: sum(v) / len(v)
    xs, ys = [p for p, _ in per_item], [w for _, w in per_item]
    mx, my = mean(xs), mean(ys)
    corr = sum((x - mx) * (y - my) for x, y in per_item) / (sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys)) ** 0.5
    out = {
        "note": "Replay of recorded lead answers from runs/main; no model call. The audit never sees the true cause.",
        "cases": len(audit_tasks), "receiver_calls_the_audit_would_make": result["summary"]["receiver_calls"],
        "label_free": {k: result["summary"][k] for k in ("stability", "fidelity_sent", "fidelity_same_size_random", "by_label")},
        "flags": result["flags"],
        "with_ground_truth": {
            "accuracy_given_everything": mean([accuracy(t["task_id"], (1 << len(t["items"])) - 1) for t in audit_tasks]),
            "accuracy_of_what_was_sent": mean([accuracy(t["task_id"], sent_mask[t["task_id"]]) for t in audit_tasks]),
            "true_worth_by_label": {k: mean(v) for k, v in sorted(true_worth.items())},
        },
        "agreement": {"correlation_of_item_pull_with_true_worth": corr, "items": len(per_item)},
    }
    path = HERE.parent / "first_study_replay.json"
    path.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    print()
    print(ha.render(result))


if __name__ == "__main__":
    main()
