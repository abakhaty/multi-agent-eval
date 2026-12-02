# The handoff audit

Read this when the user wants to measure which handoff items matter, check whether a
prompt change helped, or compare what senders chose against simple baselines.

## What it does

For each task it replays the receiver several times:

1. with every item the senders had available (the full-information decision),
2. with many random subsets of those items,
3. with the items that were actually sent, if the log says which,
4. with random picks of the same size, as a baseline.

From those it reports, with no ground truth:

- **stability**: how often the receiver repeats its own full-information decision. If
  this is low the receiver is the problem and the rest is noise.
- **pull**, per item: how much including the item raises agreement with the
  full-information decision. Negative means it pulls the decision away.
- **swing**, per item: how much the decision changes at all when the item is present,
  from 0 to 1. A hunch with high swing and low pull is steering the receiver somewhere
  the full evidence does not go.
- **fidelity**: how often the decision from what was actually sent matches the
  full-information decision, beside the same figure for a random pick.

## Why random subsets and not leave-one-out

Removing one item at a time is cheaper and is what most people try first. It fails
whenever two items overlap: take either away and the other still does the job, so both
score zero. Adding one item at a time fails the opposite way, when two items only work
together. In the study behind this skill, leave-one-out levelled off at an accuracy
of 63% however many replays it was given; random subsets reached 87%.

## What it does not do

It does not tell the user what is true. Agreement with the full-information decision is
a stand-in for correctness, and a good one only when the receiver, given everything, is
usually right. Where some tasks do have known answers, score those separately and check
that fidelity and accuracy move together before leaning on fidelity elsewhere.

Where a few tasks have a known outcome, use them as a spot check, not as the audit's
target. Even ten are enough to see whether the full-information decision was right on
most of them. If it was not, fix the receiver or the evidence before auditing handoffs.

In the replay that validates this script on recorded study data, where answers were
known, the two did move together: what senders chose matched the full-information
decision 51% of the time against 41% for a random pick, and was actually correct 50% of
the time. Item pull correlated 0.65 with each item's true effect on accuracy.

## Step 1: build tasks.jsonl

One line per task. A task is one decision the receiver made.

```json
{"task_id": "case-0412", "context": "whatever the receiver needs besides the items",
 "items": [
   {"id": "r1-3", "sender": "researcher-1", "label": "decisive", "sent": true,
    "text": "the item as the receiver would see it"},
   {"id": "r1-4", "sender": "researcher-1", "label": "hunch", "sent": false, "text": "..."}
 ]}
```

- `items` must include what senders had and did **not** pass on, or there is nothing to
  compare against. Write each unsent candidate the way the sender would have reported
  it (one finding per item, in the same voice and format as the sent ones), so the
  receiver cannot tell replayed candidates from real reports by their style. If the system only logs what was sent, change it to log each
  sender's candidate items for a sample of tasks first.
- `label` is the status from the handoff contract. If senders did not label their
  items, label them yourself from the text, and say in the report that the labels are
  yours.
- `sent` marks what was actually passed on. Leave it out and the fidelity lines are
  skipped.
- `known_decision`, on a task, is the right decision where you happen to know it. It is
  reported on its own line as a check, never shown to the receiver and never used to
  score items.
- Twenty to fifty tasks is enough to see the pattern. Five to ten items per task works
  well. With more items use about four random subsets per item (`--masks 80` for 20
  items), or each item is in too few replays to score.

To get candidates that were not sent, have each sender reply in two parts for the
sampled tasks: first every item it considered, each with an id and a status, then the
ids it passes on in order. The first part becomes `items`; the second sets `sent`.

Two cautions when building tasks from past cases:

- **Leakage.** Logs of past cases often contain the resolution. Cut each task's context
  and items off at the moment the decision was made, or the replayed receiver is
  reading the answer.
- **Decisions with two parts** (a category and an action, say). Either join them into
  one label, which counts a replay as agreeing only when both match, or run the audit
  once per part. Start with the part that matters most.

## Step 2: wrap the receiver

The audit needs a command that reads one JSON object on stdin
(`{"task": {...}, "items": [...]}`) and prints the decision as its last line. Use the
real receiver prompt and model, unchanged, so the audit measures the system in use.
`scripts/example_receiver.py` is a template.

The decision must be a short label that can be compared exactly: an option name, a
category, approve or reject. If the receiver writes prose, add a final line that maps
its answer to one of a fixed set of labels, and audit that.

## Step 3: check the cost, then run

```bash
python scripts/handoff_audit.py --tasks tasks.jsonl --masks 24 --estimate
python scripts/handoff_audit.py --tasks tasks.jsonl --receiver "python my_receiver.py" \
    --masks 24 --repeats 3 --out audit.json
```

Calls are roughly tasks x (masks + 2 x repeats + 6). Thirty tasks at the defaults is
about 1,100 receiver calls. Tell the user the number before running; it is their bill.

Every finished call is appended to `audit.json.calls.jsonl`. If the run dies (a rate
limit, a crashed receiver), run the same command again and it continues from there. A
failed call is retried twice before the run stops, and the error shows the end of the
receiver's stderr. The random subsets depend only on the seed and each task's id, so
two audits of the same tasks use the same subsets even if `sent` differs.
`audit.json` also keeps every call's decision under `calls`, for your own scoring.

## Step 4: read it

Go through the output in this order.

0. **"No usable decision" above a few percent**: the receiver's replies are being cut
   off or are not ending in a decision. Fix the output format or length limit first.
1. **Stability below about 80%**: stop. Fix the receiver (the fixed-form receiver block
   in the contract usually helps) and rerun.
2. **Fidelity of what was sent against the random pick**: if they are close, the
   senders' selection is adding little. That is the headline number for whether the
   sender block is needed.
3. **By label**: decisive items should have the highest pull. Hunches should have low
   swing. A hunch row with swing as high as the decisive row, or negative pull, is the
   failure this skill is named for.
4. **Sent rate by label**: if hunches are sent as often as decisive items, the sender
   block is not in force.
5. **Individual items** in `audit.json` with high swing and a hunch label: read a few.
   These are the concrete examples to show the team.

## Step 5: change one thing and rerun

Apply the sender block, or the receiver block, not both at once, and rerun on the same
tasks with the same seed.

A receiver change needs only the rerun. A sender change needs one more step, because
`sent` describes the old senders: run the new senders on the same tasks, match each
item they pass on to the candidate it corresponds to (add it as a new candidate if
there is no match), and set `sent` from that. The random-subset rows do not depend on
`sent` and will be unchanged; the fidelity lines and the sent rates are what move. Compare fidelity and the hunch row. In the study the sender
block alone took hunch forwarding from 68% to 10%.

Before investing in fine-tuning, also run a rule-based sender through the same audit:

```bash
python scripts/rule_sender.py --tasks tasks.jsonl --per-sender 2 --out tasks-rule.jsonl
python scripts/handoff_audit.py --tasks tasks-rule.jsonl --receiver "python my_receiver.py" --out audit-rule.json
```

It sets `sent` by rule (decisive first, then conditional, never a hunch) and leaves
everything else alone, so the two audits differ only in the "sent" lines. If the agents
do not beat the rule, improve the prompt or use the rule.
