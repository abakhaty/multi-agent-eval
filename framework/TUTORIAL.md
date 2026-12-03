# Tutorial: apply Hunch or Proof to your own system

For someone who runs or is building a system where one AI agent reports to another.
It takes you from "I think the lead agent trusts bad reports" to a measured answer and
a prompt change. You do not need to know which decisions are right.

It works when the receiving agent ends with something you can compare exactly: a choice
among options, a category, approve or reject. If yours writes prose, add a last line
that maps the answer to one of a fixed set of labels, and work with that.

## 1. Find the handoff and state its limit

Pick one place where an agent reports to another. Write down:

- who sends, who receives, and what the receiver decides;
- how many items a sender may pass on.

If there is no stated limit, senders pass on everything and rank nothing, and the
receiver ends up choosing with less information than the sender had. State the limit as
a number of items. Two or three per sender is a good start.

## 2. Make every item say what it is

```json
{
  "claim": "one or two sentences: what you are asserting",
  "status": "decisive | conditional | hunch | context",
  "bears_on": ["rules out: <option>", "supports: <option>"],
  "basis": "where it came from, so it can be checked"
}
```

| Status | Meaning |
|---|---|
| decisive | On its own it rules an option out, settles a question, or passes or fails a named check, and the basis can be checked |
| conditional | It matters only together with something else. Say what |
| hunch | It suggests something and establishes nothing |
| context | Background needed to read the rest |

Guesses are not banned. A good one breaks ties. The point is that the receiver can tell
a guess from a checked fact, and that a guess never takes a slot a decisive item needed.

For decisions that are a grade against checks (approve, approve with conditions,
reject), "rules out" means "rules out the more favourable grade", and a clean pass is
decisive too. This only works if the checks have names; if your prompts never say what
they are, write them down first.
[`handoff-contract.md`](skill/hunch-or-proof/references/handoff-contract.md) has
variants for diagnosis, review, research synthesis and code review.

## 3. Tell the sender how to choose

Add this to whatever already tells the agent what to report. In the study, this was the
change that moved accuracy from 60% to 81%.

```
You can pass on at most {N} items, so choose them.
- An item is decisive if, on its own, it rules an option out or settles a question and
  you can point to where it came from. Pass decisive items first.
- Report the line, not the feeling: the clause, figure, log entry or test that shows it.
- If you have more decisive items than slots, pass the ones with the largest
  consequences and say how many you left out.
- Do not repeat what has already been reported.
- Pass an item that proves nothing by itself only if it could matter in combination
  with something another agent may hold, and say what that something is.
- A hunch may be wrong. Pass one only if slots remain, and label it as a hunch.
For each item give: claim, status (decisive / conditional / hunch / context),
what it bears on, and its basis.
```

## 4. Make the receiver show its eliminations

```
Before you decide, list each option and say whether the items you were given rule it
out, and by which item. Use hunches only to choose among options that are still
standing. Then give your decision.
```

This matters most for smaller models. If output length is tight, use the fixed-form
variant in the contract so the reasoning cannot run out of room before the answer.

## 5. Measure it

### Collect tasks

Take 20 to 50 past decisions. For each, you need every item the senders **had**,
including the ones they did not pass on. If your system logs only what was sent, change
it to log each sender's candidate items for a sample of tasks.

```json
{"task_id": "case-0412", "context": "what the receiver needs besides the items",
 "items": [
   {"id": "a-1", "sender": "agent-a", "label": "decisive", "sent": true,  "text": "..."},
   {"id": "a-2", "sender": "agent-a", "label": "hunch",    "sent": false, "text": "..."}
 ]}
```

One task per line in `tasks.jsonl`. `label` is the status; if your senders did not
state one, assign it yourself and note that the labels are yours. Write unsent
candidates in the same voice and format as sent ones.

### Wrap your receiver

The audit calls a command of yours for every replay. It gets
`{"task": {...}, "items": [...]}` on stdin and prints the decision as its last line.
Use your real receiver prompt and model unchanged.
[`example_receiver.py`](skill/hunch-or-proof/scripts/example_receiver.py) is a
template.

### Run

```bash
cd skill/hunch-or-proof/scripts
python handoff_audit.py --tasks tasks.jsonl --masks 24 --estimate
python handoff_audit.py --tasks tasks.jsonl --receiver "python my_receiver.py" --out audit.json
```

The first command prints how many receiver calls the run will make, roughly
tasks x (masks + 12). Thirty tasks is about 1,100 calls. Finished calls are saved as the
run goes; if it stops part way, run the same command again and it continues. With more
than about ten items per task, use roughly four random subsets per item (`--masks 80`
for 20 items).

Two cautions when building tasks from past cases. Cut each task off at the moment the
decision was made, or the replayed receiver may be reading the resolution. And if a
task has a known right decision, add it as `"known_decision"`: it is reported on its
own line as a check and never shown to the receiver.

### Read the output

```
# Handoff audit: 50 tasks, 1800 receiver calls

- Receiver repeats its own full-information decision: 97%
- Decision from what was actually sent matches the full-information decision: 51%
- Same number of items chosen at random: 41%

| | Items | Pull | Swing | Sent |
|---|---|---|---|---|
| conditional | 30 | +0.12 | 0.33 | 47% |
| decisive | 270 | +0.12 | 0.40 | 40% |
| hunch | 100 | -0.05 | 0.32 | 78% |

## Flags
- Hunches pull the decision away from the full-information one (pull -0.05).
- Senders pass on hunches at least as often as decisive items (78% against 40%).
```

That is real output, from the measuring study's recorded data. Read it in this order:

1. **Stability.** If the receiver does not repeat its own decision at least about 80%
   of the time when given everything, fix the receiver first.
2. **Sent against random.** If what senders chose is not clearly better than a random
   pick of the same size, the selection is adding little. Here: 51% against 41%.
3. **Pull by status.** Decisive items should pull hardest toward the full-information
   decision. A hunch row with negative pull, or with swing as high as the decisive
   row, means guesses are steering the receiver.
4. **Sent rate by status.** Hunches passed on more often than decisive items means the
   sender rule is not in force. Here: 78% against 40%.

**Pull** is how much including an item raises agreement with the decision made from
everything. **Swing** is how much the decision changes at all when the item is present,
from 0 to 1.

Why random subsets and not removing one item at a time: if two items overlap, removing
either changes nothing, so both look worthless. In the study that approach levelled off
at 63% accuracy however many replays it was given; random subsets reached 87%.

## 6. Change one thing and rerun

Add the sender block or the receiver block, not both at once, and rerun on the same
tasks. A receiver change needs only the rerun. A sender change needs the new senders
run on the same tasks first, so that `sent` describes them.

Then run a rule-based sender through the same audit: decisive items first, then
conditional ones, never a hunch.

```bash
python rule_sender.py --tasks tasks.jsonl --per-sender 2 --out tasks-rule.jsonl
python handoff_audit.py --tasks tasks-rule.jsonl --receiver "python my_receiver.py" --out audit-rule.json
```
 If your agents do not beat it, improve the prompt
or use the rule. In the training study, neither trained team showed a clear advantage
over an untrained model given a five-sentence prompt, so prompt and rule changes are the
cheaper thing to exhaust first.

## What the audit cannot tell you

It measures what moves your receiver's decision and whether that decision matches the
one made from everything. It does not tell you what is true. If your receiver is wrong
with full information, no audit of the handoff will show it. Where you do have known
outcomes for some tasks, check on those that the full-information decision was usually
right before you lean on the rest.

## Using the skill instead

Install it (`cp -r skill/hunch-or-proof ~/.claude/skills/` for Claude Code) and ask in
your own words. It will design the handoff for a new system, review the prompts and
transcripts of an existing one, or set up and read the audit with you.
