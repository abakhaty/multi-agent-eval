---
name: hunch-or-proof
description: Design, review and audit handoffs between AI agents so that checked evidence is not crowded out by plausible guesses. Use this whenever the user is building, reviewing or debugging a multi-agent system, an orchestrator with sub-agents, or any pipeline where one agent reports findings to another under a length or attention limit. Use it when sub-agent reports sound confident but turn out wrong, when a lead agent's decision seems to follow whoever sounded surest, when deciding what a sub-agent should return or how long its report should be, when writing the prompt that tells an agent what to pass on, or when the user asks which messages in a pipeline actually matter. Also use it for human-in-the-loop handoffs, such as an agent briefing a reviewer.
---

# Hunch or Proof

A method for the point in a multi-agent system where one agent hands findings to
another and cannot hand over everything. It has three parts: a contract for what a
handoff item must say about itself, two short prompt blocks (one for the sender, one
for the receiver), and an audit that measures which items actually move the receiver's
decision. None of it needs a ground-truth answer.

## Why this exists

Two studies sit behind it. The write-ups are in `writeups/` of the repository this
skill ships in (github.com/abakhaty/hunch-or-proof-multi-agent-framework).

- When agents could pass on only part of what they found, they passed on a suggestive
  guess two times in three, even though the same model had marked that guess as proving
  nothing. Team accuracy was 60% against 83% for a simple rule. The receiving agent
  used what it was given almost perfectly; the loss was in what senders chose.
- Showing senders their own evidence annotations changed nothing. Four sentences
  telling them how to choose recovered almost all of the loss. Agents followed the rule
  when told and did not find it alone.
- Whether a guess is worth a slot depends on how often such guesses are right. In the
  study it had to be right about three times in four before it beat a checked fact.
- Scoring a message by removing it and seeing what changes fails when two messages
  overlap: remove either and nothing changes, so both look worthless. Withholding
  random subsets does not have that flaw.
- Fine-tuning the senders showed no clear advantage over an untrained model given a
  five-sentence prompt. The comparison was uncertain, so it does not show the two are
  equivalent; it does mean prompt changes are the cheaper thing to try first.

These are results on synthetic tasks with two model families. Treat the practices
below as well-motivated defaults to test on the user's system, not as proven on it.

## Pick the mode

Work out which of these the user needs. Often it is more than one, in this order.

**Design** — they are building or changing a handoff. Produce the contract and the two
prompt blocks, fitted to their task. Read `references/handoff-contract.md`.

**Review** — they have prompts, transcripts or logs and something is going wrong, or
they want a second opinion. Read the material, classify what is being passed on, and
report what you find using the review format below.

**Audit** — they want numbers. Help them replay their receiver on withheld subsets with
`scripts/handoff_audit.py`, and compare against `scripts/rule_sender.py`. Read
`references/audit-guide.md`. `scripts/example_receiver.py` is a receiver wrapper to
adapt.

If the user has only a vague worry ("the orchestrator keeps trusting bad sub-agent
reports"), start with Review on whatever they can show you, then propose the smallest
Design change, then offer the Audit to check it worked.

## The contract in brief

Every item an agent passes on carries four things. The full version, with the reasoning
and task-specific variants, is in `references/handoff-contract.md`.

| Field | What it holds |
|---|---|
| `claim` | What the sender is asserting, in one or two sentences |
| `status` | `decisive`, `conditional`, `hunch` or `context` |
| `bears_on` | Which options, hypotheses or decisions it rules out or supports |
| `basis` | Where it came from, so the receiver or a person can check it |

- **decisive**: on its own it rules an option out, settles a question, or passes or
  fails a named check, and the basis can be checked. A clean pass is decisive too: it
  removes a reason for concern.
- **conditional**: it matters only together with something else. Say what the missing
  piece is.
- **hunch**: it suggests something and establishes nothing. Impressions, pattern
  matches, an anecdote, "this usually means".
- **context**: background the receiver may need to read the rest.

The status is the sender's own honest reading. The point is not to ban hunches; a
good hunch is often what breaks a tie. The point is that the receiver can tell which is
which, and that a hunch never takes a slot a decisive item needed.

## The two prompt blocks

Adapt the wording to the task; keep the logic. These are the starting text.

Sender, added to whatever tells the agent what to report:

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

Drop the "do not repeat" line when senders run in parallel and cannot see each other's
reports; it has nothing to act on.

Receiver, added to whatever tells the agent how to decide:

```
Before you decide, list each option and say whether the items you were given rule it
out, and by which item. Use hunches only to choose among options that are still
standing. Then give your decision.
```

The sender rule applies even when the limit is generous. Agents asked for "the most
important things" often send impressions and leave the specific finding in their notes
with room to spare; the rule is what tells them the finding is the report.

The receiver block matters more for smaller models. In the studies a small model given
40 tokens for a bare answer scored 27% with all the evidence in front of it; chance was
17%.

## Review format

When reviewing prompts, transcripts or logs, report in this shape:

```
## What is being passed on
A table of the handoff items you found: who sent it, the claim, the status you would
give it, and what it bears on. Mark items whose status the sender did not state.

## What the decision rested on
Which items the receiver's decision actually used, as far as the text shows.

## Findings
Each with the evidence for it. Look in particular for:
- hunches passed on while decisive items were left behind
- hunches stated with the same confidence as checked facts
- a decision that follows a hunch where decisive items point elsewhere or are absent
- two agents each leaving a shared fact for the other to report
- reports with no stated limit, where everything is passed and nothing is ranked

## Changes
The smallest edits to the sender and receiver prompts that address the findings,
written out so they can be pasted in.

## What this review cannot tell you
What you could not determine from the material, and what the audit would measure.
```

Be straight about the last section. Reading transcripts shows what was said, not what
would have happened had something else been said. Only the audit shows that.

If the user has outcomes for some cases (a human reviewer overturned the decision, an
incident had a confirmed cause), use them to say where the fault lies. For each such
case, ask whether the item that would have changed the decision existed and was not
sent (a sender fault), or was sent and set aside (a receiver fault). A handful of cases
sorted this way tells the user which prompt block to add first.

## Things that look helpful and were not

- **Passing the evidence annotations along without a rule.** Senders who could see
  which items were marked as ruling nothing out still passed them on.
- **Telling agents what their teammates hold.** When two agents were told they shared a
  document, each tended to leave it for the other, and the fact reached the receiver
  less often. If coordination information is given, assign the shared item to one
  named agent.
- **Scoring messages by leave-one-out.** See the audit guide.
- **Training before prompting.** Try the two blocks and a rule-based sender first, and
  measure. Keep the rule as a baseline: in the studies it was hard to beat.

## Limits to state to the user

- The audit measures influence on the receiver's decision, and agreement with the
  decision the receiver makes when given everything. Neither is correctness. If the
  receiver is wrong with full information, the audit will not show it.
- It needs decisions that can be compared: a choice among options, a category, approve
  or reject. Free-text outputs must first be mapped to such a label.
- The status labels are the sender's own. A sender that labels a hunch as decisive
  defeats the contract; spot-check a sample of `basis` fields.
