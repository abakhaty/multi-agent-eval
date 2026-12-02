# The handoff contract

Read this when designing or changing what one agent passes to another.

## Contents

1. The item schema
2. Choosing the limit
3. Fitting the statuses to the task
4. Sender block, with variants
5. Receiver block, with variants
6. Coordination between senders
7. Checking the contract is being followed

## 1. The item schema

```json
{
  "claim": "The March invoice total does not match the ledger entry.",
  "status": "decisive",
  "bears_on": ["rules out: the discrepancy is a rounding difference"],
  "basis": "invoice INV-2291 line 14; ledger export row 5,832"
}
```

Keep `claim` short. A long claim usually hides two items of different status, and the
weaker one borrows the stronger one's credibility.

`bears_on` is what makes an item usable. "Rules out X" is the strongest form because it
can be combined: three items that each rule out one option leave the receiver with a
clear remainder. "Supports X" is weaker and should be rare outside hunches.

`basis` is what keeps `status` honest. An item marked decisive with no checkable basis
should be treated as a hunch.

## 2. Choosing the limit

There is always a limit, whether or not it is written down: the receiver's context, its
attention, or a person's patience. An unstated limit means senders pass on everything
and rank nothing, and the receiver does the selecting with less information than the
sender had.

State the limit as a number of items, not a number of words. Start with two or three
per sender and raise it only if the audit shows decisions changing when more is passed.

## 3. Fitting the statuses to the task

The four statuses are written for tasks that narrow down options. Most decision tasks
can be put that way, but the wording should match the domain.

| Task shape | decisive | conditional | hunch |
|---|---|---|---|
| Diagnosis, root cause, triage | rules a cause out, with the reading or log that shows it | a reading that matters only with a second one | "this pattern usually means" |
| Review, due diligence, audit | a specific clause, figure or line that fails or passes a named check | a term whose effect depends on another document | an overall impression of quality or risk |
| Research synthesis | a result from a source that directly addresses the question | a result that applies only if an assumption holds | an analogy, a trend, a secondary summary |
| Code or change review | a failing test, a reproduced bug, a violated invariant | a risk that exists only under a given configuration | "this looks fragile" |

If a task has no fixed options, make `bears_on` name the open question the item
addresses and whether it narrows the answer.

### Graded decisions and checklists

Many decisions are not a pick among rival explanations but a grade against checks:
approve, approve with conditions, reject. Here "rules out" means "rules out the more
favourable grade".

- A **failed check** is decisive and bears on the grade: "fails the 12-month liability
  minimum; rules out plain approval".
- A **passed check** is decisive too: "passes: data-processing terms are the standard
  clauses". Passes are worth a slot when the receiver would otherwise wonder.
- A figure whose meaning depends on a threshold nobody has stated (a credit score, a
  latency number) is **conditional** on that threshold. Say so, and ask the user to
  supply it.
- An overall impression of quality or risk is a **hunch**, however senior it sounds.

This only works if the checks have names. If the user's prompts never say what the
checks are, that is the first finding: senders cannot report against a standard they
were not given. Help the user list them.

## 4. Sender block

```
You can pass on at most {N} items, so choose them.
- An item is decisive if, on its own, it rules an option out or settles a question and
  you can point to where it came from. Pass decisive items first.
- Do not repeat what has already been reported.
- Pass an item that proves nothing by itself only if it could matter in combination
  with something another agent may hold, and say what that something is.
- A hunch may be wrong. Pass one only if slots remain, and label it as a hunch.
For each item give: claim, status (decisive / conditional / hunch / context),
what it bears on, and its basis.
```

Why each line is there:

- *"report the line, not the feeling"* is for the case where the limit is not even
  binding. Agents asked for a summary write "looks mature" and leave the open finding
  in their notes. This line says the finding is the report.
- *the overflow line* stops a sender with five decisive items and three slots from
  silently dropping two. The receiver should know something was left out.

- *"so choose them"* makes selection the task. Without it agents summarise.
- *decisive first* is the line that did the work in the study. Agents already knew
  which items proved nothing and passed them on anyway until told this.
- *do not repeat* stops two senders spending slots on the same fact.
- *the combination line* is for evidence that is useless alone. It was the hardest
  kind for agents to handle, and naming the missing piece lets the receiver or another
  sender complete it.
- *label it as a hunch* keeps the guess available as a tie-breaker.

Variant, when hunches are known to be reliable in this setting (say, a specialist
model's prior that has a measured hit rate): say so and give the rate. Agents in the
study did move with a stated reliability, though not far enough.

```
In this setting a hunch of this kind is right about {X} times in ten.
```

## 5. Receiver block

```
Before you decide, list each option and say whether the items you were given rule it
out, and by which item. Use hunches only to choose among options that are still
standing. Then give your decision.
```

Variant for small models or tight output budgets: fix the form so the reasoning cannot
run out of room.

```
Reply in exactly this form. One line per option: "<option>: ruled out" or
"<option>: not ruled out", then a reason of at most ten words. Then your decision on
the last line.
```

Variant for graded decisions:

```
List each required check and mark it passed, failed or not shown, naming the item.
A failed check stands unless an item directly answers it; an impression does not offset
it. A check that is not shown is an open question, not a pass. Then give the grade the
checks support, and say which failed or missing check would change it.
```

Variant when the receiver should be able to refuse:

```
If more than one option is still standing and no item separates them, say so and name
what you would need to see.
```

## 6. Coordination between senders

If senders can see what others have reported, the "do not repeat" line is enough. If
they cannot see each other at all, drop that line; it has nothing to act on.

If they cannot, avoid telling them only that some material is shared. In the study,
two agents told they held the same document each tended to leave it for the other.
Either assign each shared item to one named sender, or let duplicates through and
de-duplicate at the receiver.

When one sender's item completes another's (the conditional case), let the second
sender state the combined conclusion in `bears_on`. A small receiver will not reliably
combine two halves on its own.

## 7. Checking the contract is being followed

- Sample handoffs and check that `status: decisive` items have a `basis` a person can
  follow. Count how many do not.
- Count the share of passed items by status. If hunches are passed as often as
  decisive items, the sender block is not being applied.
- Run the audit (`audit-guide.md`) to see whether the receiver's decisions move with
  the right items.
