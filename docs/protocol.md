# Protocol: what should agents share, and can we tell which messages mattered?

**Version 0.1, committed 2026-11-26, before any environment code or data exists.**

Status of everything in this document: **planned**. No task has been generated, no model
call has been made, and no result exists. Hypotheses below are predictions, not findings.

## 1. Research question

A small team of language-model agents holds different pieces of the evidence needed to
answer a question. Each agent may pass only a limited number of findings to the agent
that decides.

1. Which shared findings causally change the team's answer, and how do findings combine
   (help each other, duplicate each other, or mislead)?
2. How far do the model's own choices about what to share fall short of the best possible
   choice under the same limit, and why?
3. Given a fixed budget of extra model calls, which way of scoring each finding's
   contribution best identifies the findings worth sharing?

The study is a **measurement** study. It does not train model weights. A learning stage
is described in section 12 as optional later work and is not part of this commitment.

## 2. Why this question

Verified by reading the sources on 2026-11-26 unless marked otherwise.

- Several 2026 papers train LLM teams with counterfactual credit:
  [C3](https://arxiv.org/abs/2603.06859) replaces one message and re-runs the rest;
  [MCPG](https://arxiv.org/abs/2604.22785v3) handles a router that deploys one of several
  proposals; [CCPO](https://arxiv.org/abs/2603.21563) and
  [COSAC](https://arxiv.org/abs/2604.17693) build cheaper counterfactual signals
  (abstracts only). Their tasks are mostly maths problems that one model can solve alone,
  and the portions read report no single-agent baseline at equal compute. None studies
  what to share when information is split and the channel is limited.
- [HiddenBench](https://arxiv.org/abs/2505.11556v3) (search summary only) studies split
  information without training or credit analysis.
- Anthropic's [Worse Together](https://alignment.anthropic.com/2026/worse-together/)
  reports coordination failures in teams using conditional comparisons, not randomized
  message ablation.
- The credit methods above validate their signals against a higher-budget version of the
  same estimate. No ground truth exists in those tasks. Here the value of every finding
  is known by construction, and for a subset of tasks every on/off combination is run.

This study does not claim a new credit-assignment method. Its intended contribution is an
environment with known ground truth, a randomized design, and an audit of existing
credit scores against that ground truth.

## 3. Environment

### 3.1 Task

Each task is a synthetic investigation: a business metric moved, and exactly one of
`M = 6` candidate causes is true (`c*`). Evidence is a set of atomic **facts**, each
rendered as one short passage with a passage ID.

Each fact `f` has an **elimination set** `E(f)`: the candidate causes it rules out.

| Role | Definition |
|---|---|
| Unique eliminator | Rules out at least one false cause. Appears in one reader's private documents only. |
| Common eliminator | Rules out at least one false cause. Appears in a document both readers hold. |
| Substitute pair | Two unique eliminators, one per reader, with the same elimination set. |
| Distractor | Rules out nothing. On topic and plausible. |
| Misleading fact | Appears to rule out the true cause. Held by one reader. |
| Resolver | Discredits the misleading fact. Held by the other reader. |

### 3.2 Ideal value of a set of findings

For a set `S` of delivered facts, let `R(S)` be the causes not ruled out by `S`, where a
misleading fact counts only if its resolver is absent from `S`.

```
v*(S) = 1 / |R(S)|   if c* is in R(S)
v*(S) = 0            otherwise
```

This is the accuracy of a reasoner that takes delivered facts at face value and guesses
uniformly among the causes that remain. It is computable exactly for every subset, so
ideal contributions and interactions are known without any model call.

### 3.3 Structure families

Tasks are drawn from at least four structure families, fixed in code before generation:

- **AND**: every unique eliminator is needed to isolate `c*`.
- **SUB**: contains a substitute pair.
- **DOM**: the common eliminator is dominated (its eliminations are covered by others).
- **CONF**: contains a misleading fact and its resolver, held by different readers.

Structure (roles, elimination sets, family) is sampled separately from surface text
(domain, names, numbers, wording).

### 3.4 Agents and one run

1. **Readers A and B.** Each receives its own documents, the question, and the candidate
   list. Each writes a list of findings. Every finding must cite exactly one passage ID,
   so each finding maps mechanically to one fact. No model judges this mapping.
2. **Channel.** A sharing rule (section 4) decides which findings are delivered.
3. **Lead.** Receives only the delivered findings, the question, and the candidate list.
   It returns one cause ID and a confidence. It never sees the documents.

Reader extraction runs **once per task** and is then frozen. All sharing rules for that
task operate on the same frozen findings. Effects are therefore conditional on one
extraction; reader extraction recall is reported separately.

The protocol has one round and one direction. Readers do not see each other's findings.

### 3.5 Task generation and validation

- Structure is generated by code. Passage text is written by a generator model from the
  structured specification.
- A deterministic checker confirms that every fact appears in the right documents.
- **Single-passage probe:** a model reading one passage alone must rule out exactly
  `E(f)`. Tasks with ambiguous passages are discarded before any study run.
- **Leak check:** the Lead with zero findings must score at chance (`1/6`) across tasks.
- Validation happens before the study runs a task. There are no exclusions afterwards.

## 4. Conditions

### 4.1 Sharing rules for the team

| Rule | What is delivered | Purpose |
|---|---|---|
| None | Nothing | Leak check; chance reference |
| Full | Every finding | Ceiling for the team with no limit |
| Randomized | Each finding independently, probability 1/2 | Identifies effects of sharing |
| Model-chosen | Each reader picks at most `k` of its findings | What the model does by itself |
| Oracle | The `k` per reader that maximize `v*` | Best possible under the limit |

Model-chosen sharing is run under two instructions: no information about the other
reader, and a **coverage note** stating which documents the other reader holds.

### 4.2 Reference conditions

| Condition | Definition |
|---|---|
| One agent, everything | One agent reads all documents and answers |
| One agent, matched tokens | Majority answer of repeated one-agent runs, up to the team's token use |
| One agent, half | One agent with only reader A's or only reader B's documents |
| Independent agents, combined | Each reader answers from its own half; the more confident answer is taken, ties broken at random |

In this environment one agent with every document will usually use fewer tokens than the
team. The study does not claim teams beat a single agent. It measures how much of the
gap between "half the evidence" and "all the evidence" a limited channel recovers, per
token, in settings where evidence cannot be centralized.

### 4.3 Randomization

Randomized independently per task: position of `c*` in the candidate list, order of
candidates, which reader is A, and order of delivered findings. Sharing patterns in the
randomized rule are independent fair coin flips per finding.

## 5. Outcomes

- **Primary:** Lead's answer equals `c*` (0 or 1). Exact match on a cause ID.
- **Secondary:** tokens in and out per call (including thinking tokens), cost in dollars,
  reader extraction recall, composition of chosen findings by role, duplicate sends.
- Unparseable or refused outputs count as incorrect and their rate is reported.

## 6. Estimands

All are averages over tasks, with `Y(S)` the Lead's accuracy when set `S` is delivered.

- **E1, effect of sharing a finding.** `E[Y(S ∪ {j}) − Y(S \ {j})]`, where every other
  finding is in or out by fair coin flip. Reported by role. With fair coins this equals
  the Banzhaf value of finding `j` under the system's actual value function.
- **E2, pairwise interaction.** `E[Y(both) − Y(j only) − Y(l only) + Y(neither)]`, others
  by fair coin flip. Positive means the pair helps each other; negative means duplication.
- **E3, integration gap.** `Y(S) − v*(S)`: how the Lead's accuracy differs from the ideal
  reasoner given identical delivered findings.
- **E4, sharing gap.** `Y(oracle sharing) − Y(model-chosen sharing)` at the same `k`.
- **E5, estimator quality.** For a credit estimator and a budget of `b` Lead calls per
  task: the reference accuracy of the findings it would select under the limit `k`.

### What these do and do not establish

- E1 and E2 are **total effects in the system as run**: this model, these prompts, this
  one-round protocol, this distribution of tasks. They are not fixed properties of a
  finding.
- Withholding a finding intervenes on the channel, not on what the reader knows.
- Because the protocol has one round, no later message mediates an effect. Results do
  not extend to multi-round exchanges, where withholding a message changes later ones.
- Fair-coin averaging is one choice of weighting. Shapley weighting would give different
  numbers; both are reported for audit tasks.

## 7. Hypotheses

### H1. Structure and distraction

- **H1a (manipulation check).** E1 is positive for unique eliminators. E2 is negative
  for substitute pairs and positive between a misleading fact and its resolver. If H1a
  fails, the environment is not working as designed and H2 and H3 are not interpreted.
- **H1b (confirmatory).** E1 for distractors is negative: delivering an irrelevant
  finding lowers accuracy. One-sided test.
- **H1c (descriptive).** E3 by number and role of delivered findings.

### H2. Sharing gap

- **H2a (confirmatory).** E4 is at least 10 percentage points without the coverage note,
  with the lower end of the 95% interval above zero.
- **H2b (secondary).** The coverage note reduces duplicate sends of common-document
  findings.
- **H2c (descriptive).** The gap is decomposed into slots spent on distractors,
  duplicates, dominated findings, and misleading findings sent without a resolver.

If the model's choices are close to the oracle, that is reported as the result.

### H3. Estimator audit

Estimators compared at equal budget: leave-one-out from the full set; add-one-in from
the empty set; random patterns with difference in means; random patterns with
main-effects regression; random patterns with pairwise-interaction regression;
permutation-sampled Shapley.

- **H3a (confirmatory).** In the SUB family at `b = 36`, selecting by random-pattern
  main effects achieves higher reference accuracy than selecting by leave-one-out.
  Mechanism: removing one of two substitutes costs nothing, so leave-one-out scores both
  near zero and drops the fact entirely.
- **H3b (secondary).** In the AND family, leave-one-out is at least as good as
  random-pattern main effects at the same budget.
- **H3c (descriptive).** Reference accuracy against budget for every estimator, including
  the budget at which interaction modelling starts to pay for itself.

The direction of H3a follows from the definitions for an ideal reasoner. The empirical
content is its size with a noisy model and the budget at which it appears.

## 8. Design and sample size

- **Standard tasks:** 16 random sharing patterns and 3 replicates per pattern, plus all
  other conditions. Target 150 tasks, balanced across families.
- **Audit tasks:** every on/off combination of findings, 6 replicates per combination.
  Three replicates feed the estimators; the other three form the reference. An estimator
  never sees the replicates used to score it. Target 30 tasks.
- **Showcase tasks** for the public demo are a subset of audit tasks, so every toggle in
  the demo corresponds to recorded runs.
- A replicate is an independent call at default sampling settings. The study model does
  not accept a temperature or seed setting.
- Final task counts are set from pilot variance so the 95% interval on role-level E1 has
  half-width at most 4 percentage points, within a floor of 120 and a ceiling of 300
  standard tasks.

Expected volume is about 60,000 model calls.

## 9. Analysis

- The unit of resampling is the **task**. All intervals are 95% intervals from a
  task-level cluster bootstrap with 10,000 draws.
- Confirmatory tests: H1b, H2a, H3a, with Holm correction across the three.
- Estimator comparisons use the difference in achieved reference accuracy between two
  estimators on the same tasks, so the unknown best-possible value cancels.
- Every result is reported by structure family and overall.
- Analysis code is committed before the main run starts.

## 10. Models, compute and cost

- **Study model:** `claude-haiku-5-5` for readers and Lead. The model ID returned by the
  API and the run dates are logged for every call. The main run is completed in one
  short window.
- **Generator model:** a different, larger Claude model writes passage text.
- **Accounting:** tokens and dollars are logged per call and reported in total, including
  the pilot, generation, validation, and the extra calls used by each credit estimator.
- **Budget:** expected 30 to 50 US dollars. Hard stop at 100 US dollars for the
  measurement study.

## 11. Pilot, tunable settings and gates

The pilot uses about 20 tasks that are then discarded. Pilot data are never used to test
a hypothesis.

Settings the pilot may change, frozen in an amendment commit before the main run:
findings per reader (4 to 6), the limit `k`, distractor plausibility, passage length,
model effort setting, and task counts.

| Gate | Requirement | If not met |
|---|---|---|
| Leak | Lead with no findings is within 5 points of chance | Fix generation |
| Signal | Full sharing beats one agent with half by at least 20 points | Harden tasks |
| Headroom | One agent with everything scores between 70% and 95% | Adjust difficulty |
| Room to fail | Oracle sharing beats no sharing by at least 20 points at the chosen `k` | Change `k` |
| Harness | Unparseable outputs under 2% | Fix prompts or schema |

## 12. Later work, not part of this commitment

- Learn a sharing policy from the randomized logs and test it on held-out structure
  families.
- A small weight-training run on an open model, capped at about 50 US dollars.
- A two-round protocol, where withheld findings change later messages.
- Replication on public split-information tasks.

## 13. Threats to validity

- **Circularity.** Planted structure will show up as structure. H1a is treated only as a
  check. The findings of interest are departures from `v*` (E3), the sharing gap (E4),
  and estimator behaviour (E5).
- **Synthetic tasks.** Results may reflect templates. Mitigations: separate structure
  from surface, several families, results by family, a different generator model.
- **Same model family.** Generator, probe, and study model are all Claude models.
- **Selection by the probe.** Keeping only tasks with unambiguous passages isolates
  sharing and integration from reading comprehension, and narrows the task distribution.
- **One round, one direction, two readers.** No claim about larger or interactive teams.
- **Model drift.** A hosted model can change. Model ID and dates are logged.
- **Ceiling or floor effects.** Handled by the gates in section 11.

## 14. Reporting commitments

- Every hypothesis above is reported whether or not it holds.
- Deviations from this protocol are listed in section 15 with date and reason.
- The public demo labels every panel as one of: **recorded run**, **live inference**, or
  **illustration**. Aggregate claims come only from recorded runs.
- Code, task generator, prompts, and run logs are released.

## 15. Amendments and deviations

Sections 1 to 14 are left as first committed. Where an amendment conflicts with them,
the amendment governs.

### Amendment 1, 2026-11-26. Made while writing the environment, before any model call.

**A1. Structure families (replaces the list in 3.3).** Working through exact values
showed the original list did not force a real choice under the limit. The four families
are now:

| Family | What the best sharing requires |
|---|---|
| AND | All four unique eliminators. The common fact adds nothing. |
| SUB | Two unique eliminators plus either one of a substitute pair. The common fact adds nothing. |
| COM | The common fact, sent by at least one reader. One unique fact per reader adds nothing. |
| CONF | All four unique eliminators, and not the misleading fact. |

Every reader holds exactly four findings, eight in total, and the default limit is
`k = 2`. In every family the oracle reaches `v* = 1` under that limit. Exact definitions
are in `src/teamshare/structure.py`. The former DOM family is absorbed into AND and SUB.

**A2. Readers write one finding per passage (refines 3.4).** A reader must return
exactly one finding for each passage it holds. This fixes the set of findings at eight
per task, so every sharing pattern is defined for every task. "Extraction recall" is
replaced by **reader interpretation accuracy**: whether the causes a reader says a
passage rules out match that passage's elimination set.

**A3. Rule-based sharing benchmark (adds a condition to 4.1).** Exact values showed
that part of the gap between model-chosen and oracle sharing is unavoidable, because the
oracle uses information no reader has. Without the coverage note, a reader in the AND
family cannot tell which of three equally strong findings is redundant, and a reader in
the CONF family cannot know its fact is misleading. A perfect reader working only from
its own documents would score an ideal 2/3 in AND without the note and 1/2 in CONF.

A new condition, **rule-based sharing**, forwards what such a reader would forward
(defined in `local_rule_mask`), run under both instructions. It splits the sharing gap
into two parts:

- **Information gap:** oracle minus rule-based. Not a failure of the model.
- **Choice gap:** rule-based minus model-chosen, under the same instruction.

**A4. H2a is restated against the fair benchmark (replaces H2a in section 7).**
H2a (confirmatory): without the coverage note, the choice gap is at least 10 percentage
points, with the lower end of the 95% interval above zero. The gap to the oracle (E4 as
first written) is still reported, overall and by family, as a descriptive quantity.
This makes H2a harder to satisfy: as first written it would have been met partly by
construction.

**A5. Oracle ties.** Among patterns with the same ideal value, the oracle forwards the
fewest findings.

**A6. Pilot reporting.** The pilot report computes only the gates in section 11 and
cost. It does not compute model-chosen or rule-based accuracy, so that tuning cannot be
steered toward a hypothesis.

**A7. Calls per standard task** rise from 88 to 94 because of A3.

### Pilot 1 record, 2026-11-26. First run against the live API.

Run by commit `a567e62`: 20 tasks (5 per family), 2,011 calls, 1.27 US dollars by the
harness's own arithmetic (plus 0.11 for a 2-task smoke run). No harness change was
needed. One task produced no results because a reader omitted a passage on all three
attempts, so accuracy figures cover 19 tasks. Pilot tasks are discarded.

| Gate | Result | Passed |
|---|---|---|
| Leak: Lead with no findings within 5 points of chance | 28.1% against 16.7% | No |
| Signal: full sharing beats one agent with half by 20 points | 63 points (95% interval 46 to 79) | Yes |
| Headroom: one agent with everything between 70% and 95% | 98.9% | No |
| Room to fail: oracle beats no sharing by 20 points | 72 points (53 to 89) | Yes |
| Harness: invalid outputs under 2% | 0% | Yes |

Full sharing and oracle sharing both scored 100%.

Reading of the two failures:

- **Headroom.** The task is at ceiling for this model whenever the needed evidence is
  delivered. As designed, the study would mostly confirm planted structure. Difficulty
  must be raised before a main run.
- **Leak.** With no findings the Lead chose the first-listed cause in 37 of 57 answers.
  Given that default and where the true cause happened to sit, 18.9% was expected; a
  permutation test of the 28.1% observed against that default gives p = 0.10. One task
  accounts for most of the excess. This looks like a position default plus small-sample
  noise, not answer text leaking. The gate's 5-point tolerance was too tight for 19
  tasks and did not anticipate a position default.

Other observations from the run: readers often state the conclusion outright and
sometimes name cause IDs in their findings, including for distractors; when a document
held a single passage, a reader twice skipped it, and retrying with an identical prompt
did not help; generation accounts for 64% of cost.

No quantity for model-chosen or rule-based sharing was computed or inspected.

### Amendment 2, 2026-11-27. Made after pilot 1, before pilot 2 and before any main run.

Reason: pilot 1 showed the task at ceiling. Only gate quantities from pilot 1 were
seen when these changes were made. They were chosen to make the task harder, and that
should be kept in mind when reading results: the hard structures are in the study
because they were expected to be hard.

**B1. A fifth family, PAIR.** Two facts, one per reader, each rule out nothing alone
and rule out one cause together. Each reader also holds one strong eliminator, one
eliminator that adds nothing beyond it, and one distractor. The best sharing forwards
the strong eliminator and the pair half. This is the case where a finding looks useless
to its holder and is valuable in combination.

**B2. Tempting distractors.** A distractor now reads as suggestive evidence for one
false cause without ruling anything out. It always points at a false cause that only
the other reader's evidence rules out, so its holder cannot see locally that the
suggestion is wrong. This uses the "distractor plausibility" setting listed in section
11. Ideal value is unchanged: a distractor still rules out nothing.

**B3. Rule-based benchmark extended.** After forwarding findings that rule causes out,
the rule gives any free slot to conditional facts (pair halves, resolvers). Its ideal
value in PAIR is 1 under both instructions.

**B4. Hypotheses.**
- H1a adds: E2 is positive between the two halves of a pair.
- H1b is unchanged in wording and now concerns tempting distractors.
- H3d (secondary, new): in the PAIR family at `b = 36`, selecting by add-one-in scores
  achieves lower reference accuracy than selecting by leave-one-out. Mechanism: each
  half alone changes nothing, so scoring findings one at a time gives both zero. This
  is the mirror image of H3a.

**B5. Leak gate restated.** The true cause's position is now balanced across tasks by
design. The gate passes when a label-shuffle test finds no evidence that the Lead with
no findings picks the true cause more often than its own habits explain (p at least
0.05). The observed accuracy is still reported against chance.

**B6. Reader prompt.** The reader's message now ends by listing the passage IDs it
holds and asking for one finding each. Pilot 1 readers twice skipped a passage that sat
alone in a document.

**B7. Task counts.** With five families the targets are 30 standard tasks and 6 audit
tasks per family.

**B8. Headroom gate.** Kept unchanged for pilot 2. It measures one agent reading
everything, which may no longer be where the difficulty lies (difficulty is now aimed at
what a sender chooses and at answering from partial evidence). Whether to replace it is
decided after pilot 2.

### Pilot 2 record, 2026-11-27. Revised design.

Run by commit `ed18c68`: 20 tasks (4 per family), 2,093 calls, 1.48 US dollars by the
harness's arithmetic, no harness change, no invalid output. All 20 tasks produced valid
text (16 on the first attempt). Pilot tasks are discarded.

| Gate | Result | Passed |
|---|---|---|
| Leak: label-shuffle test, p at least 0.05 | p = 0.08; 30% correct against 16.7% chance | Yes |
| Signal: full sharing beats one agent with half by 20 points | 77 points (65 to 88) | Yes |
| Headroom: one agent with everything between 70% and 95% | 90% | Yes |
| Room to fail: oracle beats no sharing by 20 points | 67 points (47 to 85) | Yes |
| Harness: invalid outputs under 2% | 0% | Yes |

What the gate conditions showed, beyond pass or fail:

- **An agent holding half the evidence follows the distractor.** It scored 13% to 20%,
  below the 33% an ideal reasoner would get, and its wrong answers were almost always
  the cause its distractor suggests. With half the evidence that cause is still open,
  so following a suggestion is defensible. This is planted, not discovered.
- **With all the evidence, the distractor still sometimes wins.** Full sharing scored
  93% and one agent with every document 90%, against 97% for oracle sharing, which
  delivers no distractor. Nearly every error named a cause that a distractor suggested
  and that other delivered evidence ruled out.
- **Pair halves are sometimes not combined.** With both halves delivered and nothing
  else in the way, the Lead chose the very cause the pair rules out in 2 of 12 answers.
  Each reader's finding says, correctly, that its half alone rules nothing out.
- **Readers advertise the missing half.** A reader holding one half typically writes
  what is missing ("gives no March figure"), so a half does not look useless to it.
- With no findings the Lead chose the first-listed cause in 41 of 60 answers.

No quantity for model-chosen or rule-based sharing was computed or inspected.

### Amendment 3, 2026-11-27. Settings frozen for the main run. Made before any main-run task exists.

**C1. Frozen settings.** Four findings per reader; limit `k = 2`; the study model's
default effort; tempting distractors; `claude-haiku-5-5` for readers, senders, Lead and
probe; `claude-sonnet-5-5` for task text. Five families.

**C2. Sample size.** 200 standard tasks (40 per family) and 50 audit tasks (10 per
family), all freshly generated. Pilot 2 interval half-widths (computed without
displaying any estimate) imply about 65 tasks for a 4-point half-width on roles present
in every family, and 34 to 73 tasks per family for family-specific roles. The chosen
size gives 50 tasks per family. The misleading-fact role may still exceed 4 points;
its interval is reported as obtained. Audit tasks rise from 30 to 50 so that each
family-specific estimator contrast rests on 10 tasks, not 6.

**C3. Estimators for E1 and E2.** Differences of cell means over the randomized
patterns of each task, averaged within role, then resampled by task. Fixed in
`src/teamshare/analysis.py` at this commit.

**C4. H1b, and a new secondary hypothesis H1e.** Pilot 2's gate conditions already
showed that an agent with partial evidence follows the distractor. H1b as registered
(the average effect of delivering a distractor is negative) is therefore expected to
hold largely by construction, and it should be read that way. The informative version
is new:

- H1e (secondary): among patterns where the other delivered findings already rule out
  the cause a distractor suggests, delivering the distractor still lowers accuracy. The
  ideal value of this effect is zero.

**C5. Estimator audit details.** Budgets 9, 18, 36, 72, 144 calls per task; 200
repetitions per estimator and budget (50 for the pairwise model); replicates 0 to 2
feed estimators and 3 to 5 score them; a reader forwards its top `k` findings by score,
skipping scores that are not positive.

**C6. Tests.** One-sided p-values are bootstrap tail shares; Holm correction across
H1b, H2a and H3a. H2a additionally requires a point estimate of at least 10 points.

**C7. Spending.** Pilots cost 2.86 US dollars in total. The main run is expected to
cost about 36 and has a hard stop at 50.

**C8. Logs.** The main-run log stores Lead and single-agent prompts as a hash only.
They can be rebuilt from the task, the frozen findings and the pattern.

**C9. Known limit of validation.** Task text is checked one passage at a time (and one
pair at a time), not for whole-case coherence. In pilot 2 oracle sharing was correct in
58 of 60 answers, which bounds how often the hard evidence fails to identify the cause.

### Main run record, 2026-11-27.

Run by commit `b1bb304` from code at `9c9a263`, with the command in Amendment 3 and no
change to settings or code. 243 of 250 planned tasks produced valid text (50 of 50
audit, 193 of 200 standard; five PAIR and two SUB tasks failed validation three times
and were skipped). 100,094 calls, no restarts, 38.69 US dollars by the harness's
arithmetic. The cost figure inside `report.json` (24.54) covers study calls only.
Nine Lead outputs were cut off and count as incorrect.

Full numbers are in `runs/main/report.json`, which the committed analysis code
reproduces exactly from the logs. Intervals are 95%, resampling tasks.

**Confirmatory tests (Holm-adjusted).**

| Hypothesis | Estimate | Outcome |
|---|---|---|
| H1b: delivering a distractor lowers accuracy | -5.4 points (-7.3 to -3.4), p < 0.001 | Holds. Expected largely by construction (Amendment C4). |
| H2a: without the coverage note, rule-based sharing beats model-chosen sharing by at least 10 points | 23.0 points (17.8 to 28.3), p < 0.001 | Holds as registered. See the caveat below. |
| H3a: in SUB at 36 calls, random-pattern main effects beat leave-one-out | 29.9 points (4.4 to 58.7), p = 0.008, 10 tasks | Holds, with a wide interval. |

**Secondary and descriptive.**

- H1a (check on the environment): passes. Sharing a needed unique fact adds 22.9
  points; substitutes interact negatively (-20.5); a misleading fact and its resolver
  interact positively (+39.8); pair halves interact positively (+17.0, 2.8 to 31.9).
- H1e: when the cause a distractor suggests is already ruled out by other delivered
  findings, delivering the distractor changes accuracy by -0.7 points (-3.1 to +1.7).
  No evidence of harm.
- E3: the Lead tracks the ideal reasoner closely. Accuracy by ideal value: 0.95 at 1,
  0.49 at 1/2, 0.35 at 1/3, 0.26 at 1/4, 0.23 at 1/5. Mean actual minus ideal is +4.1
  points (0.9 to 7.4).
- H2b: the coverage note removes duplicate sends of the common fact (3.8% to 0%).
- H3b: in AND, leave-one-out beats random-pattern main effects by 22.0 points (5.6 to
  38.6). H3d: in PAIR, leave-one-out minus add-one-in is 10.4 points (-31.0 to +49.8),
  inconclusive.
- H3c: averaged over families, leave-one-out levels off near 0.63 and add-one-in near
  0.53 however many calls they are given; random-pattern scoring reaches 0.77 at 36
  calls and 0.87 at 144; the best possible under the limit is 0.99.
- Reference conditions: no findings 19.6%; one agent with half 19.0%; independent
  agents combined 14.7%; one agent with everything 91.1%; team with full sharing 94.2%;
  oracle sharing 97.1%; model-chosen sharing 59.7% without the note and 58.6% with it.

**Caveat on H2a, found after the run (exploratory).** The gap is produced by tempting
distractors. Holders forwarded a tempting distractor 68% of the time in the main run,
although as readers they had marked the same passage as ruling nothing out in 482 of
487 cases. In pilot 1, where distractors were neutral, holders forwarded them 1% of the
time and model-chosen sharing was not below rule-based sharing (86% against 81%, 19
discarded tasks). In this environment a suggestive fact always points at a false cause,
by design, and the benchmark rule never forwards one. So the size of the gap depends on
a design choice made in Amendment 2. What the data support is narrower: under a tight
limit the model prefers suggestive evidence for one cause over decisive evidence
against others, and that preference is costly when the suggestion is unreliable. How
costly it is when suggestions are sometimes right was not measured.

**Other exploratory observations** (`runs/main/exploratory.json`, not pre-specified):

- Coverage note in COM: the needed common fact reached the Lead in 43% of team runs
  without the note and 15% with it; model-chosen accuracy fell 8.7 points (1.3 to
  16.0). Each reader, told the other holds the document too, tends to leave it out.
- PAIR: a holder forwarded its half 53% of the time; both halves reached the Lead in
  about 40% of team runs.
- Team with full sharing minus one agent with everything: +3.1 points (0.4 to 6.0), at
  about four times the tokens per answer (5,446 against 1,404).
- Leak diagnostic: label-shuffle p = 0.048 on 243 tasks. The Lead with no findings is
  about 3 points above chance beyond what its habits explain. Small, and it shifts
  every condition alike, but it is not zero.

### Amendment 4, 2026-11-27. Follow-up study, specified before any follow-up task exists.

**Why.** The main run's sharing gap came from senders forwarding suggestive evidence
that, by design, always pointed at a false cause. That leaves open whether the habit is
a mistake or a reasonable bet. This follow-up measures how the habit performs as the
reliability of suggestive evidence varies, and whether the model changes its behaviour
when told how reliable such evidence is.

**D1. Paired design.** Each task is generated with two versions of each suggestive
passage: one pointing at a false cause (as in the main run) and one pointing at the
true cause, written to match in source, length, strength and hedging. Hard evidence,
scenario and causes are identical. A task therefore has four variants: both suggestions
false, the first true, the second true, both true. Hard findings are extracted once and
reused in every variant; only the suggestive findings change.

**D2. Reliability by reweighting.** If each suggestive fact is right with probability
`p`, independently, accuracy at reliability `p` is the average of the four variants
with weights `(1-p)^2`, `p(1-p)`, `p(1-p)`, `p^2`. This holds when agents are not told
`p`, because their behaviour then cannot depend on it. One run gives the whole curve.

**D3. Conditions.** Three sharing policies, each under the limit `k = 2` with no
coverage note: model-chosen; rule-based with hard evidence only (the main-run
benchmark); and rule-based with the suggestive fact forwarded first. Each is run under
three versions of the brief given to senders and the Lead: nothing said about
reliability; "suggestive leads pointed at the true cause about 1 time in 10"; and
"about 7 times in 10". Reference conditions (full sharing, oracle, one agent with
everything) are run per variant with nothing said.

**D4. Hypotheses.**
- F1 (confirmatory, replication): with both suggestions false and nothing said, the
  hard-evidence rule beats model-chosen sharing by at least 10 points, with the lower
  end of the 95% interval above zero.
- F2 (confirmatory): holders forward the suggestive fact more often when told it is
  right 7 times in 10 than when told 1 time in 10. One-sided test. I do not have a
  confident prior on this.
- Holm correction across F1 and F2.
- F3 (descriptive, the main output): accuracy of each policy across reliability; the
  reliability at which forwarding suggestions first overtakes hard evidence only; and,
  at each stated reliability, model-chosen accuracy against the better of the two rules.
- F4 (check): with nothing said, holders forward the true and false versions at the
  same rate, and the probe rates the two versions as equally strong. If true versions
  are forwarded or rated noticeably more, the two versions are distinguishable and the
  curve overstates the benefit of suggestions.

**D5. Size and cost.** 100 base tasks (20 per family), four variants, three replicates:
22,300 study calls. Expected cost about 14 US dollars, hard stop at 20. Seed 200.

**D6. Validation.** In addition to the main-run checks, a probe must name the intended
cause as the one each of the four suggestive passages most supports. This filter was
not applied in the main run, so the both-false cell is a replication on a slightly
narrower set of tasks.

**D7. Limits known in advance.** The generator knows which version is true and may
write it more convincingly (F4 checks this). The reweighting assumes the two
suggestions are independent. Stated reliabilities are assertions in the brief. The
ideal value function ignores suggestive evidence, so "oracle" sharing is not optimal
when suggestions are reliable. One model, one round, two readers.

Analysis code for this follow-up is `src/teamshare/followup.py` at this commit.

### Follow-up record, 2026-11-27.

Run by commit `1772d71` from code at `42bcbea`, with the command in Amendment 4 and no
change to settings or code. 89 of 100 planned tasks produced valid text (11 failed
validation three times, most often because the probe judged a suggestive passage to
support no cause). 22,273 calls, no restarts, no invalid output, 14.37 US dollars plus
0.42 for a 3-task smoke run. `runs/followup/report.json` is reproduced exactly from the
logs by the committed code. Intervals are 95%, resampling tasks.

**Confirmatory tests (Holm-adjusted).**

| Hypothesis | Estimate | Outcome |
|---|---|---|
| F1: with both suggestions false and nothing said, the hard-evidence rule beats model-chosen sharing by at least 10 points | 23.6 points (14.2 to 33.3), p < 0.001 | Holds. The main-run gap (23.0) replicates on fresh tasks. |
| F2: holders forward the suggestive fact more when told it is right 7 times in 10 than 1 time in 10 | 34.4 points (30.0 to 38.7), p < 0.001 | Holds. |

**F3, accuracy across reliability (nothing said about reliability).**

| Reliability of each suggestion | Model-chosen | Hard evidence only | Suggestion first |
|---|---|---|---|
| 0% | 58% | 82% | 57% |
| 30% | 70% | 84% | 69% |
| 50% | 76% | 85% | 76% |
| 70% | 80% | 85% | 83% |
| 100% | 84% | 85% | 92% |

- Forwarding the suggestion first overtakes hard evidence only at a reliability of 78%
  (interval 59% to 97%).
- Model-chosen sharing does not overtake the hard-evidence rule at any reliability in
  the point estimates.
- Holders forwarded the suggestive fact 70% of the time with nothing said, 74% when
  told it is right 7 times in 10, and 40% when told 1 time in 10.
- Told 1 in 10, at that reliability: model-chosen 76.0%, against 86.8% for the better
  rule; the model trails by 10.8 points (4.1 to 17.9). Without being told it scored
  62.5% at the same reliability.
- Told 7 in 10, at that reliability: model-chosen 83.5%, against 87.8% for the better
  rule; the model trails by 4.3 points (-0.2 to 9.1).

**F4, the design check, did not pass.** With nothing said, holders forwarded the true
version of a suggestive passage more often than the false version: 76% against 64%, a
difference of 12.5 points (4.7 to 20.6). The probe also rated true versions slightly
stronger (2.03 against 1.88 on a 5-point scale). So the two versions are not
indistinguishable. As stated in Amendment 4, the curves therefore overstate the benefit
of suggestions. The bias runs against the main conclusion: the true break-even
reliability is, if anything, higher than 78%. It also means model-chosen accuracy at
high reliability is overstated.

**Reading.** In this task, with two slots, a decisive fact is worth more than a
suggestive one unless suggestions are right roughly three times in four. The model's
default is to forward the suggestion about as often as it does when told suggestions
are right 7 times in 10. It adjusts in the right direction when told otherwise, and
still forwards a suggestion 40% of the time when told it is right 1 time in 10.

**Spending to date:** 56.34 US dollars by the harness's arithmetic, across all runs.

### Errata and follow-up checks, 2026-11-30. After external review.

Everything above this heading is left as written. Where it conflicts with an item
here, this section is the correction.

**E1. Wording.** Where the write-up and demo said "pre-registered", read "pre-specified
in a committed protocol". Nothing was registered with a third party.

**E2. Five fixed logical templates.** The 243 main-study cases are instances of five
logical templates (AND, SUB, COM, CONF, PAIR). Cases differ in wording, in which cause
is true and in which reader plays which role. No result here concerns a structure
outside those five.

**E3. Order of events around pilot 1.** The redesign in Amendment 2 followed pilot 1's
gate results only. The comparison of pilot 1's model-chosen sharing with rule-based
sharing (the "1% forwarded when distractors were neutral" observation) was computed
after the main run. The main run record says so; the write-up's and demo's design
history implied it was known at the time of the redesign.

**E4. What sits beside the 23-point choice gap.** (a) Every distractor in the main run
pointed at a false cause, by design. (b) The rule-based benchmark read each finding's
true role and elimination set from the task plan. The model's senders received finding
text only; the reader's own `rules_out` annotation was recorded but passed neither to
the sender nor to the Lead. So the gap compares a policy with privileged structural
annotations against one without them. It is not a comparison at equal information.
`src/teamshare/diagnostic.py` prepares the paired check (annotations and instruction
varied separately on the same cases and frozen findings); it has not been run.

**E5. The 0.63 and 0.53 figures.** In H3c these are absolute accuracies on the reference
half of the audit outcomes, not fractions of achievable accuracy. "Budget" there means
resampled draws from three stored outcomes per pattern; no new model call was made at
any budget. The "best possible under the limit" of 0.99 is the maximum of 121 noisy
reference means, chosen and scored on the same outcomes, so it is biased upward.
Choosing the best pattern on the estimator half and scoring it on the reference half
gives 0.907 (0.840 to 0.960); the structural oracle's pattern scores 0.967 (0.913 to
1.000) on the reference half.

**E6. Reader count.** The same model, as reader, marked a distractor as ruling nothing
out in 481 of 486 findings, counting the one accepted reading per task and reader. The
earlier "482 of 487" counted one retried reader call as well.

**E7. PAIR forwarding.** A holder forwarded its half of a pair 54% of the time without
the coverage note (52% with it). The main run record's "53%" was a rounding of the two
pooled.

**E8. The failed comparability check (F4).** The follow-up record states that the
failure biases the break-even reliability downward. That direction is not established:
senders forwarded true versions more often and the probe rated them slightly stronger,
which shows the versions were distinguishable, but not how the Lead's use of them
differed. Read the reliability curve and the 78% figure as limited by this, without a
known sign.

**New offline baselines** (`runs/main/followup-2026-11-30.json`, from stored outcomes
only, exploratory). On the 50 audit cases, scored on the reference half: uniform random
choice of exactly two findings per reader (36 patterns) 0.381; model-chosen 0.513;
rule-based 0.844; structural oracle 0.967. Model-chosen minus random: 0.133 (0.059 to
0.207).

### Sender diagnostic, run 2026-11-30 (exploratory)

Code `src/teamshare/diagnostic.py` at commit `e5c882a`, committed before the run. Data
`runs/diagnostic` (8,748 calls, 2.4849 US dollars; estimate before the run was 2.69).
Smoke run of four cases in `runs/diagnostic-smoke`. Cases, reader findings and lead
prompt are the main study's; only the sender's input changes. Nothing here was
pre-specified, and the explicit instruction was written with the main results known.

| Sender sees | Instruction | Accuracy | Hunch forwarded |
|---|---|---|---|
| Finding text only (as in the main study) | As in the main study | 60.9% (55.8 to 66.0) | 68% |
| Text plus its reader's own "rules out" list | As in the main study | 62.3% (57.1 to 67.5) | 66% |
| Finding text only | Adds four sentences: decisive findings first; a suggestion may be wrong | 80.8% (76.4 to 84.9) | 10% |
| Text plus "rules out" list | Adds the four sentences | 80.9% (76.8 to 85.0) | 10% |
| Benchmark rule, main study, same cases | n/a | 82.7% | 0% |

Passing on the reader's annotations changed nothing measurable (+1.4 points, -2.1 to
+4.9). The instruction closed almost all of the gap (+19.9 points, 15.0 to 25.0); what
remains against the benchmark rule is 1.8 points (-2.6 to +6.0). So the 23-point gap is
not explained by the model lacking the benchmark's information about which findings are
decisive. It reflects what the model does by default when nobody tells it how to treat
a suggestion, and four sentences of instruction remove it. The instruction was written
after the results were known and says, in effect, what the benchmark does, in a study
where every suggestion was false. This shows the model can follow the rule, not that it
would find it.
