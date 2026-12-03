# Hunch or Proof: what agents choose to share when each holds part of the evidence

*Ahmed Bakhaty. Evaluated model: Claude Haiku 5.5. November 2026. Interactive demo: `site/index.html`. Full record: [protocol](protocol.md).
A training extension on an open model is written up separately: [writeup-training.md](writeup-training.md).
Corrected 2026-11-30 after review; the changes are listed at the end and in the protocol's errata.*

[Project ownership and AI-assisted workflow](../framework/AUTHORS.md).

## In one paragraph

Two AI analysts each read half the evidence in a case and may pass only two findings to
a lead, who decides. The lead used what it received almost exactly as an ideal reasoner
would. The analysts were the weak point: left to choose, they forwarded a hunch they
had themselves marked as proving nothing 68% of the time, and team accuracy was 60%
against 83% for a simple rule. A follow-up found that forwarding a hunch only pays when hunches are right
about three times in four, and that the model shares as if they were that reliable. A
later diagnostic found that four sentences of instruction remove nearly all of the gap.

## The question

Multi-agent systems usually work by having agents pass findings to one another under
some limit on length or attention. Two questions follow. Which shared findings actually
change the team's answer? And do agents choose well when they cannot send everything?

Most work on credit assignment for language-model teams uses tasks one model can solve
alone, so it says little about sharing. This study builds a task where sharing is
necessary and where the value of every finding is known exactly.

## The setup

Each case is a synthetic investigation. A business metric moved, and exactly one of six
candidate causes is true. Evidence works by elimination.

- **Two analysts** each read four passages and write one finding per passage.
- **A lead** sees no documents. It picks a cause from the findings it is sent.
- **A limit:** each analyst may forward two findings.

Because cases are generated from a plan, each finding has a known role:

| Kind of finding | What it does |
|---|---|
| Decisive | Rules out one or two false causes |
| Duplicate | Decisive, but another finding already covers it |
| Half of a pair | Rules out a cause only together with a fact the other analyst holds |
| Hunch | Suggests a cause without ruling anything out |
| Misleading, and its correction | One analyst's fact appears to rule out the true cause; the other's shows why not |

**The cases come from five fixed logical templates.** The 243 main-study cases differ in
wording, in which cause is true, and in which analyst plays which role, not in logic.
Nothing here tests a structure outside those five. For any set of delivered findings,
the accuracy of an ideal reasoner is computable, which gives a ground truth for both sharing choices and
credit scores.

## What was run

| Run | Cases | Model calls | Purpose |
|---|---|---|---|
| Pilot 1 | 20 | 2,011 | Its gates showed the task was too easy; the design was then revised |
| Pilot 2 | 20 | 2,093 | Checked the revised design against five pre-set gates |
| Main study | 243 | 100,094 | Pre-specified tests |
| Follow-up | 89 | 22,273 | Pre-specified test of a caveat found after the main study |

In the main study every finding was included or withheld by coin flip across many
patterns, so the effect of sharing each finding is estimated from a randomized
experiment. Fifty cases were run under all 256 possible patterns, six times each.
Hypotheses, sample sizes and analysis code were pre-specified in a protocol committed
before the data existed. Intervals below are 95%, resampling cases.

On the order of events: the redesign after pilot 1 was decided from that pilot's gate
results alone. How the pilot's senders compared with the rule was not looked at until
after the main study, and is reported below as a retrospective observation.

## Results

**1. The lead is close to ideal.** Its accuracy tracked the ideal reasoner at every
level of evidence: 95% where the ideal is 100%, 49% where it is 50%, 35% where it is
33%. Once other findings ruled out the cause a hunch pointed at, the hunch had no
measurable effect (-0.7 points, -3.1 to +1.7).

**2. The analysts are the bottleneck.** How often each kind of finding was forwarded by
its holder, against what it was worth when delivered:

| Kind | Forwarded | Change in accuracy when delivered |
|---|---|---|
| Decisive and needed | 74% | +22.9 points |
| Half of a pair | 54% | +9.2 |
| Correction to a misleading fact | 49% | +11.4 |
| Hunch | 68% | -5.4 |
| Misleading fact | 15% | -13.3 |

As readers, the same model marked the hunch as ruling nothing out in 481 of its 486
hunch findings (one accepted reading per case and analyst).

**3. The cost.** Share of cases where the lead named the true cause:

| How evidence reached the lead | Accuracy |
|---|---|
| Analysts answer alone; the more confident answer wins | 14.7% |
| No findings | 19.6% |
| Analysts choose two findings each | 59.7% |
| Benchmark rule: decisive facts first, never a hunch (privileged annotations) | 82.7% |
| One agent with every document | 91.1% |
| Every finding forwarded | 94.2% |
| Best two findings each by the case's plan (structural oracle) | 97.1% |

The benchmark forwards what an analyst could in principle work out from its own
documents. The gap between it and the model's choices is 23.0 points (17.8 to 28.3).

Two facts belong beside that number. **Every hunch in the main study pointed at a
false cause**, by design, so forwarding one could only hurt. And **the benchmark was
given privileged annotations**: it read each finding's true role and exact elimination
set from the plan the case was built from. The model's analysts had the finding text
only; even the causes their own reader said a finding rules out were not passed to
them or to the lead. The comparison is therefore between a model working from text and
a rule working from ground truth, not between two policies with equal information. A
later diagnostic (below) found that giving the analysts their reader's annotations did
not close the gap, and that a four-sentence instruction did. A further 14
points separate the benchmark from the structural oracle, because no analyst can know what
the other holds. That part is not a failure of the model.

**4. When a hunch is worth sending.** In the main study every hunch pointed at a false
cause, by design. The follow-up wrote a true and a false version of each hunch and ran
every mix, which gives accuracy at any reliability as a weighted average.

| Reliability of each hunch | Model's choice | Decisive facts only | Hunch first |
|---|---|---|---|
| 0% | 58% | 82% | 57% |
| 50% | 76% | 85% | 76% |
| 70% | 80% | 85% | 83% |
| 100% | 84% | 85% | 92% |

Forwarding the hunch first overtakes decisive facts only at 78% reliability (59% to
97%). The model's own choices did not beat decisive facts only at any reliability.

The model does respond to being told. Analysts forwarded the hunch 70% of the time when
told nothing, 74% when told hunches are right 7 times in 10, and 40% when told 1 time
in 10. Told 1 in 10, it still trailed the better simple rule by 10.8 points (4.1 to
17.9).

**5. No cheap credit score is right everywhere.** Given a budget of extra runs to work
out which findings matter, leave-one-out levels off at an accuracy of about 0.63 and
scoring findings one at a time at about 0.53, however large the budget. Random-pattern
scoring reaches 0.77 at 36 draws and 0.87 at 144. These are absolute accuracies on the
reference half of the stored outcomes, not shares of what is achievable. A "budget"
here is a number of resampled draws from three stored outcomes per pattern; no new
model call was made at any budget. Leave-one-out wins where every fact is
needed (+22.0 points) and loses where two facts duplicate each other (-29.9 points),
because removing either duplicate costs nothing.

## What held, and how firmly

| Test | Status | Outcome |
|---|---|---|
| Model's choices trail the benchmark rule by at least 10 points | Pre-specified | Holds; replicated on fresh cases (23.6 points) |
| Analysts forward hunches more when told they are reliable | Pre-specified | Holds (34.4 points) |
| Random patterns beat leave-one-out where facts duplicate | Pre-specified | Holds, wide interval, 10 cases |
| Delivering a hunch lowers accuracy on average | Pre-specified | Holds, but largely by construction |
| A hunch still hurts once its cause is ruled out | Pre-specified | No evidence of it |
| Leave-one-out beats one-at-a-time where facts work in pairs | Pre-specified | Inconclusive |
| A note saying who shares which document makes both analysts drop the shared fact (-8.7 points) | Found afterwards | A lead to check |

## Limits

- **Scope.** One model, one round, one direction, two analysts, synthetic cases.
- **Five logical templates.** No case structure outside those five was tested.
- **The size of the gap depends on design choices.** Hunches were made tempting after
  pilot 1 and all pointed at false causes. With bland distractors the model forwarded
  them 1% of the time and matched the benchmark (19 discarded cases, looked at only
  after the main study).
- **A design check failed.** In the follow-up, analysts forwarded true hunches more
  often than false ones (76% against 64%), so the two versions were distinguishable.
  That limits how the reliability curve and the 78% break-even can be read. The data do
  not establish which way, or by how much, the estimate is off.
- **A small leak.** With no evidence the lead found the true cause slightly more often
  than its guessing habits explain (p = 0.048), about 3 points. It shifts every
  condition alike.
- **Validation is passage by passage,** not for whole-case coherence. Best-possible
  sharing scored 97%, which bounds how often the hard evidence fails to identify the
  cause.

## Baselines on the fully-run cases (added 2026-11-30, exploratory)

Fifty cases were run under every sharing pattern, six times each. Three replicates
were used to choose and three to score, so nothing below is scored on outcomes used to
pick it.

| Policy on those 50 cases | Accuracy |
|---|---|
| Two findings each, chosen uniformly at random (36 patterns) | 38.1% |
| The model's own choice | 51.3% |
| Rule with privileged annotations | 84.4% |
| Best set, chosen on one half of the outcomes and scored on the other | 90.7% |
| Structural oracle (best set by the case's plan) | 96.7% |
| Best set found in hindsight on the scoring half | 98.7% |

The model beats random choice by 13.3 points (5.9 to 20.7). The last row is the "best
possible" figure quoted in result 5; it is chosen and scored on the same outcomes and is
optimistic by about 8 points relative to the honest version two rows above it.

## Sender diagnostic (run 2026-11-30, exploratory)

The review asked whether the gap in result 3 came from the benchmark having information
the analysts lacked. All 243 main-study cases were rerun with the same reader findings,
three times per cell, 8,748 calls, 2.48 US dollars.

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

## Corrections made on 2026-11-30

- "Pre-registered" is replaced by "pre-specified in a committed protocol".
- The five fixed logical templates are stated.
- The order of events around pilot 1 is corrected.
- The two caveats on the 23-point comparison now sit beside it.
- The 0.63 and 0.53 figures are described as absolute accuracies, and budgets as
  resampled draws.
- The reader count is 481 of 486, not 482 of 487; the earlier figure included one
  retried reader call.
- The failed comparability check is no longer said to bias the break-even in a
  particular direction.
- The offline baselines and the sender diagnostic above are new.

Original run records and reports are unchanged.

## Reproduce

```bash
pip install -e ".[dev]" && pytest          # no model calls
python -m teamshare.analysis runs/main     # rebuilds the main report from the logs
python -m teamshare.followup --out runs/followup --report-only
python -c "from teamshare.analysis import audit_baselines; print(audit_baselines('runs/main')['all'])"
python -m teamshare.export_demo            # rebuilds the demo from the logs
```

Every model call is in `runs/`. Both reports reproduce exactly from those logs. Total
API cost was 56.34 US dollars by the harness's own arithmetic.
