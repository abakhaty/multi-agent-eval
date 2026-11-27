# Hunch or Proof: what agents choose to share when each holds part of the evidence

*Claude Haiku 5.5, November 2026. Interactive demo: `site/index.html`. Full record: [protocol](protocol.md).*

## In one paragraph

Two AI analysts each read half the evidence in a case and may pass only two findings to
a lead, who decides. The lead used what it received almost exactly as an ideal reasoner
would. The analysts were the weak point: 68% of the time they forwarded a hunch that
they had themselves marked as proving nothing, and team accuracy fell from 83% to 60%
as a result. A follow-up found that forwarding a hunch only pays when hunches are right
about three times in four, and that the model shares as if they were that reliable.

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

Five case types combine these. For any set of delivered findings, the accuracy of an
ideal reasoner is computable, which gives a ground truth for both sharing choices and
credit scores.

## What was run

| Run | Cases | Model calls | Purpose |
|---|---|---|---|
| Pilot 1 | 20 | 2,011 | Found the task too easy; design revised |
| Pilot 2 | 20 | 2,093 | Checked the revised design against five pre-set gates |
| Main study | 243 | 100,094 | Pre-registered tests |
| Follow-up | 89 | 22,273 | Pre-registered test of a caveat found after the main study |

In the main study every finding was included or withheld by coin flip across many
patterns, so the effect of sharing each finding is estimated from a randomized
experiment. Fifty cases were run under all 256 possible patterns, six times each.
Hypotheses, sample sizes and analysis code were committed before the data existed.
Intervals below are 95%, resampling cases.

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

As readers, the same model marked the hunch as ruling nothing out in 482 of 487 cases.

**3. The cost.** Share of cases where the lead named the true cause:

| How evidence reached the lead | Accuracy |
|---|---|
| Analysts answer alone; the more confident answer wins | 14.7% |
| No findings | 19.6% |
| Analysts choose two findings each | 59.7% |
| Fair benchmark: decisive facts first, never a hunch | 82.7% |
| One agent with every document | 91.1% |
| Every finding forwarded | 94.2% |
| Best possible two findings each | 97.1% |

The fair benchmark uses only what an analyst could work out from its own documents. The
gap between it and the model's choices is 23.0 points (17.8 to 28.3). A further 14
points separate the benchmark from the best possible, because no analyst can know what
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
out which findings matter, leave-one-out levels off near 63% of achievable accuracy and
scoring findings one at a time near 53%, however large the budget. Random-pattern
scoring reaches 77% at 36 runs and 87% at 144. Leave-one-out wins where every fact is
needed (+22.0 points) and loses where two facts duplicate each other (-29.9 points),
because removing either duplicate costs nothing.

## What held, and how firmly

| Test | Status | Outcome |
|---|---|---|
| Model's choices trail the fair benchmark by at least 10 points | Pre-registered | Holds; replicated on fresh cases (23.6 points) |
| Analysts forward hunches more when told they are reliable | Pre-registered | Holds (34.4 points) |
| Random patterns beat leave-one-out where facts duplicate | Pre-registered | Holds, wide interval, 10 cases |
| Delivering a hunch lowers accuracy on average | Pre-registered | Holds, but largely by construction |
| A hunch still hurts once its cause is ruled out | Pre-registered | No evidence of it |
| Leave-one-out beats one-at-a-time where facts work in pairs | Pre-registered | Inconclusive |
| A note saying who shares which document makes both analysts drop the shared fact (-8.7 points) | Found afterwards | A lead to check |

## Limits

- **Scope.** One model, one round, one direction, two analysts, synthetic cases.
- **The size of the gap depends on a design choice.** Hunches were made tempting after
  pilot 1. With bland distractors the model forwarded them 1% of the time and matched
  the benchmark (19 discarded cases).
- **A design check failed.** In the follow-up, analysts forwarded true hunches more
  often than false ones (76% against 64%), so the two versions were distinguishable.
  This overstates the value of hunches, which means the true break-even is, if
  anything, above 78%.
- **A small leak.** With no evidence the lead found the true cause slightly more often
  than its guessing habits explain (p = 0.048), about 3 points. It shifts every
  condition alike.
- **Validation is passage by passage,** not for whole-case coherence. Best-possible
  sharing scored 97%, which bounds how often the hard evidence fails to identify the
  cause.

## Reproduce

```bash
pip install -e ".[dev]" && pytest          # no model calls
python -m teamshare.analysis runs/main     # rebuilds the main report from the logs
python -m teamshare.followup --out runs/followup --report-only
python -m teamshare.export_demo            # rebuilds the demo from the logs
```

Every model call is in `runs/`. Both reports reproduce exactly from those logs. Total
API cost was 56.34 US dollars by the harness's own arithmetic.
