# Can training teach a team to share? Team reward against counterfactual credit

*Qwen3-4B-Instruct-2507 with LoRA adapters, December 2026. A pilot-scale extension of
[Hunch or Proof](writeup.md). Interactive demo: `site/index.html`, section "Can training
teach a team to share better?". Full record: [protocol](training/protocol.md),
[decision log](training/decisions.md), [comparison report](training/comparison-report.md).*

[Project ownership and AI-assisted workflow](../framework/AUTHORS.md).

## In one paragraph

Two small-model investigators each hold part of the evidence and may post only two
findings to a lead who decides. Each credit method received the same training-time
budget, with one run per method. The pre-specified comparison of validation-selected
checkpoints found no detectable counterfactual-credit advantage: -2.3 points
(-7.0 to +2.3). Secondary final-checkpoint gains over the untrained model were +8.3
points for team reward and +7.7 for counterfactual credit. Validation-selected
checkpoints gained +10.6 and +11.9 points on four unfamiliar logical structures,
while both trailed a scripted rule in the point estimates. Neither final checkpoint
established an advantage over a five-sentence prompted baseline. These uncertain
comparisons do not establish equivalence between methods or between training and
prompting.

## The question

*At equal total training compute, does counterfactual contribution credit produce more
robust cooperation than shared outcome rewards when the same evidence is redistributed
among teammates?*

The first study measured a frozen model and found that it shares hunches by default.
This one asks whether training can change sharing behaviour, and whether the way credit
is assigned matters.

## The setup

- **Cases.** A business metric moved; one of six causes is true. Evidence is generated
  from a plan: single facts that rule causes out, a pair (a rule and a reading that
  rule a cause out only together), and hunches that are right 70% of the time. In 30%
  of cases the evidence cannot rule out every false cause.
- **Team.** Two investigators with four private sources each and their own conversation
  history. Each turn one of them reads a source, posts a finding with a list of the
  causes it rules out, asks a teammate, replies, or passes. Two posts each. A fixed lead
  sees only the board.
- **Models.** Investigators and lead are Qwen3-4B. The note attached to each source was
  written once, beforehand, by Claude Haiku 5.5, which read each source by itself and
  never saw the plan. Only the investigators are trained (33 million adapter
  parameters; 4 billion frozen).
- **Two credit methods, one loss.** Team reward: several episodes per case, every
  decision credited with its episode's outcome minus the case average. Counterfactual
  credit: one episode per case; at two points the full state is restored and four
  alternative actions are each played to the end; an action is credited with its
  outcome minus the others'.
- **Equal compute** means four hours of wall-clock time on the same GPU, same code,
  same cases, same settings. This and the primary comparison were written down before
  the counterfactual run.
- **Redistribution.** Every test case is also scored with the same evidence dealt
  differently between the two investigators.

## What ran

| Sitting | What | Outcome |
|---|---|---|
| 1 | Setup, small-model smoke run, preflight | Preflight failed four of five gates; nothing trained |
| 2 | Team-reward run, 4 hours | 77 steps; all gates passed |
| 3 | Counterfactual run, 4 hours; held-out structures for the team adapter | 49 steps |
| 4 | Held-out structures for the counterfactual adapter; final checkpoints | Complete |

Sitting 1's failure changed the design, and that is part of the record. The lead had
been given no room to reason. Part of the hand-written evidence did not mean what the
plan said. The 4B model could not write reliable source notes or combine a pair
unaided. Fixes: a fixed answer form for the lead, rewritten evidence checked against a
stronger reader, notes from Claude Haiku, and investigators (not the lead) declaring
what a completed pair rules out. Gates were amended after they failed; originals and
their values are kept. Details: [sitting 1 review](training/sitting-1-review.md).

## Results

The primary comparison uses validation-selected checkpoints. Final-checkpoint
comparisons are secondary; the structural evaluations use the validation-selected
checkpoints.

The table below gives the share of main test cases where the lead named the true
cause. Its trained rows are final checkpoints, so this is a secondary result.

| Who plays the investigators | Dealt as in training | Dealt differently |
|---|---|---|
| No findings posted | 16.0% | 16.0% |
| Untrained model | 34.0% | 36.0% |
| Simple rule: post what the notes say is decisive | 37.3% | 38.7% |
| Untrained model, told how to choose | 39.3% | 38.7% |
| Trained with a team reward | 44.7% | 42.0% |
| Trained with counterfactual credit | 40.0% | 45.3% |
| Reference that knows the case plan | 66.7% | 68.0% |

**1. No detectable difference between the credit methods.**

| Counterfactual minus team reward | Difference |
|---|---|
| Test cases, checkpoints picked on validation (the comparison fixed in advance) | -2.3 points (-7.0 to +2.3) |
| Test cases, final checkpoints | -0.7 (-6.3 to +5.3) |
| Four logical structures never seen in training, validation-selected checkpoints | +1.2 (-3.4 to +6.2) |

**2. Improvements depend on the checkpoint and evaluation.** On the 150 main test
cases, the validation-selected checkpoints improved over the untrained model by
+5.7 points (+0.3 to +11.0) for team reward and +3.3 (-1.7 to +8.7) for
counterfactual credit. The secondary final-checkpoint gains were +8.3 (+3.0 to +13.7)
and +7.7 (+1.0 to +14.3), respectively.

On 160 cases across four unfamiliar logical structures, the validation-selected
checkpoints gained +10.6 points (+5.3 to +15.9) for team reward and +11.9
(+6.6 to +17.2) for counterfactual credit over the untrained model. Both trailed the
scripted note rule by about 6 to 7 points in the point estimates. A prompted
baseline was not run on these structural evaluations.

**3. No established robustness advantage.** The direction of the redistribution
change depends on the checkpoint. The validation-selected counterfactual checkpoint
lost about 7 points when the evidence was dealt differently; its final checkpoint
gained about 5. These runs do not establish more robust cooperation for either
credit method.

**4. Same time, very different use of it.**

| In four hours | Team reward | Counterfactual credit |
|---|---|---|
| Training steps | 77 | 49 |
| Decisions trained on | 10,360 | 632 |
| Seconds generating / optimising | 9,880 / 2,290 | 12,849 / 135 |

Counterfactual credit trained on 632 decisions, versus 10,360 for team reward, and
the accuracy difference between the methods remained uncertain. These counts do not
isolate credit-signal quality or establish sample efficiency: the methods spent their
time on different operations. In 14 of the counterfactual run's 49 steps, the sampled
alternatives were the same action, so their gradients cancelled.

**5. No established advantage over prompting.** On the main test cases, the final
team-reward and counterfactual checkpoints exceeded the untrained model given five
sentences of guidance by +4.3 points (-1.3 to +10.0) and +3.7 (-1.7 to +9.0).
Neither difference establishes superiority. Guidance alone improved the untrained
model by +4.0 points (-2.0 to +10.0), so its own effect was also uncertain. These
results do not establish that prompting and training are equivalent.

## Limits

- **One seed per method.** Variation between runs of the same method is unmeasured and
  could exceed every difference above.
- **Small.** Seventy and 48 updates. Case-level intervals span several percentage
  points, so small differences between methods are not resolved reliably.
- **A weak lead.** Even the reference board scores about 67%, indicating a substantial
  downstream bottleneck. This reference score is not a formal upper bound.
- **Checkpoint choice.** The comparison fixed in advance used the best of a few
  checkpoints on 40 validation cases, which turned out to be a noisy choice. Final
  checkpoints are reported beside it.
- **Mixed models.** Results are about 4B investigators working from a stronger model's
  notes.
- **Not run:** more seeds, four investigators in training, a trained single agent, and
  transfer to the first study's cases.
- **Not a replication of C3.** The counterfactual scheme follows C3's budget (eight
  extra outcomes per case, leave-one-out baseline) but uses adapters, a plain policy
  gradient and private histories.

## Cost

Four sittings, about 16 instance-hours, roughly 46 US dollars at third-party listed
rates that have not been checked against the bill. About 1.60 dollars of API for source
notes and text checks.

## Reproduce

```bash
pip install -e ".[dev]" && pytest                      # no GPU, no model calls
python -m teamshare.train.report runs/train/pilot-team-s0
python -m teamshare.train.report runs/train/pilot-cf-s0 runs/train/pilot-team-s0
python -m teamshare.train.report runs/train/pilot-cf-s0 runs/train/pilot-team-s0 adapter-last
python -m teamshare.export_demo --page-only            # rebuilds the demo's training section
```

Every episode behind these numbers is in `runs/train/`. The four adapters are on the
training host's disk and are not in the repository. Training itself needs a GPU with
48 GB: `python -m teamshare.train.rl --config train/configs/pilot_team.json`.

## Presentation corrections, 2026-12-02

The summary now distinguishes the pre-specified validation-selected comparison from
secondary final-checkpoint results and labels the checkpoints used for structural
evaluation. The guidance is five sentences. Claims of equivalent performance or a
stronger signal per trained decision have been replaced with the measured comparisons
and their uncertainty. The scripted-rule comparison and the uncertainty in guidance
alone are explicit. These prose corrections leave the recorded results, training code
and historical protocol unchanged.
