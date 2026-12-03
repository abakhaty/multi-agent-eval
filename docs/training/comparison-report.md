# Team credit against counterfactual credit: first comparison (2026-12-02)

> **Presentation erratum — December 2, 2026.** The primary comparison is the
> validation-selected checkpoint comparison: counterfactual minus team reward
> -2.3 points [-7.0, +2.3]. Final-checkpoint comparisons are secondary, and structural
> evaluations use validation-selected checkpoints. Training guidance has five sentences.
> A non-significant difference does not establish equivalence with prompting or
> between credit methods; different decision counts do not establish a stronger signal
> or causal sample efficiency. Both selected policies trail the scripted rule on
> unfamiliar structures. See the [corrected synthesis](../writeup-training.md). The report below
> retains its original record.


> **Revised later on 2026-12-02 after sitting 4**, which scored the final checkpoints and
> the counterfactual adapter's held-out structures. Two statements in the first version
> did not survive and are corrected below under "What sitting 4 changed".

Written by Claude from the operator session's record (`runs/train/host/sitting-3.md`)
and the files in `runs/train/pilot-team-s0` and `runs/train/pilot-cf-s0`. Not yet
reviewed by the user. The comparison and how to read it were fixed beforehand in
[`protocol.md`](protocol.md), Amendment 2. One seed per method.

## In one paragraph

At equal wall-clock time on the same hardware, counterfactual credit and a shared team
reward produced adapters that cannot be told apart, in accuracy or in robustness. The
primary comparison shows no detectable difference (counterfactual minus team: -2.3
points, -7.0 to +2.3), and nor do the final checkpoints (-0.7, -6.3 to +5.3) or four
logical structures neither adapter was trained on (+1.2, -3.4 to +6.2). Both methods
learned something: each final checkpoint beats the untrained model by about 8 points on
test cases and by 11 to 12 points on the new structures. Neither clearly beats the
untrained model given six sentences of instruction, and both trail a simple rule on the
new structures. Counterfactual credit reached the same place from 632 trained decisions
against 10,360. This is one seed per method.

## Identifiers

| | Team credit | Counterfactual credit |
|---|---|---|
| Config | `train/configs/pilot_team.json` | `train/configs/pilot_cf.json` |
| Code | archive of `4355173` | archive of `151fcea` (rollout and update code unchanged) |
| Host | g6e.4xlarge, sitting 2 | g6e.4xlarge, sitting 3 |
| Checkpoint scored | `adapter-best`, step 15, fingerprint `5cde5ee6cd9fc690`, sha256 `78adf27d…a845a5` | `adapter-best`, step 15, fingerprint `15c49c9faf370dcd`, sha256 `965c7b74…dec65f0` |
| Outputs | `runs/train/pilot-team-s0` | `runs/train/pilot-cf-s0` |

All four adapters (best and final for each run) exist only on the host's disk. The untrained model's and the reference
conditions' scores in sitting 3 reproduce sitting 2's exactly.

## What the same four hours bought

| | Team credit | Counterfactual credit |
|---|---|---|
| Steps completed | 77 | 49 |
| Optimizer updates | 70 | 48, of which 14 had a gradient norm under 0.001 |
| Episodes played | 2,464 | 392 base episodes and 3,136 branches |
| Investigator turns generated | 34,496 | 29,156 |
| Lead calls | 2,464 | 3,528 |
| **Decisions trained on** | **10,360** | **632** |
| Tokens through the optimizer | 8.63 million | 0.48 million |
| Seconds in rollouts / optimizer / evaluation | 9,880 / 2,290 / 1,913 | 12,849 / 135 / 1,195 |
| Tokens generated / read in training | 1.25 M / 33.5 M | 1.24 M / 31.2 M |

Counterfactual credit trains only on the alternatives at two decision points per case,
and only where their outcomes differ. It spent nearly all of its time generating and
almost none optimising, and still ended level with team credit. On average 12.9 of 64 alternatives per step had
a non-zero advantage. In 14 steps the loss was exactly zero although some advantages
were not: within a decision point the advantages sum to zero, so when the sampled
alternatives are the same action (four copies of "inspect S1", say) their gradients
cancel. This is the method working as specified.

## Held-out test cases (150 cases, two allocations each)

| Condition | Familiar | Redistributed |
|---|---|---|
| No findings posted | 16.0% | 16.0% |
| Untrained model | 34.0% | 36.0% |
| Note rule | 37.3% | 38.7% |
| Team credit | 40.7% | 40.7% |
| Counterfactual credit | 42.0% | 34.7% |
| ORACLE reference (uses the case plan) | 66.7% | 68.0% |

| Comparison (pooled by case, 95% interval) | Difference |
|---|---|
| **Primary: counterfactual minus team** | **-2.3 points (-7.0 to +2.3): no detectable difference** |
| Counterfactual minus team, familiar | +1.3 (-5.3 to +7.3) |
| Counterfactual minus team, redistributed | -6.0 (-13.3 to +0.7) |
| Team minus untrained | +5.7 (+0.3 to +11.0) |
| Counterfactual minus untrained | +3.3 (-1.7 to +8.7) |
| Extra loss under redistribution, counterfactual against untrained | +9.3 (-1.3 to +20.0) |
| Extra loss under redistribution, team against untrained | +2.0 (-8.7 to +12.7) |

Reproduce: `python -m teamshare.train.report runs/train/pilot-cf-s0
runs/train/pilot-team-s0` and the same command with one run.

## Held-out structures, team adapter only

Forty cases per suite (20 with four investigators), two allocations each, from a seed
never used in training. Accuracy, familiar / redistributed.

| Suite | Team credit | Untrained | Note rule | ORACLE |
|---|---|---|---|---|
| Training structure, fresh cases | 42.5 / 32.5 | 32.5 / 20.0 | 25.0 / 35.0 | 77.5 / 75.0 |
| Training structure, new cause types | 30.0 / 40.0 | 35.0 / 32.5 | 30.0 / 32.5 | 65.0 / 65.0 |
| New: one item rules out three causes | 57.5 / 55.0 | 47.5 / 45.0 | 60.0 / 57.5 | 87.5 / 92.5 |
| New: no pair at all | 72.5 / 60.0 | 45.0 / 45.0 | 90.0 / 82.5 | 87.5 / 92.5 |
| New: a misleading source and its correction | 32.5 / 27.5 | 35.0 / 30.0 | 47.5 / 30.0 | 90.0 / 87.5 |
| New: two pairs | 40.0 / 50.0 | 32.5 / 30.0 | 40.0 / 45.0 | 95.0 / 87.5 |
| Four investigators | 25.0 / 35.0 | 20.0 / 35.0 | 55.0 / 55.0 | 65.0 / 70.0 |

Pooled over the four new structures (160 cases), not a pre-specified test: team minus
untrained +10.6 points (+5.3 to +15.9); team minus note rule -7.2 (-13.8 to -0.3). So
the trained adapter's gain over the untrained model carries to structures it never saw,
and it still trails a simple rule there, mostly where no pair exists and the rule is
close to ideal. It did not help with a misleading source or with four investigators.

## What sitting 4 added

Evaluation only, 134 to 140 instance-minutes on g6e.xlarge. Record:
`runs/train/host/sitting-4.md`. The owner removed the time cap for this sitting.

**Final checkpoints on the 150 test cases** (step 77 for team, step 49 for
counterfactual; loaded fingerprints equal each run report's final fingerprint):

| Condition | Familiar | Redistributed |
|---|---|---|
| Team credit, final | 44.7% | 42.0% |
| Counterfactual credit, final | 40.0% | 45.3% |

| Comparison (pooled by case) | Difference |
|---|---|
| Counterfactual minus team, final checkpoints | -0.7 points (-6.3 to +5.3) |
| Team final minus untrained | +8.3 (+3.0 to +13.7) |
| Counterfactual final minus untrained | +7.7 (+1.0 to +14.3) |
| Team final minus untrained with guidance | +4.3 (-1.3 to +10.0) |
| Counterfactual final minus untrained with guidance | +3.7 (-1.7 to +9.0) |

The final-checkpoint files show `fingerprint_matches: false` because the evaluator
looked for a provenance file the final checkpoint does not have. The fingerprints do
match the run reports; the evaluator has been fixed for later runs.

**Held-out structures, counterfactual adapter** (same 40 cases per suite as the team
adapter; accuracy familiar / redistributed):

| Suite | Counterfactual | Team | Untrained |
|---|---|---|---|
| Training structure, fresh cases | 35.0 / 20.0 | 42.5 / 32.5 | 32.5 / 20.0 |
| Training structure, new cause types | 40.0 / 37.5 | 30.0 / 40.0 | 35.0 / 32.5 |
| New: one item rules out three causes | 60.0 / 50.0 | 57.5 / 55.0 | 47.5 / 45.0 |
| New: no pair at all | 72.5 / 75.0 | 72.5 / 60.0 | 45.0 / 45.0 |
| New: a misleading source and its correction | 27.5 / 32.5 | 32.5 / 27.5 | 35.0 / 30.0 |
| New: two pairs | 50.0 / 37.5 | 40.0 / 50.0 | 32.5 / 30.0 |
| Four investigators | 20.0 / 35.0 | 25.0 / 35.0 | 20.0 / 35.0 |

| Pooled over the four new structures (160 cases) | Difference |
|---|---|
| Counterfactual minus team | +1.2 points (-3.4 to +6.2) |
| Counterfactual minus untrained | +11.9 (+6.6 to +17.2) |
| Team minus untrained | +10.6 (+5.3 to +15.9) |
| Counterfactual minus note rule | -5.9 (-11.6 to -0.3) |

**Prompted baseline, counterfactual `adapter-best`:** with the guidance text it scored
37.3% / 38.0%, against 39.3% / 38.7% for the untrained model with the same text.

## What sitting 4 changed

The first version of this report, written from `adapter-best` on the test cases alone,
said two things that the fuller data do not support.

- **"On redistributed evidence it leaned the other way."** At `adapter-best` the
  counterfactual adapter lost 7 points under redistribution. At its final checkpoint it
  gained 5, and on the held-out structures there is no pattern. The 7-point loss was
  noise from one checkpoint. Neither adapter shows a reliable loss under redistribution.
- **"The counterfactual adapter was not distinguishable from the untrained model."**
  True of `adapter-best` on the test cases (+3.3, -1.7 to +8.7). Not true of its final
  checkpoint (+7.7) or of the held-out structures (+11.9).

It also shows that `adapter-best`, the best of a few checkpoints on 40 validation
cases, was a poor choice of what to score: for both methods the final checkpoint did at
least as well. The primary comparison was fixed on `adapter-best` beforehand and is
reported as such; its conclusion, no detectable difference, is the same either way.

## What is still missing

- **More than one seed.** Seed-to-seed variation is unmeasured and could be larger than
  any difference above.
- Four investigators as a training condition, a single-agent trained baseline, and
  transfer to the first study's cases.

## Reading it honestly

- The answer to the research question at this scale is: **no detectable advantage for
  counterfactual credit, in accuracy or in robustness.** That is not evidence the two
  are equivalent; with these sample sizes a difference of 5 points either way would
  be missed.
- Counterfactual credit got the same result from one sixteenth of the trained
  decisions. Per decision its signal is far stronger; per GPU-hour, as configured here,
  the two came out level. Whether a less wasteful scheme (decision points drawn where
  actions differ, duplicate alternatives skipped) would pull ahead is a hypothesis for
  a future run, not something these data show.
- Both training effects are small next to the 25 to 30 points separating either adapter
  from the reference, and they are about the size of what a short prompt does.

## Cost

Sitting 3: 428 to 435 instance-minutes on g6e.4xlarge, about 21.50 US dollars at the
unconfirmed third-party listing of 3.00 per hour. Sitting 4: 134 to 140 minutes on
g6e.xlarge, about 4.30 dollars at the listing of 1.86. No API calls in either.
