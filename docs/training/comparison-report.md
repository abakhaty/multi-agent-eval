# Team credit against counterfactual credit: first comparison (2026-12-02)

Written by Claude from the operator session's record (`runs/train/host/sitting-3.md`)
and the files in `runs/train/pilot-team-s0` and `runs/train/pilot-cf-s0`. Not yet
reviewed by the user. The comparison and how to read it were fixed beforehand in
[`protocol.md`](protocol.md), Amendment 2. One seed per method.

## In one paragraph

At equal wall-clock time on the same hardware, counterfactual credit did **not**
produce better or more robust cooperation than a shared team reward. The primary
comparison shows no detectable difference (counterfactual minus team: -2.3 points, -7.0
to +2.3). When the same evidence was dealt differently the counterfactual adapter lost
7 points and the team adapter lost none, a gap of 6 points whose interval just includes
zero. The counterfactual adapter was not distinguishable from the untrained model. The
likely reason is cost: in the same four hours counterfactual credit produced 632
trained decisions against 10,360. This is one seed each, so it shows what happened in
these two runs, not what the methods do in general.

## Identifiers

| | Team credit | Counterfactual credit |
|---|---|---|
| Config | `train/configs/pilot_team.json` | `train/configs/pilot_cf.json` |
| Code | archive of `4355173` | archive of `151fcea` (rollout and update code unchanged) |
| Host | g6e.4xlarge, sitting 2 | g6e.4xlarge, sitting 3 |
| Checkpoint scored | `adapter-best`, step 15, fingerprint `5cde5ee6cd9fc690`, sha256 `78adf27d…a845a5` | `adapter-best`, step 15, fingerprint `15c49c9faf370dcd`, sha256 `965c7b74…dec65f0` |
| Outputs | `runs/train/pilot-team-s0` | `runs/train/pilot-cf-s0` |

Both adapters exist only on the host's disk. The untrained model's and the reference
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
and only where their outcomes differ. On average 12.9 of 64 alternatives per step had
a non-zero advantage. In 14 steps the loss was exactly zero although some advantages
were not: within a decision point the advantages sum to zero, so when the sampled
alternatives are the same action (four copies of "inspect S1", say) their gradients
cancel. This is the method working as specified, and it is where its compute went.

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

## What is missing

- **Held-out structures for the counterfactual adapter.** The pass was cut off by the
  sitting's time limit on suite 6 of 7, and the evaluator saved nothing until the end
  (Claude's design error; it now saves after every suite and resumes). The team
  adapter's pass took 88 minutes against an estimate of 60.
- **Final checkpoints** of both runs on test cases.
- **The prompted baseline** for the counterfactual adapter.
- **More than one seed.** Seed-to-seed variation is unmeasured and could be larger than
  any difference above.

## Reading it honestly

- The answer to the research question at this scale is **no**: counterfactual credit
  did not give more robust cooperation at equal compute, and on redistributed evidence
  it leaned the other way.
- A fair objection is that this counterfactual scheme is wasteful as configured:
  decision points are drawn uniformly, so many fall where the policy has only one
  sensible action. Drawing them where actions differ, or skipping duplicate
  alternatives, would raise the yield. That is a hypothesis for a future run, not
  something these data show, and tuning it now would be tuning after the result.
- Both training effects are small next to the 26 to 29 points separating either
  adapter from the reference, and next to what a prompt does.

## Cost

Sitting 3: 428 to 435 instance-minutes on g6e.4xlarge, about 21.50 US dollars at the
unconfirmed third-party listing of 3.00 per hour. No API calls.
