# Pilot report: team-reward training, one seed (2026-12-01)

> **Correction, 2026-12-03:** the guidance text has five sentences. This report first
> said six; the two mentions below are corrected. No number changed.

> **Update 2026-12-02:** the counterfactual-credit run and the team adapter's held-out
> structures are in [`comparison-report.md`](comparison-report.md).

Written by Claude from the operator session's record (`runs/train/host/sitting-2.md`)
and the files in `runs/train/pilot-team-s0`. Not yet reviewed by the user. This is a
pilot: one method, one seed, four hours. It does not answer the research question,
which needs the counterfactual-credit arm.

## In one paragraph

The training loop works end to end on the GPU: an adapter was trained, saved, reloaded
in a new process and scored against the untrained model on 150 held-out cases. The
trained adapter beat the untrained model by 5.7 points (0.3 to 11.0), a small effect
whose interval barely excludes zero. It did not beat the untrained model given five
sentences of instruction (+1.7 points, -4.0 to +7.3). Validation accuracy showed no
upward trend over the run, and the checkpoint scored was the one from step 15 of 77.
The honest reading is: the mechanics are verified, and there is weak evidence of a
small gain that a prompt also provides.

## Identifiers

| | |
|---|---|
| Code | `git archive` of commit `4355173`, sha256 `ed195f0e…2fadff` (full value in `sitting-2.md`) |
| Configuration | `train/configs/pilot_team.json`; copy in `runs/train/pilot-team-s0/config.json` |
| Cases | `train/cases/pilot-team-s0` (reader notes by Claude Haiku 5.5, prepared offline) |
| Checkpoint scored | `pilot-team-s0/adapter-best`, step 15, fingerprint `5cde5ee6cd9fc690`, sha256 `78adf27d…a845a5` |
| Final checkpoint | `pilot-team-s0/adapter-last`, step 77, fingerprint `a0d332b39466b74f`, sha256 `a25b2546…a907ed`. Not scored on test cases |
| Where the adapters are | On the host's root volume only. They are not in the repository |
| Host | g6e.4xlarge, one L40S, sitting 2, launched 2026-12-01 03:32:36 UTC, stopped by 09:56 UTC |

## Training evidence (review item 1)

| Check | Result | Source |
|---|---|---|
| Model | Qwen/Qwen3-4B-Instruct-2507; investigators and lead. Reader notes: Claude Haiku 5.5 | `config.json`, `report.json` (`notes_*`) |
| Trainable components | 252 LoRA A and 252 LoRA B matrices, 33,030,144 parameters; 4,022,468,096 base parameters frozen | `report.json` |
| Updates | 77 steps, 70 optimizer updates (7 steps had no decision with non-zero advantage), 2,464 episodes, 10,360 trained decisions | `report.json` (`compute`) |
| Adapter changed | Fingerprint `0b7c2650aef0af34` at the start, `a0d332b39466b74f` at the end | `report.json` |
| Policy version used for rollouts | Logged at every step and evaluation; version 15 at the step-15 evaluation, 68 at step 75 | `log.jsonl` |
| Saved and reloaded | A new process loaded `adapter-best` from disk; loaded and saved fingerprints match | `eval-test-adapter-best.json` |
| Initial versus trained, same settings | Same 150 cases, same prompts, greedy decoding, same lead | `eval-test-adapter-best.json`, `episodes-test-adapter-best.jsonl` |
| Full-evidence competence | 0.453 on test cases (0.467 in the preflight, 0.375 on the 40 validation cases) | same |
| Stopped by | Time limit (4 hours), no restart, no setting changed | `report.json` |
| Failure modes seen | Valid-action rate 0.83 untrained; four allocator out-of-memory warnings that recovered (peak 42.7 GB by `nvidia-smi`); no lead reply without an answer | `sitting-2.md` |

## Held-out results (150 test cases, each in two allocations)

Share of cases where the lead named the true cause. "Closed" cases are the 97 where the
evidence can eliminate every false cause.

| Condition | Familiar | Redistributed | Familiar, closed | Redistributed, closed |
|---|---|---|---|---|
| No findings posted | 16.0% | 16.0% | 16.5% | 16.5% |
| Untrained model | 34.0% | 36.0% | 37.1% | 40.2% |
| Note rule (posts by the reader notes; cannot complete a pair) | 37.3% | 38.7% | 47.4% | 47.4% |
| Untrained model with five sentences of guidance | 39.3% | 38.7% | 47.4% | 46.4% |
| **Trained adapter (step 15)** | **40.7%** | **40.7%** | **51.5%** | **48.5%** |
| Trained adapter with guidance | 40.0% | 43.3% | 49.5% | 52.6% |
| One untrained model with all the evidence | 45.3% | | | |
| ORACLE reference (uses the case plan) | 66.7% | 68.0% | 84.5% | 87.6% |

Paired differences, both allocations pooled by case (`python -m teamshare.train.report
runs/train/pilot-team-s0`; 95% bootstrap intervals over 150 cases; no correction for
several comparisons):

| Comparison | Difference in accuracy |
|---|---|
| Trained minus untrained | +5.7 points (+0.3 to +11.0) |
| Trained minus untrained with guidance | +1.7 (-4.0 to +7.3) |
| Guidance alone, untrained | +4.0 (-2.0 to +10.0) |
| Trained minus note rule | +2.7 (-3.3 to +8.3) |
| ORACLE minus trained | +26.7 (+19.7 to +34.0) |
| Extra loss under redistribution, trained minus untrained | +2.0 (-8.7 to +12.7) |

On closed cases in the familiar allocation the trained adapter is 14.4 points above
the untrained model (5.2 to 23.7); that subgroup was not singled out in advance.

## Did it learn?

- **For:** the pooled gain over the untrained model; a gain in the value of what was
  posted (+4.2 points of ideal-reader value, 0.8 to 7.6); valid actions rose from 84%
  to about 95% on validation cases as training went on; mean training reward rose from
  0.41 in the first 11 steps to 0.45 in the last 11.
- **Against:** validation accuracy (40 cases) was 30.0% before training and 35, 35, 30,
  35, 30% at steps 15 to 75, which is flat within noise. The scored checkpoint was
  chosen as the best of five on those 40 cases, so the choice of step 15 is itself
  mostly noise. The gain disappears against a prompted baseline.
- **Scale:** 70 updates is very little training. Each step took about 183 seconds, of
  which rollouts were 128.

## What this does not show

- Nothing about counterfactual credit, which has not been run.
- Nothing about other seeds, four investigators, or held-out logical structures: the
  structural evaluation (Stage 5b) did not run because 74 minutes remained and the
  rule required 75.
- Nothing about the final checkpoint on test cases.
- The lead is weak: even the ORACLE's boards score 67 to 68%, so every team number is
  capped well below 100%.

## Measured compute and cost

| | Measured |
|---|---|
| Sitting 2 | 377 instance-minutes to the stop request, at most 384 to stopped |
| Per stage | Setup 2, smoke 11, preflight 23, pilot 241, evaluation 40, prompted follow-up 39 minutes |
| Training | 77 steps in 4 hours: rollout 9,880 s, optimizer 2,290 s, evaluation 1,913 s |
| Tokens in training | 1.25 million generated, 33.5 million prompt; 8.6 million through the optimizer |
| GPU memory | 18.5 to 19.6 GB by PyTorch's peak counter; 42.7 GB peak by `nvidia-smi` |

Cost: the hourly rate has not been checked against the AWS bill. At the third-party
listing of about 3.00 US dollars per hour for g6e.4xlarge, sitting 2 cost about 19
dollars. On g6e.xlarge (about 1.86) the same sitting would be about 12.

## Estimate for further runs, from the measured times

One training run with its evaluation and prompted follow-up is 4 h + 40 min + 39 min,
about 5.3 instance-hours; add about 40 minutes (not measured) for held-out structures.

| Work | Instance-hours | At 1.86 per hour | At 3.00 per hour |
|---|---|---|---|
| Counterfactual-credit run, one seed, equal time, plus Stage 5b for both adapters | about 7.5 | 14 | 23 |
| Three seeds for each of two methods (five more runs) | about 27 | 50 | 81 |
| Four investigators, single-agent baseline, transfer test | not estimated; no measurement yet | | |

**Power, stated before running more:** with 150 paired test cases the interval on a
difference is about plus or minus 5.5 points. Two credit methods that differ by less
than about 8 points will not be told apart by one seed each. Since training itself
moved accuracy by about 6 points here, a detectable difference between methods is
unlikely at this scale unless one method learns much faster. More test cases are
cheap; more training per run is not.
