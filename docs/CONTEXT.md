# Project context

Read this first when resuming. It says what exists, what is in progress, and where the
details live. Keep it short; put reasoning in the decision log.

## What this project is

**Hunch or Proof**: a study of what language-model agents share when each holds part of
the evidence.

1. **Frozen-model study (complete).** Two analysts, one lead, one round, Claude Haiku
   5.5, no training. Finding: the lead used evidence almost ideally; the analysts chose
   badly, forwarding hunches over decisive facts.
   - Record: `docs/protocol.md` (hypotheses, amendments, run records).
   - Write-up: `docs/writeup.md`. Demo: `site/index.html`.
   - Code: `src/teamshare/*.py`. Logs: `runs/main`, `runs/followup`, pilots.
   - Do not change these. Both reports reproduce exactly from the logs.

2. **Training extension (in progress).** Multi-round, multi-agent reinforcement learning
   on an open model. Question: at equal total training compute, does counterfactual
   contribution credit produce more robust cooperation than a shared outcome reward
   when the same evidence is redistributed among teammates?
   - Plan: `docs/training/protocol.md`. Decisions: `docs/training/decisions.md`.
   - Code: `src/teamshare/train/`. Host scripts: `train/remote/`.
   - Run directories will be `runs/train/<run-name>/`. Adapters stay off git.

## State of the training extension (2026-11-30)

| Piece | State |
|---|---|
| Environment: cases, redistribution, turns, requests, snapshots | Built, tested on CPU |
| Reader notes, baselines, evaluation from a saved adapter | Built, tested on CPU |
| Training loop with team credit and counterfactual credit | Built, tested on CPU with a tiny random model and a 0.6B model |
| GPU sitting 1 (2026-11-30) | Setup and smoke run passed; preflight failed four gates; **no pilot, no result about learning**. See `docs/training/sitting-1-review.md` |
| Changes for sitting 2 (reader notes from Haiku, rewritten evidence, pair declarations, memory fix) | Built, tested on CPU and with a CPU proxy of the 4B model; **not run on the GPU**; needs the user's go-ahead |
| GPU sitting 2 (2026-12-01): team-credit pilot, one seed, 4 hours | **Done.** Trained minus untrained +5.7 points (0.3 to 11.0); no gain over a prompted baseline. See `docs/training/pilot-report.md` |
| GPU sitting 3 (2026-12-02): counterfactual-credit run at equal time; held-out structures for the team adapter | **Done.** Counterfactual minus team -2.3 points (-7.0 to +2.3). See `docs/training/comparison-report.md` |
| GPU sitting 4 (2026-12-02): counterfactual held-out structures, both final checkpoints | **Done.** No detectable difference between the methods anywhere; both beat the untrained model by about 8 points (test) and 11 to 12 (new structures) |
| More seeds, four investigators in training, single-agent baseline, transfer test | **Not run** |
| The four adapters | On the instance's disk only; not yet copied anywhere durable |
| Training write-up and demo section | Done: `docs/writeup-training.md`; demo section built by `src/teamshare/export_training.py` |
| Held-out logical structures and their evaluation (runbook Stage 5b) | Built, tested on CPU |
| Review follow-up of 2026-11-30 (errata, offline baselines, diagnostic prepared) | See `docs/followup-2026-11-30.md` |

How it runs: `python -m teamshare.train.rl --config train/configs/<name>.json` does
everything in one process on one GPU (cases, reader notes, baselines, training,
checkpoints). `python -m teamshare.train.rl --evaluate <run dir>` reloads the saved
adapter in a fresh process and scores held-out cases against the untrained model.

## The GPU host

- Instance `i-0e47315d45ab715d6`, us-east-2, Amazon Linux 2023, **no NVIDIA driver and
  nothing installed**. Stopped. The user changed it to g6e.xlarge (1 x L40S) with a
  150 GB root volume on 2026-11-30. Starting it has failed for lack of capacity.
- The host is set up (driver, Python environment, model cache) from sitting 1. The
  hourly retry task is disabled. A second sitting follows "Sitting 2: start" in
  `docs/training/runbook.md` and needs the user's go-ahead in the operator session.
- Reached only through AWS Systems Manager: `train/remote/ssm.py`. The AWS variables
  exist only in sessions started after 2026-11-30; SSH is not possible from cloud
  sessions.
- A session may change the host only after the user approves in that session. An
  approval relayed by another session does not count.
- Setup steps and their risks: `runs/train/host/setup-log.md`. Trainer notes for the
  abandoned TRL route: `docs/training/trl-notes.md`.

## Conventions

- Every claim is labelled completed, planned, or hypothesis. No invented numbers.
- Pre-specify tests before data; log every change with its reason.
- Anything that uses simulator metadata is labelled ORACLE and never competes as a
  fair baseline.
- Develop on branch `claude/multi-agent-collaboration-research-2tlcse`.
