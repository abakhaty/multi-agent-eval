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

## State of the training extension (2026-11-29)

| Piece | State |
|---|---|
| Environment: cases, redistribution, turns, requests, snapshots | Built, tested on CPU with scripted policies |
| Reader notes written by a frozen model | Not built (needs the GPU host) |
| Team-reward training loop | Not built |
| Counterfactual credit | Not built |
| GPU host access | **Blocked.** See below |
| Any model run, any result | None |

## Blocker: reaching the GPU host

The user provisioned a host at 77.114.3.162 and supplied an SSH key. Cloud sessions of
this assistant reach the internet only through an HTTPS proxy, which resets SSH. Nothing
about the host has been verified: not the instance type, GPUs, region, or price.

Ways forward, any one of which works:
- Run the session on a machine that can SSH (the user's computer, or the host itself).
- The user runs `train/remote/inspect.sh` over SSH and shares the output.

The key must never be committed, printed, or copied to the host. No copy is kept in the
cloud session.

## Conventions

- Every claim is labelled completed, planned, or hypothesis. No invented numbers.
- Pre-specify tests before data; log every change with its reason.
- Anything that uses simulator metadata is labelled ORACLE and never competes as a
  fair baseline.
- Develop on branch `claude/multi-agent-collaboration-research-2tlcse`.
