# Runbook: one pilot sitting on the GPU host

> **Sitting 1 ran on 2026-11-30 and stopped at the preflight** (record:
> `runs/train/host/sitting-1.md`; review: `docs/training/sitting-1-review.md`). This
> runbook was amended on 2026-12-01 for a second sitting. Amended parts are marked. A
> second sitting needs the owner's go-ahead typed in the operating session; the first
> approval covered one sitting. For sitting 2, read `sitting-2.md` wherever this file
> says `sitting-1.md`, and start from "Sitting 2: start" below instead of Stage A.

For the session that operates the host. Written 2026-11-30 by the design session.
**The owner must approve this runbook in the operating session before any step that
changes the host.** An approval relayed by another session does not count.

Host: instance `i-0e47315d45ab715d6`, us-east-2, a single-GPU g6e size (one L40S, 48 GB),
root volume 150 GB, Amazon Linux 2023, nothing installed. Reached with
`train/remote/ssm.py`. The instance bills while it runs, so move briskly and stop at the
first failed gate.

What this sitting may change on the host: packages installed by `train/remote/setup.sh`
(git, tmux, gcc, make, kernel headers, the NVIDIA driver), one reboot, growing the root
filesystem to fill its volume, files under `/home/ec2-user/hop`, and processes this
runbook starts; and, through AWS, starting, stopping and resizing this one instance
with `train/remote/ec2.py`. Nothing else: no SSH or user changes, no other disks, no
terminate, no other AWS calls.

Record UTC time at the start and end of every stage in `runs/train/host/sitting-1.md`.

## Stage A. Start the instance (repeat hourly until it starts or the window closes)

The owner chose this on 2026-11-30: retry automatically, use single-GPU sizes up to
g6e.4xlarge, any time until **2026-12-07 23:59 UTC**, one sitting only, and stop the
instance at the end.

1. Pull the branch. If `runs/train/host/sitting-1.md` exists and its last `SITTING`
   line is `SITTING STARTED` or `SITTING ENDED`, a sitting has already been attempted:
   do nothing, and disable the hourly scheduled task if you can. If the window has
   closed, do the same. A last line of `SITTING ABORTED` (the owner's approval was
   missing and the instance was stopped again) allows another attempt.
2. `python train/remote/ec2.py status`. If the instance is running and there is no
   marker, the owner started it by hand: go to step 4.
3. `python train/remote/ec2.py start`. It tries g6e.xlarge, g6e.2xlarge, g6e.4xlarge in
   that order and changes the type only while the instance is stopped. If it reports no
   capacity, end the turn with one line and wait for the next hourly attempt. Do not
   report a capacity miss to the design session. If it reports any other error, stop
   and report it.
4. The moment the instance is running: write `runs/train/host/sitting-1.md` with
   `SITTING STARTED <UTC time> on <instance type>`, commit and push it before anything
   else, so no later attempt can start a second sitting. Wait until the instance is
   Online in Systems Manager.

**Hard stop.** 7.5 hours after the start time, whatever is happening: stop this
sitting's processes, save what exists, and stop the instance.

## Sitting 2: start (added 2026-12-01)

The host is already set up: driver, Python environment, model cache and code directory
are on the root volume from sitting 1.

1. Only with the owner's go-ahead for a second sitting typed in the operating session.
   If `runs/train/host/sitting-2.md` exists with a `SITTING STARTED` or `SITTING ENDED`
   line, do nothing.
2. `python train/remote/ec2.py start` (same sizes, same order). No capacity: end the
   turn with one line. The owner may also start the instance by hand; then continue
   from step 3.
3. Write and push `runs/train/host/sitting-2.md` with `SITTING STARTED <UTC time> on
   <instance type>` before anything else. Hard stop: 7.5 hours after launch.
4. Stage 0 as written. Then, in place of Stage 1: run `train/remote/setup.sh` once (it
   should print `SETUP-OK` without a reboot; if it asks for a reboot or stops, follow
   Stage 1). Replace `/home/ec2-user/hop/repo` with a fresh `git archive` of the branch
   head (`src tests train pyproject.toml`; `train/cases` is about 5 MB and must be
   included), check its sha256, reinstall with `uv pip install --python venv/bin/python
   -e repo --no-deps`, and run the Stage 1 step 3 tests. Remove
   `/home/ec2-user/hop/runs/preflight` so the preflight starts clean; keep
   `runs/smoke` from sitting 1 under a new name.
5. Continue from Stage 2.

## Sitting 3: counterfactual-credit run and held-out structures (added 2026-12-01)

The owner chose this on 2026-12-01 in the design session ("B"). It needs the owner's
go-ahead typed in the operating session, like every sitting. Marker file:
`runs/train/host/sitting-3.md`. Hard stop 7.5 hours after launch. Stop the instance at
the end in every outcome.

**Do not delete or overwrite `/home/ec2-user/hop/runs/pilot-team-s0`.** Its adapters
exist nowhere else and are evaluated again here.

1. **Same instance size as the team run.** Start with `python train/remote/ec2.py start
   g6e.4xlarge` (that size only). If the owner starts the instance by hand, check the
   type: if it is not g6e.4xlarge, stop the instance, write `SITTING ABORTED: wrong
   size` and report. The two training runs are compared at equal wall-clock time, so
   they must run on the same hardware.
2. Marker first, then Stage 0. Run `train/remote/setup.sh` (expect `SETUP-OK`), replace
   `/home/ec2-user/hop/repo` with a fresh archive of the branch head including
   `train/cases`, reinstall, run the Stage 1 step 3 tests. No smoke run.
3. **C1, counterfactual preflight (at most 20 minutes).** `venv/bin/python -m
   teamshare.train.rl --config repo/train/configs/preflight_cf.json`. Gates: exit 0;
   prepared notes loaded (P1 as amended); in the two steps `branches` above 0, at least
   one step with `trained_decisions` above 0 and `grad_norm` above 0; `adapter_changed`
   true. Report seconds per step and trained decisions per step. If a gate fails, stop.
4. **C2, counterfactual pilot (four hours, enforced twice).** `timeout 15300
   venv/bin/python -m teamshare.train.rl --config repo/train/configs/pilot_cf.json` in
   tmux. Same rules as Stage 4: check every 15 minutes, change nothing, no restart.
5. **C3, evaluation from disk (about 40 minutes).** `--evaluate
   /home/ec2-user/hop/runs/pilot-cf-s0`, exactly as Stage 5.
6. **C4, held-out structures for both adapters.** If at least 80 minutes remain:
   `--evaluate-structural /home/ec2-user/hop/runs/pilot-team-s0 --per-suite 40 --team4
   20` (expected about 60 minutes; not measured). Then, if at least 45 minutes remain:
   `--evaluate-structural /home/ec2-user/hop/runs/pilot-cf-s0 --per-suite 40 --team4 20
   --adapter-only` (expected about 30 minutes). Both read the same prepared case files.
7. **C5, final checkpoints, only if at least 40 minutes remain after C4.** `--evaluate
   <run> --adapter adapter-last --adapter-only` for `pilot-cf-s0`, then for
   `pilot-team-s0`.
8. Stage 6. Copy `runs/pilot-cf-s0` outputs, the new `eval-structural-*`,
   `episodes-structural-*`, `eval-test-*-only.json` and `episodes-test-*-only.jsonl`
   files of both runs, and the preflight's log and report. Record each adapter's path,
   size and sha256. Report every number the Stage 6 list asks for, for the
   counterfactual run, plus `branches` and `trained_decisions` per step.

## Sitting 4: finish the evaluations sitting 3 could not (added 2026-12-02)

The owner chose this on 2026-12-02 in the design session. It needs the owner's go-ahead
typed in the operating session. Marker file: `runs/train/host/sitting-4.md`. **Hard
stop 2.5 hours after launch.** Evaluation only: nothing is trained, so any allowed
instance size will do; use `python train/remote/ec2.py start` (cheapest first). Stop
the instance at the end in every outcome.

**Do not delete or overwrite anything under `/home/ec2-user/hop/runs`.** The four pilot
adapters exist nowhere else.

1. Marker first, then Stage 0. `train/remote/setup.sh` (expect `SETUP-OK`), fresh
   archive of the branch head including `train/cases`, reinstall, Stage 1 step 3 tests.
2. **D1, held-out structures for the counterfactual adapter (about 45 minutes).**
   `--evaluate-structural /home/ec2-user/hop/runs/pilot-cf-s0 --per-suite 40 --team4 20
   --adapter-only`. It now writes `eval-structural-adapter-best-only.json` and the
   episodes file after every suite; if the process is cut off, run the same command
   again and it continues.
3. **D2, final checkpoints (about 15 to 20 minutes each; not measured).** `--evaluate
   <run> --adapter adapter-last --adapter-only` for `pilot-cf-s0`, then `pilot-team-s0`.
   Start each only if at least 30 minutes remain.
4. **D3, prompted baseline for the counterfactual adapter, only if at least 50 minutes
   remain.** `--evaluate-prompted /home/ec2-user/hop/runs/pilot-cf-s0` (39 minutes in
   sitting 2).
5. Stage 6: copy the new `eval-*` and `episodes-*` files of both runs, record adapter
   sha256 values again (they should be unchanged), stop the instance, report.

## Stage 0. Confirm the host (read-only, 2 minutes)

Instance is Online in Systems Manager. Report instance type, `df -h /`, `lsblk`,
`free -h`, `nproc`. If the type is not a single-GPU g6e size or the root volume is not
about 150 GB, say so and continue only if one GPU with at least 40 GB is present.

## Stage 1. Setup (about 20 to 30 minutes)

1. Send `train/remote/setup.sh` to the host and run it as root. It prints one of:
   - `SETUP-REBOOT`: reboot the instance from inside (`shutdown -r +0` via a command),
     wait for it to come back Online, run the script again.
   - `SETUP-STOP`: a driver or header package did not install. Stop and report the
     output. Do not improvise another driver source.
   - `SETUP-OK`: continue.
2. Put the code at `/home/ec2-user/hop/repo`: try `git clone --branch
   claude/multi-agent-collaboration-research-2tlcse` of the repository; if it is private,
   send a `git archive` of `src tests train pyproject.toml` in base64 chunks and check
   its sha256. Install it: `venv/bin/python -m pip install -e repo` is not available
   under uv, so use `uv pip install --python venv/bin/python -e repo --no-deps`.
3. On the host, as ec2-user: `venv/bin/python -m pytest repo/tests/test_train_env.py
   repo/tests/test_train_tools.py -q`. Must pass. (`test_train_rl.py` needs a helper
   module on the path; run it with `cd repo && ../venv/bin/python -m pytest
   tests/test_train_rl.py -q` and report the result, but it is not a gate.)
4. Record `uv pip freeze` as `train/requirements.lock.txt` in the repository.

Set for every job: `HF_HOME=/home/ec2-user/hop/hf`. Run every long job inside tmux as
ec2-user with output to `/home/ec2-user/hop/logs/<name>.log`, and poll with short
commands.

## Stage 2. Smoke run on a small model (about 5 minutes)

`venv/bin/python -m teamshare.train.rl --config repo/train/configs/smoke.json`, then
`venv/bin/python -m teamshare.train.rl --evaluate /home/ec2-user/hop/runs/smoke`.

**Gate S.** Both exit 0; `report.json` and `eval-test-adapter-best.json` (if a best
adapter was saved) exist; the evaluation reports `fingerprint_matches: true`. This
model is too small to be competent; its accuracy is not a gate.

## Stage 3. Preflight on the pilot model (at most 40 minutes)

`venv/bin/python -m teamshare.train.rl --config repo/train/configs/preflight.json`

Read `/home/ec2-user/hop/runs/preflight/report.json` and `log.jsonl`.

**Gates as amended on 2026-12-01, after sitting 1 failed P1, P2, P3 and P5.** The
amendments, their reasons and what was checked without a GPU are in
`docs/training/sitting-1-review.md`. They were fixed before sitting 2 and are not to be
adjusted during it. The original table is in the git history at commit `e849e23`.

| Gate | Requirement | If it fails |
|---|---|---|
| P1 reader notes (amended) | The `annotated` log lines name a `prepared_file` and `note_source` `model:claude-haiku-5-5`; on validation cases `note_matches_simulator` at least 0.95 and no malformed notes | Stop. The prepared case files did not load |
| P2 competence (amended: recorded, no threshold) | Record `full_evidence` accuracy. It is a reference for reading team results, not a gate | Nothing; report the value |
| P3 lead (unchanged) | `oracle` familiar accuracy on closed cases at least 0.80 | Stop. The lead cannot use a well-chosen board |
| P4 room to learn (unchanged) | `team_base_model` familiar: valid-action rate at least 0.80, and accuracy between 0.05 and 0.90 | Stop and report the action mix and five episode transcripts |
| P5 training works (amended) | In the two steps: at least one with `trained_decisions` above 0 and `grad_norm` above 0; `adapter_changed` true; peak GPU memory under 44 GB. `micro_batch` is already 1 | Stop and report the peak memory and the longest prompt in tokens |

Also report `lead_unparsed_rate` for each baseline: the lead now writes one line per
cause before its answer, and a reply with no JSON answer scores zero. A rate above
0.05 means the 300-token limit is cutting replies off; report it, do not change it.

Also report seconds per step (rollout and optimizer separately), generated and prompt
tokens per step, and from those the number of steps a four-hour run can complete. If
generation memory allows, `gen_batch` in the pilot config may be raised to 48 or 64;
record the change. No other pilot setting may change.

## Stage 4. Pilot (four hours at most, enforced twice)

`timeout 15300 venv/bin/python -m teamshare.train.rl --config
repo/train/configs/pilot_team.json` in tmux. The config stops the run itself at 14,400
seconds including preparation; the outer timeout is a backstop. Check every 15 minutes:
process alive, last line of `log.jsonl`, GPU memory. Do not restart or change settings
mid-run. If it crashes, save the log, report the traceback, and stop.

## Stage 5. Evaluation from disk (about 20 to 30 minutes)

`venv/bin/python -m teamshare.train.rl --evaluate /home/ec2-user/hop/runs/pilot-team-s0`
in a new process. This loads the base model and the saved adapter, checks the adapter's
fingerprint against the one recorded at save time, and scores 150 held-out cases, on the
familiar and redistributed allocations, for the trained adapter and for the untrained
base model under identical settings.

## Stage 5a. Follow-up: prompted baseline (added 2026-11-30; duration not measured)

**Added after the pilot was configured; report it under its own heading.** Run it only
if at least 45 minutes remain before the hard stop, and before Stage 5b.

`venv/bin/python -m teamshare.train.rl --evaluate-prompted
/home/ec2-user/hop/runs/pilot-team-s0` in a new process. It scores the untrained base
model and the saved adapter on the pilot's own test cases with a short plain-language
rule added to the investigators' prompt. The rule text is `GUIDANCE` in
`src/teamshare/train/env.py`, fixed before any GPU run and never used in training. It
runs two of the three team evaluations Stage 5 runs, so expect about two thirds of
Stage 5's team-evaluation time. It writes `eval-prompted-adapter-best.json` and
`episodes-prompted-adapter-best.jsonl`.

## Stage 5b. Follow-up: held-out structures (about 40 minutes; added 2026-11-30)

**This stage was added after an external review, and is not part of the pilot as first
configured.** Its outputs are separate files and must be reported under their own
heading. Run it only if at least 75 minutes remain before the hard stop.

`venv/bin/python -m teamshare.train.rl --evaluate-structural
/home/ec2-user/hop/runs/pilot-team-s0` in a new process. It scores the saved adapter
and the untrained base model on: the training structures with fresh cases; the same
with held-out cause types; four logical structures never seen in training; and teams of
four. Each also on redistributed evidence. It writes `eval-structural-adapter-best.json`,
`episodes-structural-adapter-best.jsonl` and `cases-structural-*.jsonl`.

## Stage 6. Save, stop, report

1. Copy into the repository under `runs/train/<run>/` for smoke, preflight and pilot:
   `config.json`, `report.json`, `log.jsonl`, `eval-test-*.json`, `episodes-test-*.jsonl`,
   `cases-val.jsonl`, `cases-test.jsonl`, if Stage 5a ran, `eval-prompted-*.json` and
   `episodes-prompted-*.jsonl`, and, if Stage 5b ran, `eval-structural-*.json`,
   `episodes-structural-*.jsonl` and `cases-structural-*.jsonl`. Compress large files
   for transfer and check their sha256 after. Record the commit hash of the code on the
   host (`git rev-parse HEAD` in the repo, or the archive's sha256). Adapters stay on the host; record each adapter directory's path,
   size and the sha256 of `adapter_model.safetensors` in `runs/train/host/sitting-1.md`.
2. Stop every process this sitting started. Confirm with `nvidia-smi` and `tmux ls`.
3. **Stop the instance:** `python train/remote/ec2.py stop`, and confirm the state is
   `stopped`. Do this whether the sitting succeeded, failed a gate, crashed, or hit the
   hard stop. Append `SITTING ENDED <UTC time>, instance stopped` and the instance
   minutes used to `sitting-1.md`. If the stop fails, say so first and loudly in the
   report: the instance is then still billing.
4. Commit and push. No secrets in the repository.
5. Report to the design session (session_015QeWJdQWXNPrG84sEZHD9a) and tell the owner
   in this session: the commit of the code that ran, every gate's value and outcome, the pilot's stop reason and steps
   completed, validation accuracy at each evaluation, the held-out results, throughput,
   peak memory, wall-clock minutes per stage, instance type and minutes used, and
   whether the instance is confirmed stopped. Report numbers; leave interpretation to the
   design session. Say plainly what was not done or not verified.
