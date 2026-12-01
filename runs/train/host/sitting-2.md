# Sitting 2

Instance i-0e47315d45ab715d6, us-east-2c. All times UTC.

SITTING STARTED 2026-12-01T03:33:40Z on g6e.4xlarge

- Instance launch time (from EC2): 2026-12-01 03:32:36. Found already running with no marker;
  the operator session's own start at 02:57 had failed for capacity on all three sizes.
- Hard stop: 2026-12-01 11:02 (7.5 hours after launch).
- Owner approval of a second sitting under the amended runbook was typed in the operator
  session before 02:57.

## Stage log
- Stage 0, 03:33: g6e.4xlarge, 1x L40S 46068 MiB (driver 620.70.06), 16 vCPU, 124 GiB RAM, root 150G (132G free). /home/ec2-user/hop as left by sitting 1.
- Setup, 03:34 to 03:35: setup.sh once, SETUP-OK, no reboot. Code replaced by `git archive` of commit 4355173 (`src tests train pyproject.toml`, includes train/cases, 5.0M), sha256 ed195f0ede951b9b83ad7d317a6504a5fa014a70285ed12439d570ba8d2fadff, verified on host. Gate tests: 25 passed. test_train_rl.py (not a gate): 12 passed. runs/smoke kept as runs/smoke-sitting1; runs/preflight removed.
- Stage 2 smoke, 03:35:40 to 03:46:51: both exits 0; report.json and eval-test-adapter-best.json exist; fingerprint_matches true; adapter_changed true; 4 steps. Gate S PASSED.
- Stage 3 preflight started 03:47.
- Stage 3 preflight, 03:47:14 to 04:10:32 (23.3 min): exit 0, stopped_by steps, 2 steps, report.json written. Validation n=60 cases / 480 items.

  | Gate (as amended 2026-12-01) | Requirement | Value | Outcome |
  |---|---|---|---|
  | P1 reader notes | prepared_file named, note_source model:claude-haiku-5-5, match >= 0.95, no malformed | prepared files named for train/val/test; note_source ["model:claude-haiku-5-5"]; match 1.0; malformed 0 | PASSED |
  | P2 competence | recorded, no threshold | full_evidence accuracy 0.467 | recorded |
  | P3 lead | oracle familiar accuracy on closed cases >= 0.80 | 0.841 (overall 0.733) | PASSED |
  | P4 room to learn | valid rate >= 0.80; accuracy 0.05 to 0.90 | valid 0.825; accuracy 0.300 | PASSED |
  | P5 training works | step with trained_decisions > 0 and grad_norm > 0; adapter_changed; peak memory < 44 GB | step 1: trained_decisions 112, grad_norm 0.595; step 2: grad_norm 0.211; adapter_changed true; logged gpu_mem_gb 18.19 and 18.83 | PASSED on the logged measure; see caveat |

  P5 caveat: `gpu_mem_gb` is `torch.cuda.max_memory_allocated()` for the whole process. The log also has one allocator warning at 03:58:14 during the baselines ("memory allocation failed with OOM ... free: 1411776512, total: 47719186432"), after which the run continued; so memory reserved by PyTorch reached the device limit once even though allocated memory peaked at 18.83 GB. nvidia-smi samples during the run read 24 to 25 GB. `gen_batch` was therefore left at 32.
  lead_unparsed_rate: 0.0 for every baseline (full_evidence, none, note_rule, oracle, team_base_model; both allocations) and for the step-2 evaluation.
  Other baselines (familiar / redistributed accuracy): none 0.167 / 0.167; note_rule 0.333 / 0.367; oracle 0.733 / 0.700 (closed 0.841 / 0.841); team_base_model 0.300 / 0.400 (closed 0.318 / 0.432; valid 0.825 / 0.862). After 2 steps: 0.283 / 0.367.
  Timing: setup (notes load and baselines) 563.1 s; step 1 rollout 128.75 s, step 2 rollout 134.33 s; optimizer_s logged 24.7 then 49.68 (report total 74.4); wall clock between step lines 184 s; final evaluation of 60 cases about 494 s. Per step: about 14,200 generated and 360,000 prompt tokens. Estimate for a four-hour run with 40 validation cases every 15 steps: roughly 65 to 70 steps (not the configured 400).
- Stage 4 pilot started 04:12 (`timeout 15300`, config limit 14400 s). No pilot setting changed.
- Stage 4 pilot, 04:11:21 to 08:12:31: exit 0, `stopped_by` "time limit", 77 steps done, 70 optimizer updates (policy version did not advance at steps 24, 25, 26, 28, 42, 49, 65), 2,464 episodes, 10,360 trained decisions. total_seconds 14,468; setup 376.5 s; rollout 9,879.5 s; optimizer 2,290.3 s; evaluation 1,912.8 s; about 183 s per step. Training tokens: 1,252,083 generated, 33,486,495 prompt. adapter_changed true (0b7c2650aef0af34 to a0d332b39466b74f). No setting was changed and nothing was restarted.
  Checks every 15 minutes, 04:11 to 08:27: process alive at each check until the end, 0 tracebacks. nvidia-smi memory used: 16.3, 24.5, 30.5, 30.5, 33.5, 36.6, 42.7 GB through 05:41, 23.7 GB at 07:27 (full list in the operator's check log, not committed). Logged `gpu_mem_gb` (max allocated) 18.47 to 19.61. Two recovered allocator OOM warnings in pilot.log (04:19:33 during baselines, 06:11:08 during training); the run continued both times.
  Validation (40 cases; familiar / redistributed accuracy; valid rate familiar):

  | Step | Familiar | Redistributed | Familiar, closed cases | Valid rate |
  |---|---|---|---|---|
  | base model (baseline) | 0.300 | 0.200 | 0.379 | 0.843 |
  | 15 | 0.350 | 0.300 | 0.414 | 0.845 |
  | 30 | 0.350 | 0.300 | 0.414 | 0.880 |
  | 45 | 0.300 | 0.300 | 0.379 | 0.952 |
  | 60 | 0.350 | 0.250 | 0.414 | 0.977 |
  | 75 | 0.300 | 0.225 | 0.345 | 0.955 |

  best_val: score 0.325 at step 15 (adapter-best saved 05:05). Other validation baselines (familiar): full_evidence 0.375; none 0.150; note_rule 0.375; oracle 0.625 (closed 0.828). Mean training reward per 11 steps: 0.409, 0.375, 0.347, 0.361, 0.446, 0.435, 0.446. Training valid rate 0.804 to 0.991.
- Stage 5 evaluation started 08:27:52 in tmux `evals`, which runs Stage 5, then 5a if at least 45 minutes remain before 11:02, then 5b if at least 75 remain, each under a timeout ending 10:45.
- Outputs copied so far (sha256 verified): pilot to `runs/train/pilot-team-s0/`; this sitting's smoke and preflight to `runs/train/smoke-sitting2/` and `runs/train/preflight-sitting2/` (sitting 1's stay in `smoke/` and `preflight/`).

## Adapters (on the host only)
| Path under /home/ec2-user/hop/runs | Bytes (directory) | sha256 of adapter_model.safetensors |
|---|---|---|
| pilot-team-s0/adapter-best | 132196268 | 78adf27ddd2f767a4742d7e54f2f5ac643cef0c45a8344998e22d595b2a845a5 |
| pilot-team-s0/adapter-last | 132194385 | a25b2546c7d5f2e7a414fb755402e5d3a571c541b798b6ea9d59912ec4a907ed |
| preflight/adapter-best | 132196326 | f977d62a16991c756ba50a60fd54ebff9875368e3dd1adcec29fe5e6be22c4cd |
| preflight/adapter-last | 132194385 | f977d62a16991c756ba50a60fd54ebff9875368e3dd1adcec29fe5e6be22c4cd |
| smoke/adapter-best | 9212605 | 9d756c2a52079e9f626bbe2cf247c761f1ecddea6fcebdbd21140e6ca7d2c2c1 |
| smoke/adapter-last | 9210923 | 9d756c2a52079e9f626bbe2cf247c761f1ecddea6fcebdbd21140e6ca7d2c2c1 |
- Stage 5 evaluation, 08:27:52 to 09:07:59 (40.1 min): exit 0. adapter-best (selected at step 15), fingerprint 5cde5ee6cd9fc690 loaded and saved, fingerprint_matches true. 150 test cases; lead_unparsed_rate 0.0 throughout. One recovered allocator OOM warning at 08:33:14.

  | Condition | Familiar accuracy | Redistributed accuracy | Familiar, closed | Redistributed, closed | Valid rate (fam / red) | Posts per episode (fam / red) |
  |---|---|---|---|---|---|---|
  | Team, trained adapter | 0.407 | 0.407 | 0.515 | 0.485 | 0.853 / 0.851 | 3.72 / 3.71 |
  | Team, base model | 0.340 | 0.360 | 0.371 | 0.402 | 0.829 / 0.823 | 3.12 / 3.03 |
  | note_rule | 0.373 | 0.387 | 0.474 | 0.474 | n/a | 2.09 / 2.04 |
  | oracle_reference (ORACLE) | 0.667 | 0.680 | 0.845 | 0.876 | n/a | 3.68 / 3.68 |
  | none | 0.160 | 0.160 | 0.165 | 0.165 | n/a | 0 |
  | full_evidence_base (single model) | 0.453 | | | | | |

  reference_value_of_posts (fam / red): trained 0.532 / 0.568; base 0.488 / 0.529; note_rule 0.441 / 0.440; oracle 0.983 / 0.983.

## Follow-up: prompted baseline (Stage 5a, added 2026-11-30)
- 09:07:59 to 09:47:24 (39.4 min): exit 0; started with 114 minutes remaining (45 required). Same adapter-best, 150 test cases, guidance text added to investigators' prompt.

  | Condition | Familiar accuracy | Redistributed accuracy | Familiar, closed | Redistributed, closed | Valid rate (fam / red) | Posts per episode (fam / red) |
  |---|---|---|---|---|---|---|
  | Team, base model, with guidance | 0.393 | 0.387 | 0.474 | 0.464 | 0.875 / 0.871 | 3.61 / 3.35 |
  | Team, trained adapter, with guidance | 0.400 | 0.433 | 0.495 | 0.526 | 0.894 / 0.900 | 3.77 / 3.77 |

## Follow-up: held-out structures (Stage 5b): NOT RUN
- At 09:47:24, 74 minutes remained before the hard stop; the runbook requires at least 75. Skipped by the rule. No `eval-structural-*` files exist.

## Stage 6
- Evaluation outputs and logs copied to `runs/train/pilot-team-s0/` (archive sha256 e69c7462f842ed593ccfcc19dfddde05956762da37ca9829bed565556062d807 verified). Adapters stay on the host (table above).
- 09:49: `tmux ls` no server; no trainer process; nvidia-smi 0 MiB, 0 compute processes. Scratch archives removed from the host's /tmp. Root disk 20G used of 150G.
- `ec2.py stop` sent 09:49:50; state `stopped` confirmed (state_reason Client.UserInitiatedShutdown) by 09:56:00.

SITTING ENDED 2026-12-01T09:56:00Z, instance stopped. Instance time from launch (03:32:36) to the stop request: 377 minutes; to the confirmation: at most 384 minutes, on g6e.4xlarge.

Not done or not verified: Stage 5b; any seed other than 0; the counterfactual-credit arm; adapter-last was not evaluated on the test cases; no significance test was run on any difference; the exact minute the instance reached `stopped` (only bounded).
