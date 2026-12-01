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
