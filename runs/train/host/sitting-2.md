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
