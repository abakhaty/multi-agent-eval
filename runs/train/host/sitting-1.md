# Sitting 1

Instance i-0e47315d45ab715d6, us-east-2c. All times UTC.

SITTING STARTED 2026-11-30T23:40:30Z on g6e.xlarge

- Instance launch time (from EC2): 2026-11-30 23:38:57. Found already running with no marker
  (runbook Stage A step 2); the operator session's own 22:35 and 23:02 start attempts had
  both failed for capacity.
- Hard stop: 2026-12-01 07:08 (7.5 hours after launch).
- Owner approval of docs/training/runbook.md was typed in the operator session before 22:35.

## Stage log
- Stage 0 (confirm host) 23:40: g6e.xlarge, 1x L40S, 4 vCPU, 30 GiB RAM, root 150G (148G free). Host untouched since first inventory.
- Stage 1 (setup) 23:40:30 to 23:48: setup.sh pass 1 printed SETUP-REBOOT (driver 620.70.06, open DKMS module; headers package was kernel6.18-devel); one reboot at 23:45; pass 2 printed SETUP-OK at 23:47 (torch 2.14.0+cu130 sees NVIDIA L40S, 46068 MiB). Root filesystem already full size (growpart NOCHANGE). Repository is private, so code went as `git archive HEAD src tests train pyproject.toml` of commit e849e23, sha256 9b0df09e049a8eb71d2a717b7acb04bc3a23359e60301fce42c5e06140a7dad7, verified on host. Gate tests: 21 passed. test_train_rl.py (not a gate): 12 passed. Freeze saved as train/requirements.lock.txt.
- Stage 2 (smoke) 23:48:45 to 23:57:49: both exits 0; report.json and eval-test-adapter-best.json exist; fingerprint_matches true; adapter_changed true; 4 steps. Gate S PASSED.
- Stage 3 (preflight) started 23:58.
