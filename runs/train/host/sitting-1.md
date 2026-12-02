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
- Stage 3 (preflight) 23:58:20 to 00:08:50: process exited 1 with `torch.OutOfMemoryError` in `loss.backward()` during the first optimizer update (rl.py line 244 via `update`, line 397). No `report.json` was written. Gate values below are from `log.jsonl` (validation, 60 cases, 480 evidence items).

  | Gate | Requirement | Value | Outcome |
  |---|---|---|---|
  | P1 reader notes | match >= 0.80, malformed <= 2% | match 0.552 (265/480); malformed 1/480 = 0.2% | FAILED (match) |
  | P2 competence | full_evidence accuracy >= 0.85 | 0.267 | FAILED |
  | P3 lead | oracle familiar accuracy on closed cases >= 0.80 | 0.568 | FAILED |
  | P4 room to learn | valid rate >= 0.80; accuracy 0.05 to 0.90 | valid 0.892; accuracy 0.483 | passed |
  | P5 training works | a step with trained decisions and grad norm > 0; adapter changed; peak memory < 44 GB | no step completed; out of memory at 43.54 GiB in use on a 44.44 GiB device | FAILED (not measured beyond the crash) |

  Note match rate by evidence kind: eliminator 207/240, hunch 53/120, pair 5/120. Ten mismatched notes verbatim: `runs/train/preflight/mismatched-notes-10.md`.
- Stages 4, 5, 5a, 5b: NOT RUN (preflight gates failed).
- Stage 6: outputs copied to `runs/train/smoke/` and `runs/train/preflight/` (one archive, sha256 fb138d825856ecec28146831d18af7259b44d0fff5fca483c30ec7de56a0aa20, verified after transfer). No tmux sessions and no GPU processes remained before the stop.

## Code that ran

`git archive` of commit e849e23 (`src tests train pyproject.toml`), archive sha256 9b0df09e049a8eb71d2a717b7acb04bc3a23359e60301fce42c5e06140a7dad7.

## Adapters left on the host (root EBS volume)

| Path | Size | sha256 of adapter_model.safetensors |
|---|---|---|
| /home/ec2-user/hop/runs/smoke/adapter-best | 8.8M | e4cfd68a16928371d2dc34dbc0923d0c84945f468b50eeca76098753fced4bfd |
| /home/ec2-user/hop/runs/smoke/adapter-last | 8.8M | e4cfd68a16928371d2dc34dbc0923d0c84945f468b50eeca76098753fced4bfd |

No preflight or pilot adapter exists. Also on the host: the Python environment, the Hugging Face cache (9.0G at 00:08) and the code under /home/ec2-user/hop.

SITTING ENDED 2026-12-01T00:15:31Z, instance stopped (EC2 state `stopped` confirmed). Stop requested at about 00:09:25. Instance minutes used: about 37 (launch 23:38:57 to stopped 00:15:31).
