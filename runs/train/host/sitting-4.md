# Sitting 4: finish the evaluations sitting 3 could not

Runbook section: "Sitting 4" in `docs/training/runbook.md` (branch head d8ae98b).

Owner's go-ahead, typed in the operating session on 2026-12-02 (about 14:08 UTC): "run the 4th sitting. no time cap just until it gets done".

**Deviation from the runbook, on the owner's instruction:** the runbook sets a hard stop 2.5 hours after launch. The owner removed the time cap, so D1, D2 (both runs) and D3 are run to completion and the "only if N minutes remain" guards are not applied. Everything else stands: evaluation only, nothing under `/home/ec2-user/hop/runs` deleted or overwritten, instance stopped at the end in every outcome.

## Log (UTC)
- 2026-12-02T14:09:00Z start requested (ec2.py start, cheapest first)
- 14:09:12 first attempt refused for capacity on g6e.xlarge, g6e.2xlarge and g6e.4xlarge (InsufficientInstanceCapacity); retrying every 3 minutes.
- 14:09 to 15:07: 19 start attempts refused for capacity. Attempt 20 succeeded.
- SITTING STARTED 2026-12-02T15:10:14Z on g6e.xlarge (launch time from EC2).
- Stage 0: 4 vCPU, 30 GiB memory, root 150 GB with 20 GB used, one NVIDIA L40S 46068 MiB. `setup.sh` printed SETUP-OK (torch 2.14.0+cu130, transformers 5.22.2, peft 0.22.0), no reboot.
- Code: archive of commit 71d3360 (`src tests train pyproject.toml`), sha256 ec17a1997497dc518bb2aa64a2d04ecb51e85e9821d52d2384b11fefda77a4c6; previous code kept as `repo-old-*`. Tests: 25 passed; `test_train_rl.py` 14 passed.
- Adapter sha256 values before the evaluations: unchanged from sitting 3 (965c7b74…, 590bc3b8…, 78adf27d…, a25b2546…).
- Evaluation driver `/home/ec2-user/hop/evals4.sh` started in tmux `evals`: D1, D2 (cf then team), D3 in sequence, no time guards; D1 is rerun once if it exits non-zero (it continues from saved suites).
