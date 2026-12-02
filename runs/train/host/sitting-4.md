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
- D1 held-out structures, `pilot-cf-s0` adapter-best, `--adapter-only`: 15:15:36 to 16:04:30, exit 0 (49 minutes, first attempt; no rerun needed).
- D2 final checkpoint, `pilot-cf-s0` adapter-last: 16:04:30 to 16:24:46, exit 0 (20 minutes). Loaded fingerprint 13a4373d8bf7773b equals the run report's final fingerprint.
- D2 final checkpoint, `pilot-team-s0` adapter-last: 16:24:46 to 16:43:59, exit 0 (19 minutes). Loaded fingerprint a0d332b39466b74f equals the run report's final fingerprint.
- D3 prompted baseline, `pilot-cf-s0`: 16:43:59 to 17:23:23, exit 0 (39 minutes).
- No tracebacks. Allocator out-of-memory warnings (processes continued): D1 0, D2 cf 2, D2 team 1, D3 4.
- Stage 6: new `eval-*` and `episodes-*` files of both runs copied with sha256 verified; stage logs in `runs/train/sitting-4-logs/`. Adapter sha256 values after the evaluations unchanged (965c7b74…dec65f0, 590bc3b8…f9d7dc, 78adf27d…a845a5, a25b2546…a907ed). Nothing under `/home/ec2-user/hop/runs` was deleted or overwritten. No process, no tmux session, GPU memory 0 MiB before the stop. Root disk 20 GB of 150 GB used.
- Stop requested 17:24:08; state `stopped` confirmed by 17:30:19.

SITTING ENDED 2026-12-02T17:30:19Z, instance stopped. Instance minutes on g6e.xlarge: 134 to 140 (launch 15:10:14; stop requested 17:24:08, confirmed stopped 17:30:19).
