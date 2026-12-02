# Sitting 4: finish the evaluations sitting 3 could not

Runbook section: "Sitting 4" in `docs/training/runbook.md` (branch head d8ae98b).

Owner's go-ahead, typed in the operating session on 2026-12-02 (about 14:08 UTC): "run the 4th sitting. no time cap just until it gets done".

**Deviation from the runbook, on the owner's instruction:** the runbook sets a hard stop 2.5 hours after launch. The owner removed the time cap, so D1, D2 (both runs) and D3 are run to completion and the "only if N minutes remain" guards are not applied. Everything else stands: evaluation only, nothing under `/home/ec2-user/hop/runs` deleted or overwritten, instance stopped at the end in every outcome.

## Log (UTC)
- 2026-12-02T14:09:00Z start requested (ec2.py start, cheapest first)
- 14:09:12 first attempt refused for capacity on g6e.xlarge, g6e.2xlarge and g6e.4xlarge (InsufficientInstanceCapacity); retrying every 3 minutes.
