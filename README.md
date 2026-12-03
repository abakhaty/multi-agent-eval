# multi-agent-eval

The research repository behind **Hunch or Proof**: two studies of what AI agents pass
on when they cannot pass on everything, with every logged model call and the record of
each training run.

If you want the method, the tutorial or the Claude skill, start at the companion
repository: [hunch-or-proof-multi-agent-framework](https://github.com/abakhaty/hunch-or-proof-multi-agent-framework).

Project ownership and workflow: [`framework/AUTHORS.md`](framework/AUTHORS.md).

## Read

- [Measuring study](docs/writeup.md): 243 cases, 100,094 model calls with Claude Haiku
  5.5, a follow-up on 89 cases, and a later diagnostic. Agents passed on a guess they
  had marked as proving nothing 68% of the time; four sentences of instruction took
  accuracy from 60% to 81%.
- [Training study](docs/writeup-training.md): a 4B open model trained for four GPU-hours
  with a shared team reward and with counterfactual credit. The pre-specified comparison
  of validation-selected checkpoints found no detectable difference: counterfactual
  minus team reward, -2.3 points (-7.0 to +2.3). Final checkpoints, a secondary result,
  gained +8.3 and +7.7 points over the untrained model. One run per method.
- [Protocol](docs/protocol.md) with amendments and errata, the
  [training protocol](docs/training/protocol.md), the
  [decision log](docs/training/decisions.md), and the
  [comparison report](docs/training/comparison-report.md).
- The demo: [`site/index.html`](site/index.html) (overview) and
  [`site/appendix.html`](site/appendix.html) (every result), both static pages built
  from the recorded runs.

## Layout

| Path | Contents |
|---|---|
| `src/teamshare/` | Measuring study: task structures, credit estimators, harness, analysis, demo export |
| `src/teamshare/train/` | Training study: environment, policy-gradient loop, evaluation, reports |
| `framework/` | The practitioner method: handoff contract, audit script, skill, tutorial, validation |
| `runs/` | Every logged model call, report and episode record |
| `train/` | Training configurations, prepared cases, host setup and remote helpers |
| `docs/` | Write-ups, protocols, decision log and reports |
| `site/` | Demo templates and built pages |
| `tools/publish_public.py` | Assembles the companion repository from this one |

## Reproduce

```bash
pip install -e ".[dev]"
pytest                                                    # no model calls, no GPU
python -m teamshare.analysis runs/main                    # measuring study report, from the logs
python -m teamshare.followup --out runs/followup --report-only
python -m teamshare.train.report runs/train/pilot-team-s0
python -m teamshare.train.report runs/train/pilot-cf-s0 runs/train/pilot-team-s0 adapter-last
python framework/validation/replay_first_study.py         # the audit replayed on recorded answers
python -m teamshare.export_demo --page-only               # rebuild the demo pages
```

New model calls need `TEAMSHARE_API_KEY` (or `ANTHROPIC_API_KEY`); every run takes a
`--budget` in US dollars and stops when it is reached. Training needs one GPU with 48
GB: `python -m teamshare.train.rl --config train/configs/pilot_team.json`. The trained
adapters are not in this repository.

## Licence

MIT. See [`LICENSE`](LICENSE).
