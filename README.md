# multi-agent-eval

A measurement study of what language-model agents should share when each holds part of
the evidence, and of which credit scores identify the messages that mattered.

**Status (2026-11-27): main run and follow-up complete; write-up and demo not started.**
Main run: 243 tasks, 100,094 model calls. Follow-up: 89 tasks, 22,273 calls. Total
spend 56.34 US dollars. Results, including what held by construction, one caveat found
afterwards, and a design check that did not pass, are in the records at the end of the
protocol. Full numbers: `runs/main/report.json` and `runs/followup/report.json`
(pre-specified), `runs/main/exploratory.json` (not pre-specified).

- [Protocol and pre-specified hypotheses](docs/protocol.md), committed before any data,
  with dated amendments in section 15.

## Layout

| Path | What it does |
|---|---|
| `src/teamshare/structure.py` | Task structures, ideal value of any set of findings, oracle and rule-based sharing |
| `src/teamshare/credit.py` | Exact contribution measures and budgeted estimators of them |
| `src/teamshare/surface.py` | Writes task text with a generator model, then validates it |
| `src/teamshare/agents.py` | Prompts and output schemas for every role |
| `src/teamshare/runner.py` | Runs every condition for one task |
| `src/teamshare/llm.py` | API wrapper: call log, cost accounting, hard spending stop, resume |
| `src/teamshare/gates.py`, `pilot.py` | Pilot run and its pass/fail gates |
| `src/teamshare/main.py` | Main run: fresh tasks, every condition, then the report |
| `src/teamshare/analysis.py` | Estimands, intervals and tests from the protocol |
| `src/teamshare/followup.py` | Follow-up study: reliability of suggestive evidence (Amendment 4) |

## Run

```bash
pip install -e ".[dev]"
pytest                                           # no model calls
python -m teamshare.pilot --tasks 20 --dry-run   # plan only, no model calls
export TEAMSHARE_API_KEY=...                     # or ANTHROPIC_API_KEY; needed below
python -m teamshare.pilot --tasks 20 --out runs/pilot --budget 5
python -m teamshare.main --standard 200 --audit 50 --out runs/main --budget 50
python -m teamshare.analysis runs/main            # report as JSON
```

The pilot stops when spending reaches `--budget` US dollars and can be resumed: calls
already in `runs/pilot/calls.jsonl` are not repeated.
