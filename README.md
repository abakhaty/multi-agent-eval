# multi-agent-eval

A measurement study of what language-model agents should share when each holds part of
the evidence, and of which credit scores identify the messages that mattered.

**Status (2026-11-26): environment built, first pilot run, no study results.** A
20-task pilot ran against the live API to check the design. Two of five gates failed:
the task is too easy for the study model when the needed evidence is delivered. The
design is being revised before any main run. See the pilot record in the protocol.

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

## Run

```bash
pip install -e ".[dev]"
pytest                                           # no model calls
python -m teamshare.pilot --tasks 20 --dry-run   # plan only, no model calls
export TEAMSHARE_API_KEY=...                     # or ANTHROPIC_API_KEY; needed below
python -m teamshare.pilot --tasks 20 --out runs/pilot --budget 5
```

The pilot stops when spending reaches `--budget` US dollars and can be resumed: calls
already in `runs/pilot/calls.jsonl` are not repeated.
