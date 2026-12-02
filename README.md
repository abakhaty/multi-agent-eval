# multi-agent-eval

A measurement study of what language-model agents should share when each holds part of
the evidence, and of which credit scores identify the messages that mattered.

**Status (2026-11-27): study complete, write-up and demo built.** Main run: 243 cases,
100,094 model calls. Follow-up: 89 cases, 22,273 calls. Total API spend 56.34 US
dollars.

- [Write-up](docs/writeup.md): the study in two pages.
- [Demo](site/index.html): a single self-contained page that replays recorded runs.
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
| `src/teamshare/export_demo.py` | Builds the demo page and its data from the run logs |
| `site/` | The demo: `template.html` (source), `data.json`, `index.html` (built page) |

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

## The demo

`site/index.html` is one static file with its data embedded. It makes no model calls
and needs no server-side code, so any static host works: upload that one file (GitHub
Pages, Netlify, Cloudflare Pages, an S3 bucket, or any web server). The only outside
request it makes is to Google Fonts; without it the page falls back to system fonts.

To change the page, edit `site/template.html` and rebuild:

```bash
python -m teamshare.export_demo --page-only   # reuse site/data.json, rebuild the HTML
python -m teamshare.export_demo               # recompute data.json from runs/ (about 90 s)
```

The build writes `site/index.html` (a complete page) and `site/artifact.html` (the same
page without the outer document tags). Every number on the page is read from
`data.json`, which is computed from `runs/main` and `runs/followup`.

Links in the page's "Sources" list point at this branch. Update `REPO` near the top of
the script in `site/template.html` after merging to the default branch.
