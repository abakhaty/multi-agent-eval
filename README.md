# Agent memory and procedural learning

[**Read the two studies**](agent-memory/) · [Memory results](agent-memory/sleep-lab/tables/summary.md) · [Transfer results](agent-memory/procedure-lab/tables/overall.csv) · [Research portfolio and blog](https://ahmed-bakhaty-research.abakhaty.chatgpt.site)

This branch adds two CPU experiments on what language model agents learn from saved experience. All new experiments, logs and replication code are in [agent-memory](agent-memory/). The [default branch](https://github.com/abakhaty/multi-agent-eval/tree/main) contains the original communication study.

---

# Hunch or Proof — multi-agent evaluation and RL

Research on what language-model agents should share when each holds part of the
evidence, followed by pilot-scale training with team reward and counterfactual credit.

**Status (2026-12-02): both studies complete.** The frozen-model study includes 243
main cases and 89 follow-up cases. The training study trains two Qwen3-4B investigators with a shared adapter,
comparing two credit methods with one seed per method. It found no
detectable counterfactual-credit advantage at the pre-specified checkpoints.

- [Public interactive demo](https://claude.ai/artifact/Pp3ziqjT8u99Jus6cTgUC4)
- [Frozen-model study](docs/writeup.md)
- [Training study](docs/writeup-training.md), including primary and secondary results
- [Reusable framework and tutorial](https://github.com/abakhaty/hunch-or-proof-multi-agent-framework)
- [Project ownership and AI-assisted workflow](AUTHORS.md)
- [Frozen-model protocol](docs/protocol.md) and [training protocol](docs/training/protocol.md),
  including dated amendments

The training comparison uses validation-selected checkpoints; final-checkpoint results
are secondary. Both trained teams trailed a scripted rule on unfamiliar structures.
The write-ups report the uncertainty and limits of these comparisons.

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

## Licence

MIT. See [`LICENSE`](LICENSE).
