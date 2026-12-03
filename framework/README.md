# Hunch or Proof

**What AI agents pass on when they cannot pass on everything, and a way to check your
own multi-agent system without knowing the right answers.**

- **Interactive overview:** [`docs/index.html`](docs/index.html) (open it locally, or
  through GitHub Pages if it is enabled for this repository)
- **Appendix with every result:** [`docs/appendix.html`](docs/appendix.html)
- **Tutorial:** [`TUTORIAL.md`](TUTORIAL.md)
- **Claude skill:** [`skill/hunch-or-proof`](skill/hunch-or-proof)
- **Write-ups:** [measuring study](writeups/study-1-measuring.md),
  [training study](writeups/study-2-training.md)

## What we did and why

A multi-agent system is agents handing findings to each other, and no agent can hand
over everything. So every handoff involves a choice, and if the sender chooses badly
the receiver never sees the evidence. That choice is rarely measured, because in real
work nobody knows what each finding was worth.

We built investigation tasks where it is known, ran 122,367 model calls on them with
Claude Haiku 5.5, and then trained a small open model on the same kind of task.

| Finding | Figure |
|---|---|
| Agents passed on a guess they had themselves marked as proving nothing | 68% of the time |
| Cases decided correctly: agents choosing what to pass on, against a simple rule | 60% against 83% |
| The same agents after four sentences telling them how to choose | 81% |
| Effect of showing senders their own evidence labels, without the rule | +1.4 points (-2.1 to +4.9) |
| How often a guess must be right before it is worth a slot | about 78% (59% to 97%) |
| Four GPU-hours of training on a small model, against a six-sentence prompt | +8 points against +4; not distinguishable |
| Counterfactual credit against a shared team reward, equal compute | -0.7 points (-6.3 to +5.3) |

## How to use it

Anywhere one agent reports to another under a limit: an orchestrator and its
sub-agents, a research or review pipeline, an agent briefing a person.

1. **Give every sender a selection rule.** Decisive items first; guesses last and
   labelled.
2. **Make each handoff item say what it is.** A status (decisive, conditional, hunch,
   context), what it bears on, and where it came from.
3. **Have the receiver list what is ruled out before it decides.**
4. **Audit by withholding random subsets of items**, not one at a time, and compare
   what was sent against a random pick and a simple rule before you fine-tune anything.

[`TUTORIAL.md`](TUTORIAL.md) walks through all four on a system of your own.

## Quick start

```bash
git clone https://github.com/abakhaty/hunch-or-proof-multi-agent-framework
cd hunch-or-proof-multi-agent-framework

# the audit: standard library only
python skill/hunch-or-proof/scripts/handoff_audit.py --help

# the skill, for Claude Code
mkdir -p ~/.claude/skills && cp -r skill/hunch-or-proof ~/.claude/skills/
```

Then ask Claude, in your own words: "Review the handoffs in this pipeline", "What
should each sub-agent send back to the coordinator?", or "Which of these sub-agent
reports actually changed the decision?".

## What is measured and what is suggested

The findings above are measured, on synthetic tasks, with the limits listed in the
write-ups. The four practices and the skill are **derived from those findings and have
not been tested on a production system.** The audit script has been checked in one
way: replayed on the measuring study's recorded answers, without access to the true
answers, it reproduced the truth-based results
([`validation/first_study_replay.json`](validation/first_study_replay.json)).

## Limits

- Synthetic investigation tasks; two model families; one-way reporting; two senders.
- The 23-point gap in the main study was partly built in: every guess pointed at a
  wrong answer, and the rule read each finding's role from the answer key. The check
  with instructions is the fairer comparison.
- The training study is a pilot: one run per method, four GPU-hours each.
- The audit's stand-in for correctness is agreement with the decision the receiver
  makes when given everything. It does not tell you what is true.

## What is in this repository

| Path | Contents |
|---|---|
| `docs/` | The interactive overview and appendix, as static pages |
| `skill/hunch-or-proof/` | The Claude skill: contract, prompt blocks, audit script, guides |
| `TUTORIAL.md` | Applying the method to your own system |
| `writeups/` | Both studies, their protocols, corrections and decision log |
| `validation/` | The audit replayed on recorded study data |
| `research/` | Source code, tests, configurations and result files for both studies |

Raw model-call logs (about 180 MB) are not included, to keep this repository small.
They are in the research repository,
[abakhaty/multi-agent-eval](https://github.com/abakhaty/multi-agent-eval), under `runs/`,
along with the full commit history and the record of each training run. The result
files, episode records and case files are here. Trained adapters are in neither.

## Licence

MIT. See [`LICENSE`](LICENSE).

## Next research steps

Run the method on real pipelines and check it against known outcomes; test whether
agents find the rule from feedback alone; more seeds and a less wasteful counterfactual
scheme; longer exchanges and larger teams; dishonest or miscalibrated status labels; a
stronger deciding model for the trainable study.
