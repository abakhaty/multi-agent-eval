# Hunch or Proof

**What AI agents pass on when they cannot pass on everything, and a way to check your
own multi-agent system without knowing the right answers.**

- **Live demo:** [abakhaty.github.io/hunch-or-proof-multi-agent-framework](https://abakhaty.github.io/hunch-or-proof-multi-agent-framework/),
  with an [appendix of every result](https://abakhaty.github.io/hunch-or-proof-multi-agent-framework/appendix.html)
- **Interactive overview, source:** [`docs/index.html`](../site/index.html)
- **Appendix with every result:** [`docs/appendix.html`](../site/appendix.html)
- **Tutorial:** [`TUTORIAL.md`](TUTORIAL.md)
- **Claude skill:** [`skill/hunch-or-proof`](skill/hunch-or-proof)
- **Write-ups:** [measuring study](../docs/writeup.md),
  [training study](../docs/writeup-training.md)

- **Project ownership and workflow:** [AUTHORS.md](../AUTHORS.md)

## What we did and why

A multi-agent system is agents handing findings to each other, and no agent can hand
over everything. So every handoff involves a choice, and if the sender chooses badly
the receiver never sees the evidence. That choice is rarely measured, because in real
work nobody knows what each finding was worth.

We built investigation tasks where it is known, ran 122,367 model calls across
243 main-study and 89 follow-up cases with Claude Haiku 5.5, and then trained a small
open model on the same kind of task. The later instruction diagnostic is separate
from that combined call count.

| Finding | Figure |
|---|---|
| Agents passed on a guess they had themselves marked as proving nothing | 68% of the time |
| Cases decided correctly: agents choosing what to pass on, against a simple rule | 60% against 83% |
| The same agents after four sentences telling them how to choose | 81% |
| Effect of showing senders their own evidence labels, without the rule | +1.4 points (-2.1 to +4.9) |
| How often a guess must be right before it is worth a slot | about 78% (59% to 97%) |
| Secondary final-checkpoint gains over the untrained model | Team reward +8.3 points; counterfactual credit +7.7 |
| Five-sentence guidance without training | +4.0 points (-2.0 to +10.0); neither final checkpoint established superiority over this prompted baseline |
| Counterfactual minus shared team reward, same training budget | Pre-specified validation-selected checkpoints: -2.3 points (-7.0 to +2.3); secondary final checkpoints: -0.7 (-6.3 to +5.3) |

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

- Synthetic investigation tasks and two model families. The frozen-model study used
  one round of reporting by two senders. The training study used multiple turns,
  requests and a shared board, with two trained investigators.
- The 23-point gap in the main study was partly built in: every guess pointed at a
  wrong answer, and the rule read each finding's role from the answer key. The check
  with instructions is the fairer comparison.
- The training study is a pilot: one run per method, four GPU-hours each.
  Structural evaluations used validation-selected checkpoints; both trained teams
  improved over the untrained model but trailed a scripted rule in the point estimates.
  No prompted structural baseline was evaluated.
- The audit's stand-in for correctness is agreement with the decision the receiver
  makes when given everything. It does not tell you what is true.

## What is in this repository

| Path | Contents |
|---|---|
| `../site/` | The interactive overview and appendix, as static pages |
| `skill/hunch-or-proof/` | The Claude skill: contract, prompt blocks, audit script, guides |
| `TUTORIAL.md` | Applying the method to your own system |
| `../docs/` | Both studies, their protocols, corrections and decision log |
| `validation/` | The audit replayed on recorded study data |
| `../src/`, `../runs/`, `../train/` | Research source, results and configurations |

This directory contains the reusable skill and its recorded-case validation. The
parent research repository contains the source code, result files, episode records,
case files and raw model-call logs under `../runs/`, along with the commit history
and training records. Trained adapters are not included.

## Licence

MIT. See [`LICENSE`](../LICENSE).

## Next research steps

Run the method on real pipelines and check it against known outcomes; test whether
agents find the rule from feedback alone; more seeds and a less wasteful counterfactual
scheme; longer exchanges and larger teams; dishonest or miscalibrated status labels; a
stronger deciding model for the trainable study.

## Presentation corrections, 2026-12-02

The headline comparisons distinguish pre-specified validation-selected checkpoints
from secondary final checkpoints. Guidance has five sentences, and its own effect is
uncertain. No equivalence between prompting and training is claimed. The case counts
and the one-round versus multi-turn study scopes are stated separately. Recorded
results and historical protocols are unchanged.
