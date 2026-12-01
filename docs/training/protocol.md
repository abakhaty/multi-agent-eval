# Training extension: protocol draft

**Draft 0.1, 2026-11-29. Nothing here has been run on a GPU. No model has been trained
or evaluated. Sections marked PLANNED describe intent, not results.**

## Question

At equal total training compute, does counterfactual contribution credit produce more
robust cooperation than a shared outcome reward when the same evidence is redistributed
among teammates?

"Robust" means: accuracy on held-out cases whose collective evidence and answer are
unchanged but whose allocation to investigators is new, relative to accuracy on the
familiar allocation.

## Environment (built; tested on CPU with scripted policies)

- **Team.** Two investigators for integration, four for the principal experiment, plus
  a fixed lead. Six candidate causes for two investigators, eight for four.
- **Private evidence.** Each investigator holds four sources and must spend a turn to
  read one. It sees the source text and a frozen reader note.
- **Actions.** Inspect a source; post a finding with its source and the causes it rules
  out; request information from a teammate about one cause; reply privately; pass.
- **Rounds.** Seven turns each. Posts are limited to two per investigator and requests
  to one, so reading everything, posting twice and communicating once does not fit.
- **Consequences.** Posts appear on a board every investigator reads. Requests and
  replies arrive in the recipient's next observation.
- **Evidence kinds.** Decisive facts; a pair that refutes a cause only together, always
  held by two different investigators; a suggestion that is right 70% of the time with
  wording independent of truth; a duplicate; filler.
- **Open cases** (30%). One false cause has no refuting evidence, so only suggestions
  separate the last two causes.
- **Reward.** The lead reads the board and names a cause. A check against the case's
  true cause gives 1 or 0 to the whole team.
- **Redistribution.** The same items, notes and answer dealt differently, required to
  be solvable under the same limits and to keep the two pair halves apart.
- **Held-out cases.** Fresh seeds, plus four cause types never seen in training.
- **Snapshots.** An episode can be forked at any decision with all state restored.

Guards in code: no simulator metadata in any actor prompt; identifiers numbered at
random; prompts refused for cases without model-written notes.

## PLANNED: baselines to establish before any training claim

1. Full-evidence competence: the model, given every item, names the true cause.
   Failures of communication are not interpretable below a high bar here.
2. Frozen team with a competent instruction, on familiar and redistributed cases.
3. Rule from reader notes (`note_rule_policy`), which cannot complete a pair.
4. ORACLE reference (best sharing with full knowledge), labelled as such.
5. One agent with all evidence, required for any claim that collaboration helps.

## PLANNED: prompted baseline (added 2026-11-30)

The first study's diagnostic found that four sentences of instruction removed most of
the sharing gap. A trained adapter is therefore also compared with the untrained model
given a plain-language rule (`GUIDANCE` in `src/teamshare/train/env.py`, fixed before
any GPU run, never part of a training prompt). A method counts as having learned
something a prompt does not provide only if it beats this baseline on held-out cases.

## PLANNED: training

- Model: Qwen/Qwen3-4B-Instruct-2507 with one LoRA adapter shared by all investigators,
  subject to hardware fit and competence on baseline 1.
- First, ordinary team-reward RL. Then counterfactual credit from forks at saved
  decision points, with downstream turns regenerated under a fixed checkpoint.
- Common actor loss, clipping, KL treatment, token weighting and optimizer where
  feasible. Counterfactual branches count toward the compute allowance, and the
  team-reward baseline gets the same allowance.

### Checks required before any trained-model result is reported

- Investigator tokens receive loss; observations, tool results and lead output are
  masked.
- Gradients are nonzero and adapter weights change.
- Rollouts come from the intended policy version.
- The adapter saves, survives a process restart, and reloads.
- Evaluation names the adapter it used, and the untrained model is evaluated under the
  same settings.

## PLANNED: pilot

Four GPU-hours at most, checkpointed, with an enforced timeout, in a session that
survives disconnection. It should report: valid-action rate and reward distribution,
baseline 1, learning relative to initialisation, held-out performance, peak memory,
rollout throughput, optimizer time, checkpoint reliability, and a measured estimate for
the full comparison. Cost is to be computed from the verified instance type and rate,
or marked unknown.

## Not yet decided

See the open questions in `decisions.md`.

## Amendment 1, 2026-12-01 (after sitting 1's preflight failed)

Full account: [`sitting-1-review.md`](sitting-1-review.md). In short: reader notes are
now written by Claude Haiku 5.5 offline; the evidence bank was rewritten and checked
against that reader; a pair is a rule plus a field reading; investigators may declare
what a finding rules out together with one already on the board; the lead answers in a
fixed form; the single solver sees reader notes; gate P1 checks the prepared notes and
gate P2 is recorded without a threshold. Everything written above this section about
the reader, the pair evidence and the gates is superseded where it differs.
