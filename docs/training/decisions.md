# Decision log: training extension

One entry per material choice. "Reviewed" means the user has seen and accepted it; most
entries below have not been reviewed and are open to change.

| # | Date | Decision | Proposed by | Implemented by | Reviewed |
|---|---|---|---|---|---|
| 1 | 2026-11-29 | Research question, deliverables, two then four investigators, fixed lead, team-reward RL first, then counterfactual credit, four-hour pilot cap | User | not yet | n/a |
| 2 | 2026-11-29 | Keep the extension separate: `src/teamshare/train`, `docs/training`, `runs/train`. Frozen-model study untouched | User | Claude | no |
| 3 | 2026-11-29 | Generate cases from a hand-written text bank, not with a model | Claude | Claude | no |
| 4 | 2026-11-29 | Suggestions are right 70% of the time; 30% of cases are "open" | Claude | Claude | no |
| 5 | 2026-11-29 | Turn budget is sources + posts + 1, so one request or reply costs something | Claude | Claude | no |
| 6 | 2026-11-29 | Posts go to a shared board all investigators can read; requests and replies are private | Claude | Claude | no |
| 7 | 2026-11-29 | Reader notes are written once per evidence item by a frozen model and travel with the item when evidence is redistributed | User (requirement), Claude (mechanism) | Claude (mechanism only; no notes generated) | no |
| 8 | 2026-11-29 | Evidence identifiers are numbered at random | Claude | Claude | no |
| 9 | 2026-11-29 | Held-out cases use four cause types never seen in training | Claude | Claude | no |
| 10 | 2026-11-29 | Trainer candidate: TRL `AsyncGRPOTrainer` with a custom rollout loop | User | not yet | n/a |

## Reasons and caveats

**3. Text bank.** Thousands of cases are needed. Model-written cases cost about 5 cents
each in the first study and one in four drafts failed validation. A bank costs nothing
and makes it impossible for wording to depend on which cause is true. Cost: 14 cause
types and plainer text than the first study. Scenario and cause are sampled
independently, so some combinations read oddly (a bank with stock-outs). The first
study's model-written cases remain available as a transfer test.

**4. Reliability and open cases.** The follow-up found that forwarding a suggestion
only pays above roughly 78% reliability when a decisive fact is displaced. Here a
suggestion costs a post, and in a closed case every post is needed for decisive facts,
so a good policy withholds it. In an open case no evidence refutes one false cause, an
investigator has a spare post, and a 70%-reliable suggestion is worth sending. The
right action therefore depends on the case, which is what makes it learnable. Both
numbers are first guesses, not tuned on any data.

**6. Shared board.** Coordination (avoiding duplicates, completing a pair) needs
investigators to see what has been posted. Private requests let one ask another what
it holds without spending a post.

**7. Reader notes.** In the first study the sender's `rules_out` annotation was dropped
at the handoff, and the fair benchmark used perfect metadata the model never had. Here
the note is model-written, shown to the investigator on inspection, and the sender's
own `rules_out` is carried to the board and the lead. A rule-based baseline
(`note_rule_policy`) works from the same notes. The environment refuses to build
prompts for a case without model-written notes unless a test opts in.

**10. Trainer.** Verified from the TRL documentation on 2026-11-29, partly from a
summarised page: generation runs on a separate vLLM server that must use different GPUs
from the trainer; LoRA adapters are synchronised to the server; a custom
`AsyncRolloutLoop` can make one rollout a whole team episode, as TRL's
`async_grpo_s3_aggregation` example does; `compute_advantages` returns one advantage
per rollout. **Not yet verified:** whether per-decision advantages, which
counterfactual credit needs, fit that interface without a custom loss. This is to be
checked against the installed code on the host, not assumed.

## What the reference methods do (verified 2026-11-29, limits noted)

- **C3** ([repo](https://github.com/EIT-EAST-Lab/C3), Apache-2.0). Built on a vendored
  OpenRLHF PPO stack, not TRL. Base model Qwen3-4B-Instruct-2507. The training contract
  has no LoRA flags, so it appears to be full fine-tuning; the trainer code was not
  read. Budget of 8 terminal runs per instance for every method; for two agents C3
  uses a fan-out of 2 then 4. Leave-one-out baseline, no critic. PPO clip 0.2, KL
  coefficient 0.01, learning rate 1e-6. How state is restored at a decision point was
  not read.
- **CoSIR** ([arXiv 2610.17893](https://arxiv.org/abs/2610.17893)). Not a
  counterfactual method. It rewards messages by how much they reduce the team's
  surprisal about the answer, in a synthetic rating-table task, and compares against
  outcome-only RL. It reports no equal-compute comparison and no test of redistributed
  evidence. Results and compute details came from a summarised portion of the page.

Differences from C3 that will matter for a "replication and extension" claim: adapter
training instead of full fine-tuning, a different trainer, a different task, and
private histories instead of one shared trace. If these stand, the comparison must be
described as between complete training methods, not as a replication of C3.

## Open questions for the user

1. How should the assistant reach the GPU host, given that SSH is blocked from cloud
   sessions?
2. Is a text-bank environment acceptable for training, with the first study's
   model-written cases as a transfer test?
3. Is adapter training on TRL acceptable given C3 used full fine-tuning on OpenRLHF, or
   should the baseline reuse C3's own stack?
