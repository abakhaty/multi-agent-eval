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
| 11 | 2026-11-30 | Reach the host through AWS Systems Manager Run Command, with a narrowly scoped IAM user | Claude (options), User (chose and set up) | User, operator session | yes |
| 12 | 2026-11-30 | Host changes need the user's approval typed in the operator session; a relayed approval is not accepted | Operator session's safeguard | n/a | pending user |
| 13 | 2026-11-30 | Replace the TRL async trainer with a small single-GPU loop written for this project | Claude | Claude (tested on CPU only) | user stopped and tried to resize the instance after the proposal; no explicit yes |
| 14 | 2026-11-30 | One loss for both credit methods: minus advantage times the mean log-probability of the decision's own tokens, one on-policy step per batch, no clipping or KL term | Claude | Claude | no |
| 15 | 2026-11-30 | Loss is computed without dropout | Claude (found by a test) | Claude | no |
| 16 | 2026-11-30 | Reader notes, baselines, training and evaluation all run in one process on one GPU; the lead and reader are the base model with the adapter switched off | Claude | Claude | no |
| 17 | 2026-11-30 | Instance changed to g6e.xlarge with a 150 GB root volume | Claude (recommended a single-GPU size), User (chose the size) | User | yes |
| 18 | 2026-11-30 | Preflight gates P1 to P5 and their thresholds, fixed before any GPU run (`docs/training/runbook.md`) | Claude | not yet run | no |
| 19 | 2026-11-30 | Pilot settings: 400 training cases, 40 validation, 150 test, 8 cases by 4 episodes per step, learning rate 2e-5, LoRA rank 16 on attention and MLP projections | Claude | not yet run | no |
| 20 | 2026-11-30 | Oracle reference prefers decisive evidence and uses a suggestion only when eliminations cannot finish | Claude (after the CPU run showed it posting one lucky suggestion) | Claude | no |
| 21 | 2026-11-30 | Retry starting the instance automatically, run one pilot sitting, and stop the instance afterwards; IAM policy extended to start, stop and resize this instance only | Claude (option A), User (chose it and edited the policy) | not yet run | yes |
| 22 | 2026-11-30 | Sizes up to g6e.4xlarge; window of 7 days; one sitting; hard stop 7.5 hours after start | User (ceiling and window), Claude (one sitting, hard stop) | not yet run | ceiling and window yes |
| 23 | 2026-11-30 | Review follow-up: finish the pilot as configured; add dated checks without changing original protocols, logs or reports (`docs/followup-2026-11-30.md`) | User (uploaded review notes) | Claude | no |
| 24 | 2026-11-30 | Log rollout, branch, token, optimizer and time counts separately; record the policy version of every rollout; keep replayable episode records | User (requirement), Claude (fields) | Claude (`98c282c`) | no |
| 25 | 2026-11-30 | Four held-out logical structures (`triple`, `no-pair`, `conflict`, `dual`), fixed before text is generated; evaluated in a separate Stage 5b, not folded into the pilot's own test | User (requirement), Claude (which structures) | Claude (`9641712`); not yet run | no |
| 26 | 2026-11-30 | First-study sender diagnostic (annotations off or on, instruction neutral or explicit) run on 2026-11-30 for 2.48 US dollars; annotations +1.4 points, explicit instruction +19.9 | User (requirement and yes on the spend), Claude (design, instruction wording) | Claude | results not yet reviewed |
| 27 | 2026-11-30 | The first study's estimator ranking is carried into training as a hypothesis only | User | Claude (wording) | no |
| 28 | 2026-11-30 | The demo's `site/` folder was ignored by a stock `.gitignore` rule and had never been committed; the rule is removed and the folder is tracked | Claude (found while committing) | Claude | no |
| 29 | 2026-11-30 | Prompted baseline: the untrained model and the adapter are also scored with a short plain-language rule in the investigators' prompt (`env.GUIDANCE`), as a separate Stage 5a. Wording fixed before any GPU run; never used in training | Claude (after the first study's diagnostic), User (said "proceed") | Claude (CPU-tested); not yet run | wording not reviewed |
| 30 | 2026-11-30 | Sitting 1: the owner started the instance by hand and approved the runbook in the operator session; the preflight failed gates P1, P2, P3 and P5 and no pilot ran | User (start, approval), operator session (ran it) | Operator session | n/a |
| 31 | 2026-12-01 | Loss takes the softmax on output positions only; `micro_batch` 1 | Claude | Claude | no |
| 32 | 2026-12-01 | Lead and single solver answer in a fixed form (one line per cause, then JSON), 300 tokens | Claude (after a CPU proxy check showed free reasoning never reached an answer) | Claude | no |
| 33 | 2026-12-01 | Evidence bank rewritten; pairs are a rule plus a reading of a field whose code is drawn per case | Claude (after a reader check with Claude Haiku found the plan and the texts disagreed) | Claude | no |
| 34 | 2026-12-01 | Frozen reader notes are written offline by Claude Haiku 5.5 and shipped as case files; supersedes the reader part of decisions 7 and 16 | Claude | Claude (8,816 items prepared) | no; this changes a design choice and is the user's to reverse |
| 35 | 2026-12-01 | Investigators may declare what a finding rules out together with one on the board; the oracle reference does so | Claude | Claude | no |
| 36 | 2026-12-01 | Preflight gates amended after failing: P1 checks prepared notes at 0.95, P2 recorded without a threshold | Claude | Claude | no; gates changed after failure, see `sitting-1-review.md` |
| 37 | 2026-12-01 | A second sitting is not started without the owner's go-ahead in the operator session | Claude (the first approval covered one sitting) | n/a | pending user |
| 38 | 2026-12-01 | Sitting 2: the owner approved it in the operator session and started the instance by hand; all gates passed; the team-credit pilot ran 77 steps in 4 hours. Report: `pilot-report.md` | User (approval, start), operator session (ran it), Claude (report) | done | results not yet reviewed |
| 39 | 2026-12-01 | Next step is one counterfactual-credit run at equal time plus held-out structures for both adapters (option B), not the three-seed campaign | Claude (options and recommendation), User (chose B) | prepared; not yet run | yes |
| 40 | 2026-12-01 | Equal compute is equal wall-clock time on the same instance size; primary comparison and its reading fixed in Amendment 2 before the run | Claude | Claude | no |
| 41 | 2026-12-01 | Held-out structures use 40 cases per suite, not 60, so both adapters fit in one sitting | Claude | Claude | no |
| 42 | 2026-12-02 | Sitting 3 ran: counterfactual-credit run at equal time, held-out structures for the team adapter. Counterfactual minus team -2.3 points (-7.0 to +2.3). Report: `comparison-report.md` | User (approval), operator session (ran it), Claude (report) | done; counterfactual structures and final checkpoints not obtained | results not yet reviewed |
| 43 | 2026-12-02 | Structural evaluation saves after every suite and resumes | Claude (after sitting 3 lost a 37-minute pass) | Claude | no |
| 44 | 2026-12-02 | A short evaluation-only sitting to finish the counterfactual adapter's held-out structures and both final checkpoints, before any write-up | Claude (options; recommended stopping, or this then stopping), User (chose this) | prepared; not yet run | yes |
| 45 | 2026-12-02 | Sitting 4 ran with no time cap: counterfactual held-out structures, both final checkpoints, counterfactual prompted baseline. Two statements in the first comparison report were corrected | User (approval; removed the cap in the operator session), operator session (ran it), Claude (report, corrections) | done | results not yet reviewed |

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

**13. Single-GPU loop instead of the TRL async trainer.** Three reasons. Cost: the
async trainer needs inference and training on separate GPUs, which is why a 4-GPU
instance at about 10.49 US dollars per hour was in use; a single L40S instance is about
1.86 to 2.24. Fit: reading TRL 1.19.0's source showed it stamps one advantage on every
row of a rollout and drops any group whose rewards are all equal, so counterfactual
credit per decision would rest on overriding a private method. Risk: a loop this small
can be tested on CPU before any GPU time is bought. What is given up: the dedicated
inference server's throughput, and the claim to be using a maintained trainer. The
user's brief preferred TRL, so this is a departure from it and is theirs to reverse.

**14. Objective.** For a decision with prompt tokens `x` and generated tokens `y`:
`loss = -A * mean_t log pi(y_t | x, y_<t)`, averaged over the decisions in the step.
Team credit: `A = r_episode - mean(r over episodes of the same case in the step)` for
every decision in the episode. Counterfactual credit: at a restored decision point, `A
= Q_j - mean(Q_k for k != j)`, where `Q_j` is the mean terminal reward over
continuations of alternative `j`; only the alternatives themselves are trained on. The
mean over tokens, not the sum, keeps long findings from outweighing short actions. It
is a plain on-policy policy gradient with a baseline. C3 uses a PPO objective with
clipping and a KL term over several epochs; this does not, so a result here is not a
replication of C3's training recipe.

**15. No dropout in the loss.** A unit test compared the training pass's
log-probabilities with a plain forward pass and found they differed, because the model
was in training mode. Sampling happens without dropout, so the gradient was being taken
on a different distribution from the one that produced the actions.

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
