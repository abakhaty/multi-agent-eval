# Sitting 1: what failed, why, and what changed (2026-12-01)

Written by Claude from the operator session's record
(`runs/train/host/sitting-1.md`) and the outputs in `runs/train/smoke` and
`runs/train/preflight`. Every change below was proposed and implemented by Claude. None
has been reviewed by the user. Nothing here has been run on the GPU.

## What ran

Sitting 1 used about 37 instance-minutes on a g6e.xlarge on 2026-11-30 (code: archive
of commit `e849e23`). Setup and the small-model smoke run passed. The preflight on
Qwen3-4B-Instruct-2507 failed four of five gates, so no pilot was trained. **There is
still no training result.**

| Gate | Needed | Measured | Cause found afterwards |
|---|---|---|---|
| P1 reader notes match the case plan | 0.80 | 0.552 | Partly the evidence texts, partly the 4B reader |
| P2 one model, all evidence | 0.85 | 0.267 | The answer had to be a bare JSON object in 40 tokens |
| P3 lead with a complete board | 0.80 | 0.568 | Same, in the lead's prompt |
| P4 untrained team behaves | valid 0.80 | valid 0.892, accuracy 0.483 | Passed |
| P5 a training step fits in memory | under 44 GB | out of memory | The loss took a softmax over every position times the vocabulary |

## How the causes were found

No GPU was used. Two free or near-free checks were built (`train/proxy/`):

- **CPU proxy.** A quantized copy (Q8_0) of the same 4B model run with llama.cpp on the
  preflight's own cases. With the original prompt it scored 0.32 with full evidence,
  against 0.27 on the GPU, and 0.56 as reader against 0.55, so it tracks the real model
  closely enough to compare prompts. All proxy numbers are indicative: 30 to 40 cases,
  a different runtime, quantized weights.
- **Reader check.** The same reader prompt given to Claude Haiku 5.5 on the same
  evidence, to separate "the model reads badly" from "the text is ambiguous".

## Findings

1. **The lead had no room to reason** (Claude's design error). Letting it reason freely
   made things worse: 0 of 30 answers arrived within 300 tokens. A fixed form, one
   short line per cause and then the answer, parses every time.
2. **The evidence bank was partly wrong** (Claude's error; the bank was hand-written and
   never checked by a model, unlike the first study's passages). Haiku disagreed with
   the plan on 20 of 116 distinct texts. Some refutations only weakened their cause.
   Worse, pair halves of the form "the decline is only in segment X" argue against
   other causes on their own, so a case could contradict its own true cause.
3. **Two-pair cases could repeat a half** (bug in `structures.py`).
4. **The 4B model is a poor reader even of clean text.** On the rewritten bank the
   proxy reader matched the plan on 46 of 48 single-fact refutations but only 13 of 24
   suggestions and 7 of 24 pair halves: it reports things as ruled out that are not.
5. **The 4B lead does not combine a rule with a reading unaided** (proxy: 10 of 21
   closed cases), but uses a declared elimination well (19 of 21; and 23 of 26 on the
   prepared preflight cases).

## Changes for sitting 2

| # | Change | Why | Evidence so far |
|---|---|---|---|
| 1 | Loss: softmax on the output positions only; `micro_batch` 1 | Out of memory | Unit tests pass; memory not measured on a GPU |
| 2 | Lead and single solver: one line per cause, then the JSON answer; 300 tokens; last JSON object parsed; `lead_unparsed_rate` logged | Finding 1 | Proxy: all replies parse |
| 3 | Evidence bank rewritten. Refutations deny the event outright. A pair is a rule ("whenever X happens, reference field K changes") and a reading ("field K kept the same value"), with K drawn per case | Findings 2 and 3 | Haiku matches the plan on 8,808 of 8,816 prepared items |
| 4 | Frozen reader notes are written by Claude Haiku 5.5, offline, into case files that ship with the code (`train/cases`, `prepare.py`). The run refuses files that differ from the cases it would generate | Finding 4. Notes are a fixed part of the environment, written once before training, so they need not come from the model being trained. No API key goes on the host | 8,816 items, no malformed notes, 1.15 US dollars |
| 5 | An investigator may list what its finding rules out together with a finding already on the board. The oracle reference does this for the second half of a pair | Finding 5. Completing a pair becomes something investigators do and can learn, instead of something the lead must infer | Proxy P3: 0.88 on closed cases (23 of 26) |
| 6 | The single solver sees each item's reader note, as investigators do | Equal information between the centralized and team conditions | Proxy check started; not finished |
| 7 | Gates: P1 now checks that the prepared notes loaded and match at 0.95; P2 becomes a recorded reference with no threshold; P3 and P4 unchanged; P5 unchanged apart from the memory fallback | A threshold for a 4B single solver cannot be set on principle, and P1 and P3 now cover what P2 was guarding against, a broken environment | n/a |

## What this changes about the study, stated plainly

- **Three frozen components now come from two models.** Investigators and lead are
  Qwen3-4B; reader notes are Claude Haiku 5.5. Any result is about 4B investigators
  working from a stronger reader's notes.
- **The pair task moved.** In the first design the lead had to combine two facts. Now
  an investigator who sees one half on the board and holds the other must notice and
  say so. That is a coordination skill, which suits the research question, but it is a
  different task from the one first written down.
- **Gates were changed after they failed.** That is recorded here and in the runbook;
  the original gates and their values stay in `runs/train/host/sitting-1.md`. The
  amended gates are fixed before sitting 2.
- **The proxy is not the GPU.** Sitting 2's preflight decides; these checks only make
  it unlikely to fail for the same reasons.

## Cost

Sitting 1: about 37 instance-minutes (about 1.15 US dollars at the unconfirmed
third-party rate of 1.86 per hour). Reader checks and prepared notes: about 1.55 US
dollars of API. Proxy checks: none.
