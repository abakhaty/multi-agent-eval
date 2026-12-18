# Can a nightly update replace a file?

A small language model learned where to run continuous integration jobs for fictional repositories. After seven training cycles it routed 75 of 84 final jobs correctly without files. An exact lookup gave the original model 84 of 84. The more revealing test came immediately after a policy change. The updated file alone worked on all 36 cases, but the same file with yesterday’s adapter led to 11 stale choices. That comparison was exploratory.

[Results by test and seed](tables/summary.md) · [Daily scores](tables/daily.csv) · [Procedure study](../procedure-lab/)

## Check the saved run offline

From the parent directory (`agent-memory`), run `python3 verify_results.py --out recovered` with Python 3.12. The script verifies numeric file hashes, regenerates the synthetic questions and answer keys from `corpus.py`, scores each choice and compares the recalculated tables to the published ones. Use a new output directory each time or omit `--out recovered` for a temporary run.

The [score files](scores/) contain 5,376 main decisions and 612 follow-up decisions. The original notes, training examples, prompts, full probability vectors and weights are omitted. The reconstructed inputs under `recovered/sleep-lab/` are for scoring only. To check the original prompts, evidence delivery or probability rankings independently, rerun the experiment.

| File | Interpretation |
|---|---|
| `choices-*.csv` | Each file covers one random seed. Each row is one day and zero-based index into `corpus.probes`. For each arm, `choice` is its zero-based selection in the probe’s four choices, `tokens` counts input tokens, and `p` is the probability assigned to the correct answer. |
| `stress.csv` | Same probe and choice indexing. A position of zero denotes the check before training on a correction. Positions one through three show where the relevant note appeared. A value of 4 in the weights column indicates that this arm was omitted from the three-note test. |
| `compute.csv` | Training, total and per-arm evaluation times in seconds, plus peak process memory in MiB. |

## Reproduce on CPU

The original run used Python 3.12, Linux and four CPU threads. From the `sleep-lab` directory, run the following commands. The first creates a virtual environment, downloads the public base model and executes tests. It checks the six model files against fixed hashes. All subsequent phases run offline.

```bash
bash setup.sh
.venv/bin/python run.py --out runs/week --threads 4 --seeds 101 202 303 --through 7
.venv/bin/python stress.py --out runs/week
.venv/bin/python report.py --out runs/week
cat runs/week/summary.md
```

Increase `--through` one day at a time to run individual updates. The runner resumes at the last completed night and checks that configuration and seed values match. Seven batches ran back to back because the synthetic input stream was fixed. No real-world observations arrived between batches. The follow-up analysis requires all seven checkpoints. Direct dependencies are pinned and the original package versions are in `tested-versions.txt`.

## What the four arms see

| Arm | One current note fetched by repository ID | Cumulative adapter |
|---|---|---|
| base | No | No |
| files | Yes | No |
| weights | No | Yes |
| both | Yes | Yes |

Exact file lookup is deliberately strong. A single file key appears verbatim in every policy question. All current files are accessible to the retriever. Only the matching note enters the prompt. The files and both arms use identical evidence. Each arm uses the same base checkpoint, answer space and task wording. These are independent prompts. No previous answer is fed back.

In one run, for example, Ash originally ran in London and moved to Paris on night 7. A new job tests whether it routes to Paris. Direct recall asks where Ash CI runs. A third probe introduces a different city-to-color map each time and asks for the runner color. A model can remember Paris yet fail to use the legend. An exact-note failure on that probe weakens any inference about memory. There is no command execution or full agent loop.

## Methods

- Each seed randomizes repository assignments, adapter initialization and example order. Four new repositories appear each night with all four labels represented. The cohorts introduced on nights 1, 2 and 3 change cities on nights 5, 6 and 7 respectively. The active snapshot contains 28 policies by night 7. Eight held-out keys and eight geography completions are controls. Chance per four-way decision is 25%.
- The same snapshot produces one note per repository and four supervised completion templates per active record. Targets come from a structured field. Stale policies are excluded from replay. No test prompt is used as a training example. The test and training facts intentionally overlap. Learning to extract facts from raw conversation is outside this pilot.
- `model.py` takes the logits from the LM head for four distinct single-token continuations and normalizes over those four. This is constrained action selection. It does not evaluate free generation. Probabilities in the logs are conditional on the four options.
- Each night continues the same rank-8 LoRA with scale 2 on query and value projections of the final ten transformer blocks. The 153,600 trainable parameters are updated with four-choice cross-entropy, eight epochs, minibatches of 16, AdamW at 0.0015, zero weight decay and gradient norm clipping at 1. The optimizer resets nightly. Earlier blocks are frozen and cached only during training. CPU arithmetic uses FP32. The saved safetensors contain the adapter factors for this implementation.
- Primary practical comparison is final new-job accuracy of weights versus files. Weights minus base measures closed-book learning. Both minus files measures the value of the update given access to the same note. Check paired wins and losses per seed. We use descriptive results because only three independently randomized histories were run. Repeated questions, positions and days cannot be counted as independent replicates.
- `stress.py` adds two exploratory comparisons. On night 7, two randomly selected other notes surround or precede or follow the relevant one. Each of the three target positions is evaluated with the same distractors for both systems. For each revision on nights 5–7 the script also scores the updated job and current note using the previous checkpoint, before that night's training. Post-update scores are already logged in the main run.
- The main experiment is a best-case file baseline and an assisted training pipeline. Changing the prompt style, training objective, replay schedule, model size or search quality can change the outcome. Rehearsing every record every night does not measure how long an unrehearsed memory lasts. Earlier keys are the ones revised, so comparing revised and stable keys directly confounds revision with age.

## Implementation map

| File | Purpose |
|---|---|
| `corpus.py` | Policy stream, retrieval, prompts and truth |
| `fetch.py` | Pinned public model and checksum checks |
| `model.py` | Adapter, blocked forward pass, training and scoring |
| `run.py` | Four arms, lock, per-night output and resume |
| `report.py` | Paired metrics and daily CSV, Python standard library only |
| `stress.py` | Extra evaluation of saved checkpoints |
| `test_lab.py` | Split, label, retrieval, reference-logit and adapter tests |

## Related work

[SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) is distributed under Apache 2.0. [Self-Adapting Language Models](https://arxiv.org/abs/2506.10943) investigates learned self-edits and persistent weight updates. [Language Models Need Sleep](https://arxiv.org/abs/2606.03979) studies consolidation and self-generated training. This pilot uses a simpler supervised update with no teacher, learned writer or reinforcement learning.
