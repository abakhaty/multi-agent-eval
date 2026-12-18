# Can a small model learn a procedure?

A model saw a four-step list and two independent requests. It had to execute the list in order for one request and in reverse for the other. A strategy of always copying the input could pass half the individual requests but would fail every pair. The adapted model passed both goals on 95 of 96 unseen lists with familiar commands and on 7 of 96 lists when both the scenario and symbols changed. Each figure pools four training histories. The paired score is intentionally strict.

[Overall outcomes](tables/overall.csv) · [Per-seed results](tables/by_seed.csv) · [Paired differences](tables/primary_contrasts.csv) · [Cue intervention](tables/cues.csv) · [Feedback trials](tables/feedback.csv) · [Retention](tables/retention.csv) · [File-memory study](../sleep-lab/)

## Check the saved run offline

From the parent directory (`agent-memory`), run `python3 verify_results.py --out recovered` with Python 3.12. Use a new output directory, or omit `--out` to run in a temporary directory. The verifier checks code hashes and trace integrity, regenerates the tables and compares them to the published results. Open `recovered/procedure-lab/Procedure_Study.html` in your browser for individual cases.

The original recorded inputs, choices and feedback logs are in `traces.json`. This text bundle contains an XZ-compressed JSON map encoded in base64. The verifier expands it into one directory per seed. The base model and trained adapter files are excluded. Running a full replication generates the weights locally.

| Tables under recovered/procedure-lab/tables | Contents |
|---|---|
| overall.csv and by_seed.csv | Single-request completion, paired success, goal-specific success, first-step correctness, valid permutations and the four-request stress test |
| decisions.csv | Every main decision with its input order, target, generated sequence, correct prefix length, prompt token count and retrieval index |
| primary_contrasts.csv | Paired wins, losses and percentage-point differences by seed and pooled |
| by_domain.csv | Primary endpoint across six unfamiliar settings |
| matched.csv and matched_by_seed.csv | Additional file examples from the new tasks themselves |
| cues.csv and cues_by_seed.csv | Independent changes to heading and command |
| feedback.csv | Performance over feedback rounds, guesses and successful first attempts in each new practice batch |
| retention.csv | New and earlier skills after feedback training, with and without rehearsal |
| runtime.csv | Main fit and inference time, feedback time and process peak memory. Extra cue and retention study timings are in the corresponding per-seed JSON files. |

## Reproduce on CPU

Use an x86-64 Linux machine with Python 3.12 and the venv package. Run these commands from the `procedure-lab` directory. The clean environment used to check the dependencies is recorded in tested-versions.txt. Setup downloads CPU PyTorch, Transformers and six model files from the pinned public revision. fetch.py checks SHA-256 digests. There are no paid endpoints, external actions or cloud requirements.

```bash
bash setup.sh
bash replicate.sh
```

The replication runs one process at a time on four CPU threads. The original run overlapped some independent histories and diagnostic workers on one local CPU machine. Timing varies with load. Small differences are possible across CPUs, libraries or thread counts. setup.sh runs the data and model checks. To run them separately use `.venv/bin/python -m unittest test_procedure verify`.

- run.py trains the main variants, records greedy trajectories and saves the full adapter series. It resumes by finished variant or evaluation arm. The optimizer state persists within a training run. A partially trained variant restarts from the original adapter.
- learning.py independently tests acquisition of new ordering rules and provides a task-specific example for the file comparison.
- cues.py intervenes on prompt wording with all action IDs and targets held fixed.
- rehearsal.py replaces one quarter of practice with earlier experiences at equal optimizer step count. Run the entire script sequence to ensure all seed results exist before analysis.
- analyze.py checks hashes of the core scripts, independently verifies all main answers and validates the feedback traces before building the tables. render.py builds the offline report. The report text assumes the supplied four seeds and study design.

## Reading the main experiment

Read [the protocol](PROTOCOL.md) for the analysis plan fixed before the main run. The three additional diagnostics and the feedback experiment are exploratory. The term *sleep* denotes a scheduled adapter update. There is no simulation of biological sleep. There are six training batches and a held-out seventh batch. Waiting one calendar day between batches would not add data here.

Each history contains 72 lists, each demonstrated under opposite goals. The original vocabulary consists of eight single-token IDs A–H. The second alphabet uses Q–X. A different random bijection is chosen per seed. No evaluated sequence of actions, target or whole prompt occurs in the same history's initial training data. Within the test set, some conditions deliberately reuse answers or inputs across phrasings. Tests never feed back into the initial adapter. The word “new” means absent from this study's training history. Original pretraining data are unknown.

The six main arms are the untouched model, the same model with files, a fixed-length LoRA with no files, the same adapter with files, a mixed-length LoRA, and a control with instruction meanings flipped for half of the daily lists. The control preserves both sequences for every list. The file baseline searches demonstration prompts by Jaccard similarity of lowercased word sets, using only the question, and retrieves both outputs for the selected list. On the primary new-task/new-ID condition, scores tie at zero. The fallback is the first training pair. A separate comparison supplies an extra demonstration from the exact new task. Neither comparison exhausts retrieval strategies.

Every evaluation uses true autoregressive decoding over all eight raw LM output logits for the permitted action tokens. Choices outside the current list are allowed. Previous choices are never masked. No test answer tokens enter decoding. The horizon is supplied externally. The local deque-based simulator in verify.py is separate from the target generator in tasks.py. With both goals scored together, answering every request by copying yields zero paired success even though it can pass half of individual requests.

The primary denominator per arm is 96 pairs across four randomized histories. A more stringent statistic scores 48 blocks of two pairs each. Both goals must work even after interior items swap. These are repeated measurements on four adapters, with shared wording and one common base model. The tables are descriptive, with per-seed comparisons in place of a confidence interval that assumes individual attempts are independent.

## Feedback follow-up

The new algorithms are adjacent-pair exchange and one-position left rotation. Each group starts from either the frozen base with a zero-effect LoRA or the trained night-six adapter. It encounters 8, 24 and 48 cumulative lists per rule and is retested on previously reserved lists after each update. Training lists are disjoint from all held-out lists and answers. Feedback is binary at each action. After a failure the agent tries its next highest-ranked candidate without rerunning the model. The accepted action enters its prefix. It can always find the unique valid next step within eight guesses. This is strong supervision and would usually be unavailable in open coding tasks.

Each group fits only completed traces for five epochs on all new experience so far per round. Its AdamW optimizer is initialized at the start of the follow-up and persists across rounds. No earlier experience is replayed in this condition. A separate rehearsal condition starts at the same trained checkpoint and substitutes 25% earlier experience in every batch of practice data before shuffling. This preserves the number of training sequences, actions and optimizer steps but changes the number of unique new examples seen. The rehearsal condition uses the unique correct traces reconstructed offline. The audit confirms they match the accepted trajectories of both agents. These results measure generalization to new instances of two newly practiced algorithms, separately from zero-shot recognition of a new task.

## Model details

The base model is [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) under Apache 2.0. The model revision is fixed in fetch.py. The model is in float32. The adapter applies rank 16 and scale 2 to attention query and value projections in the last 12 blocks, for 368,640 trainable parameters. Training uses constrained next-token cross-entropy at all answer positions, AdamW at 0.0015, zero weight decay, maximum gradient norm 1 and minibatches of 24. The first 18 layers remain frozen. The initial supervised history uses five epochs per night on that day's 24 examples plus one randomly selected past day when available. The two length curricula have the same total number of target actions, model tokens and optimizer steps. Padding and CPU cost differ.

The training scripts write custom adapter tensors for engine.py. Use `Experiment('weights', seed)`, `restore(path)`, then `enable(True)`. No downloaded remote model code is executed.
