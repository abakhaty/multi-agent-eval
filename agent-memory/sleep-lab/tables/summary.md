# Results after night 7

Seeds 101, 202, 303. Each row reports accuracy unless labeled otherwise. Chance is 25% on the four choices.

| Test | n | Base | Files | Weights | Both |
|---|---:|---:|---:|---:|---:|
| New CI job | 84 | 23.8% | 100.0% | 89.3% | 100.0% |
| Direct recall | 84 | 25.0% | 100.0% | 75.0% | 98.8% |
| City to color | 84 | 21.4% | 17.9% | 20.2% | 20.2% |
| Unseen repositories | 24 | 25.0% | 25.0% | 20.8% | 20.8% |
| Geography controls | 24 | 100.0% | 100.0% | 79.2% | 79.2% |
| First job after an update to a prior policy | 36 | 22.2% | 100.0% | 91.7% | 100.0% |
| Used the old city on that job (lower is better) | 36 | 30.6% | 0.0% | 8.3% | 0.0% |

## Paired job decisions by seed

| Seed | Weights vs base | Weights vs files | Both vs files |
|---|---:|---:|---:|
| 101 | +57.1 pp (wins 16, losses 0) | -21.4 pp (wins 0, losses 6) | +0.0 pp (wins 0, losses 0) |
| 202 | +71.4 pp (wins 20, losses 0) | -3.6 pp (wins 0, losses 1) | +0.0 pp (wins 0, losses 0) |
| 303 | +67.9 pp (wins 19, losses 0) | -7.1 pp (wins 0, losses 2) | +0.0 pp (wins 0, losses 0) |
| Pooled | +65.5 pp (wins 55, losses 0) | -10.7 pp (wins 0, losses 9) | +0.0 pp (wins 0, losses 0) |

These comparisons reuse the same base model. The independent randomizations are the seeds. Repeated probes and nights within a seed share an adapter.

## Compute

Training took 164.2 s across all seeds. Training and main evaluation together took 321.2 s, excluding startup, downloads and optional tests. Peak process RSS reached 1339 MiB.

| Arm | Mean input tokens per job on last night | All evaluation seconds |
|---|---:|---:|
| base | 13.1 | 30.2 |
| files | 28.3 | 47.4 |
| weights | 13.1 | 30.6 |
| both | 28.3 | 48.5 |

## Exploratory checks

Each three-note case has three placements of the same target and distractors. The before-update check loads the previous checkpoint for the 12 changes per seed.

| Case | Arm | Decisions | Correct | Chose prior city on revised cases |
|---|---|---:|---:|---:|
| Three notes, all | files | 252 | 52.4% | 19.4% |
| Three notes, position 1 | files | 84 | 64.3% | 8.3% |
| Three notes, position 2 | files | 84 | 36.9% | 27.8% |
| Three notes, position 3 | files | 84 | 56.0% | 22.2% |
| Three notes, all | both | 252 | 56.0% | 19.4% |
| Three notes, position 1 | both | 84 | 47.6% | 13.9% |
| Three notes, position 2 | both | 84 | 57.1% | 25.0% |
| Three notes, position 3 | both | 84 | 63.1% | 19.4% |
| Before update | files | 36 | 100.0% | 0.0% |
| Before update | both | 36 | 69.4% | 30.6% |
| Before update | weights | 36 | 0.0% | 100.0% |
