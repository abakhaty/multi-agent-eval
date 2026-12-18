# What survives a night of training?

**Two CPU studies of memory and procedural learning in a small language model**  
[Ahmed Bakhaty](https://github.com/abakhaty) · December 2026 · [Research workflow](AUTHORS.md) · [Portfolio and blog](https://ahmed-bakhaty-research.abakhaty.chatgpt.site)

I wanted to know what an agent should commit to its weights between sessions. The first experiment tests facts that can become outdated. The second asks whether learning to perform a procedure also teaches the model when to use it.

| Study | Question | Evidence |
|---|---|---|
| [Memory and corrections](sleep-lab/) | Can a model act from memory and still follow a correction? | [Results](sleep-lab/tables/summary.md) · [Daily scores](sleep-lab/tables/daily.csv) · [Offline report](sleep-lab/report.html) |
| [Procedural transfer](procedure-lab/) | Can a model recognize the same operation in a different setting? | [Protocol](procedure-lab/PROTOCOL.md) · [Results](procedure-lab/tables/overall.csv) · [Offline report](procedure-lab/report.html) |

### When the policy changes

After seven updates, SmolLM2-135M-Instruct chose the right city for 75 of 84 new CI jobs without a file, up from 20 of 84 before training. Exact file lookup yielded 84 of 84. The most consequential errors came between updates. In a follow-up using 36 policy changes, yesterday’s adapter chose the old city 11 times despite receiving the corrected file. The base model followed that file in all 36 cases.

### When the task changes

For a list of four actions, the model had to complete two independent requests, one in order and the other in reverse. Copying the input always fails this paired test. The trained model succeeded on 95 of 96 new lists using familiar commands. When both the scenario and action names changed, it succeeded on 7 of 96. Supplying familiar commands for those same new scenarios restored performance to 60 of 96 in an exploratory check.

The result depends on what counts as success. On the unfamiliar scenarios with new symbols, the file baseline copied every input and solved 96 of 192 single requests, versus 70 of 192 for the trained model. The retriever had no matching terms and always selected the first demonstration pair. This setup offers little evidence about stronger retrieval systems.

### When learning the next skill

A simulator supplied per-action feedback for two additional rules. After 48 practice examples per rule, the previously trained model solved 175 of 192 held-out requests. A fresh model solved 176. In a separate rehearsal check, replacing one quarter of new practice with older examples preserved 160 of 192 earlier responses, compared with 34 of 192 without rehearsal. Performance on the new rules went from 175 to 173 of 192.

These are small synthetic studies with three and four independent training histories. The seven-day schedules ran in accelerated batches. Actions were constrained, the sequence length was provided, and the feedback was unusually informative. The experiments do not establish general transfer or autonomous coding ability.

## Verify the results locally

With Git and Python 3.12, run the following commands in a fresh directory. The optional output directory must be new.

```bash
git clone --depth 1 --single-branch --branch agent-memory-studies https://github.com/abakhaty/multi-agent-eval.git
cd multi-agent-eval/agent-memory
python3 verify_results.py --out recovered
```

The script verifies hashes, scores the memory study’s [numeric choices](sleep-lab/scores/) against regenerated synthetic answer keys, checks the procedure study’s recorded decisions and compares every published results table against the recalculation. It uses the standard library only. Omit `--out recovered` for a temporary run. To explore the saved reports, download either study’s `report.html` and open it in a browser.

For full CPU training, see the [memory instructions](sleep-lab/README.md) and [procedure instructions](procedure-lab/README.md). Model weights are excluded. Setup downloads the [public checkpoint](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) at a fixed revision, checks hashes and runs the tests.

## Related work

[Self-Adapting Language Models](https://arxiv.org/abs/2506.10943) and [Language Models Need Sleep](https://arxiv.org/abs/2606.03979) explore ways of turning experience into lasting changes in a model. These pilots use supervised low-rank adapters with explicitly constructed examples, without a learned writer or a separate teacher model.

For a different question about evidence passing between agents, see [Hunch or Proof](https://github.com/abakhaty/hunch-or-proof-multi-agent-framework).
