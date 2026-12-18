# Procedure learning, second experiment

Analysis plan set before the main run. Development seed 57 was used for training feasibility and prompt design, with different histories. It included locks and customer queues. Results here use entirely new randomly generated histories and only the final checkpoint. No tuning on these outcomes.

## Main test

For each of four seeds (139, 251, 397, 521), demonstrate 12 pairs per day on days 1–6. For each list there are two successful experiences, one execution in order and one in reverse. Use three templates per direction. Evaluate only on day 7, without further updates.

The primary transfer test changes the setting, instruction and available action identifiers together. The model has never trained on these test workflows in this experiment. For each list it must produce both correct orders under two different requests. Report the proportion of lists on which **both full sequences** pass. Primary comparisons are fixed-length sleep against base, fixed-length sleep against files, and hybrid against files. The shuffled arm tests learning of the association between goal and outcome. Also show individual task completion, directional splits, paired wins and losses, per-seed results and strict interior-swap checks. Seeds, rather than individual actions, are the independent training histories.

## Separating what changes

- Hold out entire permutations and target sequences, preserving template and alphabet.
- Replace all eight action tokens on the above.
- Move to six other settings with new instruction text, keeping the alphabet.
- Change both setting and alphabet, the primary endpoint.
- Extend from four actions to six on the original templates.
- Request a two-part plan with a forward and reverse phase, in either order.
- Ask for two genuinely undemonstrated algorithms, adjacent pair swaps and left rotation. These are exploratory capability probes. There is no expectation that learning reversal identifies unrelated algorithms.

Files give the most lexically similar successful list with both demonstrations. Every answer is absent from the training targets. Only the prompt is used for retrieval. Greedy rollouts choose from all eight symbols including distractors and repeated moves at every step. The task sets the number of actions. No answer prefix, valid-action mask, or success feedback is supplied at test time. The score requires all actions to be correct. Additional checks compare four-step-only training with lengths three and five at equal total demonstrated actions, and control for the model copying an input regardless of the request.
