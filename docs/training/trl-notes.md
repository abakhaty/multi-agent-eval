# TRL `AsyncGRPOTrainer` notes (source reading)

**Status: read from source only. Nothing here has been run.** No GPU job, no vLLM server and no
install has happened yet (host changes were blocked on 2026-11-30, see
`runs/train/host/setup-log.md`). Every statement about run-time behaviour is what the code
says, not what was observed.

- Version read: **TRL v1.19.0**, tag commit `39c749ed9ce139c594b4e8540fecd0b3cbcf19c9`
  (PyPI release 2026-11-25, the latest release). All classes asked about exist in this
  release, so no main-branch snapshot is needed.
- Paths are relative to the TRL repository root. `T` below means
  `trl/trainer/async_grpo_trainer.py` (4,078 lines), `C` means
  `trl/trainer/async_grpo_config.py` (443 lines), `D` means `docs/source/async_grpo_trainer.md`.

## 1. Answers the design depends on

1. **Advantage is one scalar per rollout, copied to every training row of that rollout.**
   No public hook sets it per row, per turn or per token. See section 5.
2. **Downstream of scoring, the advantage is carried per row** (`RolloutSample.advantage`,
   one float per row, expanded to one value per trained token when the batch is packed). So
   per-row credit needs exactly one private method overridden (`_score_group`); per-turn or
   per-token credit inside a row needs more (section 5).
3. **A group whose rollout rewards are all equal is dropped before advantages are used**,
   whatever `compute_advantages` returned (`T:1960-1969`). With counterfactual credit this
   matters: if all `num_generations` team episodes of a prompt get the same team reward, the
   group yields no rows even if per-agent credit differs.
4. **One team episode can be one rollout with several rows.** The s3 example does this; each
   agent becomes a row because its prompt does not extend the previous agent's tokens
   (section 6).
5. **There is no KL or beta term** in this trainer or its config (`grep -n "beta\|kl_"` on `T`
   and `C` finds nothing). Loss terms are in section 9.
6. **`num_generations >= 2` is enforced** (`C:422-426`); a "group" is `num_generations`
   rollouts of the same dataset row.
7. **LoRA mode forces a single vLLM API server**, and with the default `score_centering=True`
   the docs say that halves generation throughput (`D:461`). The s3 example uses
   `score_centering=False`.

## 2. Rollout loop hooks (`AsyncRolloutLoop`, `T:852-2038`)

The loop runs in a spawned child process; a subclass must be importable at module level and is
attached with `loop_cls = MyLoop` on a trainer subclass (`T:866-869`, `T:3074`, `D:683-731`).
Per prompt, in order (`T:857-864`): `filter_prompt` -> `generate_one` (which calls
`generate_one_turn`) -> group scored -> `compute_advantages` once per group.

| Hook | Exact signature | Lines | Default behaviour |
|---|---|---|---|
| `setup` | `async def setup(self) -> None` | `T:1118-1122` | Nothing. Called in `_run_loops` after the aiohttp session exists (`self.session`) and after the sampling checks, before the three loops start (`T:1133-1142`). |
| `close` | `async def close(self) -> None` | `T:1124-1128` | Nothing. Called in a `finally` when the loops stop, including on failure (`T:1149-1150`). |
| `filter_prompt` | `def filter_prompt(self, row_index: int, row: dict[str, Any], epoch: int) -> bool` | `T:1609-1626` | Returns `True`. A rejected prompt counts as consumed for the epoch; rejecting a whole epoch raises `RuntimeError` (`T:1636-1641`). Synchronous. |
| `generate_one` | `async def generate_one(self, prompt: Messages, tools: list[Callable], group_id: int = 0) -> Rollout` | `T:1655-1728` | Multi-turn tool loop: re-renders the whole message list with the chat template each turn, calls `generate_one_turn`, parses tool calls, runs them, stops when no tool call or at `max_tool_calling_iterations`. Returns `Rollout(completion, completion_ids, turns, tool_call_count, tool_failure_count)` with `reward` left `None`. |
| `generate_one_turn` | `async def generate_one_turn(self, prompt_ids: list[int]) -> TurnRecord` | `T:1772-1846` | One POST to `/v1/completions` with the token-id prompt. Takes **no** per-call `max_tokens` or stop argument: it always uses `config.max_completion_length`, `temperature`, `top_p`, `top_k`, `min_p`, `repetition_penalty=1.0`, `n=1`, a random seed, and `model=self._request_model`, `cache_salt=f"v{model_version}"`. With `top_p<1` or `top_k>0` it uses `/inference/v1/generate` instead and fills `output_sampling_mask`. Retries up to 30 attempts. |
| `compute_advantages` | `def compute_advantages(self, group: RolloutGroup) -> np.ndarray` | `T:1901-1922` | `(r - mean) / (std + 1e-8)` over rollouts with a non-NaN reward; NaN-reward rollouts get 0. Must return **one value per rollout**, in the order of `group.rewards`. |

Notes:
- `generate_one` is called once per generation as an asyncio task
  (`T:1341`); `prompt` is `row["prompt"]` of the dataset row (`T:1293-1296`). Other dataset
  columns become `group.reward_kwargs` (`T:1320-1324`), not arguments to `generate_one`. The
  s3 example passes the problem id inside the prompt text for this reason.
- An exception raised inside `generate_one` kills the worker (`T:1370-1371`). The s3 example
  catches its own failures and returns a rollout with `turns=[]` and `reward=None`.
- `self._request_model` is the base model name, or `f"{lora_name}-v{model_version}"` under
  adapter sync (`T:1042-1049`). Sampling through `generate_one_turn` is what guarantees the
  current adapter version is used.
- A reward source is required: `reward_funcs`, an environment with `get_reward`, or a
  `loop_cls` that overrides `generate_one` (`T:1004-1012`). With an overriding loop,
  `reward_funcs=[]` is accepted.

## 3. Record data classes

### `TurnRecord` (`T:520-548`, frozen dataclass)

```python
prompt_ids: list[int]
output_ids: list[int]
output_log_probs: list[float] = field(default_factory=list)
output_mask: list[int] | None = None
output_sampling_mask: list[list[int]] | None = None
output_sampler_logprobs: list[dict[int, float]] | None = None
```

- **Per-token output mask: `output_mask`**, one value per token of `output_ids`, `1` = train,
  `0` = context only; `None` = train every output token (`T:532-534`).
- `prompt_ids` is the full prompt of that request, including all earlier turns.
- **No reward and no advantage field on a turn.**

### `Rollout` (`T:654-685`, frozen dataclass)

```python
completion: Messages
completion_ids: list[int]
turns: list[TurnRecord]
tool_call_count: int = 0
tool_failure_count: int = 0
reward: float | None = None
rollout_id: RolloutId = field(default_factory=lambda: uuid.uuid4().hex)
```

- **Reward lives here: `Rollout.reward`**, one float for the whole rollout. It is *added* to
  the reward-function and environment rewards (`T:672-674`, `T:1882`, `T:1928`).
- `completion` and `completion_ids` are only passed to reward functions and logging; training
  rows are built from `turns`.

### `RolloutGroup` (`T:688-739`)

Per-rollout lists for the `num_generations` rollouts of one prompt: `prompts`,
`reward_kwargs`, `completions`, `completions_ids`, `completions_sequences`
(`list[list[TrainingSequence]]`, the rows of each rollout), `tool_call_counts`,
`tool_failure_counts`, `model_version`, `group_id`, `row_index`, `env_rewards`,
`rollout_rewards`, `queued_at`, and `rewards: np.ndarray | None` (total reward per rollout,
NaN if unscored; set before `compute_advantages` runs, `T:1928-1931`).

### `TrainingSequence` (`T:551-560`), one training row before scoring

`input_ids`, `completion_mask` (1 = train), `old_log_probs`, `sampling_mask`,
`sampler_logprobs`, `rollout_id`. No agent or turn index.

### `RolloutSample` (`T:742-756`), one training row after scoring

```python
prompt, completion, input_ids, completion_mask, old_log_probs, sampling_mask,
sampler_ids, sampler_log_probs,
advantage: float
model_version: int
group_id: int
metrics: dict[str, float]
enqueued_at: float | None = None
```

- **Advantage lives here: `RolloutSample.advantage`, a single float per row.**
- It has no `rollout_id`; rows of the same rollout are only identifiable by order or content.

## 4. How a multi-turn rollout becomes training rows

`_chain_to_sequences(rollout)` (`T:635-651`), called for every finished rollout at `T:1375`:

```python
builders = [_SampleBuilder(rollout.rollout_id)]
drifts = []
for turn in rollout.turns:
    held = builders[-1].tokens
    if turn.prompt_ids[: len(held)] != held:
        drifts.append(len(held) - _common_prefix_len(held, turn.prompt_ids))
        builders.append(_SampleBuilder(rollout.rollout_id))
    builders[-1].append_turn(turn)
return [b.to_training_sequence() for b in builders if b.has_trained_token()], drifts
```

- A turn whose `prompt_ids` starts with all tokens held so far **extends the current row**;
  any other turn **starts a new row**. A new row contains that turn's whole prompt as context.
- `_SampleBuilder.append_turn` (`T:587-595`): the part of `prompt_ids` beyond the held tokens
  is appended with mask 0; `output_ids` are appended with `output_mask` (or 1) and
  `output_log_probs`.
- Rows with no trained token are discarded (`has_trained_token`, `T:621-622`, `T:651`).
- Trainable tokens need one sampled log-prob each, else `ValueError` (`T:609-612`).
- Forking costs forward tokens only; rows of a group that share a prefix are forwarded once
  by tree packing (`TreeRow`, `T:110-331`).

## 5. Can an advantage be set per row or per turn? (pinned version)

**Not through a public hook.** The code that decides it is `_score_group` (`T:1924-2022`):

```python
advantages = self.compute_advantages(group)            # T:1931, one value per rollout
...
# Option 3 advantage: one advantage per conversation, stamped on every training row it produced.
# Under TRL's global token-mean loss a fork is invisible to the loss (see slime_research.md B.5),
# so we do not split the reward or the advantage across a conversation's rows.
samples = []
for prompt, completion, sequences, advantage, reward in zip(
    group.prompts, group.completions, group.completions_sequences, advantages, rewards, strict=True
):                                                     # T:1976-1982
    ...
    for seq in sequences:                              # T:1992
        ...
        samples.append(RolloutSample(..., advantage=float(advantage), ...))   # T:2006-2021
```

The docs state the same: "Every sample of a rollout gets the rollout's advantage" (`D:978`).

What the rest of the pipeline does with it:
- The dataset yields `"advantage": sample.advantage` per row (`T:2461-2471`).
- `TreeRow.pack` expands it per trained token of that row:
  `advantages.append(np.full(len(trained), sample["advantage"]))` (`T:302`).
- `compute_loss` reads a per-token tensor `inputs["advantages"][selected]` (`T:3599`).

Consequences:

| Granularity | Possible in v1.19.0? | How |
|---|---|---|
| Per rollout (team episode) | Yes, public | `compute_advantages` |
| Per row (one agent, if each agent is one row) | Only by overriding the **private** `_score_group` in the loop subclass | Call `super()._score_group(group)`, then overwrite `sample.advantage` on the returned `RolloutSample`s. Rows come back in rollout order, then row order within the rollout (`T:1980-2021`), but rows without a trained token were already removed, and `RolloutSample` has no agent id, so the mapping must be rebuilt from order or from `input_ids`. Not found: any supported way to tag a row. |
| Per turn within a row, or per token | No | The advantage is a scalar per row (`np.full`, `T:302`). It would need each credited turn to be its own row (make the next turn's `prompt_ids` not extend the held tokens, which duplicates context, mostly recovered by tree packing), or an override of `TreeRow.pack` and the collator. Not found: a per-token advantage field. |
| Rescaling in the trainer | Yes, public | Override `compute_loss` and modify `inputs["advantages"]`, as the s3 example does (section 6). Only `segment_id` (row index inside the micro-batch) is available there, not agent identity. |

Also in `_score_group`:
- `zero_std = bool(np.all(scored == scored[:1]))`; if true the method returns `[]` and the
  group is dropped (`T:1960-1969`). The test is on **rewards**, not on advantages.
- A custom `_score_group` would have to handle this itself if groups with equal team reward
  but unequal per-agent credit are to be kept.

## 6. How the s3 example gives one team episode several rows

`examples/async_grpo_s3_aggregation/async_grpo_s3_aggregation.py` (275 lines) and
`harness/team.py` (468 lines).

- One TRL rollout = one whole team episode. `TeamRolloutLoop.generate_one` (lines 137-182)
  awaits `run_team(self, self._chat, problem, seed, n, settings)` and builds turns from each
  agent's token stream (lines 151-165):

  ```python
  for st in ep.agents:
      i = 0
      for sampled, run in itertools.groupby(st.mask):
          k = len(list(run))
          if sampled:
              turns.append(TurnRecord(prompt_ids=st.tokens[:i], output_ids=st.tokens[i : i + k],
                                      output_log_probs=st.logprobs[i : i + k]))
          i += k
  ```

  Each agent keeps one append-only token list (`AgentState.tokens`, `mask`, `logprobs`,
  `team.py` 278-289), so consecutive turns of the same agent extend the row, and the first
  turn of the next agent has a different prompt and starts a new row. Module docstring,
  lines 21-22: "Each agent's turns chain into one training row, so a team gives N rows, all
  with the team's advantage."
- Agents sample through the loop: `TeamRolloutLoop.generate` (lines 125-135) calls
  `self.generate_one_turn(prompt_ids)` and truncates to the requested `max_tokens`.
- The reward is set on the rollout: `Rollout(..., reward=ep.reward)` (lines 177-182);
  `reward_funcs=[]` (line 269).
- `compute_advantages` (lines 184-191) calls the default and divides each team's advantage by
  its trained-token count. `TeamTrainer.compute_loss` (lines 209-212) rescales
  `inputs["advantages"]` so the loss is a mean over teams rather than over tokens;
  `get_batch_samples` (lines 202-207) counts the update's rows.
- `setup` (lines 104-120) builds the harness settings and replaces `self.session` with a
  larger HTTP pool; `close` (lines 122-123) closes it.
- The example is **full fine-tuning, not LoRA**, with `score_centering=False`, `epsilon=1.0`,
  `epsilon_high=1e9`, IS clip `0.2 / 5.0`, `num_generations=8`, `max_staleness=4`,
  `lr=5e-7` (lines 235-268). Its README reports "50 updates of about 150 teams on 2 H100s
  took about 4.8 hours" (README line 115).
- All agents of a team get the **same** advantage in this example. Per-agent credit is not
  demonstrated anywhere in the repository (not found).

## 7. LoRA weight sync to vLLM

Decision is automatic at trainer init: `select_adapter_sync(server_info, model, args)`
(`T:2879-2948`). Adapter-only sync is used when the model is a PEFT LoRA model **and** the
server reports a `lora_config`.

Server flags from `examples/async_grpo_math/async_grpo_lora_math.py` lines 33-40 and
`D:447-463`:

```bash
CUDA_VISIBLE_DEVICES=0 \
VLLM_SERVER_DEV_MODE=1 VLLM_ALLOW_RUNTIME_LORA_UPDATING=1 \
vllm serve <model> --gpu-memory-utilization 0.9 \
    --dtype bfloat16 --max-model-len 2048 \
    --logprobs-mode processed_logprobs \
    --weight-transfer-config '{"backend":"nccl"}' \
    --enable-lora --max-lora-rank 32 --max-loras 6
```

- `--enable-lora`: without it the trainer warns and falls back to merging the adapter and
  sending full weights over NCCL (`T:2902-2911`).
- `VLLM_ALLOW_RUNTIME_LORA_UPDATING=1`: exposes `/v1/load_lora_adapter`; a 404 there raises
  (`trl/generation/async_vllm_client.py:103-126`).
- `--max-lora-rank` must be >= the adapter rank and one of 1, 8, 16, 32, 64, 128, 256, 320,
  512 (`T:2733`, `T:2928-2935`); otherwise init raises.
- `--max-loras` must be >= `max_staleness + 2` (`T:2940-2947`); default `max_staleness=4`
  gives 6.
- `--data-parallel-size > 1` forces the merged fallback (`T:2915-2920`).
- Do not add `--api-server-count` with runtime LoRA updating: vLLM will not start (`D:461`).
- Keep `--weight-transfer-config` anyway; merged sync is the fallback (`D:459`).
- The adapter must be plain LoRA: single active adapter, no `modules_to_save`, no DoRA,
  `bias="none"`, no `target_parameters`, no `lm_head` / `embed_tokens` targets
  (`validate_lora_for_vllm_sync`, `T:2766-2827`); otherwise it silently falls back to merged
  sync with a warning.

What a sync does (`_sync_weight_lora`, `T:3956-4012`):
1. `version = model_version + 1`; pause the server (`/pause?mode=keep&clear_cache=false`).
2. `save_lora_adapter` writes the adapter to
   `<abs output_dir>/.vllm_lora/trl-policy-v{version}` with an atomic rename
   (`T:2830-2876`, directory set at `T:3436-3439`).
3. POST `/v1/load_lora_adapter` with `{"lora_name": "trl-policy-v{version}", "lora_path": dir,
   "load_inplace": False}`, resume, unload `v{version - (max_staleness + 1)}`, delete the
   directory of the version before that.
4. Set `self.model_version = version` and push it to the rollout worker, whose requests then
   name `trl-policy-v{version}` as the model (`T:1042-1049`).

When: once at train begin, before the rollout worker starts (`_TrainBeginCallback`,
`T:2263-2280`), so the first rollouts already request `trl-policy-v1`; then every
`weight_sync_steps` optimizer steps (default 1; `T:3520`, `C:378-381`).

Evidence a run can show for "the server generated with the updated adapter":
trainer log lines `Adapter-only vLLM sync enabled: ...` (`T:3530-3533`) and
`Weight sync: done. Total ...` (`T:3915`); the vLLM access log for
`/v1/load_lora_adapter`; `GET /v1/models` listing `trl-policy-vN`; metrics
`sample/staleness_*` and `perf/weight_sync_s`. The request's `model` field itself is not
logged by TRL (not found).

The server and trainer must see the same filesystem path for `<output_dir>/.vllm_lora/`
(`T:3437-3439`, `D:465`).

## 8. Checkpoints and reloading an adapter

- `<output_dir>/.vllm_lora/` is a serving cache: only recent versions are kept and old ones
  are deleted (`T:4001-4008`, warning at `D:467-468`). It is **not** the saved adapter.
- The LoRA example sets `save_strategy="no"` (line 68), so as written it **leaves no adapter
  behind**. A smoke test that must reload an adapter needs `save_strategy="steps"` (or an
  explicit save), which is a change to the example.
- At checkpoint time, `_save_checkpoint` (`T:4029-4042`) writes
  `checkpoint-<step>/rollout_state.json` containing `{"prompt_index", "model_version"}` and
  then calls the Transformers `Trainer._save_checkpoint`. What that writes for a PEFT model
  (expected: `adapter_config.json`, `adapter_model.safetensors`, optimizer and trainer state)
  is Transformers/PEFT behaviour and was **not verified here**.
- `_save` (`T:4014-4027`) only differs from the parent under FSDP with mixed precision.
- Resume: `trainer.train(resume_from_checkpoint=...)` restores the prompt position and the
  adapter version counter (`T:4044-4070`, `D:733-735`).
- Reloading a saved adapter for evaluation: **not found** in TRL for the LoRA case. The only
  evaluation recipe is in the s3 README (lines 100-108), which serves a *full* checkpoint
  directory with `vllm serve <checkpoint dir>`. For a LoRA checkpoint the expected routes are
  PEFT's `PeftModel.from_pretrained(base, checkpoint_dir)` or vLLM's
  `--enable-lora --lora-modules name=path`; both are outside TRL and unverified.
- The examples end with `trainer.end()`. No `def end(` exists anywhere under `trl/` at this
  tag (`grep -rn "def end(" trl/` is empty), so it must come from the Transformers `Trainer`
  base class; not verified.

## 9. Loss terms (`compute_loss`, `T:3591-3767`)

```python
log_ratio = log_probs - old_log_probs
coef_1 = torch.exp(log_ratio)
low, high = self.args.vllm_importance_sampling_clip_min, self.args.vllm_importance_sampling_clip_max
is_masked = (coef_1 < low) | (coef_1 > high)
if self.args.score_centering:
    ...
    per_token_loss = -advantages * (weight * log_probs - correction)
else:
    coef_2 = torch.clamp(coef_1, 1 - self.epsilon_low, 1 + self.epsilon_high)
    per_token_loss1 = coef_1 * advantages
    per_token_loss2 = coef_2 * advantages
    per_token_loss = -torch.min(per_token_loss1, per_token_loss2) * ~is_masked
loss = per_token_loss.sum()
loss = loss / tokens_per_rank          # global trained tokens of the micro-batch / world size
loss = loss / self.current_gradient_accumulation_steps
```

| Term | Config field | Default | Lines |
|---|---|---|---|
| Importance ratio vs the vLLM sampler's log-probs (covers staleness and numeric mismatch) | none | always on | `T:3632-3633` |
| Importance-sampling mask: tokens with ratio outside `[min, max]` are dropped from the loss | `vllm_importance_sampling_clip_min`, `..._max` | `0.5`, `5.0` | `T:3634-3635`, `C:331-342` |
| PPO-style clip (only when `score_centering=False`) | `epsilon`, `epsilon_high` | `0.2`, `None` (= `epsilon`) | `T:3653-3656`, `T:3113-3114`, `C:313-323` |
| Score centering (replaces the clipped surrogate; needs top log-probs from the sampler) | `score_centering`, `num_sampler_logprobs` | `True`, `8` | `T:3636-3651`, `C:324-349` |
| KL penalty / `beta` / reference model | **not found** | n/a | n/a |
| Entropy bonus | **not found** (entropy is logged only, `T:3729`) | n/a | n/a |
| MoE router auxiliary loss | `router_aux_loss_coef` | `None` | `T:3668-3670` |

Normalisation: the sum over trained tokens divided by the micro-batch's trained-token count,
then by `gradient_accumulation_steps` (`T:3658-3665`, `D:130`). Long rows therefore weigh
more than short ones unless advantages are rescaled as in the s3 example.

Other defaults that matter (`C`): `learning_rate=1e-6` (the LoRA example uses `1e-4`),
`num_generations=8`, `max_completion_length=2048`, `temperature=1.0`, `top_p=1.0`, `top_k=0`,
`max_concurrent_rollouts=512`, `max_staleness=4`, `weight_sync_steps=1`,
`rollout_worker_timeout=300.0`, `token_budget=None` (falls back to the server's
`max_model_len`), `dtype="float32"`.

Samples more than `max_staleness` versions old are dropped when consumed (`T:2428-2433`).

## 10. Requirements and constraints stated by this release

- `requires-python >= 3.11`; `torch>=2.6.0`; `transformers>=4.56.2` in the package metadata,
  but the docs say **"The trainer needs `transformers>=5.2.0`"** (`D:66`).
- Extras: `vllm>=0.23.0,<0.35.0`, `peft>=0.18.0` (`pyproject.toml:74-92`).
- Training loads its attention kernel from the Hugging Face Hub through the `kernels`
  library (`kernels-community/flash-attn3` on non-Blackwell NVIDIA GPUs; `T:359-367`,
  `D:73`). The LoRA example depends on `trl[kernels]`. So the trainer needs Hub access at
  start-up, not only for model weights.
- No colocated generation: a separate `vllm serve` process on different GPUs is mandatory
  (`D:63`, warning at `D:273-274`).
- Not supported: `use_liger_kernel`, PEFT adapters on `lm_head`, images, DeepSpeed
  (`D:59-70`).
- A tentative resolution of `trl[vllm,peft,kernels]==1.19.0` for Python 3.12 is in
  `train/requirements.resolved.txt` (resolver output, not installed, not tested). It selects
  torch 2.14.0 built against CUDA 13 libraries, which constrains the NVIDIA driver version
  on the host; check the driver the AL2023 repository offers against that before installing.

## 11. Not verified

Everything run-time: that the resolved versions install and import together; that
`Qwen/Qwen3-0.6B` or `Qwen/Qwen3-4B-Instruct-2507` train under this trainer; memory use;
throughput; that adapter sync works on this host; what a checkpoint directory contains; how a
saved adapter reloads. The LoRA example as shipped targets `Qwen/Qwen3-8B` with GSM8K and
`trackio` reporting, so running it with `Qwen/Qwen3-0.6B` and with checkpoint saving requires
editing a copy.
