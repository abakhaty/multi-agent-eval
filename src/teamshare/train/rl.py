"""Single-GPU policy-gradient training for the team environment.

    python -m teamshare.train.rl --config train/configs/pilot_team.json

Two credit methods share one loss (policy.Policy.loss) and one optimizer. They differ
only in which decisions they train on and what advantage each decision gets.

  team            Every decision in an episode gets the episode's team reward minus the
                  mean reward of the episodes run on the same case.
  counterfactual  At a saved decision point, several alternative actions are sampled
                  from the current policy. Each is continued to the end by the current
                  policy, with all state restored from the snapshot. An alternative's
                  advantage is its mean reward minus the mean reward of the other
                  alternatives at that point. Only those alternatives are trained on.

Compute is counted in generated tokens and prompt tokens, lead calls included. A run
stops at whichever comes first: its token budget, its step limit, or its time limit.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import torch

from .annotate import SYSTEM as READER_SYSTEM
from .annotate import parse_note
from .baseline import full_evidence_prompt
from .cases import Case
from .env import Episode, parse_answer
from .io import build_split, paired_redistribution, save_cases
from .policies import note_rule_policy, oracle_policy
from .policy import Decision, Policy


@dataclass
class Config:
    model: str = "Qwen/Qwen3-4B-Instruct-2507"
    out: str = "runs/train/pilot"
    credit: str = "team"  # or "counterfactual"
    n_agents: int = 2
    seed: int = 0
    # data
    train_cases: int = 2000
    val_cases: int = 100
    test_cases: int = 200
    # optimisation
    lr: float = 2e-5
    steps: int = 200
    cases_per_step: int = 8
    group_size: int = 4  # team: episodes per case
    decision_points: int = 2  # counterfactual: credited decisions per case
    alternatives: int = 4  # counterfactual: actions sampled at each credited decision
    continuations: int = 1  # counterfactual: completed episodes per alternative
    micro_batch: int = 8
    grad_clip: float = 1.0
    temperature: float = 1.0
    max_new_tokens: int = 160
    lead_max_new_tokens: int = 300
    # adapter
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.0
    target_modules: object = "all-linear"
    # limits
    time_limit_s: float = 4 * 3600
    token_budget: int = 0  # generated + prompt tokens during training; 0 means no limit
    eval_every: int = 25
    save_every: int = 25
    gen_batch: int = 32
    max_prompt_tokens: int = 4096
    # Directory of case files whose reader notes were written offline by a stronger
    # frozen reader (train/prepare.py). Empty: the base model writes the notes.
    cases_dir: str = ""


# ---------- running episodes in batches ----------

def advance(policy: Policy, episodes: list[Episode], cfg: Config, sample: bool, adapter: bool = True,
            forced: dict[int, list[int]] | None = None, role: str = "investigator") -> list[list[Decision]]:
    """Play every unfinished episode to its end, one turn at a time across the batch.
    Returns each episode's decisions made here. `forced` maps an episode index to output
    ids to use for its next action in place of sampling."""
    made: list[list[Decision]] = [[] for _ in episodes]
    forced = dict(forced or {})
    while True:
        active = [i for i, e in enumerate(episodes) if not e.done]
        if not active:
            return made
        prompts = {i: policy.encode(episodes[i].observe()) for i in active}
        free = [i for i in active if i not in forced]
        outputs = dict(forced)
        if free:
            generated = policy.generate([prompts[i] for i in free], adapter, sample,
                                        cfg.max_new_tokens, cfg.temperature, role=role)
            outputs.update(zip(free, generated))
        forced = {}
        for i in active:
            episode = episodes[i]
            turn, agent = episode.turn, episode.current
            step = episode.act(policy.decode(outputs[i]))
            made[i].append(Decision(prompts[i], outputs[i], meta={
                "case": episode.case.case_id, "turn": turn, "agent": agent,
                "valid": step.valid, "action": step.action["action"]}))


def lead_rewards(policy: Policy, episodes: list[Episode], cfg: Config, role: str = "lead",
                 keep: list | None = None) -> list[float]:
    """The fixed lead (adapter off, greedy) reads each board; an independent check
    scores its answer. `keep`, if given, receives the lead's raw outputs."""
    prompts = [policy.encode(e.lead_prompt()) for e in episodes]
    outputs = policy.generate(prompts, adapter=False, sample=False,
                              max_new_tokens=cfg.lead_max_new_tokens, role=role)
    texts = [policy.decode(o) for o in outputs]
    if keep is not None:
        keep.extend(texts)
    return [e.score(t) for e, t in zip(episodes, texts)]


# ---------- credit ----------

def collect_team(policy: Policy, cases: list[Case], cfg: Config, rng: random.Random):
    """Team credit: several episodes per case; each decision gets its episode's reward
    minus the mean reward of that case's episodes."""
    episodes = [Episode(c, rng.randrange(1 << 30)) for c in cases for _ in range(cfg.group_size)]
    made = advance(policy, episodes, cfg, sample=True)
    rewards = lead_rewards(policy, episodes, cfg)
    decisions = []
    for g in range(len(cases)):
        block = range(g * cfg.group_size, (g + 1) * cfg.group_size)
        mean = sum(rewards[i] for i in block) / cfg.group_size
        for i in block:
            for d in made[i]:
                d.advantage = rewards[i] - mean
                decisions.append(d)
    stats = {"episodes": len(episodes), "reward": sum(rewards) / len(rewards),
             "branches": 0, "agent_turns": sum(len(m) for m in made), "lead_calls": len(episodes),
             **_action_stats([d for m in made for d in m])}
    return decisions, stats


def collect_counterfactual(policy: Policy, cases: list[Case], cfg: Config, rng: random.Random):
    """Counterfactual credit by replay from saved decision points.

    For each case: play one base episode, snapshotting the full state before every
    decision. Pick decision points at random. At each, sample `alternatives` actions
    from the current policy for the same restored state, and continue each to the end
    under the current policy. Nothing is deleted from a finished episode: every credited
    outcome was actually generated from the alternative onward."""
    # 1. Base episodes, with a snapshot before each decision.
    bases = [Episode(c, rng.randrange(1 << 30)) for c in cases]
    snapshots: list[list[Episode]] = [[] for _ in bases]
    base_made: list[list[Decision]] = [[] for _ in bases]
    while not all(e.done for e in bases):
        for i, e in enumerate(bases):
            if not e.done:
                snapshots[i].append(e.fork())
        step = advance_one(policy, bases, cfg)
        for i, d in step.items():
            base_made[i].append(d)
    base_rewards = lead_rewards(policy, bases, cfg)

    # 2. Branches: one per (case, decision point, alternative, continuation).
    branches, origin = [], []
    for i, snaps in enumerate(snapshots):
        for point in rng.sample(range(len(snaps)), min(cfg.decision_points, len(snaps))):
            for alt in range(cfg.alternatives):
                branches.append(snaps[point].fork())
                origin.append((i, point, alt))
    # Sample the alternative actions: one generation per branch from its restored state.
    first = advance_one(policy, branches, cfg)
    # Continuations share the alternative's action; each gets its own copy of the state after it.
    runs, run_origin = [], []
    for b, branch in enumerate(branches):
        for _ in range(cfg.continuations):
            runs.append(branch.fork() if cfg.continuations > 1 else branch)
            run_origin.append(b)
    continued = advance(policy, runs, cfg, sample=True)
    run_rewards = lead_rewards(policy, runs, cfg)

    value = [0.0] * len(branches)
    for b, r in zip(run_origin, run_rewards):
        value[b] += r / cfg.continuations

    # 3. Leave-one-out advantage among the alternatives at the same decision point.
    decisions = []
    groups: dict[tuple[int, int], list[int]] = {}
    for b, (i, point, _) in enumerate(origin):
        groups.setdefault((i, point), []).append(b)
    for members in groups.values():
        for b in members:
            others = [value[o] for o in members if o != b]
            d = first[b]
            d.advantage = value[b] - sum(others) / len(others)
            d.meta["value"] = value[b]
            decisions.append(d)
    played = [d for m in base_made for d in m] + list(first.values())
    stats = {"episodes": len(bases), "reward": sum(base_rewards) / len(base_rewards),
             "branches": len(runs), "branch_reward": sum(run_rewards) / len(run_rewards),
             "agent_turns": len(played) + sum(len(m) for m in continued),
             "lead_calls": len(bases) + len(runs), **_action_stats(played)}
    return decisions, stats


def advance_one(policy: Policy, episodes: list[Episode], cfg: Config) -> dict[int, Decision]:
    """One sampled turn for every unfinished episode. Returns index -> decision."""
    active = [i for i, e in enumerate(episodes) if not e.done]
    prompts = [policy.encode(episodes[i].observe()) for i in active]
    outputs = policy.generate(prompts, True, True, cfg.max_new_tokens, cfg.temperature, role="investigator")
    made = {}
    for i, prompt, output in zip(active, prompts, outputs):
        episode = episodes[i]
        turn, agent = episode.turn, episode.current
        step = episode.act(policy.decode(output))
        made[i] = Decision(prompt, output, meta={"case": episode.case.case_id, "turn": turn, "agent": agent,
                                                 "valid": step.valid, "action": step.action["action"]})
    return made


def _action_stats(decisions: list[Decision]) -> dict:
    mix = Counter(d.meta["action"] for d in decisions)
    return {"decisions": len(decisions),
            "valid_rate": sum(d.meta["valid"] for d in decisions) / max(1, len(decisions)),
            "action_mix": dict(mix)}


# ---------- one optimizer step ----------

def update(policy: Policy, optimizer, decisions: list[Decision], cfg: Config) -> dict:
    """One optimizer step on a batch of decisions. Decisions with zero advantage carry
    no gradient and are skipped."""
    used = [d for d in decisions if abs(d.advantage) > 1e-9]
    if not used:
        return {"trained_decisions": 0, "trained_tokens": 0, "optimizer_tokens": 0, "loss": 0.0, "grad_norm": 0.0}
    optimizer.zero_grad(set_to_none=True)
    total = 0.0
    used.sort(key=lambda d: len(d.prompt_ids) + len(d.output_ids))  # similar lengths together: less padding
    for start in range(0, len(used), cfg.micro_batch):
        batch = used[start : start + cfg.micro_batch]
        loss = policy.loss(batch) * (len(batch) / len(used))
        loss.backward()
        total += float(loss)
    grad_norm = float(torch.nn.utils.clip_grad_norm_(policy.trainable(), cfg.grad_clip))
    optimizer.step()
    return {"trained_decisions": len(used), "trained_tokens": sum(len(d.output_ids) for d in used),
            "optimizer_tokens": sum(len(d.prompt_ids) + len(d.output_ids) for d in used),
            "loss": total, "grad_norm": grad_norm}


# ---------- evaluation and preparation, all with explicit weights ----------

def annotate(policy: Policy, cases: list[Case]) -> tuple[list[Case], dict]:
    """Frozen reader notes for every item, written by the base model (adapter off)."""
    jobs, prompts = [], []
    for ci, case in enumerate(cases):
        causes = "\n".join(f"H{i + 1}: {t}" for i, t in enumerate(case.causes))
        for ai, held in enumerate(case.holdings):
            for ii, item in enumerate(held):
                user = f"{case.situation}\n\nCandidate causes (exactly one is true):\n{causes}\n\nEvidence:\n{item.text}"
                jobs.append((ci, ai, ii))
                prompts.append(policy.encode([{"role": "system", "content": READER_SYSTEM},
                                              {"role": "user", "content": user}]))
    outputs = policy.generate(prompts, adapter=False, sample=False, max_new_tokens=110, role="reader")
    grid = [[list(held) for held in case.holdings] for case in cases]
    malformed = match = 0
    for (ci, ai, ii), out in zip(jobs, outputs):
        item = grid[ci][ai][ii]
        note, ruled, ok = parse_note(policy.decode(out), len(cases[ci].causes))
        malformed += not ok
        match += set(ruled) == set(item.rules_out)
        grid[ci][ai][ii] = replace(item, note=note or item.text, note_rules_out=ruled,
                                   note_source="model:base")
    done = [replace(c, holdings=tuple(tuple(h) for h in grid[ci])) for ci, c in enumerate(cases)]
    return done, {"items": len(jobs), "malformed_notes": malformed,
                  "note_matches_simulator": match / max(1, len(jobs))}


def prepared_or_annotated(policy: Policy, cfg: Config, filename: str, fresh: list[Case]) -> tuple[list[Case], dict]:
    """Reader notes for `fresh` cases: from a prepared file if the run names a
    `cases_dir`, otherwise written by the base model. A prepared file must hold exactly
    the cases this run would generate, so a stale file cannot be used by accident."""
    if not cfg.cases_dir:
        return annotate(policy, fresh)
    from .io import load_cases
    path = Path(cfg.cases_dir) / filename
    if not path.is_absolute() and not path.exists():
        path = Path(__file__).resolve().parents[3] / path
    prepared = load_cases(path)[: len(fresh)]
    strip = lambda c: replace(c, holdings=tuple(tuple(replace(x, note="", note_rules_out=(), note_source="none")
                                                      for x in h) for h in c.holdings))
    if [strip(c) for c in prepared] != [strip(c) for c in fresh]:
        raise ValueError(f"{path} does not match the cases this configuration generates; "
                         "run train/prepare.py again with this code and config")
    items = [x for c in prepared for x in c.items()]
    sources = sorted({x.note_source for x in items})
    if any(not s.startswith("model:") for s in sources):
        raise ValueError(f"{path} has items without model-written notes: {sources}")
    return prepared, {"items": len(items), "malformed_notes": sum(x.note == x.text and not x.note_rules_out for x in items),
                      "note_matches_simulator": sum(set(x.note_rules_out) == set(x.rules_out) for x in items) / max(1, len(items)),
                      "note_source": sources, "prepared_file": str(path)}


def evaluate(policy: Policy, cases: list[Case], cfg: Config, adapter: bool, kind: str = "team",
             keep: list | None = None, label: str = "", guidance: str = "") -> dict:
    """Greedy evaluation of one condition on a list of cases. `adapter` says whose
    weights act as investigators; the lead is always the base model. `keep`, if given,
    receives one compact record per episode: every raw output, the board, the lead's
    answer and the reward. The environment is deterministic given those outputs, so each
    investigator's private view can be rebuilt by replaying them."""
    if kind == "full_evidence":
        prompts = [policy.encode(full_evidence_prompt(c)) for c in cases]
        outputs = policy.generate(prompts, adapter=False, sample=False,
                                  max_new_tokens=cfg.lead_max_new_tokens, role="eval")
        texts = [policy.decode(o) for o in outputs]
        scores = [Episode(c, 0).score(t) for c, t in zip(cases, texts)]
        if keep is not None:
            keep.extend({"condition": label or kind, "case_id": c.case_id, "variant": c.variant,
                         "open": c.open, "lead_output": t, "reward": r}
                        for c, t, r in zip(cases, texts, scores))
        return {"n": len(cases), "accuracy": sum(scores) / len(scores),
                "lead_unparsed_rate": sum(parse_answer(t) is None for t in texts) / len(texts)}
    episodes = [Episode(c, 0, guidance=guidance) for c in cases]
    if kind == "team":
        made = advance(policy, episodes, cfg, sample=False, adapter=adapter, role="eval")
        stats = _action_stats([d for m in made for d in m])
    else:
        scripted = {"note_rule": note_rule_policy, "oracle": oracle_policy,
                    "none": lambda messages, e: '{"action": "pass"}'}[kind]
        for e in episodes:
            while not e.done:
                e.act(scripted(e.observe(), e))
        stats = {}
    lead_texts: list[str] = []
    rewards = lead_rewards(policy, episodes, cfg, role="eval", keep=lead_texts)
    if keep is not None:
        for e, text, reward in zip(episodes, lead_texts, rewards):
            keep.append({
                "condition": label or kind, "case_id": e.case.case_id, "variant": e.case.variant,
                "open": e.case.open, "reward": reward, "lead_output": text,
                "reference_value": e.reference_value(),
                "steps": [{"agent": s.agent, "raw": s.raw, "action": s.action, "valid": s.valid,
                           "error": s.error} for s in e.steps],
                "board": e.board, "requests": e.requests,
            })
    closed = [r for r, e in zip(rewards, episodes) if not e.case.open]
    return {"n": len(cases), "accuracy": sum(rewards) / len(rewards),
            "lead_unparsed_rate": sum(parse_answer(t) is None for t in lead_texts) / len(lead_texts),
            "accuracy_closed_cases": sum(closed) / len(closed) if closed else None,
            "reference_value_of_posts": sum(e.reference_value() for e in episodes) / len(episodes),
            "posts_per_episode": sum(len(e.board) for e in episodes) / len(episodes), **stats}


def evaluate_pair(policy, familiar, redistributed, cfg, adapter, kind="team", keep=None, label="",
                  guidance: str = "") -> dict:
    return {"familiar": evaluate(policy, familiar, cfg, adapter, kind, keep, label, guidance),
            "redistributed": evaluate(policy, redistributed, cfg, adapter, kind, keep, label, guidance)}


# ---------- the run ----------

def train(cfg: Config, policy: Policy | None = None) -> dict:
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    started = time.time()
    rng = random.Random(cfg.seed)
    torch.manual_seed(cfg.seed)
    if policy is None:
        policy = Policy.load(cfg.model, lora=dict(r=cfg.lora_r, lora_alpha=cfg.lora_alpha,
                                                  lora_dropout=cfg.lora_dropout,
                                                  target_modules=cfg.target_modules),
                             gen_batch=cfg.gen_batch, max_prompt_tokens=cfg.max_prompt_tokens)
    log = (out / "log.jsonl").open("a")

    def emit(record: dict) -> None:
        record["elapsed_s"] = round(time.time() - started, 1)
        log.write(json.dumps(record) + "\n")
        log.flush()

    # Data: fresh cases per split, reader notes from the frozen base model, then the
    # redistributed twins of the validation and test cases.
    report: dict = {"config": asdict(cfg)}
    data = {}
    for split, count in (("train", cfg.train_cases), ("val", cfg.val_cases), ("test", cfg.test_cases)):
        cases, note_stats = prepared_or_annotated(policy, cfg, f"cases-{split}.jsonl",
                                                  build_split(split, count, cfg.n_agents, cfg.seed))
        data[split] = cases
        save_cases(cases, out / f"cases-{split}.jsonl")
        emit({"event": "annotated", "split": split, **note_stats})
        report[f"notes_{split}"] = note_stats
    twins = {s: paired_redistribution(data[s], cfg.seed) for s in ("val", "test")}

    # Baselines before any training, under the same settings used later.
    base = {"full_evidence": evaluate(policy, data["val"], cfg, False, "full_evidence")}
    for kind in ("none", "note_rule", "oracle"):
        base[kind] = evaluate_pair(policy, data["val"], twins["val"], cfg, False, kind)
    base["team_base_model"] = evaluate_pair(policy, data["val"], twins["val"], cfg, adapter=False)
    report["baselines_val"] = base
    emit({"event": "baselines", **base})
    report["setup_seconds"] = round(time.time() - started, 1)
    report["setup_tokens_by_role"] = {k: dict(v) for k, v in policy.usage.items()}
    policy.generated_tokens = policy.prompt_tokens = 0  # count training compute from here
    policy.usage = {}

    optimizer = torch.optim.AdamW(policy.trainable(), lr=cfg.lr, weight_decay=0.0)
    fingerprints = [policy.adapter_fingerprint()]
    collect = collect_team if cfg.credit == "team" else collect_counterfactual
    train_started = time.time()
    best = (-1.0, None)
    step = 0
    stop = "steps"
    totals = {"updates": 0, "episodes": 0, "branches": 0, "agent_turns": 0, "lead_calls": 0,
              "trained_decisions": 0, "trained_tokens": 0, "optimizer_tokens": 0,
              "rollout_s": 0.0, "optimizer_s": 0.0, "eval_s": 0.0}
    for step in range(1, cfg.steps + 1):
        t0 = time.time()
        cases = rng.sample(data["train"], cfg.cases_per_step)
        # Rollouts sample from the adapter as it stands after `policy_version` updates.
        policy_version = totals["updates"]
        decisions, stats = collect(policy, cases, cfg, rng)
        t1 = time.time()
        opt = update(policy, optimizer, decisions, cfg)
        totals["updates"] += int(opt["trained_decisions"] > 0)
        for key in ("episodes", "branches", "agent_turns", "lead_calls"):
            totals[key] += stats[key]
        for key in ("trained_decisions", "trained_tokens", "optimizer_tokens"):
            totals[key] += opt[key]
        totals["rollout_s"] += t1 - t0
        totals["optimizer_s"] += time.time() - t1
        emit({"event": "step", "step": step, "policy_version": policy_version, **stats, **opt,
              "rollout_s": round(t1 - t0, 2), "optimizer_s": round(time.time() - t1, 2),
              "generated_tokens": policy.generated_tokens, "prompt_tokens": policy.prompt_tokens,
              "gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else 0})
        if step % cfg.eval_every == 0 or step == cfg.steps:
            t2 = time.time()
            val = evaluate_pair(policy, data["val"], twins["val"], cfg, adapter=True)
            totals["eval_s"] += time.time() - t2
            emit({"event": "eval", "step": step, "policy_version": totals["updates"],
                  "adapter_fingerprint": policy.adapter_fingerprint(), **val})
            score = (val["familiar"]["accuracy"] + val["redistributed"]["accuracy"]) / 2
            if score > best[0]:
                best = (score, step)
                fp = policy.save(out / "adapter-best")
                (out / "adapter-best" / "provenance.json").write_text(json.dumps(
                    {"step": step, "fingerprint": fp, "val": val, "config": asdict(cfg)}, indent=2))
        if step % cfg.save_every == 0:
            fingerprints.append(policy.save(out / "adapter-last"))
        if time.time() - started > cfg.time_limit_s:
            stop = "time limit"
            break
        if cfg.token_budget and policy.generated_tokens + policy.prompt_tokens > cfg.token_budget:
            stop = "token budget"
            break
    fingerprints.append(policy.save(out / "adapter-last"))
    report.update({
        "stopped_by": stop, "steps_done": step, "train_seconds": round(time.time() - train_started, 1),
        "train_generated_tokens": policy.generated_tokens, "train_prompt_tokens": policy.prompt_tokens,
        "adapter_fingerprint_initial": fingerprints[0], "adapter_fingerprint_final": fingerprints[-1],
        "adapter_changed": fingerprints[0] != fingerprints[-1],
        "best_val": {"score": best[0], "step": best[1]},
        "trainable_parameters": sum(p.numel() for p in policy.trainable()),
        "trainable_components": dict(Counter(
            name.split(".")[-3] + "." + name.split(".")[-2]
            for name, p in policy.model.named_parameters() if p.requires_grad)),
        "base_parameters_frozen": sum(p.numel() for p in policy.model.parameters() if not p.requires_grad),
        # Compute, reported separately so methods can be compared at equal compute and
        # not merely at equal episode counts.
        "compute": {**{k: (round(v, 1) if isinstance(v, float) else v) for k, v in totals.items()},
                    "tokens_by_role": policy.usage},
        "total_seconds": round(time.time() - started, 1),
    })
    (out / "report.json").write_text(json.dumps(report, indent=2))
    emit({"event": "done", "stopped_by": stop})
    log.close()
    return report


def evaluate_run(run_dir, which: str = "adapter-best", policy_factory=None, adapter_only: bool = False) -> dict:
    """Held-out test evaluation in a NEW process state: load the base model and the saved
    adapter from disk, confirm the adapter is the one the run saved, then score the
    trained adapter and the untrained base model under identical settings.

    `adapter_only` scores just the trained adapter (used for a second checkpoint of a
    run whose base-model and reference conditions are already on file) and writes
    eval-test-<which>-only.json."""
    from .io import load_cases

    run = Path(run_dir)
    cfg = Config(**json.loads((run / "config.json").read_text()))
    adapter_dir = run / which
    if policy_factory is None:
        policy = Policy.load(cfg.model, adapter_path=str(adapter_dir), gen_batch=cfg.gen_batch,
                             max_prompt_tokens=cfg.max_prompt_tokens)
    else:
        policy = policy_factory(str(adapter_dir))
    saved = json.loads((adapter_dir / "provenance.json").read_text()) if (adapter_dir / "provenance.json").exists() else {}
    if not saved and which == "adapter-last" and (run / "report.json").exists():
        # The final checkpoint has no provenance file of its own; the run report records
        # its fingerprint. (Sitting 4's final-checkpoint files predate this and show
        # fingerprint_matches false although the fingerprints agree with the report.)
        final = json.loads((run / "report.json").read_text())
        saved = {"fingerprint": final.get("adapter_fingerprint_final"), "step": final.get("steps_done")}
    fingerprint = policy.adapter_fingerprint()
    test = load_cases(run / "cases-test.jsonl")
    twins = paired_redistribution(test, cfg.seed)
    kept: list[dict] = []
    result = {
        "run": str(run), "adapter": which, "adapter_fingerprint_loaded": fingerprint,
        "adapter_fingerprint_saved": saved.get("fingerprint"),
        "fingerprint_matches": saved.get("fingerprint") in (None, fingerprint) and saved.get("fingerprint") is not None,
        "selected_at_step": saved.get("step"),
        "test_cases": len(test),
        "team_trained_adapter": evaluate_pair(policy, test, twins, cfg, True, "team", kept, "team_trained_adapter"),
    }
    if not adapter_only:
        result.update({
            "full_evidence_base": evaluate(policy, test, cfg, False, "full_evidence", kept, "full_evidence_base"),
            "team_base_model": evaluate_pair(policy, test, twins, cfg, False, "team", kept, "team_base_model"),
            "note_rule": evaluate_pair(policy, test, twins, cfg, False, "note_rule", kept, "note_rule"),
            "oracle_reference": evaluate_pair(policy, test, twins, cfg, False, "oracle", kept, "oracle_reference"),
            "none": evaluate_pair(policy, test, twins, cfg, False, "none", kept, "none"),
        })
    which = f"{which}-only" if adapter_only else which
    (run / f"eval-test-{which}.json").write_text(json.dumps(result, indent=2))
    with (run / f"episodes-test-{which}.jsonl").open("w") as handle:
        for row in kept:
            handle.write(json.dumps(row) + "\n")
    return result


def evaluate_prompted(run_dir, which: str = "adapter-best", policy_factory=None) -> dict:
    """FOLLOW-UP EVALUATION, added 2026-11-30; not part of the pilot as first configured.
    The first study's diagnostic found that a few sentences of instruction removed most
    of the gap between the model's sharing and a rule. So a trained adapter is compared
    here with the untrained model given that kind of instruction (env.GUIDANCE), on the
    run's own held-out test cases and their redistributed twins. The same cases under
    the neutral prompt are in eval-test-<adapter>.json; evaluation is greedy, so the two
    files are comparable. The guidance was fixed before any GPU run and is never used in
    training."""
    from .env import GUIDANCE
    from .io import load_cases

    run = Path(run_dir)
    cfg = Config(**json.loads((run / "config.json").read_text()))
    adapter_dir = run / which
    policy = (policy_factory(str(adapter_dir)) if policy_factory else
              Policy.load(cfg.model, adapter_path=str(adapter_dir), gen_batch=cfg.gen_batch,
                          max_prompt_tokens=cfg.max_prompt_tokens))
    test = load_cases(run / "cases-test.jsonl")
    twins = paired_redistribution(test, cfg.seed)
    kept: list[dict] = []
    result = {
        "run": str(run), "adapter": which, "label": "follow-up evaluation, added 2026-11-30",
        "adapter_fingerprint_loaded": policy.adapter_fingerprint(), "test_cases": len(test),
        "guidance": GUIDANCE,
        "team_base_model_with_guidance": evaluate_pair(
            policy, test, twins, cfg, False, "team", kept, "team_base_model_with_guidance", GUIDANCE),
        "team_trained_adapter_with_guidance": evaluate_pair(
            policy, test, twins, cfg, True, "team", kept, "team_trained_adapter_with_guidance", GUIDANCE),
    }
    (run / f"eval-prompted-{which}.json").write_text(json.dumps(result, indent=2))
    with (run / f"episodes-prompted-{which}.jsonl").open("w") as handle:
        for row in kept:
            handle.write(json.dumps(row) + "\n")
    return result


def evaluate_structural(run_dir, which: str = "adapter-best", per_suite: int = 60, team4: int = 30,
                        seed: int = 2026, policy_factory=None, adapter_only: bool = False) -> dict:
    """FOLLOW-UP EVALUATION, added 2026-11-30 after review; not part of the pilot as
    first configured. Scores a saved adapter and the untrained base model on suites that
    separate three things the pilot's own test set mixes or omits:

      familiar           the training structures, fresh cases, training cause types
      familiar-new-types the training structures with held-out cause types
      triple, no-pair, conflict, dual   structures never seen in training (structures.py),
                         with training cause types, so a failure is about structure
      four-investigators the training generator at twice the team size

    Every suite is also run on redistributed evidence. Cases use a seed disjoint from
    training, validation and test. Reader notes come from the frozen base model."""
    from .structures import STRUCTURES, build_structural

    run = Path(run_dir)
    cfg = Config(**json.loads((run / "config.json").read_text()))
    adapter_dir = run / which
    policy = (policy_factory(str(adapter_dir)) if policy_factory else
              Policy.load(cfg.model, adapter_path=str(adapter_dir), gen_batch=cfg.gen_batch,
                          max_prompt_tokens=cfg.max_prompt_tokens))
    suites: dict[str, list[Case]] = {
        "familiar": build_split("train", per_suite, 2, seed),
        "familiar-new-types": build_split("test", per_suite, 2, seed),
        **{name: build_structural(name, per_suite, seed) for name in STRUCTURES},
        "four-investigators": build_split("train", team4, 4, seed),
    }
    label = f"{which}-only" if adapter_only else which
    out_json, out_rows = run / f"eval-structural-{label}.json", run / f"episodes-structural-{label}.jsonl"
    fingerprint = policy.adapter_fingerprint()
    result: dict = {"run": str(run), "adapter": which, "seed": seed, "adapter_fingerprint_loaded": fingerprint,
                    "label": "follow-up evaluation, added 2026-11-30", "suites": {},
                    "per_suite": per_suite, "team4": team4, "adapter_only": adapter_only, "complete": False}
    # Results are written after every suite, and a rerun continues from the suites
    # already on file (same adapter, same sizes). Sitting 3 lost a 37-minute pass that
    # saved nothing until the end.
    if out_json.exists():
        earlier = json.loads(out_json.read_text())
        same = all(earlier.get(k) == result[k] for k in ("adapter_fingerprint_loaded", "seed", "per_suite", "team4", "adapter_only"))
        if same and not earlier.get("complete", True):
            result["suites"] = earlier["suites"]
    if not result["suites"]:
        out_rows.write_text("")
    for name, raw in suites.items():
        if name in result["suites"]:
            continue
        kept: list[dict] = []
        cases, notes = prepared_or_annotated(policy, cfg, f"cases-structural-{name}.jsonl", raw)
        twins = paired_redistribution(cases, seed)
        save_cases(cases, run / f"cases-structural-{name}.jsonl")
        suite = {
            "cases": len(cases), "notes": notes,
            "team_trained_adapter": evaluate_pair(policy, cases, twins, cfg, True, "team", kept, f"{name}/team_trained_adapter"),
        }
        if not adapter_only:  # a second run on the same suites need not repeat these
            suite.update({
                "full_evidence_base": evaluate(policy, cases, cfg, False, "full_evidence", kept, f"{name}/full_evidence_base"),
                "team_base_model": evaluate_pair(policy, cases, twins, cfg, False, "team", kept, f"{name}/team_base_model"),
                "note_rule": evaluate_pair(policy, cases, twins, cfg, False, "note_rule", kept, f"{name}/note_rule"),
                "oracle_reference": evaluate_pair(policy, cases, twins, cfg, False, "oracle", kept, f"{name}/oracle_reference"),
            })
        result["suites"][name] = suite
        with out_rows.open("a") as handle:
            for row in kept:
                handle.write(json.dumps(row) + "\n")
        result["complete"] = len(result["suites"]) == len(suites)
        out_json.write_text(json.dumps(result, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--evaluate-structural", help="follow-up: held-out structures on a finished run")
    parser.add_argument("--evaluate-prompted", help="follow-up: untrained model with plain-language guidance")
    parser.add_argument("--config", help="train from a config file")
    parser.add_argument("--evaluate", help="evaluate a finished run directory on its held-out test cases")
    parser.add_argument("--adapter", default="adapter-best")
    parser.add_argument("--adapter-only", action="store_true",
                        help="score only the trained adapter; base and reference conditions are on file")
    parser.add_argument("--per-suite", type=int, default=60)
    parser.add_argument("--team4", type=int, default=30)
    args = parser.parse_args()
    if args.evaluate_prompted:
        print(json.dumps(evaluate_prompted(args.evaluate_prompted, args.adapter), indent=2))
    elif args.evaluate_structural:
        print(json.dumps(evaluate_structural(args.evaluate_structural, args.adapter, args.per_suite, args.team4,
                                             adapter_only=args.adapter_only), indent=2))
    elif args.evaluate:
        print(json.dumps(evaluate_run(args.evaluate, args.adapter, adapter_only=args.adapter_only), indent=2))
    else:
        cfg = Config(**json.loads(Path(args.config).read_text()))
        print(json.dumps(train(cfg), indent=2))


if __name__ == "__main__":
    main()
