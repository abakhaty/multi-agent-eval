"""Training mechanics on a tiny random model. These tests establish that the loss is on
the right tokens, that gradients reach only the adapter, that a policy-gradient step
moves probability the right way, that an adapter saved to disk reloads exactly, and
that counterfactual branches start from a faithfully restored state. They say nothing
about whether a real model learns."""

import hashlib
import json
import random
from pathlib import Path

import pytest
import torch

from teamshare.train import rl
from teamshare.train.io import build_split
from teamshare.train.policy import Decision

from tiny import tiny_policy


def base_hash(policy):
    digest = hashlib.sha256()
    for name, p in sorted(policy.model.named_parameters()):
        if "lora_" not in name:
            digest.update(p.detach().numpy().tobytes())
    return digest.hexdigest()


def test_loss_is_taken_on_output_tokens_only():
    policy = tiny_policy()
    prompt = policy.encode([{"role": "user", "content": "what next?"}])
    d = Decision(prompt, policy.tokenizer.encode("ok") + [policy.eos], advantage=2.0)
    logp = policy.token_logprobs([d])[0]
    assert logp.shape == (3,)
    ids = torch.tensor([d.prompt_ids + d.output_ids])
    policy.model.eval()
    full = torch.log_softmax(policy.model(input_ids=ids).logits.float(), -1)[0]
    manual = torch.stack([full[len(prompt) - 1 + k, t] for k, t in enumerate(d.output_ids)])
    assert torch.allclose(logp, manual, atol=1e-5)
    assert float(policy.loss([d]).detach()) == pytest.approx(float(-2.0 * manual.mean().detach()), abs=1e-5)
    # Padding next to a shorter row must not change a row's loss.
    longer = Decision(prompt + prompt, d.output_ids, advantage=1.0)
    assert torch.allclose(policy.token_logprobs([d, longer])[0], logp, atol=1e-4)


def test_update_changes_the_adapter_and_nothing_else():
    policy = tiny_policy()
    optimizer = torch.optim.AdamW(policy.trainable(), lr=1e-2)
    before_adapter, before_base = policy.adapter_fingerprint(), base_hash(policy)
    prompt = policy.encode([{"role": "user", "content": "go"}])
    decisions = [Decision(prompt, policy.tokenizer.encode(t) + [policy.eos], advantage=a)
                 for t, a in (("yes", 1.0), ("no", -1.0), ("meh", 0.0))]
    out = rl.update(policy, optimizer, decisions, rl.Config(micro_batch=2))
    assert out["trained_decisions"] == 2 and out["trained_tokens"] == 4 + 3  # zero advantage is skipped
    assert out["grad_norm"] > 0
    assert policy.adapter_fingerprint() != before_adapter
    assert base_hash(policy) == before_base
    assert all("lora_" in n for n, p in policy.model.named_parameters() if p.requires_grad)
    none = rl.update(policy, optimizer, [decisions[2]], rl.Config())
    assert none["trained_decisions"] == 0 and none["grad_norm"] == 0.0


def test_policy_gradient_moves_probability_toward_rewarded_output():
    policy = tiny_policy()
    optimizer = torch.optim.AdamW(policy.trainable(), lr=2e-2)
    prompt = policy.encode([{"role": "user", "content": "pick a letter"}])
    target = policy.tokenizer.encode("A")[0]

    def p_target():
        with torch.no_grad():
            logits = policy.model(input_ids=torch.tensor([prompt])).logits[0, -1]
        return float(torch.softmax(logits, -1)[target])

    start = p_target()
    for _ in range(60):
        outs = policy.generate([prompt] * 16, adapter=True, sample=True, max_new_tokens=1)
        rewards = [float(o[:1] == [target]) for o in outs]
        mean = sum(rewards) / len(rewards)
        decisions = [Decision(prompt, o[:1] or [policy.eos], advantage=r - mean) for o, r in zip(outs, rewards)]
        # make sure the rewarded action is seen at least once, as a real run would over time
        decisions.append(Decision(prompt, [target], advantage=1.0 - mean))
        rl.update(policy, optimizer, decisions, rl.Config(micro_batch=32))
    assert p_target() > 2 * start  # 0.8% at the start for this seed


def test_adapter_saves_and_reloads_exactly_and_differs_from_base(tmp_path):
    policy = tiny_policy()
    optimizer = torch.optim.AdamW(policy.trainable(), lr=5e-2)
    prompt = policy.encode([{"role": "user", "content": "hello"}])
    d = Decision(prompt, policy.tokenizer.encode("abc"), advantage=1.0)
    for _ in range(5):
        rl.update(policy, optimizer, [d], rl.Config())
    fingerprint = policy.save(tmp_path / "adapter")
    trained = policy.token_logprobs([d])[0].detach()

    fresh = tiny_policy(adapter_path=str(tmp_path / "adapter"))  # new objects, weights from disk
    assert fresh.adapter_fingerprint() == fingerprint
    assert torch.allclose(fresh.token_logprobs([d])[0].detach(), trained, atol=1e-5)
    with fresh.model.disable_adapter():
        base = fresh.token_logprobs([d])[0].detach()
    assert not torch.allclose(base, trained, atol=1e-4)
    untouched = tiny_policy()
    assert torch.allclose(untouched.token_logprobs([d])[0].detach(), base, atol=1e-5)


def test_adapter_off_generation_matches_the_base_model():
    policy = tiny_policy()
    optimizer = torch.optim.AdamW(policy.trainable(), lr=5e-2)
    prompt = policy.encode([{"role": "user", "content": "hello there"}])
    for _ in range(5):
        rl.update(policy, optimizer, [Decision(prompt, policy.tokenizer.encode("zzzz"), advantage=1.0)], rl.Config())
    off = policy.generate([prompt], adapter=False, sample=False, max_new_tokens=8)
    assert off == tiny_policy().generate([prompt], adapter=False, sample=False, max_new_tokens=8)
    assert policy.generate([prompt], adapter=True, sample=False, max_new_tokens=8) != off


class ScriptedPolicy:
    """Stands in for a model: 'generates' by picking a canned action at random. Lets the
    counterfactual bookkeeping be checked with valid actions and nonzero rewards."""

    eos, generated_tokens, prompt_tokens = 1, 0, 0

    def __init__(self, seed=0):
        self.rng = random.Random(seed)
        self.actions = ['{"action": "pass"}'] + [f'{{"action": "inspect", "source": "S{i}"}}' for i in range(1, 5)]
        self.actions += [json.dumps({"action": "send", "source": f"S{i}", "finding": "see source", "rules_out": []})
                         for i in range(1, 5)]
        self.seen = []

    def encode(self, messages):
        self.seen.append(json.dumps(messages))
        return [len(self.seen) - 1]

    def generate(self, prompts, adapter, sample, max_new_tokens, temperature=1.0, role="investigator"):
        if not adapter:  # the lead: name a cause from the prompt
            return [[1000 + self.rng.randrange(6)] for _ in prompts]
        return [[self.rng.randrange(len(self.actions))] for _ in prompts]

    def decode(self, ids):
        return json.dumps({"cause": f"H{ids[0] - 999}", "confidence": 0.5}) if ids[0] >= 1000 else self.actions[ids[0]]


def annotated(n, agents=2):
    cases, _ = rl.annotate(tiny_policy(), build_split("train", n, agents, seed=4))
    return cases


def test_counterfactual_credit_bookkeeping_and_state_restoration():
    cases = annotated(3)
    cfg = rl.Config(decision_points=3, alternatives=4, continuations=2)
    policy = ScriptedPolicy(1)
    decisions, stats = rl.collect_counterfactual(policy, cases, cfg, random.Random(0))
    assert len(decisions) == 3 * 3 * 4 and stats["branches"] == 3 * 3 * 4 * 2
    groups = {}
    for d in decisions:
        groups.setdefault((d.meta["case"], d.meta["turn"]), []).append(d)
    assert len(groups) == 9 and all(len(g) == 4 for g in groups.values())
    for members in groups.values():
        # leave-one-out advantages within a decision point sum to zero
        assert sum(d.advantage for d in members) == pytest.approx(0.0, abs=1e-9)
        # every alternative was sampled from the same restored state: identical prompts
        histories = {policy.seen[d.prompt_ids[0]] for d in members}
        assert len(histories) == 1
        assert all(0.0 <= d.meta["value"] <= 1.0 for d in members)


def test_team_credit_gives_every_decision_its_episodes_centred_reward():
    cases = annotated(2)
    cfg = rl.Config(group_size=4)
    decisions, stats = rl.collect_team(ScriptedPolicy(2), cases, cfg, random.Random(0))
    assert stats["episodes"] == 8 and len(decisions) == 8 * 14
    for case in cases:
        mine = [d for d in decisions if d.meta["case"] == case.case_id]
        assert sum(d.advantage for d in mine) == pytest.approx(0.0, abs=1e-9)
        assert len({round(d.advantage, 6) for d in mine}) <= 4


@pytest.mark.parametrize("credit", ["team", "counterfactual"])
def test_training_run_end_to_end_then_evaluation_from_disk(tmp_path, credit):
    cfg = rl.Config(out=str(tmp_path / credit), credit=credit, train_cases=4, val_cases=3, test_cases=3,
                    steps=2, cases_per_step=2, group_size=2, decision_points=1, alternatives=2,
                    eval_every=1, save_every=1, max_new_tokens=5, lead_max_new_tokens=4, lr=1e-2)
    report = rl.train(cfg, policy=tiny_policy())
    out = Path(cfg.out)
    assert report["steps_done"] == 2 and report["stopped_by"] == "steps"
    assert set(report["baselines_val"]) == {"full_evidence", "none", "note_rule", "oracle", "team_base_model"}
    assert (out / "adapter-last" / "adapter_config.json").exists() and (out / "report.json").exists()
    events = [json.loads(line)["event"] for line in (out / "log.jsonl").read_text().splitlines()]
    assert events.count("step") == 2 and events.count("eval") == 2 and events[-1] == "done"
    assert report["train_generated_tokens"] > 0 and report["trainable_parameters"] > 0
    # Compute is reported in separate parts, and rollouts name the policy version they used.
    compute = report["compute"]
    assert compute["episodes"] > 0 and compute["agent_turns"] > 0 and compute["lead_calls"] > 0
    assert (compute["branches"] > 0) == (credit == "counterfactual")
    assert {"investigator", "lead", "eval"} <= set(compute["tokens_by_role"])
    assert "reader" in report["setup_tokens_by_role"] and report["base_parameters_frozen"] > 0
    assert all("lora_" in k for k in report["trainable_components"])
    steps = [json.loads(line) for line in (out / "log.jsonl").read_text().splitlines()]
    versions = [r["policy_version"] for r in steps if r["event"] == "step"]
    assert versions[0] == 0 and versions == sorted(versions) and versions[-1] <= compute["updates"]
    assert all(len(r["adapter_fingerprint"]) == 16 for r in steps if r["event"] == "eval")
    if (out / "adapter-best").exists():
        result = rl.evaluate_run(out, policy_factory=lambda path: tiny_policy(adapter_path=path))
        assert result["fingerprint_matches"] and result["test_cases"] == 3
        assert set(result["team_trained_adapter"]) == {"familiar", "redistributed"}
        rows = [json.loads(line) for line in (out / "episodes-test-adapter-best.jsonl").read_text().splitlines()]
        assert len(rows) == 3 + 5 * 2 * 3  # full evidence once; five conditions on two allocations
        team = [r for r in rows if r["condition"] == "team_trained_adapter"]
        assert len(team) == 6 and all(len(r["steps"]) == 14 and "raw" in r["steps"][0] for r in team)
        # A record is enough to rebuild the episode: replaying the raw outputs gives the same board.
        from teamshare.train.env import Episode
        from teamshare.train.io import load_cases, paired_redistribution
        cases = {c.case_id + c.variant: c for c in load_cases(out / "cases-test.jsonl")}
        cases.update({c.case_id + c.variant: c for c in paired_redistribution(list(cases.values()), cfg.seed)})
        for r in team:
            replay = Episode(cases[r["case_id"] + r["variant"]], 0)
            for step in r["steps"]:
                replay.observe(); replay.act(step["raw"])
            assert replay.board == r["board"]


def test_structural_follow_up_evaluation_runs_from_a_saved_adapter(tmp_path):
    cfg = rl.Config(out=str(tmp_path / "s"), train_cases=3, val_cases=2, test_cases=2, steps=1,
                    cases_per_step=1, group_size=2, eval_every=1, save_every=1, max_new_tokens=4,
                    lead_max_new_tokens=3, lr=1e-2)
    rl.train(cfg, policy=tiny_policy())
    out = Path(cfg.out)
    result = rl.evaluate_structural(out, per_suite=2, team4=1,
                                    policy_factory=lambda path: tiny_policy(adapter_path=path))
    assert set(result["suites"]) == {"familiar", "familiar-new-types", "triple", "no-pair",
                                     "conflict", "dual", "four-investigators"}
    for name, suite in result["suites"].items():
        assert set(suite["team_trained_adapter"]) == {"familiar", "redistributed"}
        assert suite["oracle_reference"]["familiar"]["reference_value_of_posts"] == 1.0
    assert (out / "episodes-structural-adapter-best.jsonl").exists()
    assert (out / "cases-structural-conflict.jsonl").exists()


def test_prompted_baseline_adds_guidance_only_where_asked(tmp_path):
    from teamshare.train.cases import generate_case, with_simulator_notes
    from teamshare.train.env import GUIDANCE, SYSTEM, Episode
    import random as _random

    case = with_simulator_notes(generate_case(_random.Random(1), "g"))
    plain = Episode(case, 0, allow_simulator_notes=True)
    guided = Episode(case, 0, allow_simulator_notes=True, guidance=GUIDANCE)
    assert all(GUIDANCE not in a.messages[0]["content"] for a in plain.agents)
    assert all(a.messages[0]["content"].endswith(GUIDANCE) for a in guided.agents)
    assert GUIDANCE not in SYSTEM and GUIDANCE not in guided.lead_prompt()[-1]["content"]

    cfg = rl.Config(out=str(tmp_path / "p"), train_cases=3, val_cases=2, test_cases=2, steps=1,
                    cases_per_step=1, group_size=2, eval_every=1, save_every=1, max_new_tokens=4,
                    lead_max_new_tokens=3, lr=1e-2)
    rl.train(cfg, policy=tiny_policy())
    out = Path(cfg.out)
    result = rl.evaluate_prompted(out, policy_factory=lambda path: tiny_policy(adapter_path=path))
    assert set(result["team_base_model_with_guidance"]) == {"familiar", "redistributed"}
    rows = [json.loads(line) for line in (out / "episodes-prompted-adapter-best.jsonl").read_text().splitlines()]
    assert {r["condition"] for r in rows} == {"team_base_model_with_guidance", "team_trained_adapter_with_guidance"}
    # the training log never saw the guidance
    assert GUIDANCE.strip()[:30] not in (out / "log.jsonl").read_text()


def test_two_runs_are_compared_on_the_cases_both_were_scored_on(tmp_path):
    from teamshare.train import report

    runs = []
    for name, credit in (("a", "counterfactual"), ("b", "team")):
        cfg = rl.Config(out=str(tmp_path / name), credit=credit, train_cases=3, val_cases=2, test_cases=3, steps=1,
                        cases_per_step=1, group_size=2, eval_every=1, save_every=1, max_new_tokens=4,
                        lead_max_new_tokens=3, lr=1e-2)
        rl.train(cfg, policy=tiny_policy())
        factory = lambda path: tiny_policy(adapter_path=path)
        rl.evaluate_run(cfg.out, policy_factory=factory)
        only = rl.evaluate_run(cfg.out, "adapter-last", policy_factory=factory, adapter_only=True)
        assert set(only) & {"team_base_model", "note_rule", "oracle_reference"} == set()
        assert only["fingerprint_matches"] is True and only["selected_at_step"] == 1
        assert (Path(cfg.out) / "eval-test-adapter-last-only.json").exists()
        structural = rl.evaluate_structural(cfg.out, per_suite=2, team4=1, policy_factory=factory,
                                            adapter_only=(name == "a"))
        assert ("team_base_model" in structural["suites"]["dual"]) == (name == "b")
        runs.append(cfg.out)
    result = report.between(*runs)
    assert result["test"]["test"]["n"] == 3 and result["test"]["test/familiar"]["n"] == 3
    assert result["structural"]["new structures, pooled"]["n"] == 8  # four structures, two cases each
    assert report.between(*runs, which="adapter-last")["test"]["test"]["n"] == 3
    assert -1.0 <= result["test"]["test"]["mean"] <= 1.0
    # the single-run comparison still works and ignores the single solver's rows
    assert "team_trained_adapter minus team_base_model" in report.compare(runs[1])["comparisons"]


def test_structural_evaluation_saves_each_suite_and_resumes(tmp_path, monkeypatch):
    cfg = rl.Config(out=str(tmp_path / "s"), train_cases=3, val_cases=2, test_cases=2, steps=1,
                    cases_per_step=1, group_size=2, eval_every=1, save_every=1, max_new_tokens=4,
                    lead_max_new_tokens=3, lr=1e-2)
    rl.train(cfg, policy=tiny_policy())
    out = Path(cfg.out)
    factory = lambda path: tiny_policy(adapter_path=path)
    real, calls = rl.evaluate_pair, []

    def stops_in_the_third_suite(policy, cases, twins, cfg_, adapter, kind="team", keep=None, label="", guidance=""):
        calls.append(label)
        if label.startswith("triple/"):
            raise KeyboardInterrupt  # the process is cut off part way
        return real(policy, cases, twins, cfg_, adapter, kind, keep, label, guidance)

    monkeypatch.setattr(rl, "evaluate_pair", stops_in_the_third_suite)
    with pytest.raises(KeyboardInterrupt):
        rl.evaluate_structural(out, per_suite=2, team4=1, policy_factory=factory, adapter_only=True)
    partial = json.loads((out / "eval-structural-adapter-best-only.json").read_text())
    assert list(partial["suites"]) == ["familiar", "familiar-new-types"] and partial["complete"] is False
    rows_before = (out / "episodes-structural-adapter-best-only.jsonl").read_text().splitlines()
    assert len(rows_before) == 8  # two suites, two cases, two allocations

    monkeypatch.setattr(rl, "evaluate_pair", real)
    calls.clear()
    result = rl.evaluate_structural(out, per_suite=2, team4=1, policy_factory=factory, adapter_only=True)
    assert result["complete"] is True and len(result["suites"]) == 7
    assert result["suites"]["familiar"] == partial["suites"]["familiar"]  # kept, not recomputed
    rows = [json.loads(line) for line in (out / "episodes-structural-adapter-best-only.jsonl").read_text().splitlines()]
    assert len(rows) == 6 * 4 + 2 and len({(r["condition"], r["variant"], r["case_id"]) for r in rows}) == len(rows)


def test_time_limit_stops_the_run(tmp_path):
    cfg = rl.Config(out=str(tmp_path / "t"), train_cases=3, val_cases=2, test_cases=2, steps=50,
                    cases_per_step=1, group_size=2, eval_every=100, save_every=100, max_new_tokens=3,
                    lead_max_new_tokens=3, time_limit_s=0.0)
    report = rl.train(cfg, policy=tiny_policy())
    assert report["stopped_by"] == "time limit" and report["steps_done"] == 1
    assert (Path(cfg.out) / "adapter-last" / "adapter_config.json").exists()
