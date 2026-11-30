"""Training environment: generation, redistribution, turn mechanics, snapshots.
No model is called. Scripted policies stand in for investigators and the lead."""

import json
import random

import pytest

from teamshare.train import bank
from teamshare.train.cases import (
    HUNCH, PAIR, best_under_limits, generate_case, ideal_value, oracle_set, redistribute, solvable,
    with_simulator_notes,
)
from teamshare.train.env import Episode, run_episode
from teamshare.train.policies import note_rule_policy, oracle_policy, random_policy, reference_lead


def case(seed=0, n=2, split="train", **kw):
    return with_simulator_notes(generate_case(random.Random(seed), f"c{seed}", n_agents=n, split=split, **kw))


@pytest.mark.parametrize("n", [2, 4])
def test_generated_cases_are_solvable_and_well_formed(n):
    opened = 0
    for seed in range(40):
        c = case(seed, n)
        assert c.n_agents == n and all(len(h) == 4 for h in c.holdings)
        assert solvable(c)
        value, _ = best_under_limits(c)
        assert value >= (0.5 if c.open else 1.0)
        halves = [sum(x.kind == PAIR for x in h) for h in c.holdings]
        assert sum(halves) == 2 and max(halves) == 1
        assert all(sum(x.kind == HUNCH for x in h) == 1 for h in c.holdings)
        assert len({x.eid for x in c.items()}) == len(c.items())
        opened += c.open
    assert 3 <= opened <= 25


def test_splits_keep_held_out_cause_types_out_of_training():
    for seed in range(60):
        assert not set(case(seed).cause_types) & set(bank.HELD_OUT)
        assert len(set(case(seed, split="test").cause_types) & set(bank.HELD_OUT)) == 2


def test_suggestion_wording_does_not_depend_on_truth():
    """A suggestion for a cause type is the same text whether or not that cause is true."""
    texts = {}
    for seed in range(300):
        c = case(seed)
        for item in c.items():
            if item.kind == HUNCH:
                kind = c.cause_types[item.suggests]
                texts.setdefault(kind, set()).add(item.text)
    assert all(len(v) == 1 for v in texts.values())
    right = [item.suggests == c.truth for seed in range(300) for c in [case(seed)] for item in c.items() if item.kind == HUNCH]
    assert 0.6 < sum(right) / len(right) < 0.8  # set reliability is 0.7


def test_identifiers_do_not_reveal_kind():
    first_is_pair = [next(x for x in case(seed).items() if x.eid == "E1").kind == PAIR for seed in range(300)]
    assert 0.1 < sum(first_is_pair) / 300 < 0.45  # 2 of 8 items are pair halves


@pytest.mark.parametrize("n", [2, 4])
def test_redistribution_keeps_evidence_answer_and_solvability(n):
    for seed in range(25):
        c = case(seed, n)
        r = redistribute(c, random.Random(seed))
        assert r.variant == "redistributed" and r.truth == c.truth and r.causes == c.causes
        assert sorted(x.eid for x in r.items()) == sorted(x.eid for x in c.items())
        by_id = {x.eid: x for x in c.items()}
        assert all(by_id[x.eid] == x for x in r.items())  # text and frozen notes travel with the item
        assert [{x.eid for x in h} for h in r.holdings] != [{x.eid for x in h} for h in c.holdings]
        assert solvable(r) and best_under_limits(r)[0] == pytest.approx(best_under_limits(c)[0])


@pytest.mark.parametrize("n", [2, 4])
def test_oracle_reference_solves_closed_cases(n):
    for seed in range(15):
        c = case(seed, n, open_fraction=0.0)
        episode, reward = run_episode(c, oracle_policy, reference_lead(seed), seed, allow_simulator_notes=True)
        assert reward == 1.0 and episode.reference_value() == 1.0
        assert all(step.valid for step in episode.steps)
        assert len(episode.steps) == c.limits.rounds * n


def test_oracle_uses_decisive_evidence_and_a_suggestion_only_when_it_must():
    open_values = []
    for seed in range(80):
        c = case(seed, 2)
        by_id = {x.eid: x for x in c.items()}
        posted = [by_id[e] for e in oracle_set(c)]
        if not c.open:
            assert all(x.kind != HUNCH for x in posted) and ideal_value(c, posted) == 1.0
        else:
            hunches = [x for x in posted if x.kind == HUNCH]
            assert len(hunches) <= 1 and all(x.suggests == c.truth for x in hunches)
            open_values.append(ideal_value(c, posted))
    # In an open case eliminations leave two causes; a right suggestion settles it.
    assert open_values and set(open_values) <= {0.5, 1.0} and 1.0 in open_values


def test_fair_rule_trails_the_oracle_because_it_cannot_complete_pairs():
    scores = {"oracle": [], "rule": [], "random": []}
    for seed in range(60):
        c = case(seed, 2, open_fraction=0.0)
        for name, policy in (("oracle", oracle_policy), ("rule", note_rule_policy), ("random", random_policy(seed))):
            episode, _ = run_episode(c, policy, reference_lead(seed), seed, allow_simulator_notes=True)
            scores[name].append(episode.reference_value())
    mean = {k: sum(v) / len(v) for k, v in scores.items()}
    assert mean["oracle"] == 1.0
    assert mean["rule"] == pytest.approx(0.5)  # everything ruled out except the pair's cause
    assert mean["random"] < mean["rule"]


def test_actor_prompts_carry_no_simulator_metadata():
    c = case(3, 4)
    episode = Episode(c, allow_simulator_notes=True)
    while not episode.done:
        episode.act(oracle_policy(episode.observe(), episode))
    seen = json.dumps([a.messages for a in episode.agents] + episode.lead_prompt())
    for leak in ("eliminator", "hunch", "neutral", "suggests", '"kind"', "truth", "pair half"):
        assert leak not in seen
    # An investigator's history never contains another's unposted evidence.
    posted = {p["eid"] for p in episode.board}
    for agent in episode.agents:
        mine = {x.eid for x in c.holdings[agent.index]}
        visible = {x.text for x in c.items() if x.eid in mine or x.eid in posted}
        text = json.dumps(agent.messages)
        for item in c.items():
            # Two investigators can hold identically worded suggestions; skip those.
            if item.eid not in mine and item.eid not in posted and item.text not in visible:
                assert item.text not in text


def test_model_notes_are_required_outside_tests():
    with pytest.raises(ValueError):
        Episode(case(1))


def test_invalid_actions_cost_the_turn_and_are_recorded():
    episode = Episode(case(2), allow_simulator_notes=True)
    for raw, error in [
        ("I think we should look around", "not a JSON object"),
        ('{"action": "send", "source": "S1", "finding": "x", "rules_out": []}', "source not read"),
        ('{"action": "inspect", "source": "S9"}', "unknown source"),
        ('{"action": "fly"}', "unknown action"),
    ]:
        episode.observe()
        step = episode.act(raw)
        assert not step.valid and step.error == error and step.action == {"action": "pass"}
    assert episode.board == []
    assert "not a valid action" in episode.observe()[-1]["content"]


def test_requests_and_replies_change_later_observations():
    episode = Episode(case(4), allow_simulator_notes=True)
    episode.observe(); episode.act('{"action": "request", "to": "I2", "about": "H3"}')
    seen = episode.observe()[-1]["content"]
    assert "Request R1 from I1" in seen and "H3" in seen
    episode.act('{"action": "inspect", "source": "S1"}')
    episode.observe(); episode.act('{"action": "pass"}')
    episode.observe(); episode.act('{"action": "reply", "request": "R1", "source": "S1", "finding": ""}')
    got = episode.observe()[-1]["content"]
    assert "Reply to R1 from I2" in got and episode.case.holdings[1][0].text in got
    assert episode.agents[0].requests_left == 0
    episode.act('{"action": "request", "to": "I2", "about": "H1"}')
    assert episode.steps[-1].error == "no requests left"


def test_fork_restores_everything_and_branches_are_independent():
    c = case(5, 4)
    base = Episode(c, seed=9, allow_simulator_notes=True)
    for _ in range(6):
        base.act(oracle_policy(base.observe(), base))
    before = json.dumps(base.record(), sort_keys=True)
    rng_state = base.rng.getstate()

    branch = base.fork()
    while not branch.done:  # a different continuation
        branch.act(random_policy(1)(branch.observe(), branch))
    assert json.dumps(base.record(), sort_keys=True) == before  # the original is untouched
    assert base.rng.getstate() == rng_state and base.turn == 6

    twin_a, twin_b = base.fork(), base.fork()
    for twin in (twin_a, twin_b):  # the same continuation from the same snapshot
        while not twin.done:
            twin.act(oracle_policy(twin.observe(), twin))
    assert json.dumps(twin_a.record(), sort_keys=True) == json.dumps(twin_b.record(), sort_keys=True)
    assert twin_a.steps[:6] == base.steps and len(branch.board) != len(twin_a.board) or branch.board != twin_a.board


def test_lead_sees_the_board_with_sender_annotations_and_nothing_else():
    c = case(6)
    episode, _ = run_episode(c, oracle_policy, reference_lead(0), allow_simulator_notes=True)
    prompt = episode.lead_prompt()[1]["content"]
    assert "(rules out:" in prompt and all(p["finding"] in prompt for p in episode.board)
    unposted = [x for x in c.items() if x.eid not in {p["eid"] for p in episode.board}]
    assert all(x.text not in prompt for x in unposted)
    assert ideal_value(c, episode.delivered()) == episode.reference_value()
