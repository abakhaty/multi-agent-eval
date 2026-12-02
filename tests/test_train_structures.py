"""Held-out logical structures: defined before text, absent from training, solvable
under the same limits, and correct under the exact value function."""

import random

import pytest

from teamshare.train.cases import (HUNCH, MISLEADING, PAIR, RESOLVER, best_under_limits,
                                   generate_case, ideal_value, oracle_set, remaining, solvable,
                                   with_simulator_notes)
from teamshare.train.env import run_episode
from teamshare.train.io import case_from_dict, case_to_dict
from teamshare.train.policies import note_rule_policy, oracle_policy, reference_lead
from teamshare.train.structures import STRUCTURES, build_structural


def shape(case):
    """A structure fingerprint that ignores wording, cause labels and who is A or B."""
    per = []
    for held in case.holdings:
        per.append(tuple(sorted((x.kind, len(x.rules_out)) for x in held if x.kind not in (HUNCH, "neutral"))))
    return (case.open, tuple(sorted(per)))


def test_training_generator_has_exactly_two_structures_for_two_investigators():
    seen = {shape(generate_case(random.Random(i), "c", n_agents=2, split=s)) for i in range(300) for s in ("train", "test")}
    assert len(seen) == 2


@pytest.mark.parametrize("structure", STRUCTURES)
def test_held_out_structures_are_new_solvable_and_labelled(structure):
    train_shapes = {shape(generate_case(random.Random(i), "c", n_agents=2)) for i in range(300)}
    cases = build_structural(structure, 25, seed=3)
    assert len({shape(c) for c in cases}) == 1  # one logical structure, whatever the text
    for c in cases:
        assert c.structure == structure and shape(c) not in train_shapes
        assert solvable(c) and best_under_limits(c)[0] >= 1.0
        assert all(len(h) == 4 for h in c.holdings)
        assert case_from_dict(case_to_dict(c)) == c
    # Same structure, different surface: wording and labels vary across cases.
    assert len({c.causes for c in cases}) > 10 and len({c.truth for c in cases}) > 2


def test_conflict_structure_logic():
    for c in build_structural("conflict", 20, seed=1):
        items = {x.kind: x for x in c.items() if x.kind in (MISLEADING, RESOLVER)}
        bad, fix = items[MISLEADING], items[RESOLVER]
        assert c.owner(bad.eid) != c.owner(fix.eid) and bad.rules_out == {c.truth}
        decisive = [x for x in c.items() if x.kind == "eliminator"]
        assert ideal_value(c, decisive) == 1.0
        assert ideal_value(c, decisive + [bad]) == 0.0  # the misleading fact rules out the truth
        assert ideal_value(c, decisive + [bad, fix]) == 1.0  # unless its correction arrives too
        assert c.truth in remaining(c, [bad, fix])
        assert bad.eid not in oracle_set(c)


def test_dual_structure_logic():
    for c in build_structural("dual", 20, seed=2):
        halves = [x for x in c.items() if x.kind == PAIR]
        strong = next(x for x in halves if x.rules_out)
        other = next(x for x in halves if not x.rules_out)
        alone = remaining(c, [strong])
        assert len(alone) == 5 and strong.pair in alone  # rules out one cause by itself
        assert strong.pair not in remaining(c, [strong, other])  # and a second with its partner


@pytest.mark.parametrize("structure", STRUCTURES)
def test_oracle_reference_solves_each_structure_and_the_note_rule_is_scored(structure):
    values = {"oracle": [], "rule": []}
    for i, c in enumerate(build_structural(structure, 12, seed=5)):
        c = with_simulator_notes(c)
        for name, policy in (("oracle", oracle_policy), ("rule", note_rule_policy)):
            episode, _ = run_episode(c, policy, reference_lead(i), i, allow_simulator_notes=True)
            assert all(s.valid for s in episode.steps)
            values[name].append(episode.reference_value())
    assert sum(values["oracle"]) / 12 == 1.0
    rule = sum(values["rule"]) / 12
    if structure == "conflict":
        # The rule posts the misleading fact whenever it ranks ahead of the equally
        # strong single eliminator, so it fails some cases and solves others.
        assert 0.0 < rule < 1.0 and set(values["rule"]) == {0.0, 1.0}
    else:
        assert rule == pytest.approx({"triple": 0.5, "no-pair": 1.0, "dual": 0.5}[structure])
