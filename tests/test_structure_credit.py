"""Checks on exact quantities. No model is called anywhere in this file: `draw` is a
table lookup, so these tests say what an ideal reasoner would do, not what a model does.
"""

import random

import pytest

from teamshare import credit
from teamshare.structure import (
    FAMILIES,
    N_CAUSES,
    feasible_masks,
    local_rule_mask,
    oracle_mask,
    sample_structure,
)

K = 2


def draws(family, seeds=range(12)):
    return [sample_structure(family, random.Random(s)) for s in seeds]


@pytest.mark.parametrize("family", FAMILIES)
def test_shape_and_endpoints(family):
    for s in draws(family):
        assert s.n == 8
        assert all(len(s.reader_bits(r)) == 4 for r in "AB")
        table = s.value_table()
        assert table[0] == pytest.approx(1 / N_CAUSES)  # nothing delivered: chance
        assert table[-1] == pytest.approx(1.0)  # everything delivered: solvable


@pytest.mark.parametrize("family", FAMILIES)
def test_oracle_solves_under_limit(family):
    for s in draws(family):
        best = oracle_mask(s, K)
        assert s.v_star(best) == pytest.approx(1.0)
        assert best in feasible_masks(s, K)
        roles = {s.fact_by_id[key.split(":")[1]].role for key in s.keys_of(best)}
        assert "distractor" not in roles and "misleading" not in roles


def _rule_value(family, note, trials=600):
    total, rng = 0.0, random.Random(11)
    for i in range(trials):
        s = sample_structure(family, random.Random(i))
        total += s.v_star(local_rule_mask(s, K, note, rng))
    return total / trials


def test_local_rule_separates_missing_information_from_poor_choice():
    """Ideal values of the rule-based benchmark. With the coverage note a reader working
    from its own documents can match the oracle wherever nothing is misleading. Without
    it, AND leaves one reader guessing among three equally strong findings."""
    for family in ("AND", "SUB", "COM", "PAIR"):
        assert _rule_value(family, note=True) == pytest.approx(1.0)
    assert _rule_value("PAIR", note=False) == pytest.approx(1.0)
    assert _rule_value("SUB", note=False) == pytest.approx(1.0)
    assert _rule_value("COM", note=False) == pytest.approx(1.0)
    assert _rule_value("AND", note=False) == pytest.approx(2 / 3, abs=0.05)
    for note in (False, True):  # the misleading fact is forwarded half the time
        assert _rule_value("CONF", note) == pytest.approx(0.5, abs=0.06)


def test_true_cause_position_is_uniform():
    counts = [0] * N_CAUSES
    for seed in range(3000):
        counts[sample_structure("AND", random.Random(seed)).c_true] += 1
    assert min(counts) > 400 and max(counts) < 600


def _bit(s, reader_role, fid):
    """Bit of the finding about `fid`; for a common fact pick by reader."""
    for i, f in enumerate(s.findings):
        if f.fid == fid and (reader_role is None or f.reader == reader_role):
            return i
    raise KeyError(fid)


def test_interaction_signs():
    for s in draws("SUB"):
        t = s.value_table()
        assert credit.interaction(t, s.n, _bit(s, None, "u2"), _bit(s, None, "v2")) < 0
    for s in draws("COM"):
        t = s.value_table()
        assert credit.interaction(t, s.n, _bit(s, "A", "c"), _bit(s, "B", "c")) < 0
    for s in draws("AND"):
        t = s.value_table()
        assert credit.interaction(t, s.n, _bit(s, None, "u2"), _bit(s, None, "v1")) > 0
    for s in draws("CONF"):
        t = s.value_table()
        assert credit.interaction(t, s.n, _bit(s, None, "x"), _bit(s, None, "r")) > 0
        assert credit.banzhaf(t, s.n)[_bit(s, None, "x")] < 0
    for s in draws("PAIR"):
        t = s.value_table()
        k1, k2 = _bit(s, None, "k1"), _bit(s, None, "k2")
        assert credit.interaction(t, s.n, k1, k2) > 0
        assert t[1 << k1] == t[1 << k2] == t[0]  # alone, a pair half changes nothing
        assert t[(1 << k1) | (1 << k2)] > t[0]


@pytest.mark.parametrize("family", FAMILIES)
def test_distractors_have_zero_ideal_value_and_shapley_is_efficient(family):
    for s in draws(family, range(4)):
        t = s.value_table()
        b, sh = credit.banzhaf(t, s.n), credit.shapley(t, s.n)
        for i, f in enumerate(s.findings):
            if s.fact_by_id[f.fid].role == "distractor":
                assert b[i] == 0 and sh[i] == 0
        assert sum(sh) == pytest.approx(t[-1] - t[0])


def test_random_estimators_converge_to_banzhaf():
    s = sample_structure("SUB", random.Random(0))
    t = s.value_table()
    exact = credit.banzhaf(t, s.n)
    rng = random.Random(1)
    for name in ("random_difference", "random_main_effects"):
        est = credit.SCORE_ESTIMATORS[name](lambda m: t[m], s.n, 20000, rng)
        assert est == pytest.approx(exact, abs=0.02)
    est = credit.shapley_permutations(lambda m: t[m], s.n, 9 * 4000, rng)
    assert est == pytest.approx(credit.shapley(t, s.n), abs=0.02)


def _achieved(s, scores, trials=400):
    t, rng = s.value_table(), random.Random(7)
    bits = [s.reader_bits(r) for r in "AB"]
    return sum(t[credit.select_by_scores(scores, bits, K, rng)] for _ in range(trials)) / trials


def test_ideal_reasoner_mechanism_behind_h3():
    """With an ideal reasoner and no noise: leave-one-out gives both substitutes zero and
    so loses the fact (H3a mechanism), while it is exactly right when every unique fact
    is needed (H3b mechanism). This is arithmetic, not a result about any model."""
    for s in draws("SUB", range(6)):
        t = s.value_table()
        loo = credit.leave_one_out(lambda m: t[m], s.n, 9, random.Random(0))
        assert loo[_bit(s, None, "u2")] == 0 and loo[_bit(s, None, "v2")] == 0
        assert _achieved(s, loo) < 1.0
        assert _achieved(s, credit.banzhaf(t, s.n)) == pytest.approx(1.0)
    for s in draws("AND", range(6)):
        t = s.value_table()
        loo = credit.leave_one_out(lambda m: t[m], s.n, 9, random.Random(0))
        assert _achieved(s, loo) == pytest.approx(1.0)


def test_ideal_reasoner_mechanism_for_pairs():
    """Mirror image of the substitute case: scoring each finding alone gives both pair
    halves zero and so drops the pair, while leave-one-out keeps it. Arithmetic only."""
    for s in draws("PAIR", range(6)):
        t = s.value_table()
        alone = credit.add_one_in(lambda m: t[m], s.n, 9, random.Random(0))
        assert alone[_bit(s, None, "k1")] == 0 and alone[_bit(s, None, "k2")] == 0
        assert _achieved(s, alone) < 1.0
        loo = credit.leave_one_out(lambda m: t[m], s.n, 9, random.Random(0))
        assert _achieved(s, loo) == pytest.approx(1.0)


def test_true_cause_position_can_be_fixed():
    for family in FAMILIES:
        for position in range(N_CAUSES):
            s = sample_structure(family, random.Random(position), c_true=position)
            assert s.c_true == position and s.value_table()[-1] == pytest.approx(1.0)


def test_pairwise_model_selects_a_sufficient_set_with_enough_data():
    s = sample_structure("COM", random.Random(3))
    t = s.value_table()
    predict = credit.random_pairwise(lambda m: t[m], s.n, 4000, random.Random(5))
    chosen = credit.select_by_function(predict, feasible_masks(s, K))
    assert t[chosen] == pytest.approx(1.0)
