"""Runs the whole main-run path, analysis included, on the coded stand-in from
test_harness. The stand-in reasons exactly, so the report must show the ideal pattern.
None of this is evidence about any real model.
"""

import asyncio
import json
from types import SimpleNamespace

import pytest

from teamshare import main as main_module
from teamshare.analysis import bootstrap, holm, report

from test_harness import FakeClient


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory):
    out = tmp_path_factory.mktemp("main")
    args = SimpleNamespace(
        out=str(out), standard=10, audit=5, budget=50.0, model="claude-haiku-5-5",
        effort=None, k=2, seed=3, concurrency=8, audit_repeats=30, dry_run=False,
    )
    asyncio.run(main_module.main_async(args, client=FakeClient()))
    return out


def test_report_shows_the_ideal_pattern(run_dir):
    result = json.loads((run_dir / "report.json").read_text())
    assert result["tasks"] == 15
    assert result["tasks_by_family"] == {f: 3 for f in ("AND", "SUB", "COM", "CONF", "PAIR")}

    reference = result["reference_conditions"]
    assert reference["full"]["mean"] == 1.0 and reference["oracle"]["mean"] == 1.0
    assert reference["solo_all"]["mean"] == 1.0 and reference["solo_all_majority"]["mean"] == 1.0
    assert reference["solo_half"]["mean"] < 0.6
    assert reference["independent_agents_combined"]["mean"] < 0.7

    effects = result["effects_of_sharing"]
    e1, e2 = effects["E1_effect_of_sharing_by_role"], effects["E2_interactions"]
    assert e1["unique"]["mean"] > 0.05
    assert e1["misleading"]["mean"] < 0
    assert abs(e1["distractor"]["mean"]) < 0.12  # the stand-in ignores distractors
    assert set(e2) == {
        "substitutes", "common_copies", "pair_halves", "misleading_and_resolver",
        "complementary_uniques",
    }  # signs are checked exactly in test_effect_and_interaction_match_exact_values
    assert abs(effects["E3_actual_minus_ideal"]["mean"]) < 0.08
    assert effects["E3_accuracy_by_ideal_value"]["1.0"]["accuracy"] == 1.0

    audit = result["estimator_audit"]
    assert audit["audit_tasks"] == 5
    assert audit["H3a_SUB_random_main_effects_minus_leave_one_out"]["mean"] > 0
    assert audit["H3d_PAIR_leave_one_out_minus_add_one_in"]["mean"] > 0
    curve = audit["H3c_reference_accuracy_by_budget"]
    assert curve["best_possible_under_limit"]["0"]["mean"] == 1.0
    assert curve["random_main_effects"]["144"]["mean"] >= curve["random_main_effects"]["9"]["mean"]

    choices = result["sharing_choices"]
    for label in ("without_note", "with_note"):
        shares = choices[label]["share_of_slots_by_role"]
        assert sum(shares.values()) == pytest.approx(1.0)
        assert choices[label]["all"]["accuracy_rule_based"]["n"] == 15
    # With the note the rule matches the oracle wherever nothing is misleading.
    for family in ("AND", "SUB", "COM", "PAIR"):
        assert choices["with_note"][family]["information_gap_oracle_minus_rule"]["mean"] == 0.0
    assert set(result["confirmatory"]["one_sided_p"]) == {"H1b", "H2a", "H3a"}


def test_main_run_log_omits_rebuildable_prompts(run_dir):
    kept = {"generator", "reader", "sender"}
    for line in (run_dir / "calls.jsonl").read_text().splitlines()[:4000]:
        record = json.loads(line)
        assert (record["user"] is not None) == (record["key"]["role"] in kept)
        assert len(record["user_sha1"]) == 40


def test_resume_makes_no_new_calls(run_dir):
    fake = FakeClient()
    args = SimpleNamespace(
        out=str(run_dir), standard=10, audit=5, budget=50.0, model="claude-haiku-5-5",
        effort=None, k=2, seed=3, concurrency=8, audit_repeats=5, dry_run=False,
    )
    asyncio.run(main_module.main_async(args, client=fake))
    assert fake.calls == 0


def test_effect_and_interaction_match_exact_values():
    """Fed every pattern with its ideal value, the analysis functions must reproduce the
    exact contribution measures."""
    import random

    from teamshare import analysis, credit
    from teamshare.structure import FAMILIES, sample_structure

    for family in FAMILIES:
        s = sample_structure(family, random.Random(2))
        table = s.value_table()
        outcomes = list(enumerate(table))
        exact = credit.banzhaf(table, s.n)
        for bit in range(s.n):
            assert analysis.effect(outcomes, bit) == pytest.approx(exact[bit])
        label, (fa, ra), (fb, rb) = analysis.PAIRS[family]
        i, j = analysis.bit_of(s, fa, ra), analysis.bit_of(s, fb, rb)
        value = analysis.interaction(outcomes, i, j)
        assert value == pytest.approx(credit.interaction(table, s.n, i, j))
        assert (value < 0) == (label in ("substitutes", "common_copies"))
        for bit in range(s.n):  # an ideal reasoner is never moved by a distractor
            if analysis.group_of(s, bit) == "distractor":
                assert analysis.distractor_effect_when_refuted(s, outcomes, bit) == pytest.approx(0)


def test_bootstrap_and_holm():
    b = bootstrap([0.2, 0.3, 0.1, 0.25, None])
    assert b["n"] == 4 and b["low"] < b["mean"] < b["high"] and b["p_not_positive"] == 0
    assert holm({"a": 0.01, "b": 0.04, "c": 0.03}) == pytest.approx({"a": 0.03, "c": 0.06, "b": 0.06})
