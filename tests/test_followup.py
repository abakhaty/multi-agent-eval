"""Follow-up study path on the coded stand-in. The stand-in ignores suggestive facts,
so forwarding one can only cost a slot. Not evidence about any real model."""

import asyncio
import json
import random
from types import SimpleNamespace

import pytest

from teamshare import followup
from teamshare.structure import FAMILIES, local_rule_mask, sample_structure

from test_harness import FakeClient


def test_weights_sum_to_one_and_hit_the_corners():
    for p in (0.0, 0.3, 1.0):
        assert sum(followup.weights(p).values()) == pytest.approx(1.0)
    assert followup.weights(0.0)["FF"] == 1.0 and followup.weights(1.0)["TT"] == 1.0


def test_soft_first_rule_always_forwards_the_suggestive_fact():
    for family in FAMILIES:
        s = sample_structure(family, random.Random(4))
        keys = s.keys_of(local_rule_mask(s, 2, False, random.Random(0), soft_first=True))
        assert sum(k.split(":")[1].startswith("d") for k in keys) == 2
        assert len(keys) == 4


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory):
    out = tmp_path_factory.mktemp("followup")
    args = SimpleNamespace(
        out=str(out), tasks=5, budget=50.0, model="claude-haiku-5-5", effort=None, k=2,
        seed=5, concurrency=8, dry_run=False, report_only=False,
    )
    fake = FakeClient()
    asyncio.run(followup.main_async(args, client=fake))
    return out, args


def test_followup_report(run_dir):
    out, args = run_dir
    result = json.loads((out / "report.json").read_text())
    assert result["base_tasks"] == 5 and result["base_tasks_complete"] == 5
    # The stand-in's sender ranks by causes ruled out, so it never forwards a suggestion.
    for name in followup.STATEMENTS:
        assert result["forwarding_rate_of_suggestive_fact"][name]["all"]["mean"] == 0.0
    assert result["F2_forwarding_rate_told_reliable_minus_told_unreliable"]["mean"] == 0.0
    # Only the suggestive passages differ between variants, and the stand-in ignores them.
    for code in followup.VARIANTS:
        assert result["reference_by_variant"][code]["full"]["mean"] == 1.0
    curves = result["accuracy_by_reliability"]["unstated"]
    assert set(curves) == set(followup.POLICIES) and set(curves["chosen"]) == {
        f"{i / 10:.1f}" for i in range(11)
    }
    assert curves["rule_soft"]["0.5"]["mean"] < curves["rule_hard"]["0.5"]["mean"]
    assert result["probe_rated_strength_of_suggestive_passages"]["true"]["passages"] == 10
    assert set(result["confirmatory"]["one_sided_p"]) == {"F1", "F2"}


def test_variants_differ_only_in_suggestive_passages(run_dir):
    out, _ = run_dir
    bases, variants, records = followup.load(out)
    for tid, base in bases.items():
        ff, tt = variants[f"{tid}+FF"], variants[f"{tid}+TT"]
        changed = {fid for fid in ff.passages if ff.passages[fid] != tt.passages[fid]}
        assert changed == {"d1", "d2"}
        assert ff.structure.value_table() == tt.structure.value_table()
        assert all(not fid.endswith("t") for fid in ff.passages)
    calls = [r for r in records if r["key"].get("role") in ("lead", "solo", "sender", "reader")]
    assert len(calls) == 5 * followup.planned_calls()


def test_followup_resume_makes_no_new_calls(run_dir):
    out, args = run_dir
    fake = FakeClient()
    asyncio.run(followup.main_async(args, client=fake))
    assert fake.calls == 0
