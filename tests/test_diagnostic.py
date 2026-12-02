"""The frozen-study diagnostic, on the coded stand-in. Checks wiring only: that it reuses
the main run's frozen findings, runs all four cells paired within cases, shows the
reader's annotations only where it should, and that its cost estimate comes from logs."""

import asyncio
import json
from types import SimpleNamespace

import pytest

from teamshare import diagnostic
from teamshare import main as main_module
from teamshare.analysis import audit_baselines, load, reader_output_counts

from test_harness import FakeClient


@pytest.fixture(scope="module")
def main_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("main_for_diag")
    args = SimpleNamespace(out=str(out), standard=5, audit=5, budget=50.0, model="claude-haiku-5-5",
                           effort=None, k=2, seed=9, concurrency=8, audit_repeats=5, dry_run=False)
    asyncio.run(main_module.main_async(args, client=FakeClient()))
    return out


def test_diagnostic_runs_four_paired_cells(main_run, tmp_path):
    args = SimpleNamespace(run=str(main_run), out=str(tmp_path / "d"), budget=5.0, reps=2, limit=4,
                           concurrency=8, dry_run=False)
    asyncio.run(diagnostic.main_async(args, client=FakeClient()))
    result = json.loads((tmp_path / "d" / "report.json").read_text())
    assert result["cases"] == 4 and len(result["accuracy"]) == 4
    assert all(v["n"] == 4 for v in result["accuracy"].values())
    assert result["status"].startswith("exploratory")
    records = [json.loads(line) for line in (tmp_path / "d" / "calls.jsonl").read_text().splitlines()]
    assert len(records) == 4 * 4 * 2 * 3  # cases x cells x replicates x (two senders and a lead)
    for r in records:
        shows = "(rules out:" in r["user"]
        if r["key"]["role"] == "sender":
            assert shows == r["key"]["annotations"]
        elif r["key"]["mask"]:
            assert shows == r["key"]["annotations"]


def test_frozen_findings_are_the_main_runs_own(main_run):
    tasks, records = load(main_run)
    task = next(iter(tasks.values()))
    findings = diagnostic.frozen_findings(task, records)
    assert len(findings) == 8
    reader = next(r for r in records if r["key"]["role"] == "reader" and r["key"]["task"] == task.task_id)
    texts = {f["text"] for f in reader["parsed"]["findings"]}
    assert texts <= {f["text"] for f in findings.values()}


def test_cost_estimate_is_built_from_logged_calls(main_run):
    estimate = diagnostic.estimate_cost(main_run, tasks=10, reps=3)
    assert estimate["calls"] == 10 * 3 * 4 * 3 and estimate["estimated_total_usd"] > 0
    assert estimate["estimated_total_usd_if_output_tokens_double"] > estimate["estimated_total_usd"]
    cells = estimate["cells"]
    assert cells["annotations=True,instruction=explicit"]["usd"] > cells["annotations=False,instruction=neutral"]["usd"]


def test_audit_baselines_and_reader_counts(main_run):
    b = audit_baselines(main_run)
    assert b["audit_cases"] == 5 and b["patterns_exactly_two_each"] == 36
    row = b["all"]
    # Choosing and scoring on the same half can only look as good or better.
    assert row["retrospective_max_at_most_two"]["mean"] >= row["empirical_selector_at_most_two"]["mean"]
    assert row["retrospective_max_at_most_two"]["mean"] >= row["structural_oracle"]["mean"]
    assert 0 <= row["random_exactly_two_each"]["mean"] <= row["everything"]["mean"]
    counts = reader_output_counts(main_run)
    assert counts["reader_slots"] == 2 * counts["tasks"]
    assert sum(v["findings"] for v in counts["by_role"].values()) == 8 * counts["tasks"]
