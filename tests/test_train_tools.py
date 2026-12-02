"""Case files, reader-note parsing and the baseline runner, with scripted stand-ins
for the model. Nothing here calls a model server."""

import json
import random

from teamshare.train import baseline
from teamshare.train.annotate import annotate_case, parse_note
from teamshare.train.cases import generate_case
from teamshare.train.io import build_split, case_from_dict, case_to_dict, paired_redistribution


class FakeChat:
    """Stands in for a model server. As a reader it answers with simulator truth; as a
    lead it reads the annotations on the board."""

    model = "fake"
    calls = prompt_tokens = completion_tokens = 0

    def __init__(self, cases):
        self.items = {(c.case_id, x.eid): x for c in cases for x in c.items()}

    def __call__(self, messages, tag=None):
        self.calls += 1
        if tag["role"] == "reader":
            item = self.items[(tag["case"], tag["eid"])]
            return json.dumps({"note": item.text, "rules_out": [f"H{c + 1}" for c in sorted(item.rules_out)]})
        if tag["role"] == "investigator":
            return '{"action": "pass"}'
        text = messages[-1]["content"]
        named = {f"H{i}" for i in range(1, 9) if f"H{i}:" in text}
        ruled = set()
        for line in text.splitlines():
            if "(rules out:" in line:
                ruled |= {h.strip() for h in line.split("(rules out:")[1].rstrip(")").split(",")}
        left = sorted(named - ruled) or sorted(named)
        return json.dumps({"cause": left[0], "confidence": 1 / len(left)})


def test_cases_round_trip_through_json():
    case = generate_case(random.Random(3), "c3", n_agents=4)
    assert case_from_dict(json.loads(json.dumps(case_to_dict(case)))) == case


def test_splits_never_share_a_case():
    train, val, test = (build_split(s, 30, 2, seed=1) for s in ("train", "val", "test"))
    ids = [c.case_id for c in train + val + test]
    assert len(set(ids)) == 90
    texts = lambda cs: {(c.situation, c.causes, c.truth, tuple(x.text for x in c.items())) for c in cs}
    assert not texts(train) & texts(val) and not texts(val) & texts(test) and not texts(train) & texts(test)


def test_parse_note_accepts_good_output_and_rejects_bad():
    assert parse_note('ok {"note": "No price change.", "rules_out": ["H2", "H2", "H5"]}', 6) == ("No price change.", (1, 4), True)
    assert parse_note('{"note": "x", "rules_out": ["H9"]}', 6)[2] is False
    assert parse_note("no json here", 6) == ("", (), False)


def test_annotation_then_baseline_pipeline(tmp_path):
    raw = build_split("val", 12, 2, seed=2)
    chat = FakeChat(raw)
    annotated = [annotate_case(c, chat)[0] for c in raw]
    assert all(x.note_source == "model:fake" for c in annotated for x in c.items())
    both = annotated + paired_redistribution(annotated, seed=2)
    assert all(x.note_source == "model:fake" for c in both for x in c.items())  # notes survive redistribution
    rows = [baseline.run_condition(c, cond, chat, chat, 0)
            for cond in ("none", "team", "note_rule", "oracle") for c in both]
    summary = baseline.summarize(rows)
    assert set(summary) == {f"{c}/{v}" for c in ("none", "team", "note_rule", "oracle") for v in ("familiar", "redistributed")}
    for variant in ("familiar", "redistributed"):
        assert summary[f"oracle/{variant}"]["reference_value_of_posts"] > summary[f"note_rule/{variant}"]["reference_value_of_posts"]
        assert summary[f"none/{variant}"]["posts_per_episode"] == 0
        assert summary[f"team/{variant}"]["action_mix"] == {"pass": 14 * 12}
        assert summary[f"oracle/{variant}"]["valid_action_rate"] == 1.0
    prompt = baseline.full_evidence_prompt(annotated[0])[1]["content"]
    assert all(x.text in prompt for x in annotated[0].items())


# ---------- changes after the first GPU preflight (2026-12-01) ----------

def test_oracle_declares_what_a_completed_pair_rules_out():
    import random as _random

    from teamshare.train.cases import PAIR, generate_case, with_simulator_notes
    from teamshare.train.env import Episode
    from teamshare.train.policies import oracle_policy

    declared = 0
    for seed in range(30):
        case = with_simulator_notes(generate_case(_random.Random(seed), f"p{seed}", open_fraction=0.0))
        episode = Episode(case, 0, allow_simulator_notes=True)
        while not episode.done:
            episode.act(oracle_policy(episode.observe(), episode))
        items = {x.eid: x for x in case.items()}
        halves = [p for p in episode.board if items[p["eid"]].kind == PAIR]
        assert len(halves) == 2
        first, second = sorted(halves, key=lambda p: p["turn"])
        target = episode.cause(items[first["eid"]].pair)
        assert first["rules_out"] == [] and second["rules_out"] == [target]
        declared += 1
        # a face-value reading of the board now leaves exactly the true cause
        ruled = {c for p in episode.board for c in p["rules_out"]}
        assert {episode.cause(i) for i in range(len(case.causes))} - ruled == {episode.cause(case.truth)}
    assert declared == 30


def test_pair_halves_are_a_rule_and_a_reading_with_a_code_drawn_per_case():
    import random as _random
    import re

    from teamshare.train.cases import PAIR, generate_case

    codes = set()
    for seed in range(40):
        case = generate_case(_random.Random(seed), f"c{seed}")
        halves = [x.text for x in case.items() if x.kind == PAIR]
        assert len(halves) == 2
        rule = next(t for t in halves if t.startswith("Whenever"))
        reading = next(t for t in halves if t.startswith("The reference field"))
        (code,) = set(re.findall(r"[A-Z]-\d\d", rule)) | set(re.findall(r"[A-Z]-\d\d", reading))
        codes.add(code)
        # the reading names no cause: it is the same sentence for every cause type
        assert reading == f"The reference field {code} kept the same value throughout the period."
    assert len(codes) > 20


def test_prepared_cases_are_used_only_if_they_match_the_configuration(tmp_path):
    import asyncio
    import random as _random
    from types import SimpleNamespace

    import pytest

    from teamshare.train import prepare, rl
    from teamshare.train.io import build_split, load_cases, save_cases

    class FakeClient:
        """Replies like a reader that reads every item exactly as the plan says."""
        def __init__(self, cases):
            self.truth = {(c.situation, x.text): x for c in cases for x in c.items()}
            self.messages = self

        async def create(self, model, max_tokens, system, messages):
            user = messages[0]["content"]
            item = next(x for (situation, text), x in self.truth.items()
                        if user.startswith(situation) and user.endswith(text))
            reply = json.dumps({"note": "n: " + item.text, "rules_out": [f"H{c + 1}" for c in sorted(item.rules_out)]})
            return SimpleNamespace(content=[SimpleNamespace(type="text", text=reply)],
                                   usage=SimpleNamespace(input_tokens=100, output_tokens=50))

    cfg = rl.Config(seed=5, train_cases=3, val_cases=2, test_cases=2, cases_dir=str(tmp_path))
    files = prepare.planned(cfg, structural=False)
    assert set(files) == {"cases-train.jsonl", "cases-val.jsonl", "cases-test.jsonl"}
    for name, cases in files.items():
        done, stats = asyncio.run(prepare.annotate_with_claude(cases, client=FakeClient(cases)))
        assert stats["note_matches_simulator"] == 1.0 and stats["malformed_notes"] == 0
        assert all(x.note_source == "model:claude-haiku-5-5" for c in done for x in c.items())
        save_cases(done, tmp_path / name)

    fresh = build_split("val", 2, 2, 5)
    cases, stats = rl.prepared_or_annotated(None, cfg, "cases-val.jsonl", fresh)
    assert stats["note_matches_simulator"] == 1.0 and stats["note_source"] == ["model:claude-haiku-5-5"]
    assert [c.case_id for c in cases] == [c.case_id for c in fresh]
    assert all(x.note.startswith("n: ") for c in cases for x in c.items())

    # a file prepared for another seed is refused
    with pytest.raises(ValueError, match="does not match"):
        rl.prepared_or_annotated(None, cfg, "cases-val.jsonl", build_split("val", 2, 2, 6))
    assert len(load_cases(tmp_path / "cases-train.jsonl")) == 3


def test_single_solver_sees_the_same_reader_notes_as_investigators():
    import random as _random

    from teamshare.train.baseline import full_evidence_prompt
    from teamshare.train.cases import generate_case, with_simulator_notes

    case = with_simulator_notes(generate_case(_random.Random(3), "f"))
    user = full_evidence_prompt(case)[1]["content"]
    for item in case.items():
        assert item.text in user and f"Reader note: {item.note}" in user
    assert "kind" not in user and "eliminator" not in user and "hunch" not in user


def test_demo_training_section_is_built_from_the_recorded_runs():
    from teamshare import export_training

    if not (export_training.CF / "episodes-test-adapter-last-only.jsonl").exists():
        import pytest
        pytest.skip("recorded runs not present")
    data = export_training.build()
    rows = {r["id"]: r for r in data["datasets"]["test"]["rows"]}
    assert set(rows) == {"none", "base", "guided", "rule", "team", "cf", "oracle"}
    assert rows["base"]["familiar"]["n"] == 150 and data["datasets"]["structures"]["cases"] == 160
    assert rows["none"]["familiar"]["mean"] < rows["base"]["familiar"]["mean"] < rows["oracle"]["familiar"]["mean"]
    assert dict((r[0], r[1:]) for r in data["compute"])["Decisions trained on"] == [10360, 632]
    cases = data["viewer"]["cases"]
    assert len(cases) == 6 and len({c["id"] for c in cases}) == 6
    for case in cases:
        assert set(case["runs"]) == {"base", "team", "cf", "rule", "oracle"}
        assert sum(c["id"] == case["truth"] for c in case["causes"]) == 1
        for run in case["runs"].values():
            assert run["correct"] == (run["answer"] == case["truth"])
