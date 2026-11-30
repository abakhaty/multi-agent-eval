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
