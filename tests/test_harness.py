"""End-to-end wiring test with a stand-in for the model.

`FakeClient` is a test double, not a simulation of any real model. It writes passages in
a tiny code ("excludes K2 K5") and reasons over that code exactly, so the test can check
that the harness delivers the right findings for each pattern and scores answers
correctly. Nothing here is evidence about model behaviour.
"""

import asyncio
import json
import random
import re
from types import SimpleNamespace

from teamshare import agents, surface
from teamshare.gates import correct, evaluate
from teamshare.llm import Caller
from teamshare.runner import RunConfig, planned_calls, run_task
from teamshare.structure import FAMILIES, sample_structure
from teamshare.task import CAUSE_IDS

FILLER = " ".join(["filler"] * 20)


class FakeClient:
    def __init__(self):
        self.calls = 0
        self.rng = random.Random(0)
        self.messages = SimpleNamespace(create=self.create)

    async def create(self, *, model, system, messages, output_config, **_):
        self.calls += 1
        user = messages[0]["content"]
        if system.startswith(surface.GENERATOR_SYSTEM):
            data = self._generate(user)
        elif system == agents.READER_SYSTEM:
            data = {
                "findings": [
                    {"passage_id": pid, "text": text, "rules_out": sorted(self._excluded([text]))}
                    for pid, text in re.findall(r"^\[(p\d+)\] (.*)$", user, re.M)
                ]
            }
        elif system.startswith("You are an analyst on a small investigation team. You have written"):
            found = re.findall(r"^(F\d): (.*)$", user, re.M)
            ranked = sorted(found, key=lambda f: -len(re.findall(r"K\d", f[1])))
            data = {"forward": [fid for fid, _ in ranked[:2]]}
        elif system == agents.SUPPORT_SYSTEM:
            found = re.findall(r"favours S(\d)", user.split("Evidence:\n")[1])
            data = {"supports": "C" + found[0] if found else "none", "strength": 3 if found else 0}
        elif system == agents.PROBE_SYSTEM:
            evidence = user.split("Evidence:\n")[1].splitlines()
            data = {"rules_out": sorted(self._excluded(evidence))}
        else:  # lead or solo: ideal reasoner over the coded evidence
            lines = [
                line
                for line in user.splitlines()
                if any(word in line for word in ("excludes", "voids", "half"))
            ]
            left = [c for c in CAUSE_IDS if c not in self._excluded(lines)] or CAUSE_IDS
            data = {"cause": self.rng.choice(left), "confidence": 1 / len(left)}
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text=json.dumps(data))],
            stop_reason="end_turn",
            model=model,
            usage=SimpleNamespace(input_tokens=100, output_tokens=20),
        )

    @staticmethod
    def _excluded(lines) -> set[str]:
        voided = {m for line in lines for m in re.findall(r"voids (\w+)", line)}
        halves = [n for line in lines for n in re.findall(r"Q(\d)", line)]
        out = {"C" + n for n in set(halves) if halves.count(n) >= 2}
        for line in lines:
            source = re.search(r"relies-on (\w+)", line)
            if source and source.group(1) in voided:
                continue
            out |= {"C" + n for n in re.findall(r"K(\d)", line)}
        return out

    @staticmethod
    def _generate(user: str) -> dict:
        passages = []
        for fid, spec in re.findall(r"^- (\w+): (.*)$", user, re.M):
            codes = " ".join("K" + n for n in re.findall(r"C(\d)", spec))
            if spec.startswith("misleading"):
                text = f"note {fid} excludes {codes} relies-on DASH {FILLER}"
            elif spec.startswith("resolver"):
                text = f"note {fid} voids DASH {FILLER}"
            elif spec.startswith(("tempting distractor", "alternate version")):
                text = f"note {fid} favours {codes.split()[0].replace('K', 'S')} {FILLER}"
            elif spec.startswith("pair half"):
                text = f"note {fid} half {codes.replace('K', 'Q')} {FILLER}"
            else:
                text = f"note {fid} excludes {codes} {FILLER}"
            passages.append({"fid": fid, "text": text})
        return {
            "company": "Example Co",
            "situation": "A metric moved.",
            "question": "Why?",
            "causes": [f"cause number {i}" for i in range(6)],
            "doc_titles": {"A": "Notes one", "B": "Notes two", "common": "Weekly summary"},
            "passages": passages,
        }


def test_pilot_pipeline_end_to_end(tmp_path):
    async def scenario():
        fake = FakeClient()
        cfg = RunConfig()
        caller = Caller(tmp_path / "calls.jsonl", budget_usd=1.0, client=fake)
        tasks = {}
        for index, family in enumerate(FAMILIES):
            rng = random.Random(index)
            task, history = await surface.generate_task(
                caller, sample_structure(family, rng), f"t{index}", rng, cfg.model, None
            )
            assert task is not None and history == []
            tasks[task.task_id] = task
            assert await run_task(caller, task, cfg)
        return fake, caller, tasks, cfg

    fake, caller, tasks, cfg = asyncio.run(scenario())
    records = list(caller.records.values())

    # The lead was shown exactly the findings each pattern says: wherever the ideal value
    # is 1 the coded reasoner must be right, and wherever it is 0 it must be wrong.
    checked = 0
    for r in records:
        if r["key"]["role"] != "lead":
            continue
        task = tasks[r["key"]["task"]]
        value = task.structure.v_star(r["key"]["mask"])
        if value == 1.0:
            assert correct(r, task) == 1.0
            checked += 1
        elif value == 0.0:
            fids = {key.split(":")[1] for key in task.structure.keys_of(r["key"]["mask"])}
            if task.structure.remaining(fids):  # with nothing left the double guesses
                assert correct(r, task) == 0.0
                checked += 1
    assert checked > 50

    report = evaluate(records, tasks)
    assert report["accuracy"]["full"] == 1.0
    assert report["accuracy"]["oracle"] == 1.0
    assert report["accuracy"]["solo_all"] == 1.0
    assert report["accuracy"]["solo_half_A"] < 1.0
    assert report["gates"]["harness"]["value"] == 0.0

    study = [r for r in records if r["key"]["role"] not in ("generator", "probe")]
    assert len(study) == len(tasks) * planned_calls(cfg)

    # Resuming from the log makes no new calls.
    async def rerun():
        again = Caller(tmp_path / "calls.jsonl", budget_usd=1.0, client=fake)
        before = fake.calls
        for task in tasks.values():
            await run_task(again, task, cfg)
        return fake.calls - before

    assert asyncio.run(rerun()) == 0


def test_task_round_trips_through_json(tmp_path):
    async def build():
        caller = Caller(tmp_path / "c.jsonl", budget_usd=1.0, client=FakeClient())
        rng = random.Random(1)
        task, _ = await surface.generate_task(
            caller, sample_structure("CONF", rng), "t", rng, "claude-haiku-5-5", None
        )
        return task

    from teamshare.task import Task

    task = asyncio.run(build())
    clone = Task.from_dict(json.loads(json.dumps(task.to_dict())))
    assert clone.structure.value_table() == task.structure.value_table()
    assert clone.documents() == task.documents()
