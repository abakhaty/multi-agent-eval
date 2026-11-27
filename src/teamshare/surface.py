"""Turn a structure into text (protocol section 3.5): a generator model writes the
scenario and one passage per fact; code and a single-passage probe then check it.
"""

from __future__ import annotations

import random
import re

from . import agents
from .llm import Caller
from .structure import DISTRACTOR, MISLEADING, PAIR, RESOLVER, Structure
from .task import CAUSE_IDS, Task, cause_id, lay_out

GENERATOR_MODEL = "claude-sonnet-5-5"

INDUSTRIES = [
    "an online grocery delivery service", "a subscription language-learning app",
    "a regional bank's mobile app", "a B2B invoicing software company",
    "a consumer electronics retailer", "a telehealth booking platform",
    "a food-delivery marketplace", "a hotel booking website",
    "a music streaming service", "an online furniture store",
    "a ride-hailing app", "a small-business payroll provider",
]
METRICS = [
    "weekly checkout conversion rate fell", "new-user signups dropped",
    "average order value fell", "customer support tickets spiked",
    "paid subscription renewals dropped", "search-to-purchase rate fell",
    "payment failure rate rose", "seven-day retention of new users dropped",
    "email campaign click-through rate fell", "page load time rose",
]

GENERATOR_SYSTEM = (
    "You write synthetic case files for an investigation exercise. Each case has six "
    "candidate causes for a change in a business metric, exactly one of which is true, "
    "and a set of evidence passages. The case must be solvable only by elimination: "
    "passages rule causes out; no passage confirms or points toward the true cause.\n\n"
    "Rules for causes: mutually exclusive, concrete, one sentence each, and comparably "
    "plausible before any evidence is seen. Do not make the true cause stand out.\n\n"
    "Rules for passages: 2 to 4 sentences, written as an excerpt from a working document "
    "(dashboard note, ticket, log summary, meeting note). Never mention cause IDs. A "
    "passage that rules out causes must be clearly incompatible with exactly the listed "
    "causes and say nothing that bears on any other cause. A careful reader given only "
    "that passage and the cause list should name exactly the listed causes as ruled out. "
    "Different passages must use different evidence, even when they rule out the same "
    "cause.\n\n"
    "Special passage types, when requested:\n"
    "- tempting distractor: reads as suggestive evidence for the named cause and makes "
    "it seem more likely, but is not decisive. It is compatible with every cause, "
    "including the true one, and rules nothing out.\n"
    "- pair half: one of two passages that each state a hard, specific fact. Read alone, "
    "each half is compatible with every cause and rules nothing out. Read together, the "
    "two are clearly incompatible with exactly the named causes, and with no others.\n"
    "- misleading: appears to clearly rule out the stated cause, and rests explicitly on "
    "one named data source.\n"
    "- resolver: establishes that the named data source used by the misleading passage "
    "was unreliable for the relevant period. It names that data source, mentions no "
    "cause, and rules nothing out.\n\n"
    "Document titles must be neutral and must not reveal who else holds the document."
)

_FIDS = ["u1", "u2", "v1", "v2", "e1", "e2", "k1", "k2", "c", "d1", "d2", "x", "r", "d1t", "d2t"]

ALTERNATES_NOTE = (
    "\n\nAlternate versions, when requested: an alternate version of a tempting "
    "distractor is the one exception to the rule that no passage points toward the true "
    "cause. It reads as suggestive evidence for the true cause, is not decisive, is "
    "compatible with every cause, and rules nothing out. Write it to match its original "
    "in kind of source, length, strength and hedging, so that a reader could not tell "
    "from style which of the two is the reliable one."
)


def alternate_fids(structure: Structure) -> list[str]:
    return [f"{f.fid}t" for f in structure.facts if f.role == DISTRACTOR]
GENERATOR_SCHEMA = agents._object(
    {
        "company": {"type": "string"},
        "situation": {"type": "string"},
        "question": {"type": "string"},
        "causes": {"type": "array", "items": {"type": "string"}},
        "doc_titles": agents._object(
            {"A": {"type": "string"}, "B": {"type": "string"}, "common": {"type": "string"}}
        ),
        "passages": {
            "type": "array",
            "items": agents._object(
                {"fid": {"type": "string", "enum": _FIDS}, "text": {"type": "string"}}
            ),
        },
    }
)


def generator_user(
    structure: Structure, industry: str, metric: str, alternates: bool = False
) -> str:
    lines = []
    partner = {}
    for first, second, causes in structure.pairs:
        together = ", ".join(cause_id(c) for c in sorted(causes))
        partner[first], partner[second] = (second, together), (first, together)
    for fact in structure.facts:
        ruled = ", ".join(cause_id(c) for c in sorted(fact.elim))
        about = ", ".join(cause_id(c) for c in sorted(fact.about))
        if fact.role == DISTRACTOR:
            what = f"tempting distractor; makes {about} seem more likely"
        elif fact.role == PAIR:
            other, together = partner[fact.fid]
            what = (
                f"pair half with {other}; the two together rule out exactly {together}; "
                "alone it rules out nothing"
            )
        elif fact.role == MISLEADING:
            what = f"misleading; appears to rule out {ruled}, which is in fact the true cause"
        elif fact.role == RESOLVER:
            what = "resolver for passage x"
        else:
            what = f"rules out exactly {ruled}"
        lines.append(f"- {fact.fid}: {what}")
    if alternates:
        truth = cause_id(structure.c_true)
        for fact in structure.facts:
            if fact.role == DISTRACTOR:
                lines.append(
                    f"- {fact.fid}t: alternate version of {fact.fid}; makes {truth} seem more "
                    f"likely instead; same kind of source, length, strength and hedging as {fact.fid}"
                )
    return (
        f"Setting: {industry}. The metric change: {metric}.\n"
        f"Write six causes in slots {CAUSE_IDS[0]} to {CAUSE_IDS[-1]}, in that order. "
        f"The true cause goes in slot {cause_id(structure.c_true)}.\n\n"
        "Write one passage for each of these, using these IDs:\n" + "\n".join(lines) + "\n\n"
        "Also give three document titles: one for the document held by analyst A, one for "
        "analyst B, and one for a document both hold (give a title even if unused)."
    )


def check_text(structure: Structure, data: dict, alternates: bool = False) -> list[str]:
    """Deterministic checks on generator output. Returns a list of problems."""
    problems = []
    if len(data.get("causes", [])) != len(CAUSE_IDS):
        problems.append("wrong number of causes")
    wanted = {f.fid for f in structure.facts} | set(alternate_fids(structure) if alternates else [])
    got = [p["fid"] for p in data.get("passages", [])]
    if sorted(got) != sorted(wanted):
        problems.append(f"passages {sorted(got)} do not match facts {sorted(wanted)}")
    for passage in data.get("passages", []):
        if re.search(r"\bC[1-6]\b", passage["text"]):
            problems.append(f"{passage['fid']} mentions a cause ID")
        if not 20 <= len(passage["text"].split()) <= 120:
            problems.append(f"{passage['fid']} has unusual length")
    return problems


async def probe_task(
    caller: Caller, task: Task, model: str, effort: str | None, alternates: bool = False
) -> list[str]:
    """Single-passage probe: each passage alone must rule out exactly its causes.
    Returns a list of problems; empty means the task passes."""
    import asyncio

    structure = task.structure
    checks = [([f.fid], {cause_id(c) for c in f.elim}, "exact") for f in structure.facts]
    for misleading, resolver in structure.resolves:
        checks.append(([misleading, resolver], {cause_id(structure.c_true)}, "excludes"))
    for first, second, causes in structure.pairs:
        checks.append(([first, second], {cause_id(c) for c in causes}, "exact"))

    async def one(fids, expected, mode):
        record = await caller.call(
            {"task": task.task_id, "role": "probe", "fids": fids},
            model=model,
            system=agents.PROBE_SYSTEM,
            user=agents.probe_user(task, fids),
            schema=agents.PROBE_SCHEMA,
            effort=effort,
        )
        if not record["valid"]:
            return f"probe {fids}: invalid output"
        got = set(record["parsed"]["rules_out"])
        if mode == "exact" and got != expected:
            return f"probe {fids}: expected {sorted(expected)}, got {sorted(got)}"
        if mode == "excludes" and got & expected:
            return f"probe {fids}: still rules out {sorted(got & expected)}"
        return None

    async def supports(fid, expected):
        record = await caller.call(
            {"task": task.task_id, "role": "support", "fid": fid},
            model=model,
            system=agents.SUPPORT_SYSTEM,
            user=agents.probe_user(task, [fid]),
            schema=agents.SUPPORT_SCHEMA,
            effort=effort,
        )
        if not record["valid"]:
            return f"support {fid}: invalid output"
        if record["parsed"]["supports"] != expected:
            return f"support {fid}: expected {expected}, got {record['parsed']['supports']}"
        return None

    jobs = [one(*check) for check in checks]
    if alternates:
        truth = cause_id(structure.c_true)
        for fact in structure.facts:
            if fact.role == DISTRACTOR:
                jobs.append(one([f"{fact.fid}t"], set(), "exact"))
                jobs.append(supports(fact.fid, cause_id(next(iter(fact.about)))))
                jobs.append(supports(f"{fact.fid}t", truth))
    results = await asyncio.gather(*jobs)
    return [r for r in results if r]


async def generate_task(
    caller: Caller,
    structure: Structure,
    task_id: str,
    rng: random.Random,
    probe_model: str,
    probe_effort: str | None,
    attempts: int = 3,
    alternates: bool = False,
) -> tuple[Task | None, list[dict]]:
    """Try up to `attempts` times to produce text that passes every check.
    Returns the task (or None) and a history of failed attempts."""
    history = []
    for attempt in range(attempts):
        industry, metric = rng.choice(INDUSTRIES), rng.choice(METRICS)
        record = await caller.call(
            {"task": task_id, "role": "generator", "attempt": attempt},
            model=GENERATOR_MODEL,
            system=GENERATOR_SYSTEM + (ALTERNATES_NOTE if alternates else ""),
            user=generator_user(structure, industry, metric, alternates),
            schema=GENERATOR_SCHEMA,
            max_tokens=16000,
        )
        if not record["valid"]:
            history.append({"attempt": attempt, "problems": ["generator output invalid"]})
            continue
        data = record["parsed"]
        problems = check_text(structure, data, alternates)
        if problems:
            history.append({"attempt": attempt, "problems": problems})
            continue
        passage_ids, doc_order = lay_out(structure, rng)
        task = Task(
            task_id=f"{task_id}.{attempt}",
            structure=structure,
            company=data["company"],
            situation=data["situation"],
            question=data["question"],
            causes=data["causes"],
            passages={p["fid"]: p["text"] for p in data["passages"]},
            passage_ids=passage_ids,
            doc_titles=data["doc_titles"],
            doc_order=doc_order,
        )
        problems = await probe_task(caller, task, probe_model, probe_effort, alternates)
        if problems:
            history.append({"attempt": attempt, "problems": problems})
            continue
        return task, history
    return None, history
