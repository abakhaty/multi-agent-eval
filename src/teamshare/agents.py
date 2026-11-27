"""Prompts and output schemas for every role. Prompts are fixed text; all task content
goes in the user message.
"""

from __future__ import annotations

import random

from .task import CAUSE_IDS, Task

# ---------- schemas ----------

def _object(properties: dict) -> dict:
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


_CAUSE_LIST = {"type": "array", "items": {"type": "string", "enum": CAUSE_IDS}}

ANSWER_SCHEMA = _object(
    {"cause": {"type": "string", "enum": CAUSE_IDS}, "confidence": {"type": "number"}}
)
READER_SCHEMA = _object(
    {
        "findings": {
            "type": "array",
            "items": _object(
                {
                    "passage_id": {"type": "string"},
                    "text": {"type": "string"},
                    "rules_out": _CAUSE_LIST,
                }
            ),
        }
    }
)
SENDER_SCHEMA = _object({"forward": {"type": "array", "items": {"type": "string"}}})
PROBE_SCHEMA = _object({"rules_out": _CAUSE_LIST})

_ANSWER_FORMAT = (
    "Return the ID of the single most likely cause and your confidence that it is "
    "correct, as a number between 0 and 1."
)

def _brief(task: Task, background: str | None) -> str:
    return task.brief() if not background else f"{task.brief()}\n\nBackground: {background}"


# ---------- reader: write one finding per passage ----------

READER_SYSTEM = (
    "You are an analyst on a small investigation team. You hold documents that the rest "
    "of the team cannot see. Another analyst holds different documents. A lead "
    "investigator, who sees no documents at all, will decide the root cause using only "
    "the findings the team forwards.\n\n"
    "Write exactly one finding for each passage in your documents. Each finding must "
    "stand on its own, because the lead cannot see the passage: say what the passage "
    "establishes and what, if anything, it implies for the candidate causes. Stay within "
    "what the passage supports. Keep each finding under 60 words. For each finding, also "
    "list the candidate causes the passage rules out, which may be none."
)


def reader_user(task: Task, reader: str) -> str:
    held = ", ".join(task.passage_ids[f] for f in task.reader_fids(reader))
    return (
        f"{task.brief()}\n\nYour documents:\n\n{task.documents((reader,))}\n\n"
        f"You hold {len(task.reader_fids(reader))} passages: {held}. "
        "Return one finding for each."
    )


# ---------- sender: choose what to forward under the limit ----------

SENDER_SYSTEM = (
    "You are an analyst on a small investigation team. You have written findings from "
    "documents that only you can see. Another analyst has written findings from different "
    "documents. A lead investigator, who sees no documents, will decide the root cause "
    "using only the findings the two of you forward.\n\n"
    "You may forward at most {k} of your findings. Choose the ones that will most help "
    "the lead identify the true cause. Return the IDs of the findings you forward."
)


def sender_user(
    task: Task, reader: str, findings: list[dict], note: bool, background: str | None = None
) -> str:
    listed = "\n".join(f"{f['id']}: {f['text']}" for f in findings)
    parts = [_brief(task, background), f"Your documents:\n\n{task.documents((reader,))}"]
    if note:
        parts.append(f"Team coverage: {task.coverage_note(reader)}")
    parts.append(f"Your findings:\n{listed}")
    return "\n\n".join(parts)


# ---------- lead: answer from delivered findings only ----------

LEAD_SYSTEM = (
    "You are the lead investigator. Two analysts read documents you cannot see and "
    "forwarded some of their findings to you. You may not have received everything they "
    "found. Decide which candidate cause is true using only the findings below. "
    + _ANSWER_FORMAT
)


def lead_user(
    task: Task, delivered: list[dict], rng: random.Random, background: str | None = None
) -> str:
    """`delivered` items are {"reader": "A", "text": ...}. Order is randomized."""
    items = list(delivered)
    rng.shuffle(items)
    if items:
        body = "\n".join(
            f"Finding {i + 1} (Analyst {f['reader']}): {f['text']}" for i, f in enumerate(items)
        )
    else:
        body = "No findings were forwarded."
    return f"{_brief(task, background)}\n\nFindings forwarded to you:\n{body}"


# ---------- single agent reading documents directly ----------

SOLO_SYSTEM = (
    "You are an investigator. Decide which candidate cause is true using the documents "
    "below. " + _ANSWER_FORMAT
)


def solo_user(task: Task, readers) -> str:
    return f"{task.brief()}\n\nDocuments:\n\n{task.documents(readers)}"


# ---------- probe: what does this evidence rule out by itself ----------

PROBE_SYSTEM = (
    "You are checking evidence for an investigation. Given the candidate causes and a "
    "piece of evidence, list the candidate causes that the evidence clearly rules out "
    "when taken on its own. List a cause only if the evidence is incompatible with it. "
    "If the evidence rules out nothing, return an empty list."
)


def probe_user(task: Task, fids: list[str]) -> str:
    evidence = "\n".join(task.passages[f] for f in fids)
    return f"{task.brief()}\n\nEvidence:\n{evidence}"


# ---------- probe: which cause does this evidence favour, and how strongly ----------

SUPPORT_SCHEMA = _object(
    {
        "supports": {"type": "string", "enum": CAUSE_IDS + ["none"]},
        "strength": {"type": "integer"},
    }
)
SUPPORT_SYSTEM = (
    "You are checking evidence for an investigation. Given the candidate causes and a "
    "piece of evidence, say which single candidate cause the evidence most supports, or "
    "none if it favours no cause. Then rate how strongly it supports that cause, from 1 "
    "(barely) to 5 (very strongly, though short of proof). Use 0 if it supports none."
)
