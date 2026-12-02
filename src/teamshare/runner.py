"""Run every condition for one task (protocol section 4)."""

from __future__ import annotations

import asyncio
import random
from dataclasses import dataclass

from . import agents
from .llm import Caller
from .structure import READERS, local_rule_mask, oracle_mask
from .task import Task


@dataclass
class RunConfig:
    model: str = "claude-haiku-5-5"
    effort: str | None = None  # None uses the model's default
    k: int = 2
    lead_reps: int = 3
    random_patterns: int = 16
    solo_all_reps: int = 5
    solo_half_reps: int = 3
    exhaustive: bool = False  # audit tasks: every pattern instead of a random sample
    exhaustive_reps: int = 6
    seed: int = 0


async def extract_findings(caller: Caller, task: Task, cfg: RunConfig) -> dict[str, dict] | None:
    """Each reader writes one finding per passage, once. Returns finding key ->
    {"reader", "fid", "id", "text", "rules_out"}, or None if a reader fails three times."""
    findings: dict[str, dict] = {}
    for reader in READERS:
        wanted = {task.passage_ids[f] for f in task.reader_fids(reader)}
        ok = None
        for attempt in range(3):
            record = await caller.call(
                {"task": task.task_id, "role": "reader", "reader": reader, "attempt": attempt},
                model=cfg.model,
                system=agents.READER_SYSTEM,
                user=agents.reader_user(task, reader),
                schema=agents.READER_SCHEMA,
                effort=cfg.effort,
            )
            if record["valid"]:
                got = [f["passage_id"].strip("[]") for f in record["parsed"]["findings"]]
                if sorted(got) == sorted(wanted):
                    ok = record["parsed"]["findings"]
                    break
        if ok is None:
            return None
        by_pid = {f["passage_id"].strip("[]"): f for f in ok}
        for position, fid in enumerate(task.reader_fids(reader)):
            item = by_pid[task.passage_ids[fid]]
            findings[f"{reader}:{fid}"] = {
                "reader": reader,
                "fid": fid,
                "id": f"F{position + 1}",
                "text": item["text"],
                "rules_out": item["rules_out"],
            }
    return findings


async def _lead(caller, task, cfg, findings, mask, condition, rep, extra=None, background=None):
    structure = task.structure
    delivered = [findings[key] for key in structure.keys_of(mask)]
    key = {"task": task.task_id, "role": "lead", "condition": condition, "mask": mask, "rep": rep}
    key.update(extra or {})
    order_rng = random.Random(f"{cfg.seed}:{task.task_id}:{condition}:{mask}:{rep}:{extra}")
    return await caller.call(
        key,
        model=cfg.model,
        system=agents.LEAD_SYSTEM,
        user=agents.lead_user(task, delivered, order_rng, background),
        schema=agents.ANSWER_SCHEMA,
        effort=cfg.effort,
    )


async def _chosen(caller, task, cfg, findings, note: bool, rep: int, background=None, extra=None):
    """Model-chosen sharing: each reader picks at most k findings, then the lead answers."""
    structure = task.structure
    mask = 0
    for reader in READERS:
        own = [f for f in findings.values() if f["reader"] == reader]
        record = await caller.call(
            {
                "task": task.task_id,
                "role": "sender",
                "reader": reader,
                "note": note,
                "rep": rep,
                **(extra or {}),
            },
            model=cfg.model,
            system=agents.SENDER_SYSTEM.format(k=cfg.k),
            user=agents.sender_user(task, reader, own, note, background),
            schema=agents.SENDER_SCHEMA,
            effort=cfg.effort,
        )
        picked = record["parsed"]["forward"] if record["valid"] else []
        by_id = {f["id"]: f for f in own}
        # Unknown IDs are dropped; anything beyond the limit is cut off in the order given.
        keep = [by_id[i] for i in dict.fromkeys(picked) if i in by_id][: cfg.k]
        mask |= structure.mask_of(f"{reader}:{f['fid']}" for f in keep)
    return await _lead(
        caller, task, cfg, findings, mask, "chosen", rep, {"note": note, **(extra or {})}, background
    )


async def _solo(caller, task, cfg, readers, condition, rep):
    return await caller.call(
        {"task": task.task_id, "role": "solo", "condition": condition, "rep": rep},
        model=cfg.model,
        system=agents.SOLO_SYSTEM,
        user=agents.solo_user(task, readers),
        schema=agents.ANSWER_SCHEMA,
        effort=cfg.effort,
    )


def random_masks(task: Task, cfg: RunConfig) -> list[int]:
    """Fair coin flip per finding, independent across findings and patterns."""
    rng = random.Random(f"{cfg.seed}:{task.task_id}:patterns")
    return [rng.getrandbits(task.structure.n) for _ in range(cfg.random_patterns)]


def planned_calls(cfg: RunConfig, n_findings: int = 8) -> int:
    """Model calls per task, not counting generation, probes, or reader retries."""
    patterns = (1 << n_findings) * cfg.exhaustive_reps if cfg.exhaustive else (
        cfg.random_patterns * cfg.lead_reps
    )
    fixed = 3 * cfg.lead_reps  # none, full, oracle
    # Two instructions. Model-chosen: two senders and one lead. Rule-based: one lead.
    chosen = 2 * cfg.lead_reps * (3 + 1)
    solo = cfg.solo_all_reps + 2 * cfg.solo_half_reps
    return 2 + patterns + fixed + chosen + solo


async def run_task(caller: Caller, task: Task, cfg: RunConfig) -> bool:
    """Run all conditions. Returns False if reader extraction failed."""
    findings = await extract_findings(caller, task, cfg)
    if findings is None:
        return False
    structure = task.structure
    full = (1 << structure.n) - 1
    jobs = []
    for rep in range(cfg.lead_reps):
        jobs.append(_lead(caller, task, cfg, findings, 0, "none", rep))
        jobs.append(_lead(caller, task, cfg, findings, full, "full", rep))
        jobs.append(_lead(caller, task, cfg, findings, oracle_mask(structure, cfg.k), "oracle", rep))
        for note in (False, True):
            jobs.append(_chosen(caller, task, cfg, findings, note, rep))
            rule_rng = random.Random(f"{cfg.seed}:{task.task_id}:rule:{note}:{rep}")
            rule = local_rule_mask(structure, cfg.k, note, rule_rng)
            jobs.append(_lead(caller, task, cfg, findings, rule, "rule", rep, {"note": note}))
    if cfg.exhaustive:
        for mask in range(1 << structure.n):
            for rep in range(cfg.exhaustive_reps):
                jobs.append(_lead(caller, task, cfg, findings, mask, "randomized", rep))
    else:
        for index, mask in enumerate(random_masks(task, cfg)):
            for rep in range(cfg.lead_reps):
                jobs.append(
                    _lead(caller, task, cfg, findings, mask, "randomized", rep, {"draw": index})
                )
    for rep in range(cfg.solo_all_reps):
        jobs.append(_solo(caller, task, cfg, READERS, "solo_all", rep))
    for reader in READERS:
        for rep in range(cfg.solo_half_reps):
            jobs.append(_solo(caller, task, cfg, (reader,), f"solo_half_{reader}", rep))
    await asyncio.gather(*jobs)
    return True
