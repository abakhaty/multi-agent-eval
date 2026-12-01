"""Prepare a run's cases offline, with reader notes written by a stronger frozen reader.

    python -m teamshare.train.prepare --config train/configs/pilot_team.json \\
        --out train/cases/pilot-team-s0 --structural

Why this exists. The first GPU preflight (2026-12-01) had the 4B base model write the
reader notes. It read suggestions and pair halves as eliminations, and 55% of its notes
matched the case plan. Notes are a fixed part of the environment, written once per
evidence item before any training, so they do not have to come from the model being
trained. This script generates exactly the cases the configuration would generate and
has Claude Haiku 5.5 write each note. The files travel with the code; no API key is
needed where training runs.

The reader sees one item at a time: the situation, the candidate causes and that item's
text. It never sees the case plan.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from dataclasses import replace
from pathlib import Path

from .annotate import SYSTEM, parse_note
from .cases import Case
from .io import build_split, save_cases

READER_MODEL = "claude-haiku-5-5"
PRICE_PER_MTOK = (0.10, 0.50)  # input, output, US dollars; prompts here are far below 100K tokens


async def annotate_with_claude(cases: list[Case], model: str = READER_MODEL, concurrency: int = 12,
                               client=None) -> tuple[list[Case], dict]:
    if client is None:
        from anthropic import AsyncAnthropic

        from ..llm import API_BASE_URL, KEY_VARIABLES

        key = next(os.environ[k] for k in KEY_VARIABLES if os.environ.get(k))
        client = AsyncAnthropic(api_key=key, base_url=API_BASE_URL, max_retries=6)
    gate = asyncio.Semaphore(concurrency)
    stats = {"items": 0, "calls": 0, "malformed_notes": 0, "input_tokens": 0, "output_tokens": 0}

    async def read(case: Case, item):
        causes = "\n".join(f"H{i + 1}: {t}" for i, t in enumerate(case.causes))
        user = f"{case.situation}\n\nCandidate causes (exactly one is true):\n{causes}\n\nEvidence:\n{item.text}"
        note, ruled, ok = "", (), False
        for _ in range(2):  # one retry for a malformed reply
            async with gate:
                reply = await client.messages.create(model=model, max_tokens=900, system=SYSTEM,
                                                     messages=[{"role": "user", "content": user}])
            stats["calls"] += 1
            stats["input_tokens"] += reply.usage.input_tokens
            stats["output_tokens"] += reply.usage.output_tokens
            text = "".join(block.text for block in reply.content if block.type == "text")
            note, ruled, ok = parse_note(text, len(case.causes))
            if ok:
                break
        stats["items"] += 1
        stats["malformed_notes"] += not ok
        # A malformed note falls back to the bare text with nothing ruled out.
        return replace(item, note=note or item.text, note_rules_out=ruled, note_source=f"model:{model}")

    async def one(case: Case) -> Case:
        holdings = [await asyncio.gather(*(read(case, x) for x in held)) for held in case.holdings]
        return replace(case, holdings=tuple(tuple(h) for h in holdings))

    done = list(await asyncio.gather(*(one(c) for c in cases)))
    items = [x for c in done for x in c.items()]
    stats["note_matches_simulator"] = sum(set(x.note_rules_out) == set(x.rules_out) for x in items) / max(1, len(items))
    by_kind: dict[str, list[int]] = {}
    for x in items:
        by_kind.setdefault(x.kind, []).append(int(set(x.note_rules_out) == set(x.rules_out)))
    stats["match_by_kind"] = {k: [sum(v), len(v)] for k, v in sorted(by_kind.items())}
    stats["cost_usd"] = round((stats["input_tokens"] * PRICE_PER_MTOK[0]
                               + stats["output_tokens"] * PRICE_PER_MTOK[1]) / 1e6, 4)
    return done, stats


def planned(cfg, structural: bool, per_suite: int = 60, team4: int = 30, seed: int = 2026) -> dict[str, list[Case]]:
    """File name -> the cases a run with this configuration generates. The structural
    suites use the same counts and seed as rl.evaluate_structural."""
    files = {f"cases-{split}.jsonl": build_split(split, count, cfg.n_agents, cfg.seed)
             for split, count in (("train", cfg.train_cases), ("val", cfg.val_cases), ("test", cfg.test_cases))}
    if structural:
        from .structures import STRUCTURES, build_structural

        files["cases-structural-familiar.jsonl"] = build_split("train", per_suite, 2, seed)
        files["cases-structural-familiar-new-types.jsonl"] = build_split("test", per_suite, 2, seed)
        for name in STRUCTURES:
            files[f"cases-structural-{name}.jsonl"] = build_structural(name, per_suite, seed)
        files["cases-structural-four-investigators.jsonl"] = build_split("train", team4, 4, seed)
    return files


async def main_async(args) -> None:
    from .rl import Config

    cfg = Config(**json.loads(Path(args.config).read_text()))
    out = Path(args.out)
    summary = {"config": args.config, "reader": args.model, "files": {}}
    for name, cases in planned(cfg, args.structural).items():
        if (out / name).exists() and not args.force:
            print(f"{name}: exists, skipped")
            continue
        done, stats = await annotate_with_claude(cases, args.model, args.concurrency)
        save_cases(done, out / name)
        summary["files"][name] = stats
        print(name, json.dumps(stats), flush=True)
    summary["cost_usd"] = round(sum(s["cost_usd"] for s in summary["files"].values()), 4)
    if summary["files"]:
        (out / "prepare.json").write_text(json.dumps(summary, indent=2))
    print("total cost_usd", summary["cost_usd"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--structural", action="store_true", help="also prepare the held-out structure suites")
    parser.add_argument("--model", default=READER_MODEL)
    parser.add_argument("--concurrency", type=int, default=12)
    parser.add_argument("--force", action="store_true")
    asyncio.run(main_async(parser.parse_args()))


if __name__ == "__main__":
    main()
