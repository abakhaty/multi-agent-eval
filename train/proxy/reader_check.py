"""Does a stronger model read the training text bank the way the case plan says?
Runs the frozen reader prompt over a file of cases with Claude Haiku 5.5 and compares
each note's ruled-out set with the simulator's. Diagnostic for the text bank; a few cents.

    python train/proxy/reader_check.py --cases runs/train/preflight/cases-val.jsonl --out reader-haiku.jsonl
"""
import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from teamshare.llm import API_BASE_URL, KEY_VARIABLES  # noqa: E402
from teamshare.train import annotate  # noqa: E402
from teamshare.train.io import load_cases  # noqa: E402


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--n", type=int, default=60)
    parser.add_argument("--model", default="claude-haiku-5-5")
    args = parser.parse_args()
    from anthropic import AsyncAnthropic

    key = next(os.environ[k] for k in KEY_VARIABLES if os.environ.get(k))
    client = AsyncAnthropic(api_key=key, base_url=API_BASE_URL)
    gate = asyncio.Semaphore(12)
    usage = {"input": 0, "output": 0}

    async def read(case, item):
        causes = "\n".join(f"H{i + 1}: {t}" for i, t in enumerate(case.causes))
        user = f"{case.situation}\n\nCandidate causes (exactly one is true):\n{causes}\n\nEvidence:\n{item.text}"
        async with gate:
            r = await client.messages.create(model=args.model, max_tokens=900, system=annotate.SYSTEM,
                                             messages=[{"role": "user", "content": user}])
        text = "".join(b.text for b in r.content if b.type == "text")
        usage["input"] += r.usage.input_tokens
        usage["output"] += r.usage.output_tokens
        note, ruled, ok = annotate.parse_note(text, len(case.causes))
        return {"case": case.case_id, "eid": item.eid, "kind": item.kind, "truth": sorted(item.rules_out),
                "ruled": list(ruled), "ok": ok, "evidence": item.text, "note": note}

    cases = load_cases(args.cases)[: args.n]
    rows = await asyncio.gather(*(read(c, x) for c in cases for x in c.items()))
    Path(args.out).write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    by: dict[str, list[int]] = {}
    for r in rows:
        by.setdefault(r["kind"], []).append(int(r["ok"] and r["ruled"] == r["truth"]))
    print(json.dumps({"model": args.model, "items": len(rows),
                      "match": sum(map(sum, by.values())) / len(rows),
                      "by_kind": {k: [sum(v), len(v)] for k, v in by.items()}, "tokens": usage}))


if __name__ == "__main__":
    asyncio.run(main())
