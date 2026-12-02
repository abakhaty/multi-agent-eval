"""Write the frozen reader note for every evidence item in a set of cases.

    python -m teamshare.train.annotate --cases cases.jsonl --out annotated.jsonl \\
        --base-url http://localhost:8000/v1 --model Qwen/Qwen3-4B-Instruct-2507

A frozen model reads each item by itself and says what it establishes and which
candidate causes it rules out. The note is written once, before any redistribution, and
travels with the item. Investigators see the note; they never see simulator metadata.
The same notes feed the rule-based baseline, so model and rule work from equal inputs.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace

from .cases import Case
from .io import load_cases, save_cases
from .llm import Chat, parallel

SYSTEM = (
    "You are reading one piece of evidence for an investigation. Say in one or two "
    "sentences what it establishes. Then list the candidate causes it rules out when "
    "taken entirely on its own. List a cause only if this evidence alone is incompatible "
    "with it. Many pieces of evidence rule out nothing on their own. Reply with one JSON "
    'object and nothing else: {"note": "...", "rules_out": ["H2"]}'
)


def parse_note(text: str, n_causes: int) -> tuple[str, tuple[int, ...], bool]:
    """Returns (note, causes ruled out, whether the output was well formed)."""
    try:
        data = json.loads(text[text.index("{") : text.rindex("}") + 1])
        note = str(data["note"]).strip()
        ruled = sorted({int(h[1:]) - 1 for h in data.get("rules_out", []) if h[:1] == "H" and h[1:].isdigit()})
        if note and all(0 <= c < n_causes for c in ruled):
            return note[:500], tuple(ruled), True
    except (ValueError, KeyError, TypeError):
        pass
    return "", (), False


def annotate_case(case: Case, chat: Chat) -> tuple[Case, int]:
    causes = "\n".join(f"H{i + 1}: {text}" for i, text in enumerate(case.causes))
    bad = 0
    holdings = []
    for held in case.holdings:
        row = []
        for item in held:
            user = f"{case.situation}\n\nCandidate causes (exactly one is true):\n{causes}\n\nEvidence:\n{item.text}"
            text = chat([{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
                        tag={"case": case.case_id, "eid": item.eid, "role": "reader"})
            note, ruled, ok = parse_note(text, len(case.causes))
            bad += not ok
            # A malformed note falls back to the bare text with nothing ruled out.
            row.append(replace(item, note=note or item.text, note_rules_out=ruled,
                               note_source=f"model:{chat.model}"))
        holdings.append(tuple(row))
    return replace(case, holdings=tuple(holdings)), bad


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cases", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--log", default=None)
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()
    chat = Chat(args.base_url, args.model, args.log, temperature=0.0, max_tokens=200)
    results = parallel(lambda c: annotate_case(c, chat), load_cases(args.cases), args.workers)
    cases = [c for c, _ in results]
    save_cases(cases, args.out)
    items = [x for c in cases for x in c.items()]
    exact = sum(set(x.note_rules_out) == set(x.rules_out) for x in items)
    by_kind: dict[str, list[int]] = {}
    for x in items:
        by_kind.setdefault(x.kind, []).append(int(set(x.note_rules_out) == set(x.rules_out)))
    print(json.dumps({
        "cases": len(cases), "items": len(items), "malformed_notes": sum(b for _, b in results),
        "note_matches_simulator": exact / len(items),
        "note_matches_simulator_by_kind": {k: sum(v) / len(v) for k, v in sorted(by_kind.items())},
        "calls": chat.calls, "prompt_tokens": chat.prompt_tokens, "completion_tokens": chat.completion_tokens,
    }, indent=2))


if __name__ == "__main__":
    main()
