"""CPU PROXY CHECK, not a result. Runs prompts from the training environment through a
quantized (Q8_0 GGUF) copy of the base model with llama.cpp, to see whether a prompt
change is worth GPU time. Quantization and a different runtime mean numbers here are
indicative only; gates are judged on the GPU run.

    python train/proxy/cpu_proxy.py --gguf MODEL.gguf --cases runs/train/preflight/cases-val.jsonl \
        --what full_old,full_new,oracle_new --n 20 --out proxy.jsonl
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from teamshare.train import annotate, baseline, env  # noqa: E402
from teamshare.train.io import load_cases  # noqa: E402
from teamshare.train.policies import oracle_policy  # noqa: E402

OLD_FORMAT = 'Reply with one JSON object: {"cause": "H1", "confidence": 0.0}'


def old(system: str) -> str:
    return system.replace(env.ANSWER_FORMAT, OLD_FORMAT)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gguf", required=True)
    parser.add_argument("--cases", required=True)
    parser.add_argument("--what", default="full_old,full_new,oracle_new")
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--out", required=True)
    parser.add_argument("--reader-system", default=None, help="file with an alternative reader prompt")
    args = parser.parse_args()
    from llama_cpp import Llama

    llm = Llama(args.gguf, n_ctx=4096, n_threads=4, verbose=False)
    cases = load_cases(args.cases)[: args.n]
    # Lead and full-evidence prompts never show reader notes, so cases without model
    # notes can be used for those checks by filling the field from the plan.
    from teamshare.train.cases import with_simulator_notes
    cases = [c if all(x.note_source.startswith('model') for x in c.items()) else with_simulator_notes(c)
             for c in cases]
    out = Path(args.out).open("a")

    def ask(messages, max_tokens):
        r = llm.create_chat_completion(messages=messages, max_tokens=max_tokens, temperature=0.0)
        return r["choices"][0]["message"]["content"]

    for what in args.what.split(","):
        scores, started = [], time.time()
        if what.startswith("reader"):
            system = Path(args.reader_system).read_text().strip() if what == "reader_alt" else annotate.SYSTEM
            by_kind: dict[str, list[int]] = {}
            for case in cases:
                causes = "\n".join(f"H{i + 1}: {t}" for i, t in enumerate(case.causes))
                for item in case.items():
                    user = f"{case.situation}\n\nCandidate causes (exactly one is true):\n{causes}\n\nEvidence:\n{item.text}"
                    text = ask([{"role": "system", "content": system}, {"role": "user", "content": user}], 220)
                    note, ruled, ok = annotate.parse_note(text, len(case.causes))
                    hit = int(ok and set(ruled) == set(item.rules_out))
                    by_kind.setdefault(item.kind, []).append(hit)
                    scores.append(hit)
                    out.write(json.dumps({"what": what, "case": case.case_id, "eid": item.eid, "kind": item.kind,
                                          "truth": list(item.rules_out), "ruled": list(ruled), "ok": ok, "text": text}) + "\n")
                    out.flush()
            summary = {k: [sum(v), len(v)] for k, v in by_kind.items()}
        else:
            for case in cases:
                episode = env.Episode(case, 0, allow_simulator_notes=True)
                if what.startswith("full"):
                    messages = baseline.full_evidence_prompt(case)
                else:
                    while not episode.done:
                        episode.act(oracle_policy(episode.observe(), episode))
                    if what.startswith("oraclepair"):
                        # The second half of a pair to reach the board declares what the
                        # pair rules out, as an investigator who can see the first half could.
                        items = {x.eid: x for x in case.items()}
                        seen = set()
                        for post in episode.board:
                            target = items[post["eid"]].pair
                            if target is not None and target in seen:
                                post["rules_out"] = [episode.cause(target)]
                            if target is not None:
                                seen.add(target)
                    messages = episode.lead_prompt()
                if what.endswith("old"):
                    messages = [{"role": "system", "content": old(messages[0]["content"])}, messages[1]]
                text = ask(messages, 40 if what.endswith("old") else 300)
                score = episode.score(text)
                scores.append(score)
                out.write(json.dumps({"what": what, "case": case.case_id, "open": case.open, "score": score,
                                      "text": text}) + "\n")
                out.flush()
            closed = [s for s, c in zip(scores, cases) if not c.open]
            summary = {"closed": [sum(closed), len(closed)]}
        print(json.dumps({"what": what, "n": len(scores), "mean": sum(scores) / len(scores), **summary,
                          "seconds": round(time.time() - started)}), flush=True)


if __name__ == "__main__":
    main()
