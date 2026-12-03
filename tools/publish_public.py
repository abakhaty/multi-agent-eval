#!/usr/bin/env python3
"""Assemble the public repository from this one.

    python tools/publish_public.py /path/to/hunch-or-proof-multi-agent-framework

Copies a fixed list of paths, rewrites a few links, removes infrastructure identifiers
from the documents, and then refuses to finish if any forbidden pattern is still
present anywhere in the output. Raw model-call logs, host records, the operating
runbook, remote-access helpers and internal notes are never copied.
"""

from __future__ import annotations

import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# source (file or directory) -> destination in the public repository
COPY = {
    "LICENSE": "LICENSE",
    "framework/README.md": "README.md",
    "framework/TUTORIAL.md": "TUTORIAL.md",
    "AUTHORS.md": "AUTHORS.md",
    "framework/skill": "skill",
    "framework/validation": "validation",
    "site/index.html": "docs/index.html",
    "site/appendix.html": "docs/appendix.html",
    "docs/writeup.md": "writeups/study-1-measuring.md",
    "docs/writeup-training.md": "writeups/study-2-training.md",
    "docs/protocol.md": "writeups/protocol.md",
    "docs/followup-2026-11-30.md": "writeups/followup-2026-11-30.md",
    "docs/training/protocol.md": "writeups/training/protocol.md",
    "docs/training/decisions.md": "writeups/training/decisions.md",
    "docs/training/pilot-report.md": "writeups/training/pilot-report.md",
    "docs/training/comparison-report.md": "writeups/training/comparison-report.md",
    "docs/training/sitting-1-review.md": "writeups/training/sitting-1-review.md",
    "src": "research/src",
    "tests": "research/tests",
    "pyproject.toml": "research/pyproject.toml",
    "train/configs": "research/train/configs",
    "train/cases": "research/train/cases",
    "train/proxy": "research/train/proxy",
    "train/requirements.resolved.txt": "research/train/requirements.resolved.txt",
    "site/template.html": "research/site/template.html",
    "site/main.template.html": "research/site/main.template.html",
    "site/data.json": "research/site/data.json",
    "runs": "research/runs",
}
# never copied, wherever they sit under a copied directory
SKIP = [
    re.compile(r"(^|/)calls[^/]*\.jsonl$"),  # raw model-call logs
    re.compile(r"(^|/)runs/train/host(/|$)"),  # host records
    re.compile(r"(^|/)(stdout|eval-stdout|evals-driver|run)\.log$"), re.compile(r"\.log$"),
    re.compile(r"(^|/)sitting-\d-logs(/|$)"), re.compile(r"(^|/)__pycache__(/|$)"), re.compile(r"\.pyc$"),
    re.compile(r"(^|/)\.pytest_cache(/|$)"), re.compile(r"(^|/)rejected\.jsonl$"),
]
# rewritten in copied text files
REWRITE = [
    (re.compile(r"i-0[0-9a-f]{16}"), "the training instance"),
    (re.compile(r"session_01[0-9A-Za-z]{16,}"), "a Claude session"),
    (re.compile(r"cse_01[0-9A-Za-z]{16,}"), "a Claude session"),
    (re.compile(r"trig_01[0-9A-Za-z]{16,}"), "a scheduled task"),
    (re.compile(r"us-east-2[a-c]?"), "one AWS region"),
    (re.compile(r"/home/ec2-user/hop/"), ""),
    (re.compile(r"`docs/training/runbook\.md`"), "the operating runbook (not published)"),
    (re.compile(r"`runs/train/host/[^`]*`"), "the sitting record (not published)"),
    (re.compile(r"`train/remote/[^`]*`"), "a remote-access helper (not published)"),
    (re.compile(r"`docs/CONTEXT\.md`"), "internal notes (not published)"),
    (re.compile(r" by the harness's arithmetic, and about 450\s+dollars of idle instance time as reported by the user\."),
     " by the harness's arithmetic."),
]
LINKS = {  # per destination file: (old, new)
    # framework/README.md is written to be correct where it sits in this repository;
    # these put its links and its description of the layout into the public layout.
    "README.md": [
        ("(../site/index.html)", "(docs/index.html)"), ("(../site/appendix.html)", "(docs/appendix.html)"),
        ("(../docs/writeup.md)", "(writeups/study-1-measuring.md)"),
        ("(../docs/writeup-training.md)", "(writeups/study-2-training.md)"),
        ("(../AUTHORS.md)", "(AUTHORS.md)"), ("(../LICENSE)", "(LICENSE)"),
        ("| `../site/` |", "| `docs/` |"), ("| `../docs/` |", "| `writeups/` |"),
        ("| `../src/`, `../runs/`, `../train/` | Research source, results and configurations |",
         "| `research/` | Source code, tests, configurations and result files for both studies |"),
        ("""This directory contains the reusable skill and its recorded-case validation. The
parent research repository contains the source code, result files, episode records,
case files and raw model-call logs under `../runs/`, along with the commit history
and training records. Trained adapters are not included.""",
         """Raw model-call logs (about 180 MB) are not included, to keep this repository small.
They are in the research repository,
[abakhaty/multi-agent-eval](https://github.com/abakhaty/multi-agent-eval), under `runs/`,
along with the full commit history and the record of each training run. The result
files, episode records and case files are here. Trained adapters are in neither."""),
    ],
    "writeups/study-1-measuring.md": [("(protocol.md)", "(protocol.md)"), ("(writeup-training.md)", "(study-2-training.md)"),

                                       ("`site/index.html`", "[`docs/appendix.html`](../docs/appendix.html)")],
    "writeups/study-2-training.md": [("(writeup.md)", "(study-1-measuring.md)"),
                                      ("`site/index.html`", "[`docs/appendix.html`](../docs/appendix.html)")],
    "writeups/followup-2026-11-30.md": [("(training/runbook.md)", "(training/protocol.md)")],
    "writeups/training/comparison-report.md": [("(../writeup-training.md)", "(../study-2-training.md)")],
}
# the output must contain none of these
FORBIDDEN = [
    re.compile(r"i-0[0-9a-f]{16}"), re.compile(r"\b\d{12}\b(?=.*(aws|arn|account))", re.I), re.compile(r"arn:aws:"),
    re.compile(r"hunch-runner"), re.compile(r"session_01[0-9A-Za-z]{10,}"), re.compile(r"trig_01[0-9A-Za-z]{10,}"),
    re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"), re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    re.compile(r"BEGIN [A-Z ]*PRIVATE KEY"), re.compile(r"sk-ant-[A-Za-z0-9]"), re.compile(r"AKIA[0-9A-Z]{12,}"),
    re.compile(r"claude\.ai/(code/)?(artifact|session)"),
]
ALLOWED_MATCHES = {"noreply@anthropic.com"}
TEXT = {".md", ".py", ".json", ".jsonl", ".html", ".toml", ".txt", ".yaml", ".yml", ".sh", ".cfg", ""}


def skipped(rel: str) -> bool:
    return any(p.search(rel) for p in SKIP)


def main() -> None:
    out = Path(sys.argv[1]).resolve()
    assert (out / ".git").exists(), f"{out} is not a git checkout"
    for child in out.iterdir():  # replace everything except the git directory
        if child.name != ".git":
            shutil.rmtree(child) if child.is_dir() else child.unlink()
    copied = 0
    for src, dst in COPY.items():
        source = ROOT / src
        files = [source] if source.is_file() else sorted(p for p in source.rglob("*") if p.is_file())
        for path in files:
            rel = path.relative_to(ROOT).as_posix()
            if skipped(rel):
                continue
            target = out / dst if source.is_file() else out / dst / path.relative_to(source)
            target.parent.mkdir(parents=True, exist_ok=True)
            if path.suffix in TEXT:
                text = path.read_text(errors="replace")
                if path.suffix in (".md", ".txt"):
                    for pattern, replacement in REWRITE:
                        text = pattern.sub(replacement, text)
                    for old, new in LINKS.get(target.relative_to(out).as_posix(), []):
                        if old != new and old not in text:
                            sys.exit(f"{rel}: expected text not found for the public copy: {old[:70]!r}")
                        text = text.replace(old, new)
                target.write_text(text)
            else:
                shutil.copy2(path, target)
            copied += 1
    (out / ".gitignore").write_text("__pycache__/\n*.pyc\n.pytest_cache/\n*.egg-info/\n.venv/\naudit.json\n")
    problems = []
    for path in sorted(p for p in out.rglob("*") if p.is_file() and ".git" not in p.parts):
        if path.suffix not in TEXT:
            continue
        text = path.read_text(errors="replace")
        if path.name.startswith("requirements"):  # package versions look like addresses
            text = re.sub(r"==[0-9.]+", "", text)
        for pattern in FORBIDDEN:
            for match in pattern.finditer(text):
                if match.group(0) not in ALLOWED_MATCHES:
                    problems.append(f"{path.relative_to(out)}: {pattern.pattern} -> {match.group(0)[:60]}")
                    break
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file() and ".git" not in p.parts)
    print(f"{copied} files, {size / 1e6:.1f} MB")
    if problems:
        print(f"REFUSED: {len(problems)} forbidden matches")
        print("\n".join(problems[:40]))
        sys.exit(1)
    print("clean: no forbidden pattern in the output")


if __name__ == "__main__":
    main()
