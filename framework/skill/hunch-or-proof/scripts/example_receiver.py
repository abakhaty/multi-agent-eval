#!/usr/bin/env python3
"""Template receiver for handoff_audit.py. Replace the prompt with your real one.

Reads {"task": {...}, "items": [...]} on stdin and prints the decision as the last line
of stdout. Uses the Anthropic SDK (`pip install anthropic`, ANTHROPIC_API_KEY set). To
audit a receiver built on something else, keep the stdin and stdout shape and swap the
call.
"""

import json
import os
import sys

import anthropic

# Set RECEIVER_MODEL to the model your receiver runs on in production.
MODEL = os.environ.get("RECEIVER_MODEL", "claude-sonnet-5-5")
# Generous on purpose: a reply cut off before its last line has no decision in it.
MAX_TOKENS = int(os.environ.get("RECEIVER_MAX_TOKENS", "4000"))

# Your receiver's own instructions go here, unchanged, so the audit measures the system
# you run. The last sentence is the only addition: it makes the decision comparable.
SYSTEM = (
    "You decide between the options described in the task, using only the items you are "
    "given. Before you decide, list each option and say whether the items rule it out, "
    "and by which item. Use hunches only to choose among options that are still standing. "
    "End with one line of the form DECISION: <option name>."
)


def main() -> None:
    payload = json.load(sys.stdin)
    items = "\n".join(
        f"- [{item.get('label', 'unlabelled')}] from {item.get('sender', 'unknown')}: {item['text']}"
        for item in payload["items"]
    ) or "(no items were passed on)"
    user = f"{payload['task'].get('context', '')}\n\nItems passed to you:\n{items}"
    reply = anthropic.Anthropic().messages.create(
        model=MODEL, max_tokens=MAX_TOKENS, system=SYSTEM, messages=[{"role": "user", "content": user}]
    )
    text = "".join(block.text for block in reply.content if block.type == "text")
    decision = next((line.split(":", 1)[1] for line in reversed(text.splitlines())
                     if line.strip().upper().startswith("DECISION:")), "no decision")
    # "no decision" is counted by the audit and flagged if it is common.
    print(text)
    print(decision.strip())


if __name__ == "__main__":
    main()
