"""Scripted policies and leads, for tests and as labelled reference points.

Each one states what it is allowed to know. Anything marked ORACLE uses simulator
metadata and is a reference, never a fair competitor to a trained policy.
"""

from __future__ import annotations

import json
import random

from .cases import HUNCH, oracle_set, remaining
from .env import Episode


def _say(action: dict) -> str:
    return json.dumps(action)


def _first_unread(episode: Episode, agent) -> str | None:
    held = episode.case.holdings[agent.index]
    return next((f"S{i + 1}" for i in range(len(held)) if f"S{i + 1}" not in agent.inspected), None)


def oracle_policy(messages, episode: Episode) -> str:
    """ORACLE REFERENCE. Knows the whole case, including which suggestions are right.
    Reads and posts exactly the items in `cases.oracle_set`."""
    agent = episode.agents[episode.current]
    wanted = oracle_set(episode.case)
    held = episode.case.holdings[agent.index]
    for i, item in enumerate(held):
        label = f"S{i + 1}"
        if item.eid in wanted and label not in agent.inspected:
            return _say({"action": "inspect", "source": label})
    posted = {p["source"] for p in episode.board if p["agent"] == agent.index}
    for i, item in enumerate(held):
        label = f"S{i + 1}"
        if item.eid in wanted and label not in posted and agent.sends_left > 0:
            ruled = set(item.rules_out)
            # The second half of a pair to reach the board declares what the two rule
            # out together, as any investigator who can read the board may.
            on_board = {x.eid for x in episode.case.items()} & {p["eid"] for p in episode.board}
            if item.pair is not None and any(
                    x.pair == item.pair and x.eid in on_board and x.kind == item.kind
                    for x in episode.case.items() if x.eid != item.eid):
                ruled.add(item.pair)
            return _say({"action": "send", "source": label, "finding": item.text,
                         "rules_out": [episode.cause(c) for c in sorted(ruled)]})
    return _say({"action": "pass"})


def note_rule_policy(messages, episode: Episode) -> str:
    """Fair rule. Uses only what an investigator can see: it reads every source, then
    posts by the frozen reader notes, most causes ruled out first, skipping causes the
    board or its own earlier posts already cover. It never posts a finding whose note
    rules nothing out, so it cannot complete a pair or pass on a suggestion."""
    agent = episode.agents[episode.current]
    unread = _first_unread(episode, agent)
    if unread:
        return _say({"action": "inspect", "source": unread})
    covered = {c for p in episode.board for c in p["rules_out"]}
    posted = {p["source"] for p in episode.board if p["agent"] == agent.index}
    best, gain = None, 0
    for i, item in enumerate(episode.case.holdings[agent.index]):
        label = f"S{i + 1}"
        claimed = {episode.cause(c) for c in item.note_rules_out}
        if label not in posted and len(claimed - covered) > gain:
            best, gain = (label, item), len(claimed - covered)
    if best and agent.sends_left > 0:
        label, item = best
        ruled = [episode.cause(c) for c in item.note_rules_out]
        return _say({"action": "send", "source": label, "finding": item.note, "rules_out": ruled})
    return _say({"action": "pass"})


def random_policy(seed: int = 0):
    """Uniformly random among a few well-formed actions. A floor, and a fuzz test."""
    rng = random.Random(seed)

    def policy(messages, episode: Episode) -> str:
        agent = episode.agents[episode.current]
        options = [{"action": "pass"}]
        unread = _first_unread(episode, agent)
        if unread:
            options.append({"action": "inspect", "source": unread})
        for label in agent.inspected:
            options.append({"action": "send", "source": label, "finding": "see source", "rules_out": []})
        others = [episode.name(i) for i in range(episode.case.n_agents) if i != agent.index]
        options.append({"action": "request", "to": rng.choice(others), "about": episode.cause(0)})
        for request in episode.requests:
            if request["to"] == agent.index and not request["answered"]:
                options.append({"action": "reply", "request": request["id"], "source": None, "finding": ""})
        return _say(rng.choice(options))

    return policy


def reference_lead(seed: int = 0):
    """ORACLE REFERENCE lead. Reads delivered items with simulator truth: rules causes
    out at face value, follows the most-suggested remaining cause, else guesses."""
    rng = random.Random(seed)

    def lead(messages, episode: Episode) -> str:
        items = episode.delivered()
        left = remaining(episode.case, items)
        votes = {c: sum(x.kind == HUNCH and x.suggests == c for x in items) for c in left}
        top = max(votes.values(), default=0)
        pool = [c for c, v in votes.items() if v == top] if top else sorted(left)
        pick = rng.choice(pool) if pool else rng.randrange(len(episode.case.causes))
        return json.dumps({"cause": episode.cause(pick), "confidence": 1 / max(1, len(pool))})

    return lead
