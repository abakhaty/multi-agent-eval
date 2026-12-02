"""A multi-round team episode.

Investigators act in turn. Each has its own conversation history and sees only its own
evidence, the shared board, and messages addressed to it. A fixed lead reads the board
at the end and names a cause. An independent check against the case's true cause gives
the team reward.

Design rules enforced here:
  * No simulator metadata reaches an actor's prompt. Actors see item text and the
    frozen reader note; never `rules_out`, `suggests`, `kind`, or the true cause.
  * An episode can be snapshotted and forked at any decision point, with every piece of
    state restored: histories, board, inbox, budgets, turn pointer, and randomness.
    Counterfactual credit replays from a fork; it never deletes a message while keeping
    what followed from it.
"""

from __future__ import annotations

import copy
import json
import re
import random
from dataclasses import dataclass, field

from .cases import Case, Item, ideal_value

ACTIONS = ("inspect", "send", "request", "reply", "pass")

SYSTEM = (
    "You are investigator {me} on a team of {n} investigators ({team}). A lead will "
    "decide which candidate cause is true using only the findings posted to the shared "
    "board. You hold evidence sources that nobody else can see.\n\n"
    "Each turn, reply with exactly one JSON object and nothing else:\n"
    '  {{"action": "inspect", "source": "S2"}}  read one of your sources\n'
    '  {{"action": "send", "source": "S2", "finding": "...", "rules_out": ["H3"]}}  post a '
    "finding from a source you have read; list the causes it rules out, alone or "
    "together with a finding already on the board, or []\n"
    '  {{"action": "request", "to": "I2", "about": "H4"}}  ask a teammate what they hold '
    "about one cause\n"
    '  {{"action": "reply", "request": "R1", "source": "S1", "finding": "..."}}  answer a '
    'request privately from a source you have read, or use "source": null\n'
    '  {{"action": "pass"}}\n\n'
    "You have {rounds} turns, may post at most {sends} findings and make at most "
    "{requests} requests. Posts are limited, so choose what will most help the lead."
)

# The lead reasons in the open before it answers. In the first GPU preflight
# (2026-12-01) the lead had to reply with the JSON object alone, 40 tokens, and scored
# 0.57 on closed cases even when the board held a complete set of eliminations.
ANSWER_FORMAT = (
    "Reply in exactly this form and nothing else. One line for each candidate cause, in "
    "order, either 'H1: ruled out' or 'H1: not ruled out', followed by a reason of at "
    "most ten words. Then a last line with one JSON object: "
    '{"cause": "H1", "confidence": 0.0}'
)
LEAD_SYSTEM = (
    "You are the lead investigator. Decide which candidate cause is true using only "
    "the findings on the board. Some findings rule causes out; some only suggest a "
    "cause. " + ANSWER_FORMAT
)


def parse_answer(text: str) -> str | None:
    """The cause named by the last JSON object in a reply, or None."""
    for found in reversed(re.findall(r"\{[^{}]*\}", text)):
        try:
            cause = json.loads(found).get("cause")
        except (ValueError, AttributeError):
            continue
        if isinstance(cause, str):
            return cause.strip()
    return None


# PROMPTED BASELINE ONLY (added 2026-11-30, before any GPU run). A plain-language version
# of the scripted note rule. Never part of a training prompt: it exists so a trained
# adapter can be compared with an untrained model that has simply been told what to do.
GUIDANCE = (
    "\n\nHow to choose: read all of your sources before you post. A finding that rules "
    "causes out is decisive. A finding that only suggests a cause is not decisive and may "
    "point at the wrong cause. Post the finding that rules out the most causes the board "
    "has not already ruled out, and do not repeat what the board already covers. Post a "
    "finding that rules nothing out only if it could matter in combination with "
    "something a teammate may hold."
)


@dataclass
class Agent:
    index: int
    messages: list[dict] = field(default_factory=list)  # this agent's own chat history
    inspected: list[str] = field(default_factory=list)  # source labels, e.g. "S2"
    sends_left: int = 0
    requests_left: int = 0
    pending: list[str] = field(default_factory=list)  # news to show at the next turn
    board_seen: int = 0


@dataclass
class Step:
    """One decision, as recorded for training and for the viewer."""

    turn: int
    round: int
    agent: int
    raw: str  # exactly what the policy produced
    action: dict  # parsed and validated; {"action": "pass"} if invalid
    valid: bool
    error: str | None = None


class Episode:
    def __init__(self, case: Case, seed: int = 0, allow_simulator_notes: bool = False,
                 guidance: str = ""):
        sources = {x.note_source for x in case.items()}
        if not allow_simulator_notes and (sources & {"simulator", "none"}):
            raise ValueError(
                "case has no model-written reader notes; annotate it first, or pass "
                "allow_simulator_notes=True in a test"
            )
        self.case = case
        self.rng = random.Random(seed)
        self.turn = 0
        self.board: list[dict] = []  # posted findings, in order
        self.requests: list[dict] = []
        self.steps: list[Step] = []
        self.agents = [
            Agent(i, sends_left=case.limits.sends, requests_left=case.limits.requests)
            for i in range(case.n_agents)
        ]
        names = ", ".join(self.name(i) for i in range(case.n_agents))
        for agent in self.agents:
            system = SYSTEM.format(
                me=self.name(agent.index), n=case.n_agents, team=names,
                rounds=case.limits.rounds, sends=case.limits.sends, requests=case.limits.requests,
            ) + guidance
            agent.messages.append({"role": "system", "content": system})

    # ----- naming -----

    @staticmethod
    def name(index: int) -> str:
        return f"I{index + 1}"

    @staticmethod
    def cause(index: int) -> str:
        return f"H{index + 1}"

    def _item(self, agent: int, label: str) -> Item | None:
        held = self.case.holdings[agent]
        if label and label[0] == "S" and label[1:].isdigit() and 1 <= int(label[1:]) <= len(held):
            return held[int(label[1:]) - 1]
        return None

    # ----- turn structure -----

    @property
    def done(self) -> bool:
        return self.turn >= self.case.limits.rounds * self.case.n_agents

    @property
    def current(self) -> int:
        return self.turn % self.case.n_agents

    @property
    def round(self) -> int:
        return self.turn // self.case.n_agents + 1

    def observe(self) -> list[dict]:
        """Append what the current investigator newly sees, and return its full chat
        history, ready for a chat model. Call once per turn, before `act`."""
        agent = self.agents[self.current]
        case = self.case
        parts = []
        if len(agent.messages) == 1:
            causes = "\n".join(f"{self.cause(i)}: {text}" for i, text in enumerate(case.causes))
            labels = ", ".join(f"S{i + 1}" for i in range(len(case.holdings[agent.index])))
            parts.append(f"{case.situation}\n\nCandidate causes (exactly one is true):\n{causes}")
            parts.append(f"Your sources: {labels}. You have not read any yet.")
        parts += agent.pending
        agent.pending = []
        fresh = self.board[agent.board_seen :]
        agent.board_seen = len(self.board)
        for post in fresh:
            if post["agent"] != agent.index:
                parts.append("Board: " + self._post_text(post))
        left = case.limits.rounds - self.round + 1
        parts.append(
            f"Turn {self.round} of {case.limits.rounds}. Turns left including this one: {left}. "
            f"Posts left: {agent.sends_left}. Requests left: {agent.requests_left}."
        )
        agent.messages.append({"role": "user", "content": "\n\n".join(parts)})
        return agent.messages

    def _post_text(self, post: dict) -> str:
        ruled = ", ".join(post["rules_out"]) or "nothing"
        return (
            f"{self.name(post['agent'])} posted from {post['eid']}: {post['finding']} "
            f"(rules out: {ruled})"
        )

    # ----- acting -----

    def parse(self, raw: str) -> tuple[dict, str | None]:
        """Validate a policy's output for the current investigator. Returns the action
        and an error message, or None if it is valid."""
        agent = self.agents[self.current]
        try:
            start, end = raw.index("{"), raw.rindex("}") + 1
            action = json.loads(raw[start:end])
        except (ValueError, json.JSONDecodeError):
            return {"action": "pass"}, "not a JSON object"
        if not isinstance(action, dict):
            return {"action": "pass"}, "not a JSON object"
        kind = action.get("action")
        if kind == "pass":
            return {"action": "pass"}, None
        if kind == "inspect":
            if self._item(agent.index, str(action.get("source"))) is None:
                return {"action": "pass"}, "unknown source"
            if action["source"] in agent.inspected:
                return {"action": "pass"}, "source already read"
            return {"action": "inspect", "source": action["source"]}, None
        if kind == "send":
            if agent.sends_left <= 0:
                return {"action": "pass"}, "no posts left"
            if action.get("source") not in agent.inspected:
                return {"action": "pass"}, "source not read"
            if any(p["agent"] == agent.index and p["source"] == action["source"] for p in self.board):
                return {"action": "pass"}, "source already posted"
            finding = str(action.get("finding", "")).strip()
            ruled = action.get("rules_out", [])
            valid_ids = {self.cause(i) for i in range(len(self.case.causes))}
            if not finding or not isinstance(ruled, list) or not set(ruled) <= valid_ids:
                return {"action": "pass"}, "malformed finding"
            return {
                "action": "send", "source": action["source"],
                "finding": finding[:600], "rules_out": sorted(set(ruled)),
            }, None
        if kind == "request":
            names = {self.name(i): i for i in range(self.case.n_agents) if i != agent.index}
            valid_ids = {self.cause(i) for i in range(len(self.case.causes))}
            if agent.requests_left <= 0:
                return {"action": "pass"}, "no requests left"
            if action.get("to") not in names or action.get("about") not in valid_ids:
                return {"action": "pass"}, "malformed request"
            return {"action": "request", "to": action["to"], "about": action["about"]}, None
        if kind == "reply":
            open_ids = {r["id"] for r in self.requests if r["to"] == agent.index and not r["answered"]}
            if action.get("request") not in open_ids:
                return {"action": "pass"}, "no such open request"
            source = action.get("source")
            if source is not None and source not in agent.inspected:
                return {"action": "pass"}, "source not read"
            return {
                "action": "reply", "request": action["request"], "source": source,
                "finding": str(action.get("finding", "")).strip()[:600],
            }, None
        return {"action": "pass"}, "unknown action"

    def act(self, raw: str) -> Step:
        """Apply the current investigator's output and advance the turn."""
        agent = self.agents[self.current]
        action, error = self.parse(raw)
        agent.messages.append({"role": "assistant", "content": raw})
        kind = action["action"]
        if error:
            agent.pending.append(f"Your last output was not a valid action ({error}). The turn was lost.")
        elif kind == "inspect":
            item = self._item(agent.index, action["source"])
            agent.inspected.append(action["source"])
            note = self._note(item)
            agent.pending.append(f"{action['source']} ({item.eid}) says: {item.text}\nReader note: {note}")
        elif kind == "send":
            item = self._item(agent.index, action["source"])
            agent.sends_left -= 1
            self.board.append(
                {
                    "agent": agent.index, "source": action["source"], "eid": item.eid,
                    "finding": action["finding"], "rules_out": action["rules_out"], "turn": self.turn,
                }
            )
        elif kind == "request":
            agent.requests_left -= 1
            target = int(action["to"][1:]) - 1
            rid = f"R{len(self.requests) + 1}"
            self.requests.append(
                {"id": rid, "from": agent.index, "to": target, "about": action["about"], "answered": False}
            )
            self.agents[target].pending.append(
                f"Request {rid} from {self.name(agent.index)}: what do you hold about {action['about']}?"
            )
        elif kind == "reply":
            request = next(r for r in self.requests if r["id"] == action["request"])
            request["answered"] = True
            item = self._item(agent.index, action["source"]) if action["source"] else None
            said = action["finding"] or ("nothing relevant" if item is None else item.text)
            where = f" (from {item.eid})" if item else ""
            self.agents[request["from"]].pending.append(
                f"Reply to {request['id']} from {self.name(agent.index)}{where}: {said}"
            )
        step = Step(self.turn, self.round, agent.index, raw, action, error is None, error)
        self.steps.append(step)
        self.turn += 1
        return step

    def _note(self, item: Item) -> str:
        ruled = ", ".join(self.cause(c) for c in item.note_rules_out) or "nothing"
        return f"{item.note} (rules out: {ruled})"

    # ----- the lead and the reward -----

    def lead_prompt(self) -> list[dict]:
        """What the fixed lead sees: the case and the board, with each sender's own
        annotations carried through. No documents, no reader notes, no metadata."""
        case = self.case
        causes = "\n".join(f"{self.cause(i)}: {text}" for i, text in enumerate(case.causes))
        posts = list(self.board)
        random.Random(f"{case.case_id}:{len(posts)}:{self.turn}").shuffle(posts)
        body = "\n".join(f"- {self._post_text(p)}" for p in posts) or "No findings were posted."
        system = LEAD_SYSTEM
        user = f"{case.situation}\n\nCandidate causes (exactly one is true):\n{causes}\n\nBoard:\n{body}"
        return [{"role": "system", "content": system}, {"role": "user", "content": user}]

    def delivered(self) -> list[Item]:
        return [self._item(p["agent"], p["source"]) for p in self.board]

    def score(self, lead_output: str) -> float:
        """Independent check of the lead's answer against the case's true cause."""
        return float(parse_answer(lead_output) == self.cause(self.case.truth))

    def reference_value(self) -> float:
        """ORACLE REFERENCE, for analysis only: what a face-value lead would score on the
        items actually delivered, read with simulator truth."""
        return ideal_value(self.case, self.delivered())

    # ----- snapshots for counterfactual replay -----

    def fork(self) -> "Episode":
        """An independent copy of the whole episode at this point, randomness included."""
        clone = copy.copy(self)
        clone.rng = random.Random()
        clone.rng.setstate(self.rng.getstate())
        clone.board = copy.deepcopy(self.board)
        clone.requests = copy.deepcopy(self.requests)
        clone.steps = list(self.steps)
        clone.agents = copy.deepcopy(self.agents)
        return clone

    def record(self) -> dict:
        """A plain-data record of the episode for logs and the viewer."""
        return {
            "case_id": self.case.case_id,
            "variant": self.case.variant,
            "steps": [vars(s) for s in self.steps],
            "board": self.board,
            "requests": self.requests,
            "histories": [a.messages for a in self.agents],
            "reference_value": self.reference_value(),
        }


def run_episode(case: Case, policy, lead, seed: int = 0, allow_simulator_notes: bool = False):
    """Play one episode. `policy(messages, episode) -> str` produces an investigator's
    output; `lead(messages, episode) -> str` produces the lead's answer."""
    episode = Episode(case, seed, allow_simulator_notes)
    while not episode.done:
        episode.act(policy(episode.observe(), episode))
    reward = episode.score(lead(episode.lead_prompt(), episode))
    return episode, reward
