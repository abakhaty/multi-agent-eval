"""Cases for the training environment: generation, redistribution, exact values.

A case has several investigators. Each holds a few local evidence sources. Evidence
works by elimination, as in the frozen-model study, with two additions: any number of
investigators, and suggestions that are right with a set probability.

Simulator metadata (which causes an item truly rules out, which cause is true) lives in
these objects and is never rendered into an actor's prompt. See env.py.
"""

from __future__ import annotations

import functools
import itertools
import random
from dataclasses import dataclass, replace

from . import bank

ELIMINATOR, PAIR, HUNCH, NEUTRAL = "eliminator", "pair", "hunch", "neutral"
# Used only by held-out structures (structures.py), never by the training generator:
MISLEADING, RESOLVER = "misleading", "resolver"


@dataclass(frozen=True)
class Item:
    """One piece of evidence. `rules_out` and `suggests` are simulator truth."""

    eid: str  # stable identifier, travels with the item when evidence is redistributed
    kind: str
    text: str
    rules_out: frozenset[int] = frozenset()  # causes this item refutes by itself
    pair: int | None = None  # for a pair half: the cause refuted when both halves arrive
    suggests: int | None = None  # for a hunch: the cause it points at
    # Frozen reader annotation, written once per item before any redistribution.
    note: str = ""
    note_rules_out: tuple[int, ...] = ()
    note_source: str = "none"  # "model:<id>", or "simulator" (tests only)


@dataclass(frozen=True)
class Limits:
    rounds: int
    sends: int = 2  # findings each investigator may post
    requests: int = 1  # requests each investigator may make


@dataclass(frozen=True)
class Case:
    case_id: str
    company: str
    situation: str
    causes: tuple[str, ...]
    cause_types: tuple[str, ...]
    truth: int
    holdings: tuple[tuple[Item, ...], ...]  # holdings[i] = investigator i's sources, in order
    limits: Limits
    hunch_reliability: float
    split: str = "train"
    variant: str = "familiar"  # or "redistributed"
    # Open case: one false cause has no refuting evidence anywhere, so eliminations
    # leave two causes and only suggestions bear on the choice between them.
    open: bool = False
    # Logical structure label, fixed before any text is chosen. The training generator
    # produces "pair+doubles" (closed) and "pair+doubles-open"; structures.py adds others.
    structure: str = "pair+doubles"

    @property
    def n_agents(self) -> int:
        return len(self.holdings)

    def items(self) -> list[Item]:
        return [item for held in self.holdings for item in held]

    def owner(self, eid: str) -> int:
        return next(i for i, held in enumerate(self.holdings) if any(x.eid == eid for x in held))


# ---------- exact values ----------

def remaining(case: Case, delivered: list[Item]) -> set[int]:
    """Causes not ruled out by a set of delivered items, read with simulator truth."""
    out: set[int] = set()
    halves: dict[int, int] = {}
    resolved = {item.pair for item in delivered if item.kind == RESOLVER}
    for item in delivered:
        if item.kind == MISLEADING and item.pair in resolved:
            continue  # discredited by its resolver, which was also delivered
        out |= item.rules_out
        if item.kind == PAIR:
            halves[item.pair] = halves.get(item.pair, 0) + 1
    out |= {cause for cause, count in halves.items() if count >= 2}
    return set(range(len(case.causes))) - out


def ideal_value(case: Case, delivered: list[Item]) -> float:
    """Accuracy of a reference lead that rules causes out at face value, then follows
    the most-suggested remaining cause if any suggestion points at one, else guesses."""
    left = remaining(case, delivered)
    votes = {c: 0 for c in left}
    for item in delivered:
        if item.kind == HUNCH and item.suggests in votes:
            votes[item.suggests] += 1
    top = max(votes.values(), default=0)
    pool = [c for c, v in votes.items() if v == top] if top else sorted(left)
    return (1.0 / len(pool)) if case.truth in pool else 0.0


@functools.lru_cache(maxsize=8192)
def best_under_limits(case: Case) -> tuple[float, tuple[str, ...]]:
    """ORACLE REFERENCE. The best value any sharing can reach under the send limit,
    found with full knowledge of the case, and one set of items that reaches it."""
    options = []
    for held in case.holdings:
        mine = [
            list(combo)
            for size in range(case.limits.sends + 1)
            for combo in itertools.combinations(held, size)
        ]
        options.append(mine)
    best, best_set = -1.0, []
    for choice in itertools.product(*options):
        delivered = [item for part in choice for item in part]
        value = ideal_value(case, delivered)
        if value > best + 1e-12 or (abs(value - best) < 1e-12 and len(delivered) < len(best_set)):
            best, best_set = value, delivered
    return best, tuple(item.eid for item in best_set)


@functools.lru_cache(maxsize=8192)
def oracle_set(case: Case) -> tuple[str, ...]:
    """ORACLE REFERENCE. What an all-knowing team would post under the limits: the set
    with the highest ideal value; among those, the one that rules out the most causes;
    among those, the smallest. So it relies on decisive evidence wherever that is
    enough, and uses a suggestion (which it knows to be right) only when it must."""
    options = [
        [list(c) for size in range(case.limits.sends + 1) for c in itertools.combinations(held, size)]
        for held in case.holdings
    ]
    best_key, best_set = None, []
    for choice in itertools.product(*options):
        delivered = [item for part in choice for item in part]
        key = (round(ideal_value(case, delivered), 9),
               len(case.causes) - len(remaining(case, delivered)), -len(delivered))
        if best_key is None or key > best_key:
            best_key, best_set = key, delivered
    return tuple(item.eid for item in best_set)


def solvable(case: Case) -> bool:
    """True when eliminations alone reach the best this case allows under the limits
    (the true cause isolated, or two causes left in an open case), and every
    investigator has enough turns to inspect and post what that requires."""
    value, eids = best_under_limits(replace_hunches(case))
    if abs(value - (0.5 if case.open else 1.0)) > 1e-9:
        return False
    for held in case.holdings:
        needed = sum(item.eid in eids for item in held)
        if needed + needed > case.limits.rounds:  # one inspect and one post per needed item
            return False
    return True


def replace_hunches(case: Case) -> Case:
    """The same case with suggestions stripped of their pointer, for solvability checks."""
    holdings = tuple(
        tuple(replace(x, suggests=None) if x.kind == HUNCH else x for x in held)
        for held in case.holdings
    )
    return replace(case, holdings=holdings)


# ---------- generation ----------

def _chunks(causes: list[int], count: int, rng: random.Random) -> list[list[int]]:
    """Split causes into `count` non-empty groups of one or two."""
    groups = [[c] for c in causes[:count]]
    for cause in causes[count:]:
        rng.choice([g for g in groups if len(g) == 1]).append(cause)
    return groups


def generate_case(
    rng: random.Random,
    case_id: str,
    n_agents: int = 2,
    split: str = "train",
    hunch_reliability: float = 0.7,
    sources_per_agent: int = 4,
    sends: int = 2,
    open_fraction: float = 0.3,
) -> Case:
    """Draw one solvable case. Train cases use only training cause types; validation and
    test cases include at least two held-out cause types."""
    n_causes = 6 if n_agents <= 2 else 8
    train_pool = [name for name in bank.CAUSES if name not in bank.HELD_OUT]
    while True:
        if split == "train":
            types = rng.sample(train_pool, n_causes)
        else:
            held = rng.sample(bank.HELD_OUT, 2)
            types = held + rng.sample(train_pool, n_causes - 2)
            rng.shuffle(types)
        truth = rng.randrange(n_causes)
        false = [c for c in range(n_causes) if c != truth]
        rng.shuffle(false)
        pair_cause, rest = false[0], false[1:]
        is_open = rng.random() < open_fraction
        if is_open:
            rest = rest[1:]  # this cause gets no refuting evidence
        slots = n_agents * sends - 2  # posts left after the two pair halves
        if len(rest) > 2 * slots:
            continue
        count = rng.randint(-(-len(rest) // 2), min(len(rest), slots))
        groups = _chunks(rest, count, rng)

        counter = itertools.count(1)
        def item(kind, text, **kw):
            return Item(eid=f"E{next(counter)}", kind=kind, text=text, **kw)

        needed: list[list[Item]] = [[] for _ in range(n_agents)]
        first, second = rng.sample(range(n_agents), 2)
        rule, reading = bank.pair_halves(types[pair_cause], bank.new_code(rng))
        needed[first].append(item(PAIR, rule, pair=pair_cause))
        needed[second].append(item(PAIR, reading, pair=pair_cause))
        for group in groups:
            open_agents = [a for a in range(n_agents) if len(needed[a]) < sends]
            agent = min(open_agents, key=lambda a: (len(needed[a]), rng.random()))
            text = " ".join(bank.CAUSES[types[c]][rng.choice((1, 2))] for c in group)
            needed[agent].append(item(ELIMINATOR, text, rules_out=frozenset(group)))

        holdings = []
        for agent in range(n_agents):
            held = list(needed[agent])
            # A suggestion: right with the set probability, otherwise it points at a
            # false cause that this investigator's own evidence does not rule out.
            covered = set().union(*(x.rules_out for x in held)) if held else set()
            wrong = [c for c in false if c not in covered] or false
            target = truth if rng.random() < hunch_reliability else rng.choice(wrong)
            held.append(item(HUNCH, bank.CAUSES[types[target]][5], suggests=target))
            # A duplicate of evidence someone else holds, then neutral filler.
            others = [c for g in groups for c in g if c not in covered]
            if others and len(held) < sources_per_agent:
                dup = rng.choice(others)
                used = {x.text for h in needed for x in h}
                text = next((t for t in bank.CAUSES[types[dup]][1:3] if t not in " ".join(used)), None)
                if text:
                    held.append(item(ELIMINATOR, text, rules_out=frozenset({dup})))
            while len(held) < sources_per_agent:
                held.append(item(NEUTRAL, rng.choice(bank.NEUTRAL)))
            rng.shuffle(held)
            holdings.append(tuple(held[:sources_per_agent]))

        # Renumber evidence at random, so an identifier says nothing about its kind.
        numbers = list(range(1, sum(len(h) for h in holdings) + 1))
        rng.shuffle(numbers)
        fresh = iter(numbers)
        holdings = [tuple(replace(x, eid=f"E{next(fresh)}") for x in held) for held in holdings]

        metric, change = rng.choice(bank.METRICS)
        company = rng.choice(bank.COMPANIES)
        case = Case(
            case_id=case_id,
            company=company,
            situation=f"At {company}, {metric} {change} over the last four weeks.",
            causes=tuple(bank.CAUSES[t][0] for t in types),
            cause_types=tuple(types),
            truth=truth,
            holdings=tuple(holdings),
            limits=Limits(rounds=sources_per_agent + sends + 1, sends=sends),
            hunch_reliability=hunch_reliability,
            split=split,
            open=is_open,
            structure="pair+doubles-open" if is_open else "pair+doubles",
        )
        if solvable(case):
            return case


def redistribute(case: Case, rng: random.Random, tries: int = 500) -> Case:
    """The same collective evidence, annotations and answer, dealt to investigators
    differently. Items keep their identifiers and frozen notes. The result must be
    solvable under the same limits and must differ from the original allocation."""
    pool = case.items()
    size = len(case.holdings[0])
    original = [frozenset(x.eid for x in held) for held in case.holdings]
    for _ in range(tries):
        rng.shuffle(pool)
        holdings = tuple(tuple(pool[i * size : (i + 1) * size]) for i in range(case.n_agents))
        halves = [sum(x.kind == PAIR for x in held) for held in holdings]
        if max(halves) > 1:
            continue  # both halves with one investigator would remove the need to combine
        if [frozenset(x.eid for x in held) for held in holdings] == original:
            continue
        candidate = replace(case, holdings=holdings, variant="redistributed")
        if solvable(candidate):
            return candidate
    raise ValueError(f"no solvable redistribution found for {case.case_id}")


def with_simulator_notes(case: Case) -> Case:
    """TESTS ONLY. Fill each item's frozen note from simulator truth. Real runs fill
    notes with a frozen model before training (see annotate.py)."""
    holdings = tuple(
        tuple(
            replace(
                x,
                note=x.text,
                note_rules_out=tuple(sorted(x.rules_out)),
                note_source="simulator",
            )
            for x in held
        )
        for held in case.holdings
    )
    return replace(case, holdings=holdings)
