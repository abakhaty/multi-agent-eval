"""Held-out logical structures, for testing generalization beyond the structures a
policy was trained on.

The training generator (cases.generate_case) yields, for two investigators, exactly two
structures: one pair plus one two-cause eliminator each ("pair+doubles"), and the same
with one false cause left unrefuted ("pair+doubles-open"). Its test split changes the
cause types and the wording, not the logic.

Here the logical structure is fixed FIRST, as a blueprint of who holds what and what
each item rules out; text is attached afterwards from the same bank. Every structure
below is absent from training:

  triple     one item rules out three causes; a pair covers one; a single covers one
  no-pair    no conjunctive evidence at all; three eliminators cover everything
  conflict   one investigator holds a fact that appears to rule out the TRUE cause; the
             other holds its correction. Sound sharing withholds the first or sends both.
  dual       an item that rules out one cause alone and a second cause only together
             with an item the other investigator holds

Each generated case is checked to be solvable within the same post and turn limits.
"""

from __future__ import annotations

import itertools
import random
from dataclasses import replace

from . import bank
from .cases import (ELIMINATOR, HUNCH, MISLEADING, NEUTRAL, PAIR, RESOLVER, Case, Item, Limits,
                    solvable)

STRUCTURES = ("triple", "no-pair", "conflict", "dual")
SOURCES = ["the legacy analytics dashboard", "the weekly KPI export", "the regional reporting tool"]


def _blueprint(structure: str, false: list[int], truth: int, rng: random.Random):
    """Who holds which decisive items. Returns two lists of item specs, one per
    investigator: (kind, causes ruled out alone, link id or None, link causes)."""
    a, b, c, d, e = false
    if structure == "triple":
        return [[(ELIMINATOR, {a, b, c}, None), (PAIR, set(), d)],
                [(ELIMINATOR, {e}, None), (PAIR, set(), d)]]
    if structure == "no-pair":
        return [[(ELIMINATOR, {a, b}, None), (ELIMINATOR, {c}, None)],
                [(ELIMINATOR, {d, e}, None)]]
    if structure == "conflict":
        return [[(ELIMINATOR, {a, b}, None), (ELIMINATOR, {c}, None), (MISLEADING, {truth}, 99)],
                [(ELIMINATOR, {d, e}, None), (RESOLVER, set(), 99)]]
    if structure == "dual":
        # The first investigator's item rules out `a` alone and, with the partner's half, `d`.
        return [[(PAIR, {a}, d), (ELIMINATOR, {b, c}, None)],
                [(PAIR, set(), d), (ELIMINATOR, {e}, None)]]
    raise ValueError(structure)


def generate_structured(rng: random.Random, case_id: str, structure: str, split: str = "train",
                        hunch_reliability: float = 0.7, sources_per_agent: int = 4, sends: int = 2) -> Case:
    """One two-investigator case with a held-out structure. `split="train"` uses only
    cause types seen in training, so a failure here is about structure, not vocabulary."""
    train_pool = [name for name in bank.CAUSES if name not in bank.HELD_OUT]
    while True:
        if split == "train":
            types = rng.sample(train_pool, 6)
        else:
            types = rng.sample(bank.HELD_OUT, 2) + rng.sample(train_pool, 4)
            rng.shuffle(types)
        truth = rng.randrange(6)
        false = [c for c in range(6) if c != truth]
        rng.shuffle(false)
        plan = _blueprint(structure, false, truth, rng)
        if rng.random() < 0.5:
            plan = plan[::-1]
        counter = itertools.count(1)
        source = rng.choice(SOURCES)
        holdings = []
        codes: dict[int, str] = {}
        sides: dict[int, int] = {}
        for specs in plan:
            held = []
            for kind, alone, link in specs:
                text_of = lambda c, k: bank.CAUSES[types[c]][k]
                if kind == ELIMINATOR:
                    text = " ".join(text_of(c, rng.choice((1, 2))) for c in sorted(alone))
                    held.append(Item(f"E{next(counter)}", ELIMINATOR, text, rules_out=frozenset(alone)))
                elif kind == PAIR:
                    code = codes.setdefault(link, bank.new_code(rng))
                    sides[link] = sides.get(link, -1) + 1  # per pair: rule first, then reading
                    half = bank.pair_halves(types[link], code)[sides[link] % 2]
                    extra = " ".join(text_of(c, 1) for c in sorted(alone))
                    held.append(Item(f"E{next(counter)}", PAIR, (extra + " " + half).strip(),
                                     rules_out=frozenset(alone), pair=link))
                elif kind == MISLEADING:
                    text = f"According to {source}: {text_of(truth, 1)}"
                    held.append(Item(f"E{next(counter)}", MISLEADING, text, rules_out=frozenset({truth}), pair=link))
                elif kind == RESOLVER:
                    text = (f"Data engineering confirmed that {source} was misreporting throughout the "
                            "period; any figure taken from it for these weeks should be disregarded.")
                    held.append(Item(f"E{next(counter)}", RESOLVER, text, pair=link))
            covered = set().union(*(x.rules_out for x in held)) if held else set()
            wrong = [c for c in false if c not in covered] or false
            target = truth if rng.random() < hunch_reliability else rng.choice(wrong)
            held.append(Item(f"E{next(counter)}", HUNCH, bank.CAUSES[types[target]][5], suggests=target))
            while len(held) < sources_per_agent:
                held.append(Item(f"E{next(counter)}", NEUTRAL, rng.choice(bank.NEUTRAL)))
            rng.shuffle(held)
            holdings.append(held[:sources_per_agent])
        numbers = list(range(1, sum(len(h) for h in holdings) + 1))
        rng.shuffle(numbers)
        fresh = iter(numbers)
        holdings = tuple(tuple(replace(x, eid=f"E{next(fresh)}") for x in held) for held in holdings)
        metric, change = rng.choice(bank.METRICS)
        company = rng.choice(bank.COMPANIES)
        case = Case(
            case_id=case_id, company=company,
            situation=f"At {company}, {metric} {change} over the last four weeks.",
            causes=tuple(bank.CAUSES[t][0] for t in types), cause_types=tuple(types), truth=truth,
            holdings=holdings, limits=Limits(rounds=sources_per_agent + sends + 1, sends=sends),
            hunch_reliability=hunch_reliability, split=split, structure=structure,
        )
        if solvable(case):
            return case


def build_structural(structure: str, count: int, seed: int, split: str = "train") -> list[Case]:
    return [generate_structured(random.Random(f"{seed}:structural:{structure}:{split}:{i}"),
                                f"{structure}-{split}-{i:04d}", structure, split)
            for i in range(count)]
