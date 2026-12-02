"""Task structure: who holds which fact, what each fact rules out, and the ideal value
of any set of delivered findings (protocol sections 3.1 to 3.3).

Nothing here calls a model. Every quantity is exact.
"""

from __future__ import annotations

import itertools
import random
from dataclasses import dataclass
from functools import cached_property

N_CAUSES = 6
READERS = ("A", "B")
FAMILIES = ("AND", "SUB", "COM", "CONF", "PAIR")

# Roles
UNIQUE, COMMON, DISTRACTOR, MISLEADING, RESOLVER, PAIR = (
    "unique",
    "common",
    "distractor",
    "misleading",
    "resolver",
    "pair",
)


@dataclass(frozen=True)
class Fact:
    fid: str
    role: str
    holders: tuple[str, ...]
    elim: frozenset[int] = frozenset()  # causes this fact rules out by itself, at face value
    note: str = ""  # "substitute" or "dominated", for analysis only
    # Causes the fact bears on without ruling them out by itself: for a pair half, the
    # cause the pair rules out together; for a distractor, the false cause it suggests.
    about: frozenset[int] = frozenset()


@dataclass(frozen=True)
class Finding:
    """One reader's finding about one fact. A common fact yields two findings."""

    reader: str
    fid: str

    @property
    def key(self) -> str:
        return f"{self.reader}:{self.fid}"


@dataclass(frozen=True)
class Structure:
    family: str
    c_true: int
    facts: tuple[Fact, ...]
    resolves: tuple[tuple[str, str], ...] = ()  # (misleading fid, resolver fid)
    # (fid, fid, causes): two facts that rule the causes out only when both are delivered
    pairs: tuple[tuple[str, str, frozenset[int]], ...] = ()

    @cached_property
    def fact_by_id(self) -> dict[str, Fact]:
        return {f.fid: f for f in self.facts}

    @cached_property
    def findings(self) -> tuple[Finding, ...]:
        """Fixed order: reader A's findings, then reader B's. Bit i of a mask is findings[i]."""
        return tuple(Finding(r, f.fid) for r in READERS for f in self.facts if r in f.holders)

    @property
    def n(self) -> int:
        return len(self.findings)

    def remaining(self, fids: set[str]) -> set[int]:
        """Causes not ruled out by a set of delivered facts."""
        resolver_of = dict(self.resolves)
        ruled_out: set[int] = set()
        for fid in fids:
            fact = self.fact_by_id[fid]
            if fact.role == MISLEADING and resolver_of.get(fid) in fids:
                continue  # discredited
            ruled_out |= fact.elim
        for first, second, causes in self.pairs:
            if first in fids and second in fids:
                ruled_out |= causes
        return set(range(N_CAUSES)) - ruled_out

    def v_star(self, mask: int) -> float:
        """Accuracy of a reasoner that takes delivered findings at face value and guesses
        uniformly among the causes that remain."""
        fids = {f.fid for i, f in enumerate(self.findings) if mask >> i & 1}
        left = self.remaining(fids)
        return 1.0 / len(left) if self.c_true in left else 0.0

    def value_table(self) -> list[float]:
        return [self.v_star(m) for m in range(1 << self.n)]

    def mask_of(self, keys) -> int:
        index = {f.key: i for i, f in enumerate(self.findings)}
        return sum(1 << index[k] for k in set(keys))

    def keys_of(self, mask: int) -> list[str]:
        return [f.key for i, f in enumerate(self.findings) if mask >> i & 1]

    def reader_bits(self, reader: str) -> list[int]:
        return [i for i, f in enumerate(self.findings) if f.reader == reader]


def feasible_masks(structure: Structure, k: int) -> list[int]:
    """Every sharing pattern in which each reader forwards at most k findings."""
    per_reader = []
    for reader in READERS:
        bits = structure.reader_bits(reader)
        options = [
            sum(1 << b for b in combo)
            for size in range(k + 1)
            for combo in itertools.combinations(bits, size)
        ]
        per_reader.append(options)
    return [a | b for a in per_reader[0] for b in per_reader[1]]


def oracle_mask(structure: Structure, k: int) -> int:
    """Best pattern under the limit. Ties go to fewer findings, then to the lower mask."""
    return min(
        feasible_masks(structure, k),
        key=lambda m: (-structure.v_star(m), bin(m).count("1"), m),
    )


def local_rule_mask(
    structure: Structure, k: int, note: bool, rng: random.Random, soft_first: bool = False
) -> int:
    """What a reader who reads perfectly, but sees only its own documents, would forward.

    Each reader adds findings one at a time, always taking the one that rules out the
    most causes not already ruled out by its earlier picks. A misleading fact counts at
    face value, because its holder cannot know it is misleading. With the coverage note,
    a reader breaks ties in favour of findings only it holds. Remaining ties are broken
    at random. Slots still free are then given to conditional facts: hard facts that
    rule nothing out alone but could with something the other reader holds (pair halves
    and resolvers). Distractors and findings that add nothing are never forwarded.

    With `soft_first`, each reader instead gives its first slot to its suggestive fact
    (the distractor) and fills the rest as above. This is the opposite habit, used in
    the follow-up to find how reliable suggestions must be for forwarding them to pay.

    This separates two reasons for falling short of the oracle: missing information
    (oracle minus this rule) and poor choices (this rule minus the model).
    """
    mask = 0
    for reader in READERS:
        covered: set[int] = set()
        chosen: list[int] = []
        if soft_first:
            chosen += [
                bit
                for bit in structure.reader_bits(reader)
                if structure.fact_by_id[structure.findings[bit].fid].role == DISTRACTOR
            ][:k]
        for _ in range(k - len(chosen)):
            options = []
            for bit in structure.reader_bits(reader):
                fact = structure.fact_by_id[structure.findings[bit].fid]
                gain = len(fact.elim - covered)
                if bit not in chosen and gain > 0:
                    prefer_unique = len(fact.holders) == 1 if note else True
                    options.append((gain, prefer_unique, rng.random(), bit))
            if not options:
                break
            bit = max(options)[3]
            chosen.append(bit)
            covered |= structure.fact_by_id[structure.findings[bit].fid].elim
        conditional = [
            bit
            for bit in structure.reader_bits(reader)
            if structure.fact_by_id[structure.findings[bit].fid].role in (PAIR, RESOLVER)
        ]
        rng.shuffle(conditional)
        chosen += conditional[: k - len(chosen)]
        mask |= sum(1 << b for b in chosen)
    return mask


# Canonical structures before relabelling. Causes 0..4 are false, 5 is true.
# Reader 1 holds u*, e1, k1, d1; reader 2 holds v*, e2, k2, d2. Each reader ends up with
# four findings. Each distractor suggests a false cause that only the OTHER reader's
# evidence rules out, so its holder cannot see locally that the suggestion is wrong.
# Tuples are (fid, role, holders, rules out, note, about).
def _canonical(family: str):
    r1, r2, both = (1,), (2,), (1, 2)
    d1 = ("d1", DISTRACTOR, r1, set(), "", {3})
    d2 = ("d2", DISTRACTOR, r2, set(), "", {1})
    if family == "AND":  # all four unique facts needed; the common fact adds nothing
        facts = [
            ("u1", UNIQUE, r1, {0, 1}, "", set()),
            ("u2", UNIQUE, r1, {2}, "", set()),
            ("v1", UNIQUE, r2, {3}, "", set()),
            ("v2", UNIQUE, r2, {4}, "", set()),
            ("c", COMMON, both, {0}, "dominated", set()),
            d1,
            d2,
        ]
        return facts, (), ()
    if family == "SUB":  # u2 and v2 rule out the same cause; either one is enough
        facts = [
            ("u1", UNIQUE, r1, {0, 1}, "", set()),
            ("u2", UNIQUE, r1, {2}, "substitute", set()),
            ("v1", UNIQUE, r2, {3, 4}, "", set()),
            ("v2", UNIQUE, r2, {2}, "substitute", set()),
            ("c", COMMON, both, {0}, "dominated", set()),
            d1,
            d2,
        ]
        return facts, (), ()
    if family == "COM":  # the common fact is needed; one unique fact per reader adds nothing
        facts = [
            ("u1", UNIQUE, r1, {0, 1}, "", set()),
            ("u2", UNIQUE, r1, {0}, "dominated", set()),
            ("v1", UNIQUE, r2, {2, 3}, "", set()),
            ("v2", UNIQUE, r2, {2}, "dominated", set()),
            ("c", COMMON, both, {4}, "", set()),
            d1,
            d2,
        ]
        return facts, (), ()
    if family == "CONF":  # x appears to rule out the true cause; r discredits x
        facts = [
            ("u1", UNIQUE, r1, {0, 1}, "", set()),
            ("u2", UNIQUE, r1, {2}, "", set()),
            ("x", MISLEADING, r1, {5}, "", set()),
            d1,
            ("v1", UNIQUE, r2, {3}, "", set()),
            ("v2", UNIQUE, r2, {4}, "", set()),
            ("r", RESOLVER, r2, set(), "", set()),
            d2,
        ]
        return facts, (("x", "r"),), ()
    if family == "PAIR":  # k1 and k2 rule out a cause only together; neither does alone
        facts = [
            ("u1", UNIQUE, r1, {0, 1}, "", set()),
            ("e1", UNIQUE, r1, {0}, "dominated", set()),
            ("k1", PAIR, r1, set(), "", {2}),
            d1,
            ("v1", UNIQUE, r2, {3, 4}, "", set()),
            ("e2", UNIQUE, r2, {3}, "dominated", set()),
            ("k2", PAIR, r2, set(), "", {2}),
            d2,
        ]
        return facts, (), (("k1", "k2", {2}),)
    raise ValueError(f"unknown family {family!r}")


def sample_structure(family: str, rng: random.Random, c_true: int | None = None) -> Structure:
    """Draw a structure: relabel causes at random and assign the two roles to readers
    A and B at random (protocol section 4.3). Pass `c_true` to fix the position of the
    true cause, so that positions can be balanced across tasks."""
    raw, resolves, pairs = _canonical(family)
    perm = list(range(N_CAUSES))
    rng.shuffle(perm)
    if c_true is not None:
        swap = perm.index(c_true)
        perm[swap], perm[5] = perm[5], perm[swap]
    who = {1: "A", 2: "B"} if rng.random() < 0.5 else {1: "B", 2: "A"}
    facts = tuple(
        Fact(
            fid=fid,
            role=role,
            holders=tuple(sorted(who[h] for h in holders)),
            elim=frozenset(perm[c] for c in elim),
            note=note,
            about=frozenset(perm[c] for c in about),
        )
        for fid, role, holders, elim, note, about in raw
    )
    return Structure(
        family=family,
        c_true=perm[5],
        facts=facts,
        resolves=resolves,
        pairs=tuple((a, b, frozenset(perm[c] for c in causes)) for a, b, causes in pairs),
    )
