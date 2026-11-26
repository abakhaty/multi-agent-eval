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
FAMILIES = ("AND", "SUB", "COM", "CONF")

# Roles
UNIQUE, COMMON, DISTRACTOR, MISLEADING, RESOLVER = (
    "unique",
    "common",
    "distractor",
    "misleading",
    "resolver",
)


@dataclass(frozen=True)
class Fact:
    fid: str
    role: str
    holders: tuple[str, ...]
    elim: frozenset[int] = frozenset()  # causes this fact rules out, taken at face value
    note: str = ""  # "substitute" or "dominated", for analysis only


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


def local_rule_mask(structure: Structure, k: int, note: bool, rng: random.Random) -> int:
    """What a reader who reads perfectly, but sees only its own documents, would forward.

    Each reader adds findings one at a time, always taking the one that rules out the
    most causes not already ruled out by its earlier picks, and stops at k or when
    nothing adds anything. A misleading fact counts at face value, because its holder
    cannot know it is misleading. With the coverage note, a reader breaks ties in favour
    of findings only it holds. Remaining ties are broken at random.

    This separates two reasons for falling short of the oracle: missing information
    (oracle minus this rule) and poor choices (this rule minus the model).
    """
    mask = 0
    for reader in READERS:
        covered: set[int] = set()
        chosen: list[int] = []
        for _ in range(k):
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
        mask |= sum(1 << b for b in chosen)
    return mask


# Canonical structures before relabelling. Causes 0..4 are false, 5 is true.
# Reader 1 holds u*, reader 2 holds v*. Each reader ends up with four findings.
def _canonical(family: str) -> tuple[list[tuple], tuple[tuple[str, str], ...]]:
    r1, r2, both = (1,), (2,), (1, 2)
    if family == "AND":  # all four unique facts needed; the common fact adds nothing
        facts = [
            ("u1", UNIQUE, r1, {0, 1}, ""),
            ("u2", UNIQUE, r1, {2}, ""),
            ("v1", UNIQUE, r2, {3}, ""),
            ("v2", UNIQUE, r2, {4}, ""),
            ("c", COMMON, both, {0}, "dominated"),
            ("d1", DISTRACTOR, r1, set(), ""),
            ("d2", DISTRACTOR, r2, set(), ""),
        ]
        return facts, ()
    if family == "SUB":  # u2 and v2 rule out the same cause; either one is enough
        facts = [
            ("u1", UNIQUE, r1, {0, 1}, ""),
            ("u2", UNIQUE, r1, {2}, "substitute"),
            ("v1", UNIQUE, r2, {3, 4}, ""),
            ("v2", UNIQUE, r2, {2}, "substitute"),
            ("c", COMMON, both, {0}, "dominated"),
            ("d1", DISTRACTOR, r1, set(), ""),
            ("d2", DISTRACTOR, r2, set(), ""),
        ]
        return facts, ()
    if family == "COM":  # the common fact is needed; one unique fact per reader adds nothing
        facts = [
            ("u1", UNIQUE, r1, {0, 1}, ""),
            ("u2", UNIQUE, r1, {0}, "dominated"),
            ("v1", UNIQUE, r2, {2, 3}, ""),
            ("v2", UNIQUE, r2, {2}, "dominated"),
            ("c", COMMON, both, {4}, ""),
            ("d1", DISTRACTOR, r1, set(), ""),
            ("d2", DISTRACTOR, r2, set(), ""),
        ]
        return facts, ()
    if family == "CONF":  # x appears to rule out the true cause; r discredits x
        facts = [
            ("u1", UNIQUE, r1, {0, 1}, ""),
            ("u2", UNIQUE, r1, {2}, ""),
            ("x", MISLEADING, r1, {5}, ""),
            ("d1", DISTRACTOR, r1, set(), ""),
            ("v1", UNIQUE, r2, {3}, ""),
            ("v2", UNIQUE, r2, {4}, ""),
            ("r", RESOLVER, r2, set(), ""),
            ("d2", DISTRACTOR, r2, set(), ""),
        ]
        return facts, (("x", "r"),)
    raise ValueError(f"unknown family {family!r}")


def sample_structure(family: str, rng: random.Random) -> Structure:
    """Draw a structure: relabel causes at random and assign the two roles to readers
    A and B at random (protocol section 4.3)."""
    raw, resolves = _canonical(family)
    perm = list(range(N_CAUSES))
    rng.shuffle(perm)
    who = {1: "A", 2: "B"} if rng.random() < 0.5 else {1: "B", 2: "A"}
    facts = tuple(
        Fact(
            fid=fid,
            role=role,
            holders=tuple(sorted(who[h] for h in holders)),
            elim=frozenset(perm[c] for c in elim),
            note=note,
        )
        for fid, role, holders, elim, note in raw
    )
    return Structure(family=family, c_true=perm[5], facts=facts, resolves=resolves)
