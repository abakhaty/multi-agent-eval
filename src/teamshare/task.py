"""A task: a structure plus its surface text, and how each agent sees it."""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass

from .structure import N_CAUSES, READERS, Fact, Structure

CAUSE_IDS = [f"C{i + 1}" for i in range(N_CAUSES)]


def cause_id(index: int) -> str:
    return CAUSE_IDS[index]


@dataclass
class Task:
    task_id: str
    structure: Structure
    company: str
    situation: str
    question: str
    causes: list[str]  # position i is cause index i
    passages: dict[str, str]  # fid -> text
    passage_ids: dict[str, str]  # fid -> "p3"
    doc_titles: dict[str, str]  # "A", "B", "common" -> title
    doc_order: dict[str, list[str]]  # reader -> fids in the order the reader sees them

    # ----- what a reader sees -----

    def reader_fids(self, reader: str) -> list[str]:
        return self.doc_order[reader]

    def fid_of_passage(self, pid: str) -> str | None:
        return next((fid for fid, p in self.passage_ids.items() if p == pid), None)

    def documents(self, readers=READERS) -> str:
        """Documents held by the given readers. A common document appears once."""
        facts = self.structure.fact_by_id
        blocks, common_done = [], False
        for reader in readers:
            private = [f for f in self.doc_order[reader] if facts[f].holders == (reader,)]
            common = [f for f in self.doc_order[reader] if len(facts[f].holders) > 1]
            if private:
                blocks.append(self._doc(self.doc_titles[reader], private))
            if common and not common_done:
                blocks.append(self._doc(self.doc_titles["common"], common))
                common_done = True
        return "\n\n".join(blocks)

    def _doc(self, title: str, fids: list[str]) -> str:
        lines = [f'Document: "{title}"']
        lines += [f"[{self.passage_ids[f]}] {self.passages[f]}" for f in fids]
        return "\n".join(lines)

    def brief(self) -> str:
        causes = "\n".join(f"{cause_id(i)}: {text}" for i, text in enumerate(self.causes))
        return (
            f"Company: {self.company}\n"
            f"What happened: {self.situation}\n"
            f"Question: {self.question}\n\n"
            f"Candidate causes (exactly one is true):\n{causes}"
        )

    def coverage_note(self, reader: str) -> str:
        facts = self.structure.fact_by_id
        if any(len(facts[f].holders) > 1 for f in self.doc_order[reader]):
            return (
                f'The other analyst also holds the document "{self.doc_titles["common"]}". '
                "Your other document is held only by you."
            )
        return "The other analyst holds none of your documents."

    # ----- storage -----

    def to_dict(self) -> dict:
        data = asdict(self)
        data["structure"] = {
            "family": self.structure.family,
            "c_true": self.structure.c_true,
            "facts": [
                {
                    **asdict(f),
                    "elim": sorted(f.elim),
                    "about": sorted(f.about),
                    "holders": list(f.holders),
                }
                for f in self.structure.facts
            ],
            "resolves": [list(pair) for pair in self.structure.resolves],
            "pairs": [[a, b, sorted(causes)] for a, b, causes in self.structure.pairs],
        }
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "Task":
        s = data["structure"]
        structure = Structure(
            family=s["family"],
            c_true=s["c_true"],
            facts=tuple(
                Fact(
                    f["fid"],
                    f["role"],
                    tuple(f["holders"]),
                    frozenset(f["elim"]),
                    f["note"],
                    frozenset(f.get("about", [])),
                )
                for f in s["facts"]
            ),
            resolves=tuple(tuple(pair) for pair in s["resolves"]),
            pairs=tuple((a, b, frozenset(causes)) for a, b, causes in s.get("pairs", [])),
        )
        return cls(**{**data, "structure": structure})


def lay_out(structure: Structure, rng: random.Random) -> tuple[dict[str, str], dict[str, list[str]]]:
    """Assign passage IDs and per-reader passage order at random."""
    fids = [f.fid for f in structure.facts]
    numbers = list(range(1, len(fids) + 1))
    rng.shuffle(numbers)
    passage_ids = {fid: f"p{n}" for fid, n in zip(fids, numbers)}
    doc_order = {}
    for reader in READERS:
        held = [f.fid for f in structure.facts if reader in f.holders]
        rng.shuffle(held)
        doc_order[reader] = held
    return passage_ids, doc_order
