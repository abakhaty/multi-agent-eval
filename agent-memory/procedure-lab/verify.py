"""Independent, local action-order simulator. Run python verify.py for tests."""
from collections import deque
import unittest


def expected(actions, rule):
    """Return the required execution order for an ordered collection of unique IDs.

    Split workflows require two equally sized blocks. For pair swaps on odd
    lengths the final unpaired item stays in place.
    """
    pending = deque(actions)
    if len(set(pending)) != len(pending):
        raise ValueError("Each initial action ID must be unique")
    result = []
    if rule in ("forward", "reverse"):
        take = pending.popleft if rule == "forward" else pending.pop
        while pending:
            result.append(take())
    elif rule in ("fr", "rf"):
        if len(pending) % 2:
            raise ValueError("Split workflows require an even number of actions")
        first = deque(pending.popleft() for _ in range(len(pending) // 2))
        for block, direction in zip((first, pending), rule):
            take = block.popleft if direction == "f" else block.pop
            while block:
                result.append(take())
    elif rule == "swap":
        while pending:
            left = pending.popleft()
            if pending:
                result.append(pending.popleft())
            result.append(left)
    elif rule == "rotate":
        if pending:
            pending.append(pending.popleft())
        result.extend(pending)
    else:
        raise ValueError(f"Unknown workflow {rule!r}")
    return tuple(result)


def check(actions, rule, proposed):
    """Count consecutive valid actions up to the first error or task completion.

    The simulator halts after the final action. For variable-length generations
    also check the output length if trailing tokens must invalidate a solution.
    """
    plan = expected(actions, rule)
    completed = 0
    for required, chosen in zip(plan, proposed):
        if chosen != required:
            break
        completed += 1
    return completed


class SimulatorTests(unittest.TestCase):
    def test_execution(self):
        start = tuple("DBCA")
        plans = {"forward": "DBCA", "reverse": "ACBD", "fr": "DBAC",
                 "rf": "BDCA", "swap": "BDAC", "rotate": "BCAD"}
        for rule, plan in plans.items():
            with self.subTest(rule=rule):
                self.assertEqual(expected(start, rule), tuple(plan))
                self.assertEqual(check(start, rule, plan), len(start))
                self.assertEqual(check(start, rule, plan[:2]), 2)
                self.assertEqual(check(start, rule, plan[:2] + "?" + plan[3:]), 2)
                self.assertEqual(check(start, rule, plan[0] + plan[0] + plan[2:]), 1)
        self.assertEqual(start, tuple("DBCA"))

    def test_sizes(self):
        self.assertEqual(expected("ABCDEF", "fr"), tuple("ABCFED"))
        self.assertEqual(expected("ABCDEF", "rf"), tuple("CBADEF"))
        self.assertEqual(expected("ABCDE", "swap"), tuple("BADCE"))
        self.assertEqual(expected(("login", "exit", "add"), "rotate"), ("exit", "add", "login"))
        self.assertEqual(expected("X", "reverse"), ("X",))
        self.assertEqual(expected((), "rotate"), ())

    def test_invalid_fixtures(self):
        for start, rule in [("ABA", "forward"), ("ABC", "rf"), ("AB", "unknown")]:
            with self.subTest(start=start, rule=rule), self.assertRaises(ValueError):
                expected(start, rule)

    def test_stops_at_error(self):
        def bad_trace():
            yield "B"
            yield "X"
            raise AssertionError("Consumed an action after failure")
        self.assertEqual(check("AB", "reverse", bad_trace()), 1)


if __name__ == "__main__":
    unittest.main()
