"""Thin wrapper around the Anthropic API: structured outputs, a JSONL log of every call,
cost accounting, a hard spending stop, and resume-from-log.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from pathlib import Path

import anthropic

# US dollars per million tokens (input, output). Haiku 5.5 rate is for prompts of
# 100K tokens or fewer, which covers every prompt in this study.
PRICES = {
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-5": (2.00, 10.00),
}


class BudgetExceeded(RuntimeError):
    pass


def key_id(key: dict) -> str:
    return hashlib.sha1(json.dumps(key, sort_keys=True).encode()).hexdigest()[:16]


class Caller:
    def __init__(self, log_path: Path, budget_usd: float, concurrency: int = 8, client=None):
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.budget_usd = budget_usd
        self.spent_usd = 0.0
        self.records: dict[str, dict] = {}
        self._client = client
        self._gate = asyncio.Semaphore(concurrency)
        if self.log_path.exists():
            for line in self.log_path.read_text().splitlines():
                record = json.loads(line)
                self.records[record["key_id"]] = record
                self.spent_usd += record["cost_usd"]

    @property
    def client(self):
        if self._client is None:
            self._client = anthropic.AsyncAnthropic(max_retries=5)
        return self._client

    async def call(
        self,
        key: dict,
        *,
        model: str,
        system: str,
        user: str,
        schema: dict,
        effort: str | None = None,
        max_tokens: int = 8000,
    ) -> dict:
        """Make one call, or return the logged record if this key already ran.

        A record is `valid` when the model returned JSON matching the schema. Refusals
        and truncated outputs are logged as invalid. Transport errors are raised and not
        logged, so a rerun retries them.
        """
        kid = key_id(key)
        if kid in self.records:
            return self.records[kid]
        if self.spent_usd >= self.budget_usd:
            raise BudgetExceeded(f"spent ${self.spent_usd:.2f} of ${self.budget_usd:.2f}")

        output_config: dict = {"format": {"type": "json_schema", "schema": schema}}
        if effort:
            output_config["effort"] = effort
        async with self._gate:
            response = await self.client.messages.create(
                model=model,
                max_tokens=max_tokens,
                system=system,
                messages=[{"role": "user", "content": user}],
                output_config=output_config,
            )

        text = next((b.text for b in response.content if b.type == "text"), "")
        parsed, error = None, None
        if response.stop_reason != "end_turn":
            error = f"stop_reason={response.stop_reason}"
        else:
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError as exc:
                error = f"bad json: {exc}"

        price_in, price_out = PRICES[model]
        usage = response.usage
        cost = (usage.input_tokens * price_in + usage.output_tokens * price_out) / 1e6
        record = {
            "key_id": kid,
            "key": key,
            "model_requested": model,
            "model_returned": response.model,
            "effort": effort,
            "stop_reason": response.stop_reason,
            "valid": parsed is not None,
            "error": error,
            "parsed": parsed,
            "user": user,
            "text": text,
            "input_tokens": usage.input_tokens,
            "output_tokens": usage.output_tokens,  # includes thinking tokens
            "cost_usd": cost,
            "ts": time.time(),
        }
        self.records[kid] = record
        self.spent_usd += cost
        with self.log_path.open("a") as handle:
            handle.write(json.dumps(record) + "\n")
        return record
