"""Thin wrapper around the Anthropic API: structured outputs, a JSONL log of every call,
cost accounting, a hard spending stop, and resume-from-log.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import time
from pathlib import Path

import anthropic

# US dollars per million tokens (input, output). Haiku 5.5 rate is for prompts of
# 100K tokens or fewer, which covers every prompt in this study.
PRICES = {
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-5": (2.00, 10.00),
}


# The study key is read from TEAMSHARE_API_KEY first, so it cannot be confused with
# credentials a hosting tool keeps under the standard name. The endpoint is pinned for
# the same reason: some environments set ANTHROPIC_BASE_URL for their own use, and the
# SDK would otherwise send study calls there.
KEY_VARIABLES = ("TEAMSHARE_API_KEY", "ANTHROPIC_API_KEY")
API_BASE_URL = "https://api.anthropic.com"


def study_api_key() -> str:
    for name in KEY_VARIABLES:
        if os.environ.get(name):
            return os.environ[name]
    raise RuntimeError(f"no API key: set one of {', '.join(KEY_VARIABLES)}")


class BudgetExceeded(RuntimeError):
    pass


def key_id(key: dict) -> str:
    return hashlib.sha1(json.dumps(key, sort_keys=True).encode()).hexdigest()[:16]


class Caller:
    def __init__(
        self,
        log_path: Path,
        budget_usd: float,
        concurrency: int = 8,
        client=None,
        keep_prompts_for: tuple[str, ...] | None = None,
    ):
        """`keep_prompts_for`: roles whose prompt text is stored in the log; None keeps
        all. Lead and solo prompts can be rebuilt from the task, the frozen findings and
        the pattern, so a large run need not store them."""
        self.keep_prompts_for = keep_prompts_for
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

    def _keeps(self, key: dict) -> bool:
        return self.keep_prompts_for is None or key.get("role") in self.keep_prompts_for

    @property
    def client(self):
        if self._client is None:
            self._client = anthropic.AsyncAnthropic(
                api_key=study_api_key(), base_url=API_BASE_URL, max_retries=5
            )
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
        output_config: dict = {"format": {"type": "json_schema", "schema": schema}}
        if effort:
            output_config["effort"] = effort
        async with self._gate:
            # Checked here, not on entry, so queued calls see what earlier ones spent.
            if self.spent_usd >= self.budget_usd:
                raise BudgetExceeded(f"spent ${self.spent_usd:.2f} of ${self.budget_usd:.2f}")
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
            "user": user if self._keeps(key) else None,
            "user_sha1": hashlib.sha1(user.encode()).hexdigest(),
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
