"""Minimal client for an OpenAI-compatible chat endpoint (a local vLLM server).

Standard library only, so it runs on the training host without extra packages. Every
call is logged with the model or adapter name it used, so a result can always be tied
to the weights that produced it.
"""

from __future__ import annotations

import json
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


class Chat:
    def __init__(self, base_url: str, model: str, log_path=None, temperature=1.0, max_tokens=400,
                 timeout=180, extra: dict | None = None):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model, self.temperature, self.max_tokens = model, temperature, max_tokens
        self.timeout, self.extra = timeout, extra or {}
        self.log_path = Path(log_path) if log_path else None
        self._lock = threading.Lock()
        self.calls = self.prompt_tokens = self.completion_tokens = 0

    def __call__(self, messages: list[dict], tag: dict | None = None) -> str:
        body = {"model": self.model, "messages": messages, "temperature": self.temperature,
                "max_tokens": self.max_tokens, **self.extra}
        request = urllib.request.Request(
            self.url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
        )
        started = time.time()
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            data = json.loads(response.read())
        text = data["choices"][0]["message"]["content"] or ""
        usage = data.get("usage", {})
        with self._lock:
            self.calls += 1
            self.prompt_tokens += usage.get("prompt_tokens", 0)
            self.completion_tokens += usage.get("completion_tokens", 0)
            if self.log_path:
                with self.log_path.open("a") as handle:
                    handle.write(json.dumps({
                        "tag": tag, "model_requested": self.model, "model_returned": data.get("model"),
                        "text": text, "finish": data["choices"][0].get("finish_reason"),
                        "prompt_tokens": usage.get("prompt_tokens"),
                        "completion_tokens": usage.get("completion_tokens"),
                        "seconds": round(time.time() - started, 3), "ts": started,
                    }) + "\n")
        return text


def parallel(function, items, workers: int = 32) -> list:
    """Run a function over items on a thread pool, keeping order."""
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(function, items))
