"""Spending guard for paid teacher calls (spec 6.2).

Local teachers always cost 0. For a hosted teacher, every call is priced from
``teacher.price_usd_per_mtok``, logged to ``data/raw/spend.jsonl`` and checked against
``budget.max_usd`` before it is sent, so generation stops before the budget is crossed.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path

from brx import paths
from brx.config import ConfigError, PriceSection
from brx.meta import now_ist
from brx.providers.base import BudgetExceeded, ChatResult


class SpendGuard:
    def __init__(
        self,
        *,
        max_usd: float,
        price: PriceSection,
        is_local: bool,
        log_path: Path = paths.SPEND_LOG,
    ) -> None:
        if not is_local and price.input == 0 and price.output == 0:
            raise ConfigError(
                "A hosted teacher needs teacher.price_usd_per_mtok in configs/data.yaml, so "
                "spending can be estimated and capped."
            )
        self.max_usd = max_usd
        self.price = price
        self.is_local = is_local
        self.log_path = log_path
        self._lock = threading.Lock()
        self._spent = self._read_spent()

    def _read_spent(self) -> float:
        if not self.log_path.is_file():
            return 0.0
        total = 0.0
        with self.log_path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    total += float(json.loads(line).get("cost_usd", 0.0))
        return total

    @property
    def spent_usd(self) -> float:
        return self._spent

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        if self.is_local:
            return 0.0
        return (input_tokens * self.price.input + output_tokens * self.price.output) / 1_000_000

    def check(self, est_input_tokens: int, est_output_tokens: int) -> None:
        estimate = self.cost(est_input_tokens, est_output_tokens)
        if estimate == 0:
            return
        with self._lock:
            if self._spent + estimate > self.max_usd:
                raise BudgetExceeded(
                    f"the next call (about ${estimate:.4f}) would pass budget.max_usd "
                    f"(${self.max_usd:.2f}; ${self._spent:.4f} spent so far)"
                )

    def record(self, result: ChatResult, stage: str) -> float:
        cost = self.cost(result.input_tokens, result.output_tokens)
        if cost == 0 or result.cached:
            return 0.0
        entry = {
            "timestamp": now_ist().isoformat(timespec="seconds"),
            "model": result.model,
            "stage": stage,
            "input_tokens": result.input_tokens,
            "output_tokens": result.output_tokens,
            "cost_usd": round(cost, 6),
        }
        with self._lock:
            paths.ensure_dir(self.log_path.parent)
            with self.log_path.open("a", encoding="utf-8", newline="\n") as handle:
                handle.write(json.dumps(entry) + "\n")
            self._spent += cost
        return cost
