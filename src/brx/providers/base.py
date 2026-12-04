"""The interface every teacher or judge provider implements (spec 11.2)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Protocol

from pydantic import BaseModel, Field

from brx.render import Message


class ProviderError(RuntimeError):
    """A provider call failed after its retries, or the provider refused the request."""


class BudgetExceeded(ProviderError):
    """The next call could push spending past ``budget.max_usd``."""


class ChatResult(BaseModel):
    text: str
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    latency_s: float = Field(ge=0)
    model: str
    finish_reason: str | None = None
    reasoning_chars: int = Field(default=0, ge=0)
    cached: bool = False

    @property
    def truncated(self) -> bool:
        """The answer stopped at ``max_tokens`` instead of finishing."""
        return self.finish_reason == "length"


class Provider(Protocol):
    name: str
    model: str

    def chat(
        self,
        messages: Sequence[Message],
        *,
        temperature: float,
        max_tokens: int,
        seed: int | None,
        extra: Mapping[str, Any] | None = None,
    ) -> ChatResult: ...
