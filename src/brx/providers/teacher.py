"""The teacher used by data generation: provider + cache + spending guard + concurrency limit."""

from __future__ import annotations

import math
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

from brx.config import DataConfig, StageSettings
from brx.logging_utils import get_logger
from brx.providers.base import ChatResult, Provider
from brx.providers.budget import SpendGuard
from brx.providers.cache import RequestCache, request_key
from brx.providers.openai_compat import Endpoint, OpenAICompatProvider, resolve_endpoint
from brx.render import Message

log = get_logger(__name__)

Stage = Literal["brief", "answers", "output", "critique"]


def estimate_tokens(messages: Sequence[Message]) -> int:
    """chars/4 estimate of the prompt size, used for budgets and dry runs."""
    return math.ceil(sum(len(message["content"]) for message in messages) / 4)


@dataclass
class TeacherStats:
    calls: int = 0
    cache_hits: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0
    reasoning_leaks: int = 0
    truncated: int = 0

    def as_dict(self) -> dict[str, Any]:
        speed = self.output_tokens / self.seconds if self.seconds else None
        return {
            "calls": self.calls,
            "cache_hits": self.cache_hits,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "seconds": round(self.seconds, 1),
            "output_tokens_per_s_incl_prompt": round(speed, 2) if speed else None,
            "reasoning_leaks": self.reasoning_leaks,
            "truncated": self.truncated,
        }


class Teacher:
    def __init__(
        self,
        provider: Provider,
        *,
        stages: dict[str, StageSettings],
        base_extra: dict[str, Any],
        guard: SpendGuard,
        cache: RequestCache | None,
        concurrency: int,
    ) -> None:
        self.provider = provider
        self.stages = stages
        self.base_extra = base_extra
        self.guard = guard
        self.cache = cache
        self.concurrency = concurrency
        self.stats = TeacherStats()
        self._slots = threading.Semaphore(concurrency)
        self._lock = threading.Lock()

    @property
    def model(self) -> str:
        return self.provider.model

    def request_extra(self, stage: Stage) -> dict[str, Any]:
        settings = self.stages[stage]
        extra = {**self.base_extra, **settings.extra}
        if settings.json_mode:
            extra["response_format"] = {"type": "json_object"}
        return extra

    def call(self, stage: Stage, messages: Sequence[Message], *, seed: int) -> ChatResult:
        settings = self.stages[stage]
        extra = self.request_extra(stage)
        key = request_key(
            provider=self.provider.name,
            model=self.provider.model,
            messages=messages,
            temperature=settings.temperature,
            max_tokens=settings.max_tokens,
            seed=seed,
            extra=extra,
        )
        if self.cache is not None:
            hit = self.cache.get(key)
            if hit is not None:
                with self._lock:
                    self.stats.cache_hits += 1
                return hit
        self.guard.check(estimate_tokens(messages), settings.max_tokens)
        with self._slots:
            result = self.provider.chat(
                messages,
                temperature=settings.temperature,
                max_tokens=settings.max_tokens,
                seed=seed,
                extra=extra,
            )
        self.guard.record(result, stage)
        if self.cache is not None:
            self.cache.put(key, result)
        with self._lock:
            self.stats.calls += 1
            self.stats.input_tokens += result.input_tokens
            self.stats.output_tokens += result.output_tokens
            self.stats.seconds += result.latency_s
            self.stats.reasoning_leaks += int(result.reasoning_chars > 0)
            self.stats.truncated += int(result.truncated)
        if result.reasoning_chars:
            log.warning("The teacher returned thinking text on a %s call; check extra_body.", stage)
        return result


def stage_map(cfg: DataConfig) -> dict[str, StageSettings]:
    stages = cfg.teacher.stages
    return {
        "brief": stages.brief,
        "answers": stages.answers,
        "output": stages.output,
        "critique": stages.critique,
    }


def build_teacher(
    cfg: DataConfig,
    *,
    endpoint: Endpoint | None = None,
    provider: Provider | None = None,
    cache: RequestCache | None = None,
) -> Teacher:
    """Wire the teacher from ``configs/data.yaml`` and ``.env``."""
    endpoint = endpoint or resolve_endpoint(cfg.teacher)
    guard = SpendGuard(
        max_usd=cfg.budget.max_usd, price=cfg.teacher.price_usd_per_mtok, is_local=endpoint.is_local
    )
    if provider is None:
        provider = OpenAICompatProvider(
            endpoint,
            timeout_s=cfg.teacher.request_timeout_s,
            max_attempts=cfg.teacher.max_attempts,
        )
    concurrency = (
        cfg.teacher.concurrency_local if endpoint.is_local else cfg.teacher.concurrency_hosted
    )
    return Teacher(
        provider,
        stages=stage_map(cfg),
        base_extra=dict(cfg.teacher.extra_body),
        guard=guard,
        cache=cache if cache is not None else RequestCache(),
        concurrency=concurrency,
    )
