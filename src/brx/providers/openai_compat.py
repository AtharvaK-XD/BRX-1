"""A provider for any OpenAI-compatible chat endpoint: local Ollama, vLLM or a hosted service.

The base URL, model and API key come from ``.env`` (``TEACHER_BASE_URL``, ``TEACHER_MODEL``,
``TEACHER_API_KEY``), falling back to ``configs/data.yaml``. The API key is held as a secret and
never printed or logged. Network errors, rate limits and 5xx responses are retried with
exponential backoff.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, SecretStr
from tenacity import (
    RetryCallState,
    Retrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from brx import paths
from brx.config import TeacherSection
from brx.logging_utils import get_logger
from brx.providers.base import ChatResult, ProviderError
from brx.render import Message

log = get_logger(__name__)

ENV_KEYS = ("TEACHER_BASE_URL", "TEACHER_MODEL", "TEACHER_API_KEY")
LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "0.0.0.0"})
_ERROR_BODY_LIMIT = 300

WaitStrategy = Callable[[RetryCallState], float]


class RetryableHTTPError(ProviderError):
    """A 429 or 5xx response: worth retrying."""


class Endpoint(BaseModel):
    model_config = ConfigDict(frozen=True)

    base_url: str
    model: str
    api_key: SecretStr | None = None

    @property
    def is_local(self) -> bool:
        return (urlparse(self.base_url).hostname or "") in LOCAL_HOSTS


def read_env(env_file: Path = paths.ENV_FILE) -> dict[str, str]:
    """Teacher settings from ``.env``, overridden by real environment variables (Colab/Kaggle)."""
    values: dict[str, str] = {}
    if env_file.is_file():
        for key, value in dotenv_values(env_file).items():
            if key in ENV_KEYS and value:
                values[key] = value.strip()
    for key in ENV_KEYS:
        if os.environ.get(key, "").strip():
            values[key] = os.environ[key].strip()
    return values


def resolve_endpoint(cfg: TeacherSection, env: Mapping[str, str] | None = None) -> Endpoint:
    values = read_env() if env is None else env
    key = (values.get("TEACHER_API_KEY") or "").strip()
    return Endpoint(
        base_url=((values.get("TEACHER_BASE_URL") or "").strip() or cfg.base_url).rstrip("/"),
        model=(values.get("TEACHER_MODEL") or "").strip() or cfg.model,
        api_key=SecretStr(key) if key else None,
    )


def _log_retry(state: RetryCallState) -> None:
    error = state.outcome.exception() if state.outcome else None
    log.warning("Teacher call failed (attempt %d): %s. Retrying.", state.attempt_number, error)


class OpenAICompatProvider:
    name = "openai_compat"

    def __init__(
        self,
        endpoint: Endpoint,
        *,
        timeout_s: float,
        max_attempts: int,
        client: httpx.Client | None = None,
        wait: WaitStrategy | None = None,
    ) -> None:
        self.endpoint = endpoint
        self.model = endpoint.model
        self._max_attempts = max_attempts
        self._wait: WaitStrategy = wait or wait_exponential(multiplier=1, min=2, max=60)
        self._client = client or httpx.Client(timeout=timeout_s)

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> OpenAICompatProvider:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.endpoint.api_key is not None:
            headers["Authorization"] = f"Bearer {self.endpoint.api_key.get_secret_value()}"
        return headers

    def _post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        response = self._client.post(
            f"{self.endpoint.base_url}{path}", json=body, headers=self._headers()
        )
        if response.status_code == 429 or response.status_code >= 500:
            raise RetryableHTTPError(f"HTTP {response.status_code} from {self.endpoint.base_url}")
        if response.status_code >= 400:
            detail = response.text[:_ERROR_BODY_LIMIT].replace("\n", " ")
            raise ProviderError(
                f"HTTP {response.status_code} from {self.endpoint.base_url}: {detail}"
            )
        data = response.json()
        if not isinstance(data, dict):
            raise ProviderError("the teacher returned JSON that is not an object")
        return data

    def list_models(self) -> list[str]:
        response = self._client.get(f"{self.endpoint.base_url}/models", headers=self._headers())
        if response.status_code >= 400:
            raise ProviderError(f"HTTP {response.status_code} listing models")
        data = response.json().get("data", [])
        return sorted(str(item.get("id")) for item in data if isinstance(item, dict))

    def chat(
        self,
        messages: Sequence[Message],
        *,
        temperature: float,
        max_tokens: int,
        seed: int | None,
        extra: Mapping[str, Any] | None = None,
    ) -> ChatResult:
        body: dict[str, Any] = {
            **(extra or {}),
            "model": self.model,
            "messages": [dict(message) for message in messages],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        if seed is not None:
            body["seed"] = seed
        retrying = Retrying(
            stop=stop_after_attempt(self._max_attempts),
            wait=self._wait,
            retry=retry_if_exception_type((httpx.TransportError, RetryableHTTPError)),
            before_sleep=_log_retry,
            reraise=True,
        )
        start = time.perf_counter()
        try:
            for attempt in retrying:
                with attempt:
                    data = self._post("/chat/completions", body)
        except (httpx.TransportError, RetryableHTTPError) as exc:
            raise ProviderError(
                f"teacher at {self.endpoint.base_url} failed after {self._max_attempts} "
                f"attempts: {exc}"
            ) from exc
        return parse_chat_response(data, latency_s=time.perf_counter() - start, model=self.model)


def parse_chat_response(data: Mapping[str, Any], *, latency_s: float, model: str) -> ChatResult:
    try:
        choice = data["choices"][0]
        message = choice["message"]
    except (KeyError, IndexError, TypeError) as exc:
        raise ProviderError("the teacher response has no choices[0].message") from exc
    usage = data.get("usage") or {}
    reasoning = message.get("reasoning") or message.get("reasoning_content") or ""
    return ChatResult(
        text=str(message.get("content") or ""),
        input_tokens=int(usage.get("prompt_tokens") or 0),
        output_tokens=int(usage.get("completion_tokens") or 0),
        latency_s=latency_s,
        model=str(data.get("model") or model),
        finish_reason=choice.get("finish_reason"),
        reasoning_chars=len(str(reasoning)),
    )
