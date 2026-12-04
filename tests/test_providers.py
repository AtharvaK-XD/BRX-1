import json
from pathlib import Path

import httpx
import pytest
from tenacity import wait_none

from brx.config import ConfigError, PriceSection, load_data_config
from brx.providers.base import BudgetExceeded, ChatResult, ProviderError
from brx.providers.budget import SpendGuard
from brx.providers.cache import RequestCache, request_key
from brx.providers.openai_compat import (
    Endpoint,
    OpenAICompatProvider,
    read_env,
    resolve_endpoint,
)
from brx.providers.teacher import Teacher, stage_map

MESSAGES = [{"role": "user", "content": "hello"}]
OK_BODY = {
    "model": "m",
    "choices": [{"message": {"content": "hi there"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 7, "completion_tokens": 3},
}


def _provider(handler, *, key: str | None = None, attempts: int = 3) -> OpenAICompatProvider:
    endpoint = Endpoint(
        base_url="http://localhost:11434/v1",
        model="m",
        api_key=None if key is None else key,
    )
    client = httpx.Client(transport=httpx.MockTransport(handler))
    return OpenAICompatProvider(
        endpoint, timeout_s=5, max_attempts=attempts, client=client, wait=wait_none()
    )


def test_resolve_endpoint_prefers_env_over_config() -> None:
    cfg = load_data_config().teacher
    default = resolve_endpoint(cfg, {})
    assert (default.base_url, default.model, default.api_key) == (cfg.base_url, cfg.model, None)
    assert default.is_local
    env = {
        "TEACHER_BASE_URL": "https://api.example.com/v1/",
        "TEACHER_MODEL": "other",
        "TEACHER_API_KEY": "sk-test-not-real",  # pragma: allowlist secret
    }
    custom = resolve_endpoint(cfg, env)
    assert custom.base_url == "https://api.example.com/v1"
    assert custom.model == "other"
    assert not custom.is_local
    assert "sk-test-not-real" not in repr(custom)
    assert custom.api_key is not None
    assert custom.api_key.get_secret_value() == "sk-test-not-real"


def test_read_env_takes_only_teacher_keys(tmp_path: Path, monkeypatch) -> None:
    for key in ("TEACHER_BASE_URL", "TEACHER_MODEL", "TEACHER_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text("HF_TOKEN=abc\nTEACHER_MODEL=qwen\nTEACHER_API_KEY=\n", encoding="utf-8")
    assert read_env(env_file) == {"TEACHER_MODEL": "qwen"}
    monkeypatch.setenv("TEACHER_MODEL", "from-env")
    assert read_env(env_file) == {"TEACHER_MODEL": "from-env"}


def test_chat_sends_the_request_and_parses_the_reply() -> None:
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("Authorization")
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json=OK_BODY)

    result = _provider(handler).chat(
        MESSAGES, temperature=0.5, max_tokens=50, seed=9, extra={"reasoning_effort": "none"}
    )
    assert seen["url"] == "http://localhost:11434/v1/chat/completions"
    assert seen["auth"] is None
    body = seen["body"]
    assert body["model"] == "m"
    assert body["messages"] == MESSAGES
    assert (body["temperature"], body["max_tokens"], body["seed"]) == (0.5, 50, 9)
    assert body["reasoning_effort"] == "none"
    assert body["stream"] is False
    assert result.text == "hi there"
    assert (result.input_tokens, result.output_tokens) == (7, 3)
    assert not result.truncated
    assert result.reasoning_chars == 0


def test_api_key_goes_only_in_the_header() -> None:
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["auth"] = request.headers.get("Authorization")
        seen["body"] = request.content.decode()
        return httpx.Response(200, json=OK_BODY)

    _provider(handler, key="sk-test-not-real").chat(
        MESSAGES, temperature=0, max_tokens=5, seed=None
    )
    assert seen["auth"] == "Bearer sk-test-not-real"
    assert "sk-test-not-real" not in seen["body"]


def test_reasoning_and_truncation_are_reported() -> None:
    body = {
        "choices": [
            {"message": {"content": "x", "reasoning": "let me think"}, "finish_reason": "length"}
        ]
    }
    result = _provider(lambda r: httpx.Response(200, json=body)).chat(
        MESSAGES, temperature=0, max_tokens=5, seed=1
    )
    assert result.truncated
    assert result.reasoning_chars == len("let me think")


def test_server_errors_are_retried_then_succeed() -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(503) if calls["n"] < 3 else httpx.Response(200, json=OK_BODY)

    result = _provider(handler).chat(MESSAGES, temperature=0, max_tokens=5, seed=1)
    assert result.text == "hi there"
    assert calls["n"] == 3


def test_retries_stop_after_max_attempts() -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(429)

    with pytest.raises(ProviderError, match="failed after 2 attempts"):
        _provider(handler, attempts=2).chat(MESSAGES, temperature=0, max_tokens=5, seed=1)
    assert calls["n"] == 2


def test_client_errors_are_not_retried() -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(404, text="model not found")

    with pytest.raises(ProviderError, match="404"):
        _provider(handler).chat(MESSAGES, temperature=0, max_tokens=5, seed=1)
    assert calls["n"] == 1


def test_network_errors_are_retried() -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            raise httpx.ConnectError("refused")
        return httpx.Response(200, json=OK_BODY)

    assert _provider(handler).chat(MESSAGES, temperature=0, max_tokens=5, seed=1).text
    assert calls["n"] == 2


def _result(**overrides) -> ChatResult:
    values = {"text": "t", "input_tokens": 1000, "output_tokens": 500, "latency_s": 1.0}
    return ChatResult(model="m", **{**values, **overrides})


def test_request_key_depends_on_every_field() -> None:
    base = {
        "provider": "p",
        "model": "m",
        "messages": MESSAGES,
        "temperature": 0.7,
        "max_tokens": 10,
        "seed": 1,
        "extra": {"a": 1},
    }
    key = request_key(**base)
    assert key == request_key(**base)
    for field, value in [("seed", 2), ("extra", {"a": 2}), ("temperature", 0.6), ("model", "n")]:
        assert request_key(**{**base, field: value}) != key


def test_cache_round_trip_and_bad_entries(tmp_path: Path) -> None:
    cache = RequestCache(tmp_path)
    assert cache.get("ab" * 32) is None
    cache.put("ab" * 32, _result())
    hit = cache.get("ab" * 32)
    assert hit is not None and hit.cached and hit.text == "t"
    (tmp_path / "ab" / f"{'ab' * 32}.json").write_text("{broken", encoding="utf-8")
    assert cache.get("ab" * 32) is None


def test_local_teacher_costs_nothing(tmp_path: Path) -> None:
    guard = SpendGuard(
        max_usd=0, price=PriceSection(), is_local=True, log_path=tmp_path / "s.jsonl"
    )
    guard.check(10**6, 10**6)
    assert guard.record(_result(), "output") == 0
    assert not (tmp_path / "s.jsonl").exists()


def test_hosted_teacher_needs_prices() -> None:
    with pytest.raises(ConfigError, match="price_usd_per_mtok"):
        SpendGuard(max_usd=1, price=PriceSection(), is_local=False)


def test_hosted_spending_is_logged_and_capped(tmp_path: Path) -> None:
    log = tmp_path / "spend.jsonl"
    price = PriceSection(input=1.0, output=2.0)
    guard = SpendGuard(max_usd=0.005, price=price, is_local=False, log_path=log)
    cost = guard.record(_result(), "output")
    assert cost == pytest.approx(0.002)
    entry = json.loads(log.read_text(encoding="utf-8"))
    assert entry["stage"] == "output" and entry["cost_usd"] == pytest.approx(0.002)
    again = SpendGuard(max_usd=0.005, price=price, is_local=False, log_path=log)
    assert again.spent_usd == pytest.approx(0.002)
    again.check(1000, 500)
    with pytest.raises(BudgetExceeded):
        again.check(2000, 1000)


class _CountingProvider:
    name = "counting"
    model = "m"

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def chat(self, messages, *, temperature, max_tokens, seed, extra=None) -> ChatResult:
        self.calls.append({"extra": dict(extra or {}), "seed": seed})
        return _result(text=f"reply {len(self.calls)}")


def test_teacher_uses_the_cache_and_stage_settings(tmp_path: Path) -> None:
    cfg = load_data_config()
    provider = _CountingProvider()
    guard = SpendGuard(max_usd=0, price=PriceSection(), is_local=True, log_path=tmp_path / "s")
    teacher = Teacher(
        provider,
        stages=stage_map(cfg),
        base_extra={"reasoning_effort": "none"},
        guard=guard,
        cache=RequestCache(tmp_path / "cache"),
        concurrency=1,
    )
    first = teacher.call("critique", MESSAGES, seed=5)
    second = teacher.call("critique", MESSAGES, seed=5)
    assert first.text == second.text == "reply 1"
    assert second.cached
    assert len(provider.calls) == 1
    extra = provider.calls[0]["extra"]
    assert extra["response_format"] == {"type": "json_object"}
    assert extra["reasoning_effort"] == "none"
    teacher.call("brief", MESSAGES, seed=5)
    assert provider.calls[1]["extra"]["presence_penalty"] == 1.5
    assert "response_format" not in provider.calls[1]["extra"]
    assert teacher.stats.calls == 2 and teacher.stats.cache_hits == 1
