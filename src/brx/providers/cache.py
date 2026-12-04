"""Request cache: a rerun or a crash never pays (or waits) twice for one teacher call (spec 11.2).

The key hashes provider, model, messages, temperature, max_tokens, seed and any extra request
fields. Responses live under ``data/raw/cache/`` (git-ignored). Prompts and replies are data;
nothing here runs them.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from brx import paths
from brx.logging_utils import get_logger
from brx.providers.base import ChatResult
from brx.render import Message

log = get_logger(__name__)


def request_key(
    *,
    provider: str,
    model: str,
    messages: Sequence[Message],
    temperature: float,
    max_tokens: int,
    seed: int | None,
    extra: Mapping[str, Any] | None = None,
) -> str:
    payload = {
        "provider": provider,
        "model": model,
        "messages": [dict(message) for message in messages],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "seed": seed,
        "extra": dict(extra or {}),
    }
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class RequestCache:
    def __init__(self, root: Path = paths.RAW_CACHE) -> None:
        self.root = root

    def _path(self, key: str) -> Path:
        return self.root / key[:2] / f"{key}.json"

    def get(self, key: str) -> ChatResult | None:
        path = self._path(key)
        if not path.is_file():
            return None
        try:
            result = ChatResult.model_validate_json(path.read_text(encoding="utf-8"))
        except (ValidationError, ValueError) as exc:
            log.warning("Ignoring unreadable cache entry %s (%s); it will be replaced.", path, exc)
            return None
        return result.model_copy(update={"cached": True})

    def put(self, key: str, result: ChatResult) -> None:
        path = self._path(key)
        paths.ensure_dir(path.parent)
        tmp = path.with_suffix(".json.tmp")
        stored = result.model_copy(update={"cached": False})
        tmp.write_text(stored.model_dump_json(), encoding="utf-8", newline="\n")
        os.replace(tmp, path)
