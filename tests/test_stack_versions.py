from __future__ import annotations

from datetime import date
from pathlib import Path

import httpx
import pytest

from brx.data.stack_versions import (
    Source,
    StackSources,
    StackVersions,
    check_pinned_versions,
    fetch_versions,
    load_sources,
    load_stack_versions,
    major_minor,
    runtime_line,
    write_stack_versions,
)

TODAY = date(2026, 12, 4)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("19.3.1", "19.3"), ("v26.0.0", "26.0"), ("2.14.0rc1", "2.14"), ("0.165.2", "0.165")],
)
def test_major_minor(raw: str, expected: str) -> None:
    assert major_minor(raw) == expected


@pytest.mark.parametrize("raw", ["latest", "7", "x.y"])
def test_major_minor_rejects_bad_versions(raw: str) -> None:
    with pytest.raises(ValueError):
        major_minor(raw)


CYCLES = [
    {"cycle": "27", "releaseDate": "2026-10-20", "lts": False, "eol": "2027-06-01"},
    {"cycle": "26", "releaseDate": "2026-04-21", "lts": "2026-10-27", "eol": "2029-04-30"},
    {"cycle": "25", "releaseDate": "2025-10-15", "lts": False, "eol": "2026-06-01"},
    {"cycle": "24", "releaseDate": "2025-05-06", "lts": "2025-10-28", "eol": "2028-04-30"},
]


def test_runtime_line_skips_young_and_non_lts_lines() -> None:
    assert runtime_line(CYCLES, today=TODAY, min_age_days=180, lts_only=True) == "26"


def test_runtime_line_without_lts_rule_takes_newest_old_enough() -> None:
    assert runtime_line(CYCLES, today=TODAY, min_age_days=30, lts_only=False) == "27"


def test_runtime_line_skips_lines_past_end_of_life() -> None:
    cycles = [{"cycle": "3.9", "releaseDate": "2020-10-05", "eol": "2025-10-31"}]
    with pytest.raises(ValueError, match="No release line"):
        runtime_line(cycles, today=TODAY, min_age_days=0, lts_only=False)


def _handler(request: httpx.Request) -> httpx.Response:
    url = str(request.url)
    if url == "https://registry.npmjs.org/react/latest":
        return httpx.Response(200, json={"version": "19.3.0"})
    if url == "https://registry.npmjs.org/@supabase%2Fsupabase-js/latest":
        return httpx.Response(200, json={"version": "2.120.4"})
    if url == "https://pypi.org/pypi/fastapi/json":
        return httpx.Response(200, json={"info": {"version": "0.165.1"}})
    if url == "https://endoflife.date/api/nodejs.json":
        return httpx.Response(200, json=CYCLES)
    return httpx.Response(404)


def test_fetch_versions_uses_each_registry_without_network() -> None:
    sources = StackSources(
        groups={
            "javascript": {
                "node_lts": Source(registry="runtime", package="nodejs", lts_only=True),
                "react": Source(registry="npm", package="react"),
            },
            "python": {"fastapi": Source(registry="pypi", package="fastapi")},
            "services": {"supabase_js": Source(registry="npm", package="@supabase/supabase-js")},
        }
    )
    with httpx.Client(transport=httpx.MockTransport(_handler)) as client:
        versions = fetch_versions(sources, client, TODAY)
    assert versions.flat() == {
        "node_lts": "26",
        "react": "19.3",
        "fastapi": "0.165",
        "supabase_js": "2.120",
    }
    assert versions.checked_on == TODAY


def test_fetch_versions_raises_on_registry_error() -> None:
    sources = StackSources(groups={"javascript": {"x": Source(registry="npm", package="nope")}})
    with (
        httpx.Client(transport=httpx.MockTransport(_handler)) as client,
        pytest.raises(httpx.HTTPStatusError),
    ):
        fetch_versions(sources, client, TODAY)


def test_write_and_load_round_trip(tmp_path: Path) -> None:
    versions = StackVersions(
        checked_on=TODAY, javascript={"react": "19.3"}, python={"python": "3.14"}, services={}
    )
    path = write_stack_versions(versions, tmp_path / "stack_versions.yaml")
    assert path.read_text(encoding="utf-8").startswith("# Pinned versions")
    assert load_stack_versions(path) == versions


def test_committed_versions_cover_every_source() -> None:
    sources = load_sources()
    versions = load_stack_versions()
    for group, entries in sources.groups.items():
        assert set(entries) == set(getattr(versions, group)), group


@pytest.fixture(scope="module")
def committed() -> tuple[StackSources, StackVersions]:
    return load_sources(), load_stack_versions()


def test_pinned_versions_pass(committed: tuple[StackSources, StackVersions]) -> None:
    sources, versions = committed
    pinned = versions.flat()
    text = (
        f"Use React {pinned['react']} with Vite {pinned['vite']}, "
        f"Node.js {pinned['node_lts']} LTS, Python {pinned['python']} "
        f"and @supabase/supabase-js {pinned['supabase_js']}."
    )
    assert check_pinned_versions(text, sources, versions) == []


def test_less_precise_version_is_accepted(committed: tuple[StackSources, StackVersions]) -> None:
    sources, versions = committed
    major = versions.flat()["react"].split(".")[0]
    assert check_pinned_versions(f"React {major} hooks", sources, versions) == []


def test_invented_version_is_reported(committed: tuple[StackSources, StackVersions]) -> None:
    sources, versions = committed
    problems = check_pinned_versions("Build it with React 17.0 and Django 2.2.", sources, versions)
    assert len(problems) == 2
    assert "React 17.0" in problems[0]


def test_alias_inside_another_word_is_ignored(
    committed: tuple[StackSources, StackVersions],
) -> None:
    sources, versions = committed
    text = "Install pytest-django 4.9 and use preact 10.0 and Prisma ORM features."
    assert check_pinned_versions(text, sources, versions) == []
