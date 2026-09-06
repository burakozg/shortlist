"""Test fixtures.

Two autouse fixtures, both there to stop a test from reading or writing the real
deployment. The environment one matters more than it looks: a developer with
`SHORTLIST_SEARCH__PROVIDER=brave` exported would otherwise see a different
config than CI, and the failure would look like a code bug.
"""

from __future__ import annotations

import os
import sqlite3
from collections.abc import Iterator
from pathlib import Path

import pytest

from shortlist import db
from shortlist.api import auth, pages
from shortlist.config import Settings


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """No SHORTLIST_* from the developer's shell, and no .env from the repo."""
    for key in list(os.environ):
        if key.startswith("SHORTLIST_"):
            monkeypatch.delenv(key, raising=False)
    # pydantic-settings reads .env relative to the working directory, and the
    # repo has one during local development. Point it at a file that cannot
    # exist rather than deleting anyone's.
    monkeypatch.setenv("SHORTLIST_CONFIG_FILE", str(tmp_path / "absent.yaml"))
    monkeypatch.chdir(tmp_path)


@pytest.fixture(autouse=True)
def _clean_module_state() -> Iterator[None]:
    """Reset the two module-level caches so tests cannot leak into each other."""
    auth.reset_throttle()
    pages.clear_cache()
    yield
    auth.reset_throttle()
    pages.clear_cache()


#: The smallest config that validates. `llm` has no default on purpose — an
#: app with no model chain cannot do its job, and a default would hide that
#: until the first turn.
MINIMAL_LLM = {
    "chat": [{"model": "openrouter/test-chat"}],
    "extract": [{"model": "openrouter/test-extract"}],
}


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        data_dir=tmp_path / "data",
        llm=MINIMAL_LLM,  # type: ignore[arg-type]
        admin_api_key="test-key",  # type: ignore[arg-type]
        # No background jobs: a refresh racing a test would make its outcome
        # depend on the clock. The scheduler has its own tests.
        scheduler={"enabled": False},  # type: ignore[arg-type]
    )


@pytest.fixture
def conn(tmp_path: Path) -> Iterator[sqlite3.Connection]:
    connection = db.connect(tmp_path / "data" / "shortlist.db")
    yield connection
    connection.close()
