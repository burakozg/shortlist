"""The container's boot path must apply the console's stored overrides.

This is the test that was missing. Every existing override test drove
`create_app()` with no settings, which was the one branch that read the file;
the container builds its settings in `main.py` and passes them in, so it took
the other branch and ignored every override ever saved. The admin page said
"waiting for a restart" and the restart changed nothing.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from shortlist import main, overrides
from shortlist.config import Settings, booted_settings

#: Enough config.yaml to satisfy the required chains. The autouse fixture in
#: conftest points SHORTLIST_CONFIG_FILE at an absent file, so each test here
#: supplies its own rather than reading the repo's.
CONFIG_YAML = """
llm:
  chat: [{model: openrouter/moonshotai/kimi-k2.5}]
  extract: [{model: openrouter/mistralai/mistral-small-3.2-24b-instruct}]
"""


def _deploy_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An environment shaped like the container's."""
    data_dir = tmp_path / "data"
    data_dir.mkdir(exist_ok=True)
    config = tmp_path / "config.yaml"
    config.write_text(CONFIG_YAML)
    monkeypatch.setenv("SHORTLIST_DATA_DIR", str(data_dir))
    monkeypatch.setenv("SHORTLIST_ADMIN_API_KEY", "test-key")
    monkeypatch.setenv("SHORTLIST_CONFIG_FILE", str(config))
    return data_dir


@pytest.fixture
def deployment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """...with an override the console has already stored."""
    data_dir = _deploy_env(tmp_path, monkeypatch)
    overrides.save(data_dir, {"logging.level": "DEBUG", "search.max_results": 3})
    return data_dir


def test_booted_settings_applies_the_stored_overrides(deployment: Path) -> None:
    settings = booted_settings()
    assert settings.logging.level == "DEBUG"
    assert settings.search.max_results == 3


def test_no_overrides_file_is_not_an_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _deploy_env(tmp_path, monkeypatch)
    assert booted_settings().search.max_results == 8, "the built-in default"


def test_the_console_entry_point_starts_with_them_applied(
    deployment: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The regression proper: what `main.cli()` hands uvicorn."""
    started: dict[str, Any] = {}
    monkeypatch.setattr(main, "create_app", lambda settings: started.setdefault("cfg", settings))
    monkeypatch.setattr(main, "_port_is_free", lambda host, port: True)
    monkeypatch.setattr(main.uvicorn, "run", lambda app, **kw: None)

    main.cli()

    cfg: Settings = started["cfg"]
    assert cfg.logging.level == "DEBUG", "the container ignored the saved override"
    assert cfg.search.max_results == 3


def test_the_stored_file_survives_a_restart_unchanged(deployment: Path) -> None:
    """`./deploy apply` recreates the container; /data is a bind mount."""
    booted_settings()
    assert json.loads(overrides.path_for(deployment).read_text())["logging.level"] == "DEBUG"


def test_a_defaulted_field_does_not_read_as_pending_forever(settings: Settings) -> None:
    """The banner has to clear once the value is actually running.

    A stored tier is `{"model": …}`; the running one has `max_tokens` and
    `temperature` filled in by pydantic. Comparing them raw reports drift that
    does not exist, and a banner that never clears is as useless as none.
    """
    saved = [{"model": tier.model} for tier in settings.llm.chat]
    assert overrides.normalised(settings, "llm.chat", saved) == overrides.current(
        settings, "llm.chat"
    )


def test_a_genuinely_different_model_still_reads_as_pending(settings: Settings) -> None:
    saved = [{"model": "openrouter/moonshotai/kimi-k2.5"}]
    assert overrides.normalised(settings, "llm.chat", saved) != overrides.current(
        settings, "llm.chat"
    )
