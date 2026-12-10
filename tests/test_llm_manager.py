"""The homelab LLM manager feeds the `llm.chat` / `llm.extract` chains."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from shortlist.config import load_settings

CONFIG_YAML = """
llm:
  chat: [{model: openrouter/own/chat, max_tokens: 8192}]
  extract: [{model: openrouter/own/extract, max_tokens: 4096}]
"""


def _load(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, answers: dict):
    cfg = tmp_path / "config.yaml"
    cfg.write_text(CONFIG_YAML)
    monkeypatch.setenv("SHORTLIST_CONFIG_FILE", str(cfg))
    with patch("shortlist.config.resolve_llm", lambda app, task, d: answers.get(task)):
        return load_settings()


def test_chains_come_from_the_manager_with_their_params(tmp_path, monkeypatch):
    chat = {"source": "manager", "chain": [
        {"provider": "openrouter", "model": "vendor/a", "params": {"max_tokens": 8192}},
        {"provider": "openrouter", "model": "vendor/b"},
    ]}
    s = _load(tmp_path, monkeypatch, {"chat": chat})
    assert [(t.model, t.max_tokens) for t in s.llm.chat] == [("openrouter/vendor/a", 8192), ("openrouter/vendor/b", 4096)]
    assert s.llm.extract[0].model == "openrouter/own/extract"  # no answer: config stands


def test_no_answers_leaves_config_alone(tmp_path, monkeypatch):
    s = _load(tmp_path, monkeypatch, {})
    assert s.llm.chat[0].model == "openrouter/own/chat"
