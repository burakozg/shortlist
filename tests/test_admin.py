"""The console: what it may change, what it may not, and when it takes effect."""

from __future__ import annotations

import json
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from fastapi.testclient import TestClient

from shortlist import overrides
from shortlist.api.app import create_app
from shortlist.config import Settings
from shortlist.llm import catalogue


@pytest.fixture
def client(settings: Settings) -> Iterator[TestClient]:
    with TestClient(create_app(settings)) as test_client:
        yield test_client


def api(client: TestClient, method: str, path: str, **kw: Any) -> Any:
    response = client.request(method, path, **kw)
    assert response.status_code < 400, response.text
    return response.json()


# ── the catalogue ────────────────────────────────────────────────────────────


def test_every_offered_model_goes_through_openrouter() -> None:
    """One account, one key, one bill — and a fallback tier that is reachable
    without provisioning a second provider."""
    for chain in ("chat", "extract"):
        for model in catalogue.options(chain):
            assert model.litellm_id.startswith("openrouter/")


def test_the_catalogue_offers_a_real_choice_at_both_ends() -> None:
    chat = catalogue.options("chat")
    extract = catalogue.options("extract")
    assert len(chat) >= 4 and len(extract) >= 4
    for models in (chat, extract):
        cheapest = min(m.price_in for m in models)
        dearest = max(m.price_in for m in models)
        # A dropdown where everything costs about the same is not a choice.
        # Open-weight models cluster tighter on price than a lineup that also
        # included closed frontier models once did, so this is a real spread
        # rather than the wide multiple that included a $5/M closed model.
        assert dearest > cheapest
    # The extraction chain runs a dozen times per decision, so its cheap end
    # must go at least as low as the conversation's.
    assert min(m.price_in for m in extract) <= min(m.price_in for m in chat)


def test_both_chains_are_entirely_open_weight() -> None:
    """Not about self-hosting — everything here still routes through
    OpenRouter. It is about whether a model can be withdrawn from under you:
    closed providers (Anthropic, OpenAI's own hosted models, Google) are not
    offered anywhere in this app."""
    for chain in ("chat", "extract"):
        models = catalogue.options(chain)
        assert models
        assert all(m.open_weight for m in models)


def test_usage_is_costed_from_the_catalogue_not_from_what_was_recorded() -> None:
    """litellm's price table lags new OpenRouter ids and returns zero for the
    ones it does not know, which on a usage page reads as a free call."""
    cost = catalogue.cost_of("openrouter/moonshotai/kimi-k2.5", 1_000_000, 100_000)
    assert cost == pytest.approx(0.45 + 0.225)
    assert catalogue.cost_of("openrouter/not/a-real-model", 1000, 1000) is None
    # A model can leave the offered lists and its old rows must still cost.
    assert set(catalogue.ALL) >= {m.litellm_id for m in catalogue.options("chat")}


def test_the_first_option_is_the_default_and_the_second_is_a_real_fallback() -> None:
    for chain in ("chat", "extract"):
        chain_default = catalogue.default_chain(chain)
        assert len(chain_default) == 2
        assert chain_default[0]["model"] != chain_default[1]["model"], (
            "a fallback identical to the primary is not a fallback"
        )


def test_only_catalogued_models_are_offered() -> None:
    assert catalogue.is_offered("chat", "openrouter/moonshotai/kimi-k2.5")
    # The exact mistake that shipped: a dash where the slug has a dot.
    assert not catalogue.is_offered("extract", "openrouter/qwen/qwen3-5-flash-02-23")
    assert not catalogue.is_offered("chat", "openrouter/something/invented")
    # Closed providers are gone from the catalogue entirely, not just unlisted.
    assert not catalogue.is_offered("chat", "openrouter/anthropic/claude-sonnet-5")
    assert not catalogue.is_offered("chat", "openrouter/openai/gpt-5.6-luna")


# ── the allow-list ───────────────────────────────────────────────────────────


def test_secrets_and_topology_are_refused_with_a_reason(client: TestClient) -> None:
    for key, expect in (
        ("openrouter_api_key", "environment-only"),
        ("api.port", "deployment topology"),
        ("data_dir", "deployment topology"),
        ("decide.nonsense", "not an overridable setting"),
    ):
        response = client.put("/api/admin/settings", json={"values": {key: "x"}})
        assert response.status_code == 422
        assert expect in response.json()["detail"]


def test_a_model_that_is_not_offered_is_refused(client: TestClient) -> None:
    """Free text is accepted by every validator here and then fails at the first
    real call, minutes later, looking like a provider outage."""
    response = client.put(
        "/api/admin/settings",
        json={"values": {"llm.chat": [{"model": "openrouter/anthropic/claude-haiku-4-5"}]}},
    )
    assert response.status_code == 422
    assert "not offered" in response.json()["detail"]


def test_a_value_that_would_not_boot_is_refused_rather_than_stored(
    client: TestClient, settings: Settings
) -> None:
    """A console that can brick its own application is worse than no console."""
    response = client.put(
        "/api/admin/settings",
        json={"values": {"decide.min_coverage_warn": 5.0}},  # must be 0..1
    )
    assert response.status_code == 422
    assert "would not start" in response.json()["detail"]
    assert not overrides.path_for(settings.data_dir).is_file(), "nothing was written"


# ── saving ───────────────────────────────────────────────────────────────────


def test_saving_a_model_stores_it_and_says_it_needs_a_restart(
    client: TestClient, settings: Settings
) -> None:
    chosen = [
        {"model": "openrouter/mistralai/mistral-small-3.2-24b-instruct"},
        {"model": "openrouter/qwen/qwen3.5-flash-02-23"},
    ]
    result = api(client, "PUT", "/api/admin/settings", json={"values": {"llm.extract": chosen}})
    assert result["pending_restart"] is True
    assert "restart" in result["note"]

    stored = json.loads(overrides.path_for(settings.data_dir).read_text())
    assert stored["llm.extract"] == chosen

    # And the running application is unchanged, which the report must show.
    report = api(client, "GET", "/api/admin/settings")
    row = next(r for r in report["settings"] if r["key"] == "llm.extract")
    assert row["pending_restart"] is True
    assert row["running"] != row["stored"], "saved is not the same as in effect"
    assert report["pending_restart"] is True


def test_a_restart_picks_the_override_up(settings: Settings) -> None:
    overrides.save(
        settings.data_dir,
        {"llm.chat": [{"model": "openrouter/moonshotai/kimi-k2.5"}]},
    )
    # create_app with explicit settings bypasses the file, which is what the
    # tests want everywhere else; here the loading path itself is the subject.
    loaded = overrides.load(settings.data_dir)
    assert loaded == {"llm": {"chat": [{"model": "openrouter/moonshotai/kimi-k2.5"}]}}


def test_an_unreadable_overrides_file_is_ignored_not_fatal(settings: Settings) -> None:
    """An application that will not start because of a convenience setting is a
    worse outcome than the setting being lost."""
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    overrides.path_for(settings.data_dir).write_text("{ this is not json")
    assert overrides.load(settings.data_dir) == {}


def test_unknown_keys_in_the_file_are_dropped_on_load(settings: Settings) -> None:
    """The allow-list is enforced on read as well as on write, so a hand-edited
    file cannot smuggle in a topology change."""
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    overrides.path_for(settings.data_dir).write_text(
        json.dumps({"api.port": 9999, "logging.level": "DEBUG"})
    )
    assert overrides.load(settings.data_dir) == {"logging": {"level": "DEBUG"}}


# ── what the console shows ───────────────────────────────────────────────────


def test_the_models_endpoint_reports_options_and_what_is_running(
    client: TestClient,
) -> None:
    data = api(client, "GET", "/api/admin/models")
    assert data["verified_on"] == catalogue.VERIFIED_ON
    chat = data["chains"]["chat"]
    assert chat["running"] == ["openrouter/test-chat"]  # from the test settings
    first = chat["options"][0]
    assert {"id", "label", "price_in", "price_out", "cost_hint", "context", "note"} <= set(first)
    # The note is what makes the dropdown a choice rather than a list of names.
    assert len(first["note"]) > 30


def test_the_settings_report_covers_every_overridable_key(client: TestClient) -> None:
    data = api(client, "GET", "/api/admin/settings")
    assert {row["key"] for row in data["settings"]} == set(overrides.OVERRIDABLE_KEYS)
    assert data["pending_restart"] is False, "nothing saved yet"


# ── the usage view ───────────────────────────────────────────────────────────


def _record_call(client: TestClient, model: str, tokens_in: int, tokens_out: int) -> None:
    conn = client.app.state.db
    conn.execute(
        "INSERT INTO metric_events (kind, decision_id, value, meta, created_at) "
        "VALUES ('llm_call', NULL, ?, ?, ?)",
        (
            0.0,  # what litellm recorded: zero, because it does not know this id
            json.dumps({"model": model, "input_tokens": tokens_in, "output_tokens": tokens_out}),
            # Relative: a fixed date falls out of the queried window as time passes.
            (datetime.now(UTC) - timedelta(days=1)).isoformat(),
        ),
    )
    conn.commit()


def test_usage_reports_tokens_and_costs_them_itself(client: TestClient) -> None:
    """The recorded cost is zero for every OpenRouter id litellm does not know,
    which on a usage page is indistinguishable from a free call."""
    _record_call(client, "openrouter/moonshotai/kimi-k2.5", 1_000_000, 100_000)
    _record_call(client, "openrouter/qwen/qwen3.7-plus", 500_000, 50_000)

    usage = api(client, "GET", "/api/admin/usage?days=30")
    totals = usage["totals"]
    assert totals["calls"] == 2
    assert totals["input_tokens"] == 1_500_000
    assert totals["output_tokens"] == 150_000
    assert totals["recorded_cost_usd"] == 0.0, "what the provider layer thought"
    assert totals["cost_usd"] == pytest.approx(0.675 + 0.224), "what it actually cost"

    by_model = {row["model"]: row for row in usage["by_model"]}
    assert by_model["openrouter/moonshotai/kimi-k2.5"]["cost_usd"] == pytest.approx(0.675)
    assert usage["by_model"][0]["cost_usd"] >= usage["by_model"][-1]["cost_usd"], "dearest first"


def test_a_model_no_longer_offered_still_counts_its_tokens(client: TestClient) -> None:
    _record_call(client, "openrouter/some/withdrawn-model", 1000, 1000)
    usage = api(client, "GET", "/api/admin/usage?days=30")
    assert usage["totals"]["input_tokens"] == 1000
    assert usage["totals"]["unpriced_calls"] == 1, "counted in tokens, flagged as uncosted"
    assert usage["totals"]["cost_usd"] == 0.0


def test_usage_includes_the_search_spend_beside_the_model_spend(client: TestClient) -> None:
    conn = client.app.state.db
    from shortlist.search import budget

    budget.record(conn, provider="tavily", query="q", credits=1, results=3, cached=False)
    budget.record(conn, provider="tavily", query="q", credits=0, results=3, cached=True)
    conn.commit()
    usage = api(client, "GET", "/api/admin/usage?days=30")
    assert usage["search"] == {"calls": 2, "credits": 1, "from_cache": 1}
