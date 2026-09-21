"""The app boots and /healthz answers honestly."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from shortlist.api.app import create_app
from shortlist.config import Settings


@pytest.fixture
def client(settings: Settings) -> Iterator[TestClient]:
    # The `with` is not optional: TestClient only runs the lifespan inside it,
    # and the lifespan is what opens the database. Without it every test here
    # would exercise an app whose state was never wired up.
    with TestClient(create_app(settings)) as test_client:
        yield test_client


def test_healthz_is_open_and_reports_state(client: TestClient) -> None:
    response = client.get("/healthz")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["db"] == "ok"
    assert body["decisions"] == 0
    assert body["data_dir"] == "writable"
    # Keys are reported as present/absent, never echoed.
    assert body["search_key"] == "unset"


def test_healthz_names_an_unconfigured_search_provider(client: TestClient) -> None:
    """A missing key degrades search, and says so, rather than failing to boot."""
    body = client.get("/healthz").json()
    assert "SHORTLIST_TAVILY_API_KEY" in body["search_warning"]


def test_healthz_reports_a_broken_db_without_failing(settings: Settings, tmp_path: Path) -> None:
    """The contract: describe the problem, do not become it."""
    app = create_app(settings)
    with TestClient(app) as client:
        app.state.db.close()  # simulate the connection dying under us
        response = client.get("/healthz")
    assert response.status_code == 200
    assert response.json()["status"] == "degraded"
    assert response.json()["db"].startswith("error:")


def test_pages_render_with_the_nav_injected(client: TestClient) -> None:
    for path, label in (("/decisions", "Decisions"), ("/profile", "Profile"), ("/admin", "Admin")):
        response = client.get(path)
        assert response.status_code == 200
        assert "<!--NAV-->" not in response.text, "the placeholder should have been replaced"
        assert f">{label}</a>" in response.text
        assert response.headers["X-Robots-Tag"] == "noindex, nofollow"


def test_decision_page_shell_is_served_for_any_id(client: TestClient) -> None:
    assert client.get("/decisions/anything-at-all").status_code == 200


def test_root_redirects_to_the_list(client: TestClient) -> None:
    response = client.get("/", follow_redirects=False)
    assert response.status_code == 302
    assert response.headers["location"] == "/decisions"
