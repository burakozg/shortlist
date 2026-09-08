"""The FastAPI application.

Two routers, and the split matters: `health_router` is unauthenticated and must
never 500 because a dependency is down — Docker's HEALTHCHECK and the deploy
script's probe both read it, and a health endpoint that fails when the thing it
reports on fails tells you nothing you didn't already know. Everything else
hangs off `api_router`, which carries a blanket API-key dependency so a new
route cannot be added unauthenticated by forgetting a decorator.
"""

from __future__ import annotations

import sqlite3
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any

from fastapi import APIRouter, Depends, FastAPI, Request
from fastapi.responses import RedirectResponse

from .. import __version__, db, overrides
from ..agent import runner
from ..config import Settings, booted_settings
from ..logging_setup import configure, get_logger, secret_state
from . import pages
from .auth import require_api_key

log = get_logger(__name__)

health_router = APIRouter()
api_router = APIRouter(prefix="/api", dependencies=[Depends(require_api_key)])


@health_router.get("/healthz")
async def healthz(request: Request) -> dict[str, Any]:
    """Liveness and configuration report. Never raises.

    Every probe here is wrapped, because the contract is that this endpoint
    describes the system's state rather than sharing it. A database that cannot
    be read is `"db": "error: ..."` and HTTP 200 — the container is up, and the
    thing that is wrong is named.
    """
    settings: Settings = request.app.state.settings
    conn: sqlite3.Connection | None = getattr(request.app.state, "db", None)

    report: dict[str, Any] = {
        "status": "ok",
        "version": __version__,
        "time": datetime.now(UTC).isoformat(timespec="seconds"),
    }

    try:
        if conn is None:
            report["db"] = "not opened"
        else:
            row = conn.execute("SELECT COUNT(*) AS n FROM decisions").fetchone()
            report["db"] = "ok"
            report["decisions"] = int(row["n"])
    except Exception as exc:
        report["db"] = f"error: {type(exc).__name__}"
        report["status"] = "degraded"

    try:
        probe = settings.data_dir / ".writable"
        settings.data_dir.mkdir(parents=True, exist_ok=True)
        probe.write_text("", encoding="utf-8")
        probe.unlink(missing_ok=True)
        report["data_dir"] = "writable"
    except Exception as exc:
        report["data_dir"] = f"error: {type(exc).__name__}"
        report["status"] = "degraded"

    report["search_provider"] = settings.search.provider
    report["search_key"] = secret_state(settings.provider_key(settings.search.provider))
    if settings.search_warning:
        report["search_warning"] = settings.search_warning
    report["admin_key"] = secret_state(getattr(request.app.state, "admin_api_key", None))
    llm = getattr(request.app.state, "llm", None)
    report["model"] = (
        "not configured" if llm is None else ("loaded" if getattr(llm, "loaded", True) else "idle")
    )
    return report


@health_router.get("/", include_in_schema=False)
async def root() -> RedirectResponse:
    return RedirectResponse(url="/decisions", status_code=302)


def _register_pages(app: FastAPI, *, cache: bool) -> None:
    for path, filename, _label in pages.NAV_ITEMS:
        app.add_api_route(
            path,
            _page_handler(filename, cache=cache),
            methods=["GET"],
            include_in_schema=False,
        )
    # The decision workbench. The id is not passed to the renderer — the shell
    # is the same for every decision and the page fetches its own data.
    app.add_api_route(
        "/decisions/{decision_id}",
        _page_handler("decision.html", cache=cache),
        methods=["GET"],
        include_in_schema=False,
    )


def _page_handler(filename: str, *, cache: bool) -> Any:
    async def handler() -> Any:
        return pages.page_response(filename, cache=cache)

    return handler


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build the application. Takes settings so tests need no environment."""
    # Explicit settings are taken as given (tests, and `main.py`, which has
    # already applied the overrides). Otherwise load them the way a deployment
    # does — including the console's stored overrides.
    cfg = settings if settings is not None else booted_settings()
    if settings is None and (applied := overrides.load_flat(cfg.data_dir)):
        log.info("app.overrides_applied", keys=sorted(applied))
    configure(level=cfg.logging.level, json_logs=cfg.logging.json_logs)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        conn = db.connect(cfg.db_path)
        app.state.db = conn
        # No model credentials means no model, not a broken app: the document
        # and the scoring work entirely without one, and a sheet can be built by
        # hand. Routes check for None rather than assuming a client exists.
        #
        # Lazy, and that matters here rather than being tidiness: importing
        # litellm takes minutes on this NAS under load, and doing it in the
        # lifespan leaves the app listening but unhealthy for all of it — which
        # a deploy probe cannot distinguish from a crash. See llm/lazy.py.
        if cfg.openrouter_api_key or cfg.anthropic_api_key:
            from ..llm.lazy import LazyLLM

            app.state.llm = LazyLLM(cfg, conn)
        else:
            app.state.llm = None
        log.info(
            "app.started",
            version=__version__,
            db=str(cfg.db_path),
            port=cfg.api.port,
            search_provider=cfg.search.provider,
            search_key=secret_state(cfg.provider_key(cfg.search.provider)),
        )
        if cfg.search_warning:
            log.warning("app.search_unconfigured", detail=cfg.search_warning)
        # One fetcher for the process. It owns the HTTP client, the per-domain
        # pacing and the concurrency gate — all of which are only meaningful if
        # every request shares them. A fetcher per request would let ten
        # concurrent calls hit one retailer ten times at once, politely, each.
        from ..research.fetch import Fetcher

        async with Fetcher(cfg, conn) as fetcher:
            app.state.fetcher = fetcher
            jobs = None
            if cfg.scheduler.enabled:
                from ..scheduler import build

                jobs = build(cfg, conn, fetcher)
                jobs.start()
                log.info(
                    "scheduler.started",
                    price_refresh=cfg.scheduler.price_refresh_cron,
                    cache_sweep=cfg.scheduler.cache_sweep_cron,
                )
            try:
                yield
            finally:
                # Turns outlive their connection, so they have to be stopped
                # here rather than by the client going away.
                await runner.shutdown()
                if jobs is not None:
                    jobs.shutdown(wait=False)
                conn.close()

    app = FastAPI(
        title="shortlist",
        version=__version__,
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
    )
    app.state.settings = cfg
    app.state.admin_api_key = cfg.admin_api_key.get_secret_value() if cfg.admin_api_key else None
    # Imported for its decorators' side effect of populating `api_router`, and
    # imported *here* rather than at module scope because routes.py imports
    # `api_router` from this module — the cycle only resolves in this direction.
    from . import routes  # noqa: F401

    app.include_router(health_router)
    app.include_router(api_router)
    _register_pages(app, cache=cfg.logging.level != "DEBUG")
    return app
