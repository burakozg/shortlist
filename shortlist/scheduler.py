"""The background jobs. There are two, and both are cheap by construction.

**Price refresh** re-reads stored offer URLs. It costs no search credits at all,
which is what makes running it daily across every open decision reasonable.

**Cache sweep** drops page bodies well past their usefulness.

In-process APScheduler rather than a second container, matching the sibling
projects: this is a single-user application on a memory-tight NAS, and a
scheduler that needs its own process to run two jobs a day is not worth what it
costs to keep alive.

`max_instances=1` on the refresh job is deliberate. A run that overlaps itself
would double the request rate at every retailer, which is precisely the
behaviour the per-domain pacing exists to prevent — and the NAS is slow enough
that an overlap is a real possibility rather than a theoretical one.
"""

from __future__ import annotations

import sqlite3

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger

from .config import Settings
from .logging_setup import get_logger
from .research import cache, refresh
from .research.fetch import Fetcher
from .utils import iso_now

log = get_logger(__name__)


def build(settings: Settings, conn: sqlite3.Connection, fetcher: Fetcher) -> AsyncIOScheduler:
    scheduler = AsyncIOScheduler(timezone=settings.scheduler.timezone)

    async def refresh_prices() -> None:
        try:
            results = await refresh.refresh_all(conn, settings, fetcher)
        except Exception:
            log.warning("scheduler.refresh_failed", exc_info=True)
            return
        conn.execute(
            "INSERT INTO meta (key, value) VALUES ('last_price_refresh', ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (iso_now(),),
        )
        conn.commit()
        log.info(
            "scheduler.refreshed",
            decisions=len(results),
            observed=sum(r.observed for r in results),
            blocked=sum(r.blocked for r in results),
        )

    async def sweep_cache() -> None:
        try:
            with conn:
                removed = cache.sweep(conn, ttl_hours=settings.fetch.page_ttl_hours)
                conn.execute(
                    "INSERT INTO meta (key, value) VALUES ('last_cache_sweep', ?) "
                    "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                    (iso_now(),),
                )
        except Exception:
            log.warning("scheduler.sweep_failed", exc_info=True)
            return
        log.info("scheduler.swept", removed=removed)

    scheduler.add_job(
        refresh_prices,
        CronTrigger.from_crontab(settings.scheduler.price_refresh_cron),
        id="price_refresh",
        max_instances=1,
        coalesce=True,
    )
    scheduler.add_job(
        sweep_cache,
        CronTrigger.from_crontab(settings.scheduler.cache_sweep_cron),
        id="cache_sweep",
        max_instances=1,
        coalesce=True,
    )
    return scheduler
