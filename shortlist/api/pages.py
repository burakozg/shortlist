"""Serving the hand-written HTML pages, with the nav injected server-side.

Each page is one self-contained file — inline `<style>`, inline `<script>`, no
build step, no CDN — which is the convention across the sibling projects and the
reason a browser can load this over a LAN with nothing else running.

The nav is the one thing that cannot live in each file, because then adding a
page means editing every page and forgetting one is invisible. Each file carries
a `<!--NAV-->` placeholder that is replaced here.

Pages are read from disk on every request in debug mode and cached otherwise:
editing a page during development should not need a restart, and in production
re-reading four files forever is pointless I/O.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import HTTPException, status
from fastapi.responses import HTMLResponse

STATIC_DIR = Path(__file__).parent / "static"

#: (path, filename, label). Order is the order they appear.
NAV_ITEMS: tuple[tuple[str, str, str], ...] = (
    ("/decisions", "decisions.html", "Decisions"),
    ("/profile", "profile.html", "Profile"),
    ("/admin", "admin.html", "Admin"),
)

#: Pages reachable by URL but not in the nav — a decision is reached from the
#: list, and a nav entry for "the decision you are not looking at" is nonsense.
EXTRA_PAGES: tuple[str, ...] = ("decision.html",)

_NAV_PLACEHOLDER = "<!--NAV-->"

_cache: dict[str, str] = {}


def _render_nav(current: str) -> str:
    parts = []
    for path, filename, label in NAV_ITEMS:
        active = ' class="active"' if filename == current else ""
        parts.append(f'<a href="{path}"{active}>{label}</a>')
    return f"<nav>{''.join(parts)}</nav>"


def render(filename: str, *, cache: bool = True) -> str:
    """The page's HTML with its nav filled in."""
    if cache and filename in _cache:
        return _cache[filename]
    path = STATIC_DIR / filename
    # Defence against a route ever passing a caller-supplied name: resolve and
    # confirm the result is still inside STATIC_DIR before reading it.
    if path.resolve().parent != STATIC_DIR.resolve() or not path.is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="no such page")
    html = path.read_text(encoding="utf-8").replace(_NAV_PLACEHOLDER, _render_nav(filename))
    if cache:
        _cache[filename] = html
    return html


def page_response(filename: str, *, cache: bool = True) -> HTMLResponse:
    return HTMLResponse(
        render(filename, cache=cache),
        # The page shell carries no data — every value on it arrives from an
        # authenticated API call the script makes — but it is still this app's
        # UI and has no business in anyone's index.
        headers={"X-Robots-Tag": "noindex, nofollow"},
    )


def clear_cache() -> None:
    _cache.clear()
