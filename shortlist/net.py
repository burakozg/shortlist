"""Outbound HTTP with guardrails. Ported from podcast-digest's `net.py`.

Every outbound request in this application goes through this module: explicit
timeouts, a redirect cap, an http(s)-only scheme check, DNS resolution with
private-address rejection, and hard byte caps.

**Redirects are walked here, not by httpx.** Vetting only the URL a fetch starts
at leaves the guard checking one host while the transport connects to another,
and any host in a redirect chain can answer with a `Location` pointing at a LAN
address. Every request goes out with `follow_redirects=False` and each hop is
re-checked before it is followed. A relative `Location` is resolved against the
URL that produced it, so it cannot smuggle a host past the check.

**What changed in the port.** podcast-digest fetches URLs supplied by RSS feeds,
so it enforces a registrable-domain allowlist — a fixed set of podcast CDNs.
Here the URLs come from a search API and from pages the user asked about, and
there is no finite list of retailers worth knowing about, so the allowlist arm
is gone. Every *other* guard is kept, and the SSRF guard is the important one:
the allowlist was defence in depth, the private-address check is what actually
stops "fetch this product page" from meaning "fetch the NAS admin panel".

Accepted residual, unchanged from the original: the address is checked and then
connected to separately, so a resolver answering differently between the two
would not be caught (TOCTOU). Closing that needs a connection-pinning transport.

Politeness — per-domain rate limiting, robots.txt, circuit breaking — is *not*
here. It lives in `research/fetch.py`, layered on top, because it needs the
database and this module deliberately has no state.
"""

from __future__ import annotations

import asyncio
import ipaddress
import socket
from collections.abc import AsyncIterator, Iterable
from contextlib import asynccontextmanager
from typing import Final
from urllib.parse import urljoin, urlparse

import httpx
import tldextract

from .logging_setup import get_logger

log = get_logger(__name__)

DEFAULT_USER_AGENT: Final = (
    "shortlist/0.1 (+self-hosted personal shopping assistant; contact: local admin)"
)

MAX_REDIRECTS: Final = 5

#: Statuses that mean "go somewhere else". Deliberately not every 3xx: 304 Not
#: Modified is the answer to a conditional re-fetch and carries no Location, so
#: treating the whole range as redirects breaks the cheap revalidation path that
#: most price refreshes take.
REDIRECT_CODES: Final = frozenset({301, 302, 303, 307, 308})

#: Content types accepted for a page fetch. A retailer page is HTML; a spec
#: sheet is occasionally JSON. Anything else is not something we can extract.
TEXT_CONTENT_TYPES: Final = (
    "text/",
    "application/json",
    "application/xhtml+xml",
    "application/xml",
    "application/octet-stream",
)

#: Offline suffix-list extractor — never fetches the public suffix list at
#: runtime. The container has no reason to, and a network call here would be a
#: surprising dependency of a function that looks pure.
_extract = tldextract.TLDExtract(suffix_list_urls=(), fallback_to_snapshot=True)


class UrlRejected(Exception):
    """URL failed a security guard. Log and skip; do not retry."""


class DownloadTooLarge(Exception):
    """Response exceeded its byte cap; the transfer was aborted."""


async def _resolve(host: str) -> list[str]:
    """Addresses ``host`` resolves to.

    Its own function so tests can replace it: the suite must never touch a real
    resolver, and a hostname that happens to exist would otherwise make the
    address check depend on someone else's DNS.
    """
    loop = asyncio.get_running_loop()
    infos = await loop.getaddrinfo(host, None, proto=socket.IPPROTO_TCP)
    return [str(info[4][0]) for info in infos]


def _is_reachable_publicly(address: str) -> bool:
    """Whether ``address`` is a public unicast address we are willing to fetch."""
    try:
        parsed = ipaddress.ip_address(address)
    except ValueError:
        # Unparseable is not "safe": refuse rather than guess.
        return False
    return not (
        parsed.is_private
        or parsed.is_loopback
        or parsed.is_link_local
        or parsed.is_reserved
        or parsed.is_unspecified
        or parsed.is_multicast
    )


def registrable_domain(url: str) -> str:
    """eTLD+1 of ``url``, or '' when it cannot be determined."""
    host = urlparse(url).hostname or ""
    result = _extract(host)
    return result.registered_domain.lower() if result.registered_domain else ""


def build_client(
    *,
    timeout: float = 30.0,
    user_agent: str = DEFAULT_USER_AGENT,
) -> httpx.AsyncClient:
    """A client that never follows a redirect on its own.

    `follow_redirects=False` is not a default to be overridden — it is the whole
    mechanism by which every hop reaches `_vet`.
    """
    return httpx.AsyncClient(
        timeout=httpx.Timeout(timeout, connect=10.0),
        follow_redirects=False,
        headers={
            "User-Agent": user_agent,
            # Swedish pages first where a site negotiates, since Swedish
            # availability and pricing is the point.
            "Accept-Language": "sv-SE,sv;q=0.9,en;q=0.8",
        },
    )


async def vet(url: str) -> None:
    """Raise :class:`UrlRejected` unless ``url`` is safe to fetch.

    Scheme, host, then resolution. The DNS lookup is why this is async and why
    it is not folded into a cheap synchronous predicate: it costs a round trip,
    so it belongs where a connection is actually about to be made.
    """
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise UrlRejected(f"scheme {parsed.scheme!r} not allowed: {url!r}")
    host = parsed.hostname
    if not host:
        raise UrlRejected(f"no host in URL: {url!r}")
    try:
        addresses = await _resolve(host)
    except OSError as exc:
        raise UrlRejected(f"cannot resolve {host!r}: {exc}") from exc
    if not addresses:
        raise UrlRejected(f"{host!r} resolved to nothing")
    # *Every* answer must be public: a name returning one public and one private
    # address would otherwise be a coin toss decided by the resolver.
    for address in addresses:
        if not _is_reachable_publicly(address):
            raise UrlRejected(
                f"{host!r} resolves to non-public address {address} — "
                "refusing to fetch a LAN or loopback target"
            )


def permits(url: str) -> bool:
    """Scheme and host only, without the DNS cost. For filtering result lists."""
    parsed = urlparse(url)
    return parsed.scheme in ("http", "https") and bool(parsed.hostname)


@asynccontextmanager
async def guarded_stream(
    client: httpx.AsyncClient,
    url: str,
    *,
    headers: dict[str, str] | None = None,
) -> AsyncIterator[httpx.Response]:
    """Stream ``url``, vetting every redirect hop before following it.

    Yields the first non-redirect response.
    """
    current = url
    await vet(current)
    for _ in range(MAX_REDIRECTS + 1):
        try:
            async with client.stream(
                "GET", current, headers=headers or {}, follow_redirects=False
            ) as response:
                if response.status_code not in REDIRECT_CODES:
                    yield response
                    return
                location = response.headers.get("location")
                if not location:
                    raise UrlRejected(
                        f"{current!r}: {response.status_code} redirect without a Location header"
                    )
                target = urljoin(current, location)
        except httpx.InvalidURL as exc:
            # httpx parses the Location to populate `next_request` even when it
            # is not following redirects, so a malformed target fails there
            # before this code sees it. It is still a refused URL.
            raise UrlRejected(f"{current!r}: unusable redirect target ({exc})") from exc
        # Outside the context manager: the redirect's own body is of no interest
        # and its connection is released before the next request goes out.
        await vet(target)
        log.debug("net.redirect_followed", frm=current, to=target)
        current = target
    raise UrlRejected(f"{url!r}: more than {MAX_REDIRECTS} redirects")


def content_type_ok(content_type: str | None, allowed: Iterable[str] = TEXT_CONTENT_TYPES) -> bool:
    if not content_type:
        # Some hosts omit the header. Byte caps still apply and the payload is
        # only ever handed to a parser, never executed, so let it through.
        return True
    main = content_type.split(";", 1)[0].strip().lower()
    return any(main.startswith(prefix) for prefix in allowed)


class FetchResult:
    """What one guarded fetch produced. A plain object, not a row."""

    __slots__ = (
        "body",
        "content_type",
        "etag",
        "final_url",
        "last_modified",
        "retry_after",
        "status",
        "url",
    )

    def __init__(
        self,
        *,
        url: str,
        final_url: str,
        status: int,
        body: str,
        content_type: str | None,
        etag: str | None,
        last_modified: str | None,
        retry_after: str | None = None,
    ) -> None:
        self.url = url
        self.final_url = final_url
        self.status = status
        self.body = body
        self.content_type = content_type
        self.etag = etag
        self.last_modified = last_modified
        #: A refusing server often says how long to wait. Carried through so the
        #: caller can honour it instead of guessing a cooldown.
        self.retry_after = retry_after


async def fetch_text(
    client: httpx.AsyncClient,
    url: str,
    *,
    max_bytes: int,
    allowed_content_types: Iterable[str] = TEXT_CONTENT_TYPES,
    headers: dict[str, str] | None = None,
) -> FetchResult:
    """GET a text resource, refusing anything over ``max_bytes``.

    Does *not* raise on a non-2xx status: a 429 from a retailer is information
    the caller records and degrades on, not an exception to unwind through. Only
    a guard violation or an oversized body raises.
    """
    async with guarded_stream(client, url, headers=headers) as response:
        content_type = response.headers.get("content-type")
        if response.status_code < 400 and not content_type_ok(content_type, allowed_content_types):
            raise UrlRejected(f"unexpected content-type {content_type!r} for {url!r}")
        declared = response.headers.get("content-length")
        if declared and declared.isdigit() and int(declared) > max_bytes:
            raise DownloadTooLarge(f"{url}: declared {declared} bytes > cap {max_bytes}")
        chunks: list[bytes] = []
        total = 0
        async for chunk in response.aiter_bytes():
            total += len(chunk)
            if total > max_bytes:
                raise DownloadTooLarge(f"{url}: exceeded cap {max_bytes} bytes")
            chunks.append(chunk)
        encoding = response.charset_encoding or "utf-8"
        return FetchResult(
            url=url,
            final_url=str(response.url),
            status=response.status_code,
            body=b"".join(chunks).decode(encoding, errors="replace"),
            content_type=content_type,
            etag=response.headers.get("etag"),
            last_modified=response.headers.get("last-modified"),
            retry_after=response.headers.get("retry-after"),
        )
