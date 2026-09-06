"""The outbound guards. The SSRF one is the reason this module exists.

Every test here patches `net._resolve`: the suite must never touch a real
resolver, or the guards would be testing someone else's DNS.
"""

from __future__ import annotations

import httpx
import pytest
import respx

from shortlist import net


@pytest.fixture(autouse=True)
def _no_real_dns(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_resolve(host: str) -> list[str]:
        return {
            "example.com": ["93.184.216.34"],
            "cdn.example.com": ["93.184.216.35"],
            "evil.example": ["10.0.0.150"],
            "split.example": ["93.184.216.34", "127.0.0.1"],
            "nothing.example": [],
        }.get(host, ["93.184.216.34"])

    monkeypatch.setattr(net, "_resolve", fake_resolve)


async def test_rejects_non_http_schemes() -> None:
    for url in ("file:///etc/passwd", "ftp://example.com/x", "javascript:alert(1)"):
        with pytest.raises(net.UrlRejected, match="scheme"):
            await net.vet(url)


async def test_rejects_a_host_resolving_into_the_lan() -> None:
    with pytest.raises(net.UrlRejected, match="non-public address"):
        await net.vet("https://evil.example/product")


async def test_rejects_a_host_with_one_private_answer() -> None:
    """A name returning one public and one private address is not a coin toss."""
    with pytest.raises(net.UrlRejected, match="non-public address"):
        await net.vet("https://split.example/product")


async def test_rejects_a_host_that_resolves_to_nothing() -> None:
    with pytest.raises(net.UrlRejected, match="resolved to nothing"):
        await net.vet("https://nothing.example/")


def test_registrable_domain() -> None:
    assert net.registrable_domain("https://www.elgiganten.se/product/1") == "elgiganten.se"
    assert net.registrable_domain("https://shop.example.co.uk/x") == "example.co.uk"
    assert net.registrable_domain("not a url") == ""


@respx.mock
async def test_fetch_text_returns_body_and_validators() -> None:
    respx.get("https://example.com/p").mock(
        return_value=httpx.Response(
            200,
            html="<html><body>hello</body></html>",
            headers={"ETag": 'W/"abc"', "Last-Modified": "Wed, 02 Sep 2026 10:00:00 GMT"},
        )
    )
    async with net.build_client() as client:
        result = await net.fetch_text(client, "https://example.com/p", max_bytes=100_000)
    assert "hello" in result.body
    assert result.status == 200
    assert result.etag == 'W/"abc"'
    assert result.last_modified is not None


@respx.mock
async def test_fetch_text_does_not_raise_on_a_429() -> None:
    """A retailer's 429 is information to record, not an exception to unwind.

    This is the elgiganten.se path: the caller marks the source blocked and
    falls back to the search snippet, which it cannot do if the fetch throws.
    """
    respx.get("https://example.com/p").mock(return_value=httpx.Response(429, text="slow down"))
    async with net.build_client() as client:
        result = await net.fetch_text(client, "https://example.com/p", max_bytes=100_000)
    assert result.status == 429


@respx.mock
async def test_fetch_text_aborts_over_the_byte_cap() -> None:
    respx.get("https://example.com/big").mock(
        return_value=httpx.Response(200, text="x" * 5000, headers={"content-type": "text/html"})
    )
    async with net.build_client() as client:
        with pytest.raises(net.DownloadTooLarge):
            await net.fetch_text(client, "https://example.com/big", max_bytes=1000)


@respx.mock
async def test_declared_content_length_is_refused_before_reading() -> None:
    respx.get("https://example.com/big").mock(
        return_value=httpx.Response(200, text="ok", headers={"content-length": "999999"})
    )
    async with net.build_client() as client:
        with pytest.raises(net.DownloadTooLarge, match="declared"):
            await net.fetch_text(client, "https://example.com/big", max_bytes=1000)


@respx.mock
async def test_rejects_an_unexpected_content_type() -> None:
    respx.get("https://example.com/x.zip").mock(
        return_value=httpx.Response(200, content=b"PK", headers={"content-type": "application/zip"})
    )
    async with net.build_client() as client:
        with pytest.raises(net.UrlRejected, match="content-type"):
            await net.fetch_text(client, "https://example.com/x.zip", max_bytes=1000)


@respx.mock
async def test_redirect_hops_are_followed_and_re_vetted() -> None:
    respx.get("https://example.com/a").mock(
        return_value=httpx.Response(302, headers={"location": "https://cdn.example.com/b"})
    )
    respx.get("https://cdn.example.com/b").mock(return_value=httpx.Response(200, text="arrived"))
    async with net.build_client() as client:
        result = await net.fetch_text(client, "https://example.com/a", max_bytes=1000)
    assert result.body == "arrived"


@respx.mock
async def test_a_redirect_into_the_lan_is_refused() -> None:
    """The whole reason redirects are walked here instead of by httpx."""
    respx.get("https://example.com/a").mock(
        return_value=httpx.Response(302, headers={"location": "https://evil.example/admin"})
    )
    async with net.build_client() as client:
        with pytest.raises(net.UrlRejected, match="non-public address"):
            await net.fetch_text(client, "https://example.com/a", max_bytes=1000)


@respx.mock
async def test_a_relative_redirect_cannot_smuggle_a_host() -> None:
    respx.get("https://example.com/a").mock(
        return_value=httpx.Response(302, headers={"location": "/b"})
    )
    respx.get("https://example.com/b").mock(return_value=httpx.Response(200, text="same host"))
    async with net.build_client() as client:
        result = await net.fetch_text(client, "https://example.com/a", max_bytes=1000)
    assert result.body == "same host"


@respx.mock
async def test_a_redirect_loop_is_capped() -> None:
    respx.get("https://example.com/loop").mock(
        return_value=httpx.Response(302, headers={"location": "https://example.com/loop"})
    )
    async with net.build_client() as client:
        with pytest.raises(net.UrlRejected, match="more than"):
            await net.fetch_text(client, "https://example.com/loop", max_bytes=1000)


@respx.mock
async def test_a_redirect_without_a_location_is_refused() -> None:
    respx.get("https://example.com/a").mock(return_value=httpx.Response(301))
    async with net.build_client() as client:
        with pytest.raises(net.UrlRejected, match="without a Location"):
            await net.fetch_text(client, "https://example.com/a", max_bytes=1000)


@respx.mock
async def test_304_is_not_treated_as_a_redirect() -> None:
    """It carries no Location; treating the whole 3xx range as redirects broke
    the cheap revalidation path in the project this was ported from."""
    respx.get("https://example.com/p").mock(return_value=httpx.Response(304))
    async with net.build_client() as client:
        result = await net.fetch_text(client, "https://example.com/p", max_bytes=1000)
    assert result.status == 304
