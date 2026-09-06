"""Getting structured facts and readable text out of a fetched page.

**JSON-LD first, always. No CSS selectors anywhere.** Most e-commerce embeds
`schema.org/Product` because Google asks it to, which means the price and the
availability arrive as *data* rather than as a number scraped out of a `<span>`
whose class name changes with the next redesign. A selector-based extractor is a
maintenance treadmill; this one survives a site rebuild untouched.

The parsing is hand-rolled rather than `extruct`, which drags in `rdflib` for a
job that is forty lines: find the script tags, `json.loads` each, flatten
`@graph`, and be forgiving about the shapes real sites emit.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from bs4 import BeautifulSoup, Tag

from ..decide import units

#: Tags whose text is never page content.
_NOISE = ("script", "style", "noscript", "nav", "header", "footer", "form", "svg", "iframe")

_WHITESPACE = re.compile(r"[ \t ]+")
_BLANK_LINES = re.compile(r"\n{3,}")

#: Prices as Swedish pages print them, for the snippet fallback: "1 495 kr",
#: "1.495:-", "2 999,00 SEK".
#:
#: `:-` takes no trailing word boundary — it ends in punctuation, so
#: requiring one meant "1.495:-" at the end of a line never matched at all.
#: The number is lazy so it stops at the marker rather than swallowing what
#: follows it.
PRICE_IN_TEXT = re.compile(r"(\d[\d\s\u00a0.,]*?)\s*(?:kr\b|SEK\b|:-)", re.IGNORECASE)


def json_ld_blocks(html: str) -> list[Any]:
    """Every `application/ld+json` payload on the page, flattened.

    Forgiving on purpose. Real sites ship trailing commas, HTML comments wrapped
    around the JSON, and several blocks where the spec suggests one. A block
    that will not parse is skipped rather than failing the page — the readable
    text is still worth having.
    """
    soup = BeautifulSoup(html, "lxml")
    blocks: list[Any] = []
    for tag in soup.find_all("script", attrs={"type": "application/ld+json"}):
        raw = tag.string or tag.get_text() or ""
        raw = raw.strip().removeprefix("<!--").removesuffix("-->").strip()
        if not raw:
            continue
        try:
            parsed = json.loads(raw)
        except ValueError:
            continue
        blocks.extend(_flatten(parsed))
    return blocks


def _flatten(node: Any) -> list[Any]:
    """`@graph` and bare lists both mean "several things"; unwrap them."""
    if isinstance(node, list):
        out: list[Any] = []
        for item in node:
            out.extend(_flatten(item))
        return out
    if isinstance(node, dict):
        if "@graph" in node:
            return _flatten(node["@graph"])
        return [node]
    return []


def _types(node: dict[str, Any]) -> set[str]:
    value = node.get("@type", "")
    values = value if isinstance(value, list) else [value]
    return {str(v).split("/")[-1].lower() for v in values}


def find_product(blocks: list[Any]) -> dict[str, Any] | None:
    """The `Product` node, if the page declares one."""
    for node in blocks:
        if isinstance(node, dict) and "product" in _types(node):
            return node
    return None


@dataclass(frozen=True, slots=True)
class Offer:
    """One price as the page stated it.

    `low`/`high` rather than a single number: an `AggregateOffer` — which is
    what a comparison site emits — is a range, and a used market has no point
    price at all. Equal low and high is the ordinary new-goods case.
    """

    low: float | None
    high: float | None
    currency: str
    availability: str | None
    seller: str | None
    #: NULL rather than a guess: Swedish consumer sites quote incl. moms and
    #: some B2B sites do not, and comparing the two silently is a real error.
    includes_vat: bool | None = None


def _number(value: Any) -> float | None:
    """A number as a page writes it, or None.

    Delegates to the same reader the spec values use. Swedish price formatting
    is the same problem twice: "1.495" is fifteen hundred, not one and a half,
    and a naive float() on it is wrong in a way that looks entirely plausible
    until it is compared against a real price.
    """
    if value is None:
        return None
    if isinstance(value, int | float):
        return float(value)
    try:
        return units.parse_number(str(value))
    except units.ConversionError:
        return None


def _availability(value: Any) -> str | None:
    if not value:
        return None
    return str(value).rstrip("/").split("/")[-1].split("#")[-1]


def offers_of(product: dict[str, Any]) -> list[Offer]:
    """Every offer the Product node carries, `Offer` or `AggregateOffer`."""
    raw = product.get("offers")
    if raw is None:
        return []
    nodes = raw if isinstance(raw, list) else [raw]
    offers: list[Offer] = []
    for node in nodes:
        if not isinstance(node, dict):
            continue
        seller = node.get("seller")
        if isinstance(seller, dict):
            seller = seller.get("name")
        if "aggregateoffer" in _types(node):
            offers.append(
                Offer(
                    low=_number(node.get("lowPrice")),
                    high=_number(node.get("highPrice")),
                    currency=str(node.get("priceCurrency") or "SEK"),
                    availability=_availability(node.get("availability")),
                    seller=str(seller) if seller else None,
                )
            )
            continue
        price = _number(node.get("price"))
        offers.append(
            Offer(
                low=price,
                high=price,
                currency=str(node.get("priceCurrency") or "SEK"),
                availability=_availability(node.get("availability")),
                seller=str(seller) if seller else None,
            )
        )
    return [o for o in offers if o.low is not None or o.high is not None]


def identity_of(product: dict[str, Any]) -> dict[str, str]:
    """Brand, name, GTIN and MPN — whatever the page declares.

    A GTIN match is decisive for deduplication later, and it arrives free here,
    so it is worth capturing on every product page even when nothing needs it yet.
    """
    brand = product.get("brand")
    if isinstance(brand, dict):
        brand = brand.get("name")
    found = {
        "brand": str(brand) if brand else "",
        "name": str(product.get("name") or ""),
        "gtin": str(product.get("gtin13") or product.get("gtin") or product.get("gtin12") or ""),
        "mpn": str(product.get("mpn") or product.get("sku") or ""),
        "image": "",
    }
    image = product.get("image")
    if isinstance(image, list) and image:
        image = image[0]
    if isinstance(image, dict):
        image = image.get("url")
    if image:
        found["image"] = str(image)
    return {k: v for k, v in found.items() if v}


def readable_text(html: str, *, max_chars: int = 40_000) -> str:
    """The page as prose, with the furniture stripped.

    Deliberately not a readability algorithm. A spec page's value is in its
    table, and every "main content" heuristic worth the name is built for
    articles and throws tables away. Removing known noise and keeping the rest
    is both simpler and better here.

    Table rows are rendered as `label: value`, because that is the shape the
    extraction prompt is asked to read and a flattened table is unusable.
    """
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(_NOISE):
        tag.decompose()

    for table in soup.find_all("table"):
        lines = []
        for row in table.find_all("tr"):
            cells = [c.get_text(" ", strip=True) for c in row.find_all(["th", "td"])]
            cells = [c for c in cells if c]
            if len(cells) >= 2:
                lines.append(f"{cells[0]}: {' '.join(cells[1:])}")
            elif cells:
                lines.append(cells[0])
        replacement = soup.new_tag("div")
        replacement.string = "\n".join(lines)
        table.replace_with(replacement)

    # Definition lists carry specs about as often as tables do.
    for definition in soup.find_all("dl"):
        pairs = []
        terms = definition.find_all("dt")
        for term in terms:
            value = term.find_next_sibling("dd")
            if isinstance(value, Tag):
                pairs.append(f"{term.get_text(' ', strip=True)}: {value.get_text(' ', strip=True)}")
        replacement = soup.new_tag("div")
        replacement.string = "\n".join(pairs)
        definition.replace_with(replacement)

    text = soup.get_text("\n")
    text = _WHITESPACE.sub(" ", text)
    text = "\n".join(line.strip() for line in text.splitlines())
    text = _BLANK_LINES.sub("\n\n", text).strip()
    return text[:max_chars]


def title_of(html: str) -> str:
    soup = BeautifulSoup(html, "lxml")
    if soup.title and soup.title.string:
        return str(soup.title.string).strip()[:200]
    heading = soup.find("h1")
    return heading.get_text(" ", strip=True)[:200] if heading else ""


def normalise_for_match(text: str) -> str:
    """Squash a string to the form the hallucination guard compares on.

    Whitespace and case only. Anything more aggressive — stripping punctuation,
    folding digits — would start matching text that is not actually on the page,
    which defeats the point of the check.
    """
    return _WHITESPACE.sub(" ", text.replace(" ", " ")).strip().lower()


def appears_in(needle: str, haystack: str) -> bool:
    """Whether ``needle`` was really printed on the page.

    The cheapest useful defence against a model inventing a specification: an
    extracted value has to quote text that is actually there. It catches
    fabricated strings, not a plausible number lifted from the wrong row of the
    right table — that residual is real, and the README says so.
    """
    if not needle.strip():
        return False
    return normalise_for_match(needle) in normalise_for_match(haystack)


def microdata_offer(html: str) -> Offer | None:
    """schema.org expressed as HTML attributes rather than as JSON.

    The second rung of the price ladder. Older Swedish e-commerce emits this
    where newer sites emit JSON-LD, and it is still *declared* data rather than
    a number scraped out of a span whose class name changes with the redesign.
    """
    soup = BeautifulSoup(html, "lxml")
    price_tag = soup.find(None, {"itemprop": "price"})
    if not isinstance(price_tag, Tag):
        return None
    raw = price_tag.get("content") or price_tag.get_text(" ", strip=True)
    price = _number(raw)
    if price is None:
        return None

    currency_tag = soup.find(None, {"itemprop": "priceCurrency"})
    currency = "SEK"
    if isinstance(currency_tag, Tag):
        currency = str(currency_tag.get("content") or currency_tag.get_text(strip=True) or "SEK")
    availability_tag = soup.find(None, {"itemprop": "availability"})
    availability = None
    if isinstance(availability_tag, Tag):
        availability = _availability(
            availability_tag.get("href") or availability_tag.get("content")
        )
    return Offer(low=price, high=price, currency=currency, availability=availability, seller=None)


def og_offer(html: str) -> Offer | None:
    """Open Graph product tags. The third rung, and the last declared one."""
    soup = BeautifulSoup(html, "lxml")
    amount = None
    currency = "SEK"
    for tag in soup.find_all("meta"):
        name = str(tag.get("property") or tag.get("name") or "").lower()
        content = tag.get("content")
        if name in ("og:price:amount", "product:price:amount"):
            amount = _number(content)
        elif name in ("og:price:currency", "product:price:currency") and content:
            currency = str(content)
    if amount is None:
        return None
    return Offer(low=amount, high=amount, currency=currency, availability=None, seller=None)


def price_in_text(text: str) -> Offer | None:
    """The last rung: a price as a Swedish page writes it, out of prose.

    Only for sources where nothing better exists — a search extract of a
    retailer that will not be fetched. Two things make it more than a regex:

    **Shipping thresholds are excluded.** "Fri frakt över 500 kr" sits in
    almost every Swedish retail snippet, and reading it as the price is not a
    weak answer, it is a confidently wrong one. Any amount preceded by a
    shipping or "from" cue is dropped.

    **Ambiguity returns nothing.** If more than one plausible price survives,
    this refuses rather than picking. A cell that stays unknown is honest and
    the coverage badge accounts for it; a cell holding the wrong one of two
    numbers is invisible.
    """
    cues = re.compile(
        r"(frakt|fr[åa]n|over|över|upp till|spara|rabatt|ord\.?\s*pris|ordinarie)",
        re.IGNORECASE,
    )
    found: list[float] = []
    for match in PRICE_IN_TEXT.finditer(text):
        # Look back only as far as the start of this clause. A flat character
        # window reaches into the previous sentence, so "Fri frakt över 500 kr.
        # Priset är 2 990 kr." had the real price excluded by the shipping
        # offer that preceded it — the opposite of the intended effect.
        window = text[max(0, match.start() - 40) : match.start()]
        clause = re.split(r"[.!?;\n]", window)[-1]
        if cues.search(clause):
            continue
        amount = _number(match.group(1))
        if amount is not None:
            found.append(amount)

    distinct = sorted(set(found))
    if len(distinct) != 1:
        return None
    return Offer(low=distinct[0], high=distinct[0], currency="SEK", availability=None, seller=None)
