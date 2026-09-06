"""How much a source's word is worth, by domain.

The tier lists are **config data, not code** (`trust:` in config.yaml). That is
what keeps this application category-agnostic at the research boundary:
researching cars instead of headphones is an edit adding `blocket.se` and
`bilweb.se`, never a change to a module.

Tier 1 is the exception and is derived per decision rather than listed: the
manufacturer of a candidate is whoever the brand is, and no fixed list could
know that in advance.

Trust is not a veto. It decides which value a cell *displays* when sources
disagree, and how much certainty that value carries — a forum post is still
recorded, it just does not outrank a datasheet.
"""

from __future__ import annotations

from typing import Final

from ..config import TrustConfig
from ..net import registrable_domain
from ..utils import slugify

Tier = str

#: sources.trust_tier is an integer 1-5 with a CHECK constraint; these are the
#: names those numbers stand for, best first.
TIER_NUMBER: Final[dict[Tier, int]] = {
    "manufacturer": 1,
    "retailer_se": 2,
    "aggregator": 2,
    "review": 3,
    "other": 4,
    "forum": 5,
}


def tier_of(
    url: str,
    cfg: TrustConfig,
    *,
    brand: str = "",
    brand_domains: dict[str, str] | None = None,
) -> Tier:
    """Which tier ``url`` belongs to for a candidate of ``brand``."""
    domain = registrable_domain(url)
    if not domain:
        return "other"

    known = (brand_domains or {}).get(brand.lower())
    if known and domain == known.lower():
        return "manufacturer"
    # A brand token in the registrable domain is the cheap heuristic — sony.com
    # for Sony, sennheiser-hearing.com for Sennheiser. It is only ever used to
    # *promote* a source, so a false negative costs precision, not correctness.
    brand_slug = slugify(brand).replace("-", "")
    if brand_slug and brand_slug in domain.replace("-", "").replace(".", ""):
        return "manufacturer"

    for tier in ("retailer_se", "aggregator", "review", "forum"):
        listed = getattr(cfg, tier, [])
        if any(domain == d.lower() or domain.endswith("." + d.lower()) for d in listed):
            return tier
    return "other"


def tier_number(tier: Tier) -> int:
    return TIER_NUMBER.get(tier, 4)


def weight_of(tier: Tier, cfg: TrustConfig) -> float:
    """The multiplier a value from this tier carries into `certainty`."""
    return float(cfg.tier_weight.get(tier, 0.45))


def is_fetchable(url: str, cfg: TrustConfig) -> bool:
    """Whether we fetch this domain's pages, as opposed to reading its snippet.

    Aggregators are excluded by default. They have no public API, their terms do
    not invite crawling, and the value is in the retailer pages they point at
    anyway — so they earn their place in search results and nowhere else.
    """
    if cfg.fetch_aggregators:
        return True
    domain = registrable_domain(url)
    return not any(domain == d.lower() or domain.endswith("." + d.lower()) for d in cfg.aggregator)
