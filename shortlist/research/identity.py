"""Deciding when two candidates are the same product.

Retailers name the same thing four different ways — `Sony WH-1000XM5 Trådlösa
hörlurar Svart | Elgiganten`, `WH1000XM5B`, `Sony WH-1000XM5 - Svart` — and a
shortlist with the same headphones on it twice is worse than useless, because
the min-max normalisation then treats one product as two data points.

The rule is three-tiered and the middle tier is the important one:

* An exact **GTIN or MPN match merges decisively.** Both arrive free from
  retail JSON-LD, and they are the only identifiers that actually identify.
* An identical **identity key** — brand slug plus model slug, after the retailer
  furniture and the colour are stripped — merges.
* **Everything else only ever asks.** Fuzzy similarity never merges anything.

That last rule is not caution, it is measurement. Scored with token_sort_ratio:

    Sony WH-1000XM5  vs  Sony WH1000XM5      97   same product, punctuation
    Sony WH-1000XM5  vs  Sony WH-1000XM4     93   DIFFERENT, one generation apart
    Apple AirPods Pro vs Apple AirPods Pro Max 89  DIFFERENT
    Bose QuietComfort Ultra vs Bose QC Ultra  72   same product, abbreviated

There is no threshold that merges the punctuation variant and not the previous
generation — 97 and 93 are four points apart, and consecutive model numbers are
exactly the case that matters most, because a shortlist that has quietly folded
the XM4 into the XM5 shows one product's price against the other's battery. So
similarity is used only to decide **what to ask about**, never to decide.
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass

from rapidfuzz import fuzz

from ..utils import iso_now, slugify

#: Similar enough to be worth asking about. Deliberately broad: the cost of a
#: question is a click, and the cost of a wrong merge is a comparison that is
#: quietly about two different products.
ASK_ABOVE = 0.80

#: Names that differ only in a digit — XM4 and XM5, Mark II and Mark III — are
#: the most dangerous pair there is: near-identical strings, different products,
#: often sitting side by side on the same shelf. Flagged in the reason so the
#: person reading the proposal sees the thing that matters.
_DIGITS = re.compile(r"\d+")

#: Retailer furniture that says nothing about the product. Applied before
#: slugging, so "Sony WH-1000XM5 Trådlösa hörlurar | Elgiganten" and
#: "Sony WH-1000XM5" reach the same key.
_NOISE = re.compile(
    r"""
    \s*[|»]\s*.*$                       # everything after a pipe is the shop
    | \b(tr[åa]dl[öo]sa?|wireless|bluetooth|brusreducerande|noise[- ]cancell?ing)\b
    | \b(h[öo]rlurar|headphones|earbuds|k[öo]rlurar)\b
    | \b(fri\s+frakt|frakt|kampanj|rea|nyhet|begagnad)\b
    | \(\s*20\d\d\s*\)                   # a model year in brackets
    | \s*[-–]\s*$
    """,
    re.IGNORECASE | re.VERBOSE,
)

#: Colour and capacity, which are variants of one product rather than products.
_VARIANT = re.compile(
    r"\b(svart|vit|bl[åa]|gr[åa]|beige|silver|graphite|midnight|black|white|blue|"
    r"\d+\s?(gb|tb))\b",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class Identity:
    brand: str
    model: str
    variant: str
    key: str


def parse(brand: str, name: str) -> Identity:
    """Split a retailer's product title into brand, model and variant."""
    cleaned = _NOISE.sub(" ", name)
    variants = [m.group(0).strip() for m in _VARIANT.finditer(cleaned)]
    cleaned = _VARIANT.sub(" ", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" -–,")

    if brand and cleaned.lower().startswith(brand.lower()):
        cleaned = cleaned[len(brand) :].strip(" -–")
    return Identity(
        brand=brand.strip(),
        model=cleaned,
        variant=" ".join(variants),
        key=f"{slugify(brand) or 'unknown'}/{slugify(cleaned)}",
    )


def similarity(left: str, right: str) -> float:
    """Similarity in [0, 1], as `token_sort_ratio`.

    Not `token_set_ratio`, which scores "AirPods Pro" against "AirPods Pro Max"
    at a flat 100 because it ignores tokens present in only one side. That is
    the wrong behaviour here — the extra token *is* the product difference.
    """
    return float(fuzz.token_sort_ratio(left.lower(), right.lower())) / 100.0


def differs_only_in_digits(left: str, right: str) -> bool:
    """Whether two names are the same but for their numbers."""
    if _DIGITS.sub("#", left.lower()) != _DIGITS.sub("#", right.lower()):
        return False
    return _DIGITS.findall(left) != _DIGITS.findall(right)


def find_match(
    conn: sqlite3.Connection,
    did: str,
    *,
    identity: Identity,
    gtin: str = "",
    mpn: str = "",
    exclude_id: int | None = None,
) -> tuple[int | None, str, float]:
    """The existing candidate this is, if any.

    Returns (candidate id or None, why, similarity). Only `gtin`, `mpn` and
    `identity_key` are merge-worthy; `"ask"` means raise a proposal.

    ``exclude_id`` is not optional in practice: this runs *after* the row has
    been inserted, so without it the new candidate matches itself at 1.0 and
    every duplicate check silently passes.
    """
    if gtin:
        row = conn.execute(
            "SELECT id FROM candidates WHERE decision_id = ? AND gtin = ?", (did, gtin)
        ).fetchone()
        if row:
            return int(row["id"]), "gtin", 1.0
    if mpn:
        row = conn.execute(
            "SELECT id FROM candidates WHERE decision_id = ? AND mpn = ?", (did, mpn)
        ).fetchone()
        if row:
            return int(row["id"]), "mpn", 1.0

    rows = [
        row
        for row in conn.execute(
            "SELECT id, brand, model, variant, identity_key FROM candidates "
            "WHERE decision_id = ? AND status != 'merged'",
            (did,),
        ).fetchall()
        if int(row["id"]) != exclude_id
    ]
    for row in rows:
        if row["identity_key"] == identity.key:
            return int(row["id"]), "identity_key", 1.0

    best_id: int | None = None
    best_score = 0.0
    mine = f"{identity.brand} {identity.model}".strip()
    for row in rows:
        theirs = f"{row['brand']} {row['model']}".strip()
        score = similarity(mine, theirs)
        if score > best_score:
            best_id, best_score = int(row["id"]), score

    # No auto-merge arm. See the module docstring: no threshold separates a
    # punctuation variant from the previous generation.
    if best_id is not None and best_score >= ASK_ABOVE:
        return best_id, "ask", best_score
    return None, "new", best_score


def propose_merge(
    conn: sqlite3.Connection, did: str, left_id: int, right_id: int, score: float, reason: str
) -> int:
    """Queue a merge for a person to decide. Ordered so the pair is stable."""
    low, high = sorted((left_id, right_id))
    conn.execute(
        "INSERT INTO merge_proposals (decision_id, left_id, right_id, similarity, reason, "
        "status, created_at) VALUES (?,?,?,?,?, 'pending', ?) "
        "ON CONFLICT(left_id, right_id) DO NOTHING",
        (did, low, high, score, reason, iso_now()),
    )
    row = conn.execute(
        "SELECT id FROM merge_proposals WHERE left_id = ? AND right_id = ?", (low, high)
    ).fetchone()
    return int(row["id"])


def merge(conn: sqlite3.Connection, keep_id: int, drop_id: int) -> None:
    """Fold ``drop_id`` into ``keep_id``.

    Spec values move only into gaps. The kept candidate's own values were either
    researched against it or typed by hand, and overwriting those with a
    duplicate's would silently prefer whichever row happened to be merged second.
    """
    conn.execute(
        "UPDATE OR IGNORE spec_values SET candidate_id = ? WHERE candidate_id = ? "
        "AND attribute_id NOT IN ("
        "  SELECT attribute_id FROM spec_values WHERE candidate_id = ? AND status != 'unknown')",
        (keep_id, drop_id, keep_id),
    )
    # Prices and offer targets are per-retailer observations; more of them is
    # strictly better, and they cannot conflict.
    conn.execute(
        "UPDATE price_history SET candidate_id = ? WHERE candidate_id = ?", (keep_id, drop_id)
    )
    conn.execute(
        "UPDATE OR IGNORE offer_targets SET candidate_id = ? WHERE candidate_id = ?",
        (keep_id, drop_id),
    )
    conn.execute(
        "UPDATE candidates SET status = 'merged', merged_into = ?, updated_at = ? WHERE id = ?",
        (keep_id, iso_now(), drop_id),
    )
