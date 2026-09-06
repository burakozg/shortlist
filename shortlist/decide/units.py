"""Unit conversion by physical dimension — not by product category.

This is the piece that lets the app compare headphones and cars with the same
code. A spec sheet attribute declares a `dimension` (`mass`, `length`, `time`,
…) and a canonical `unit`; a value extracted in any other unit of the *same*
dimension converts to it. `1.5 kg` becomes `1500 g` without anything here
knowing what a laptop is, because grams and kilograms are related by physics
rather than by a taxonomy someone has to maintain.

Two rules make the whole thing safe:

* **Conversion only within a dimension.** Asking for grams from a value in
  hours is not a bug to be papered over with a guess — it means the extraction
  found the wrong row, and the honest result is `unparsed` with the original
  text kept.
* **Currency converts to nothing.** `SEK` is its own dimension with one member.
  A EUR price is recorded as unparsed rather than converted, because a wrong
  exchange rate produces a plausible number, and a plausible wrong price is
  worse than a visible gap.
"""

from __future__ import annotations

import re
from typing import Final, NamedTuple


class Unit(NamedTuple):
    dimension: str
    #: How many canonical units one of these is. The canonical unit of a
    #: dimension is simply the one whose factor is 1.
    factor: float


#: Roughly sixty entries covering consumer goods. It is short because physics
#: is category-agnostic: the same table serves battery life, kerb weight, screen
#: size, charging power and storage.
UNITS: Final[dict[str, Unit]] = {
    # mass — canonical: gram
    "mg": Unit("mass", 0.001),
    "g": Unit("mass", 1.0),
    "gram": Unit("mass", 1.0),
    "grams": Unit("mass", 1.0),
    "gr": Unit("mass", 1.0),
    "kg": Unit("mass", 1000.0),
    "kilo": Unit("mass", 1000.0),
    "kilogram": Unit("mass", 1000.0),
    "t": Unit("mass", 1_000_000.0),
    "oz": Unit("mass", 28.349523125),
    "lb": Unit("mass", 453.59237),
    "lbs": Unit("mass", 453.59237),
    # length — canonical: millimetre
    "mm": Unit("length", 1.0),
    "cm": Unit("length", 10.0),
    "dm": Unit("length", 100.0),
    "m": Unit("length", 1000.0),
    "km": Unit("length", 1_000_000.0),
    "in": Unit("length", 25.4),
    '"': Unit("length", 25.4),
    "inch": Unit("length", 25.4),
    "tum": Unit("length", 25.4),  # Swedish
    "ft": Unit("length", 304.8),
    "mil": Unit("length", 10_000_000.0),  # Swedish mil = 10 km, not a thousandth of an inch
    # time — canonical: hour
    "ms": Unit("time", 1 / 3_600_000),
    "s": Unit("time", 1 / 3600),
    "sek": Unit("time", 1 / 3600),  # Swedish "sekund" — see the SEK note below
    "min": Unit("time", 1 / 60),
    "h": Unit("time", 1.0),
    "hr": Unit("time", 1.0),
    "hrs": Unit("time", 1.0),
    "hour": Unit("time", 1.0),
    "hours": Unit("time", 1.0),
    "tim": Unit("time", 1.0),  # Swedish
    "timme": Unit("time", 1.0),
    "timmar": Unit("time", 1.0),
    "minut": Unit("time", 1 / 60),
    "minuter": Unit("time", 1 / 60),
    "d": Unit("time", 24.0),
    "day": Unit("time", 24.0),
    "days": Unit("time", 24.0),
    "dag": Unit("time", 24.0),
    "dagar": Unit("time", 24.0),
    "week": Unit("time", 168.0),
    "month": Unit("time", 730.0),
    "year": Unit("time", 8760.0),
    "yr": Unit("time", 8760.0),
    # energy — canonical: watt-hour
    "mwh": Unit("energy", 0.001),
    "wh": Unit("energy", 1.0),
    "kwh": Unit("energy", 1000.0),
    "j": Unit("energy", 1 / 3600),
    "kj": Unit("energy", 1 / 3.6),
    "mah": Unit("charge", 1.0),  # NOT energy: mAh needs a voltage to become Wh
    "ah": Unit("charge", 1000.0),
    # power — canonical: watt
    "mw": Unit("power", 0.001),
    "w": Unit("power", 1.0),
    "kw": Unit("power", 1000.0),
    "hp": Unit("power", 745.699872),
    "bhp": Unit("power", 745.699872),
    "ps": Unit("power", 735.49875),
    "hk": Unit("power", 735.49875),  # Swedish hästkrafter
    # data — canonical: megabyte
    "kb": Unit("data", 0.001),
    "mb": Unit("data", 1.0),
    "gb": Unit("data", 1000.0),
    "tb": Unit("data", 1_000_000.0),
    # data rate — canonical: megabit per second
    "kbps": Unit("data_rate", 0.001),
    "mbps": Unit("data_rate", 1.0),
    "gbps": Unit("data_rate", 1000.0),
    # frequency — canonical: hertz
    "hz": Unit("frequency", 1.0),
    "khz": Unit("frequency", 1000.0),
    "mhz": Unit("frequency", 1_000_000.0),
    "ghz": Unit("frequency", 1_000_000_000.0),
    # volume — canonical: litre
    "ml": Unit("volume", 0.001),
    "cl": Unit("volume", 0.01),
    "l": Unit("volume", 1.0),
    "liter": Unit("volume", 1.0),
    # sound — canonical: decibel. No conversions; the dimension exists so a
    # dB value cannot be silently read as something else.
    "db": Unit("sound", 1.0),
    "dba": Unit("sound", 1.0),
    # temperature is deliberately absent: °C to °F is an offset as well as a
    # scale, so it does not fit the factor model, and nothing here needs it.
    # currency — one member, and that is the point. See the module docstring.
    "kr": Unit("currency_sek", 1.0),
    "sek_currency": Unit("currency_sek", 1.0),
    "öre": Unit("currency_sek", 0.01),
}

#: `SEK` is genuinely ambiguous in Swedish text: the currency, and the
#: abbreviation for *sekund*. It is mapped to seconds above because a spec sheet
#: writes "3 sek" far more often than it writes a price without "kr" — and a
#: price attribute never reaches this table anyway, since price is not on the
#: spec sheet at all (it has its own history and one value per retailer).
AMBIGUOUS: Final = frozenset({"sek"})

#: "1 495,50" / "1.495,50" / "1,495.50" / "1 495" — Swedish pages use a comma
#: decimal separator and a space or dot for thousands, and a naive float() on
#: any of them is wrong in a way that reads as plausible.
_NUMBER = re.compile(r"-?\d[\d\s., ]*")


class ConversionError(ValueError):
    """The value could not be expressed in the requested unit."""


def normalize_unit(raw: str | None) -> str:
    """Fold a printed unit to a table key. '"' and 'Kg' both find their entry."""
    if raw is None:
        return ""
    return raw.strip().lower().replace("²", "2").replace("³", "3")


def dimension_of(unit: str | None) -> str | None:
    entry = UNITS.get(normalize_unit(unit))
    return entry.dimension if entry else None


def parse_number(text: str) -> float:
    """The first number in ``text``, read the way Swedish pages write them.

    Raises rather than guessing: a spec cell that does not contain a number is
    a cell that should be stored as text, not as a zero.
    """
    match = _NUMBER.search(text.replace(" ", " "))
    if not match:
        raise ConversionError(f"no number in {text!r}")
    body = match.group(0).strip().replace(" ", "")
    # Whichever separator appears last is the decimal one. "1.495,50" -> comma;
    # "1,495.50" -> dot; "1495,5" -> comma; "1.495" -> ambiguous, and treated as
    # a thousands separator because three trailing digits is the giveaway.
    last_comma, last_dot = body.rfind(","), body.rfind(".")
    if last_comma > last_dot:
        body = body.replace(".", "").replace(",", ".")
    elif last_dot > last_comma:
        body = body.replace(",", "")
        if len(body) - last_dot == 4 and body.count(".") == 1:
            body = body.replace(".", "")  # "1.495" is fifteen hundred, not 1.495
    else:
        body = body.replace(",", "").replace(".", "")
    try:
        return float(body)
    except ValueError as exc:
        raise ConversionError(f"cannot read a number from {text!r}") from exc


def convert(value: float, from_unit: str | None, to_unit: str | None) -> float:
    """``value`` expressed in ``to_unit``.

    A missing unit on either side means "already canonical" — some attributes
    are dimensionless counts. Mismatched dimensions raise: that is an extraction
    error, and papering over it with a guess is how a comparison becomes fiction.
    """
    source, target = normalize_unit(from_unit), normalize_unit(to_unit)
    if source == target:
        return value
    if not source or not target:
        return value
    src, dst = UNITS.get(source), UNITS.get(target)
    if src is None:
        raise ConversionError(f"unknown unit {from_unit!r}")
    if dst is None:
        raise ConversionError(f"unknown unit {to_unit!r}")
    if src.dimension != dst.dimension:
        raise ConversionError(
            f"cannot convert {from_unit!r} ({src.dimension}) to "
            f"{to_unit!r} ({dst.dimension}) — they measure different things"
        )
    return value * src.factor / dst.factor


def parse_quantity(text: str, to_unit: str | None) -> float:
    """Read ``text`` and express it in ``to_unit``.

    The unit is the token immediately *after* the number, not the first token in
    what is left once the number is removed. That distinction is the whole
    function: extraction quotes a page verbatim, and pages write
    ``Speltid 24 h``, ``Vikt 254 g``, ``up to 30 hours``. Removing the number
    from ``Speltid 24 h`` leaves ``Speltid h``, whose first token is a Swedish
    word — so the earlier reading rejected every labelled value a real spec
    table contains, and a search extract is mostly labelled values.

    A number with nothing after it is assumed to be in ``to_unit``: ``30`` in a
    column headed "hours" means thirty hours.
    """
    normalised = text.replace("\u00a0", " ")
    match = _NUMBER.search(normalised)
    if match is None:
        raise ConversionError(f"no number in {text!r}")
    number = parse_number(match.group(0))

    tail = normalised[match.end() :].strip()
    candidate = tail.split()[0].strip("().,;:") if tail.split() else ""
    found = normalize_unit(candidate)
    if found and found in UNITS:
        return convert(number, found, to_unit)
    if found and to_unit and found != normalize_unit(to_unit):
        raise ConversionError(f"unknown unit {candidate!r} in {text!r}")
    return number
