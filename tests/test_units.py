"""Unit conversion: within a dimension only, and Swedish number formats."""

from __future__ import annotations

import pytest

from shortlist.decide import units


@pytest.mark.parametrize(
    ("value", "src", "dst", "expected"),
    [
        (1.5, "kg", "g", 1500.0),
        (250, "g", "kg", 0.25),
        (1, "in", "mm", 25.4),
        (6.7, "tum", "mm", 170.18),  # Swedish for inch
        (90, "min", "h", 1.5),
        (2, "d", "h", 48.0),
        (1, "kwh", "wh", 1000.0),
        (150, "hk", "w", 110324.8125),  # Swedish hästkrafter
        (1, "gb", "mb", 1000.0),
        (2.4, "ghz", "mhz", 2400.0),
    ],
)
def test_converts_within_a_dimension(value: float, src: str, dst: str, expected: float) -> None:
    assert units.convert(value, src, dst) == pytest.approx(expected)


def test_refuses_across_dimensions() -> None:
    """An extraction that produced hours for a weight field found the wrong row.

    Converting anyway would turn a visible error into a plausible number, which
    is the whole failure this guard exists to prevent.
    """
    with pytest.raises(units.ConversionError, match="different things"):
        units.convert(30, "h", "g")


def test_refuses_an_unknown_unit() -> None:
    with pytest.raises(units.ConversionError, match="unknown unit"):
        units.convert(1, "furlong", "mm")


def test_currency_is_its_own_dimension() -> None:
    """A price never becomes another currency here — a wrong FX rate is worse
    than a visible gap."""
    assert units.dimension_of("kr") == "currency_sek"
    with pytest.raises(units.ConversionError):
        units.convert(100, "kr", "g")


def test_mah_is_not_energy() -> None:
    """mAh needs a voltage to become Wh, so it gets its own dimension rather
    than a conversion that silently assumes 3.7 V."""
    assert units.dimension_of("mah") == "charge"
    with pytest.raises(units.ConversionError):
        units.convert(500, "mah", "wh")


def test_identical_and_missing_units_pass_through() -> None:
    assert units.convert(5, "g", "g") == 5
    assert units.convert(5, None, "g") == 5
    assert units.convert(5, "g", None) == 5


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("1495", 1495.0),
        ("1 495", 1495.0),  # thin space, as Swedish pages write it
        ("1 495,50", 1495.5),  # comma decimal
        ("1.495,50", 1495.5),  # dot thousands, comma decimal
        ("1,495.50", 1495.5),  # the English convention
        ("1.495", 1495.0),  # three trailing digits: thousands, not 1.495
        ("30,5", 30.5),
        ("-12,5", -12.5),
    ],
)
def test_parses_numbers_the_way_pages_write_them(text: str, expected: float) -> None:
    assert units.parse_number(text) == pytest.approx(expected)


def test_parse_number_refuses_text_with_no_number() -> None:
    with pytest.raises(units.ConversionError, match="no number"):
        units.parse_number("Ja")


@pytest.mark.parametrize(
    ("text", "canonical", "expected"),
    [
        ("30 h", "h", 30.0),
        ("30h", "h", 30.0),
        ("1,5 kg", "g", 1500.0),
        ("250 g", "g", 250.0),
        # No unit in the cell: the column header's unit is meant.
        ("30", "h", 30.0),
        ('6,7"', "mm", pytest.approx(170.18)),
    ],
)
def test_parse_quantity(text: str, canonical: str, expected: float) -> None:
    assert units.parse_quantity(text, canonical) == expected


def test_parse_quantity_refuses_a_unit_it_cannot_place() -> None:
    with pytest.raises(units.ConversionError, match="unknown unit"):
        units.parse_quantity("30 gallons", "h")


@pytest.mark.parametrize(
    ("text", "canonical", "expected"),
    [
        # Extraction quotes a page verbatim, and pages label their values. These
        # are the shapes that actually turn up in Swedish spec tables and search
        # extracts; an earlier reading rejected every one of them, because
        # removing the number from "Speltid 24 h" leaves a Swedish word where
        # the unit should be.
        ("Speltid 24 h", "h", 24.0),
        ("Vikt 254 g", "g", 254.0),
        ("Vikt: 254 g.", "g", 254.0),
        ("Speltid 30 timmar", "h", 30.0),
        ("up to 30 hours", "h", 30.0),
        ("Batteritid upp till 1,5 dagar", "h", 36.0),
        ("Vikt 1,5 kilo", "g", 1500.0),
    ],
)
def test_a_labelled_value_still_parses(text: str, canonical: str, expected: float) -> None:
    assert units.parse_quantity(text, canonical) == pytest.approx(expected)


def test_a_label_with_no_unit_after_the_number_uses_the_column_unit() -> None:
    assert units.parse_quantity("Speltid 30", "h") == 30.0


def test_a_genuinely_wrong_unit_is_still_refused() -> None:
    """The looser reading must not become a licence to guess."""
    with pytest.raises(units.ConversionError, match="unknown unit"):
        units.parse_quantity("Vikt 254 gallons", "g")
