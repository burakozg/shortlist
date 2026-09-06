"""Structured responses. Each one is a contract the model must satisfy.

Field descriptions are load-bearing: instructor puts them in the schema the
model sees, so a description here is prompt text, not documentation. Ranges are
enforced by pydantic rather than asked for politely — a weight of 15 is a
validation retry, not a silently out-of-range slider.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class AttributeDraft(BaseModel):
    """One column of the comparison table."""

    key: str = Field(
        description=(
            "snake_case identifier, stable for the life of the decision, e.g. battery_life_anc_on"
        )
    )
    label: str = Field(description="Short human label for the table row, e.g. 'Battery (ANC on)'")
    description: str = Field(default="", description="One line on what exactly this measures")
    datatype: Literal["number", "integer", "boolean", "enum", "text"]
    unit: str | None = Field(
        default=None,
        description=(
            "Canonical unit symbol every candidate will be recorded in: g, mm, h, Wh, W, "
            "dB, GB, Hz, L. Null for boolean, enum and text."
        ),
    )
    dimension: Literal[
        "mass",
        "length",
        "time",
        "energy",
        "charge",
        "power",
        "data",
        "data_rate",
        "frequency",
        "volume",
        "sound",
        "none",
    ] = Field(
        default="none",
        description=(
            "The physical quantity, so a value found in another unit of the same kind can be "
            "converted. 'none' for counts, booleans, enums and text."
        ),
    )
    direction: Literal["higher_better", "lower_better", "target", "none"] = Field(
        default="none", description="Which way is better, for scoring"
    )
    enum_values: list[str] = Field(
        default_factory=list, description="Allowed values, best first, when datatype is enum"
    )
    extraction_hint: str = Field(
        default="",
        description='What this is usually called on a spec page, e.g. "Playback time", "Speltid"',
    )


class CriterionDraft(BaseModel):
    key: str = Field(description="Matches an attribute key when the criterion measures one")
    label: str
    weight: int = Field(ge=0, le=10, description="0 = ignore entirely, 10 = the thing that decides")
    direction: Literal["higher_better", "lower_better", "target", "preferred_order", "match"] = (
        "higher_better"
    )
    target_value: float | None = None
    tolerance: float | None = None
    rationale: str = Field(default="", description="Why this weight, in one clause")


class ConstraintDraft(BaseModel):
    """A hard filter stated in the brief. Only what was actually said."""

    label: str = Field(description="How to show it, e.g. 'Under 3000 kr'")
    subject: str = Field(description="An attribute key, or 'price', or 'availability'")
    op: Literal["max", "min", "equals", "one_of", "contains", "is_true", "is_false"]
    value_num: float | None = None
    value_text: str | None = None
    unit: str | None = None


class SpecSheet(BaseModel):
    """The frozen contract every candidate in this decision is measured against."""

    title: str = Field(description="Short name for the decision, e.g. 'Over-ear headphones'")
    category: str = Field(description="What kind of thing is being bought, in plain words")
    search_terms_sv: list[str] = Field(
        default_factory=list, description="Swedish search phrases for this category"
    )
    search_terms_en: list[str] = Field(default_factory=list)
    attributes: list[AttributeDraft] = Field(
        min_length=3,
        max_length=16,
        description=(
            "8-14 attributes that genuinely separate candidates in this category. Not a datasheet "
            "dump: every row costs the reader attention and dilutes the weighting."
        ),
    )
    criteria: list[CriterionDraft] = Field(default_factory=list)
    constraints: list[ConstraintDraft] = Field(default_factory=list)


class ExtractedValue(BaseModel):
    """One attribute, as the page stated it."""

    key: str = Field(description="The attribute key from the sheet. Never invent one.")
    status: Literal["known", "unknown", "not_applicable"] = Field(
        description=(
            "'known' only when the page actually states it. 'not_applicable' when the "
            "attribute cannot apply to this product at all. Otherwise 'unknown' — guessing "
            "from what is typical for the category is the one thing that must never happen."
        )
    )
    raw_text: str = Field(
        default="",
        description=(
            "The value COPIED VERBATIM from the page, including its unit and any hedging "
            "words. This is checked against the page text; a value that does not appear "
            "there is discarded. Empty when status is not 'known'."
        ),
    )
    value: float | None = Field(
        default=None, description="The number in raw_text, if it is numeric"
    )
    unit: str | None = Field(
        default=None, description="The unit as printed on the page, e.g. 'kg', 'tum', 'h'"
    )
    confidence: float = Field(
        default=0.8,
        ge=0,
        le=1,
        description="How sure you are this is the right field, not how precise the number is",
    )


class ProposedAttribute(BaseModel):
    """Something worth comparing that the sheet does not cover."""

    attribute: AttributeDraft
    evidence: str = Field(description="The page text that shows this product states it")


class Extraction(BaseModel):
    """Everything one page yields about one candidate."""

    values: list[ExtractedValue]
    #: Capped low on purpose: an auto-growing sheet becomes sixty columns where
    #: fifty hold one value each, and every added column dilutes the weighting.
    proposed_attributes: list[ProposedAttribute] = Field(default_factory=list, max_length=3)
    brand: str = Field(default="", description="The manufacturer, if the page names it")
    model_name: str = Field(default="", description="The product name, if the page names it")
