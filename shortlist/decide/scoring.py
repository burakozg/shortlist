"""Turning a table of facts and a set of weights into a ranking you can audit.

Pure functions: no I/O, no database, no LLM. Everything arrives as plain values
so the whole thing is testable against a fixture, and so the API can compute it
on the way out without a second code path.

Three commitments shape the arithmetic, and each exists because the obvious
alternative lies:

**Unknowns are never imputed.** An imputed zero makes a candidate nobody
researched come last; an imputed mean makes it come middle. Instead an unknown
gets a *certainty* factor, and certainty divides out of the weighted mean's
denominator — so a candidate is scored on what is actually known about it, with
the missing weight redistributed across the rest. Alongside it, `coverage` says
how much of your criteria the score rests on, and the UI is expected to shout
when that is low. An unknown must never look like a win.

**Normalisation is relative to the shortlist shown.** The question is "which of
these", not "how good in the abstract", so utilities are min–maxed across the
candidates in front of you. Adding a candidate re-ranks the others. That is
correct and it does surprise people, which is why `lo`/`hi` are reported.

**A failed hard constraint hides nothing.** The candidate stays in the result,
marked excluded and carrying the constraint it failed. What you ruled out, and
why, is information. And a constraint whose subject is unknown for a candidate
never silently passes — it reports `unknown`, and the UI badges it.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

#: Cell states, mirroring `spec_values.status`.
Status = Literal["known", "unknown", "not_applicable", "conflicting", "unparsed", "unverified"]
Direction = Literal["higher_better", "lower_better", "target", "preferred_order", "match"]
UnknownPolicy = Literal["neutral", "pessimistic", "exclude"]


@dataclass(frozen=True, slots=True)
class Thresholds:
    """The tuned numbers. Mirrors `DecideConfig` so scoring never imports config."""

    certainty_stale: float = 0.5
    certainty_unknown: float = 0.5
    certainty_conflicting: float = 0.6
    certainty_unverified: float = 0.4
    min_coverage_warn: float = 0.6
    tie_band: float = 0.03
    #: Candidates needed before outlier clamping is applied at all.
    outlier_min_n: int = 5
    #: Tukey fence multiplier. See `_range_for` for why this rather than a
    #: percentile trim.
    outlier_iqr_k: float = 1.5


@dataclass(frozen=True, slots=True)
class Criterion:
    key: str
    label: str
    weight: int
    direction: Direction = "higher_better"
    target_value: float | None = None
    tolerance: float | None = None
    #: For enum criteria: best first. A value's rank in this list is its utility.
    preferred_order: Sequence[str] = ()
    #: For `match`: the values that count as a hit.
    preferred_values: Sequence[str] = ()


@dataclass(frozen=True, slots=True)
class Observation:
    """One (candidate, criterion) cell, as stored — before any normalisation."""

    status: Status = "unknown"
    value: float | None = None
    text: str | None = None
    boolean: bool | None = None
    #: Source-derived confidence, before staleness is folded in.
    certainty: float = 1.0
    stale: bool = False
    display: str = "—"
    source_id: int | None = None
    fetched_at: str | None = None


@dataclass(frozen=True, slots=True)
class Constraint:
    id: int
    label: str
    subject: str
    op: Literal["max", "min", "equals", "one_of", "contains", "is_true", "is_false"]
    value_num: float | None = None
    value_text: str | None = None
    hard: bool = True


@dataclass(frozen=True, slots=True)
class Cell:
    """A scored cell: the ingredients, kept so every number stays inspectable."""

    criterion_key: str
    status: Status
    #: Utility in [0, 1], or None when the criterion contributes nothing.
    u: float | None
    #: Weight multiplier in [0, 1]. Zero means "excluded from this score".
    certainty: float
    display: str
    stale: bool
    source_id: int | None
    fetched_at: str | None


@dataclass(frozen=True, slots=True)
class ConstraintResult:
    constraint_id: int
    label: str
    outcome: Literal["pass", "fail", "unknown"]
    overridden: bool = False


@dataclass(frozen=True, slots=True)
class CandidateScore:
    candidate_id: int
    #: None when nothing is known: a candidate with no data has no score, which
    #: is different from a score of zero.
    score: float | None
    coverage: float
    #: The score if every unknown turned out best / worst. The width of the band
    #: is how much of the ranking is still a guess.
    best: float | None
    worst: float | None
    cells: dict[str, Cell]
    constraints: tuple[ConstraintResult, ...] = ()
    excluded: bool = False


@dataclass(frozen=True, slots=True)
class Scorecard:
    ranked: tuple[CandidateScore, ...]
    excluded: tuple[CandidateScore, ...]
    #: criterion key -> the (lo, hi) used to normalise it, so a screenshot of a
    #: ranking can be reconstructed later.
    ranges: Mapping[str, tuple[float, float]] = field(default_factory=dict)
    #: True when the top two are inside the tie band and the ranking should not
    #: be presented as a winner.
    too_close: bool = False


def _percentile(sorted_values: Sequence[float], q: float) -> float:
    if not sorted_values:
        raise ValueError("percentile of nothing")
    if len(sorted_values) == 1:
        return sorted_values[0]
    position = q * (len(sorted_values) - 1)
    low = int(position)
    high = min(low + 1, len(sorted_values) - 1)
    return sorted_values[low] + (sorted_values[high] - sorted_values[low]) * (position - low)


def _range_for(values: Sequence[float], thresholds: Thresholds) -> tuple[float, float]:
    """The (lo, hi) a criterion is normalised against.

    Clamped to Tukey fences (Q1 − 1.5·IQR, Q3 + 1.5·IQR) once there are enough
    candidates. Without any clamping, one absurd value — a 4 000 kr item among
    300 kr ones — compresses every real difference into the bottom two per cent
    of the scale and the criterion stops discriminating at all.

    A p5/p95 trim was the obvious alternative and does not work at these sizes:
    with five candidates, p95 interpolates *into* the outlier (3 272 of a
    4 000 kr maximum) and barely helps. The IQR fence is computed from the
    middle of the distribution, so a single extreme value cannot move it —
    which is the whole property wanted here.

    Never widens: the fence only ever pulls the range in, so a genuinely spread
    field is normalised against its real extremes.
    """
    ordered = sorted(values)
    low, high = ordered[0], ordered[-1]
    if len(ordered) < thresholds.outlier_min_n:
        return low, high
    q1 = _percentile(ordered, 0.25)
    q3 = _percentile(ordered, 0.75)
    spread = (q3 - q1) * thresholds.outlier_iqr_k
    fenced_low = max(low, q1 - spread)
    fenced_high = min(high, q3 + spread)
    # A degenerate fence (every value identical, or IQR of zero with outliers on
    # both sides) would invert the range; fall back to the honest extremes.
    return (fenced_low, fenced_high) if fenced_high > fenced_low else (low, high)


def _has_value(observation: Observation) -> bool:
    return observation.status in ("known", "conflicting", "unverified") and (
        observation.value is not None
        or observation.boolean is not None
        or observation.text is not None
    )


def _numeric_utility(value: float, criterion: Criterion, lo: float, hi: float) -> float:
    if criterion.direction == "target":
        target = criterion.target_value if criterion.target_value is not None else (lo + hi) / 2
        spread = criterion.tolerance or max(abs(hi - target), abs(target - lo)) or 1.0
        return max(0.0, 1.0 - min(1.0, abs(value - target) / spread))
    if hi == lo:
        # A criterion nobody differs on carries no signal. Half for everyone
        # keeps it from silently becoming a tiebreaker in whichever direction
        # floating-point noise happens to fall.
        return 0.5
    scaled = (min(max(value, lo), hi) - lo) / (hi - lo)
    return 1.0 - scaled if criterion.direction == "lower_better" else scaled


def _text_utility(observation: Observation, criterion: Criterion) -> float | None:
    if observation.boolean is not None:
        return 1.0 if observation.boolean else 0.0
    text = (observation.text or "").strip()
    if not text:
        return None
    if criterion.direction == "match":
        wanted = {v.strip().lower() for v in criterion.preferred_values}
        return 1.0 if text.lower() in wanted else 0.0
    order = [v.strip().lower() for v in criterion.preferred_order]
    if order:
        try:
            rank = order.index(text.lower())
        except ValueError:
            return 0.0
        return 1.0 if len(order) == 1 else 1.0 - rank / (len(order) - 1)
    # An enum with no stated preference orders nothing. Neutral rather than a
    # made-up ranking.
    return 0.5


def _effective_certainty(observation: Observation, thresholds: Thresholds) -> float:
    """How much weight this cell's evidence deserves.

    Multiplicative caps rather than a lookup, so a stale *and* conflicting value
    is discounted for both reasons instead of whichever branch was written last.
    """
    certainty = observation.certainty
    if observation.status == "conflicting":
        certainty = min(certainty, thresholds.certainty_conflicting)
    if observation.status == "unverified":
        certainty = min(certainty, thresholds.certainty_unverified)
    if observation.stale:
        certainty = min(certainty, thresholds.certainty_stale)
    return max(0.0, min(1.0, certainty))


def _evaluate_constraint(
    constraint: Constraint, observation: Observation | None
) -> Literal["pass", "fail", "unknown"]:
    """A constraint can never silently pass on a value nobody knows."""
    if observation is None or not _has_value(observation):
        return "unknown"
    match constraint.op:
        case "max":
            if observation.value is None or constraint.value_num is None:
                return "unknown"
            return "pass" if observation.value <= constraint.value_num else "fail"
        case "min":
            if observation.value is None or constraint.value_num is None:
                return "unknown"
            return "pass" if observation.value >= constraint.value_num else "fail"
        case "is_true" | "is_false":
            if observation.boolean is None:
                return "unknown"
            want = constraint.op == "is_true"
            return "pass" if observation.boolean is want else "fail"
        case "equals":
            actual = (observation.text or "").strip().lower()
            return "pass" if actual == (constraint.value_text or "").strip().lower() else "fail"
        case "contains":
            actual = (observation.text or "").lower()
            return "pass" if (constraint.value_text or "").lower() in actual else "fail"
        case "one_of":
            try:
                allowed = {
                    str(v).strip().lower() for v in json.loads(constraint.value_text or "[]")
                }
            except (ValueError, TypeError):
                return "unknown"
            return "pass" if (observation.text or "").strip().lower() in allowed else "fail"
    # No fallback arm: `op` is a Literal and the match above covers every value,
    # so mypy proves anything here unreachable. A new operator therefore fails
    # type-checking rather than silently returning "unknown" at runtime.


def score(
    *,
    candidates: Sequence[int],
    criteria: Sequence[Criterion],
    observations: Mapping[int, Mapping[str, Observation]],
    constraints: Sequence[Constraint] = (),
    constraint_subjects: Mapping[int, Mapping[str, Observation]] | None = None,
    overrides: Iterable[tuple[int, int]] = (),
    unknown_policy: UnknownPolicy = "neutral",
    thresholds: Thresholds | None = None,
) -> Scorecard:
    """Rank ``candidates`` against ``criteria``.

    ``observations`` is candidate id -> criterion key -> cell. Missing entries
    are treated as `unknown`, which is the same thing said differently.

    ``constraint_subjects`` is candidate id -> constraint *subject* -> cell;
    separate from ``observations`` because a constraint may be about something
    that is not a scored criterion (availability, say).
    """
    limits = thresholds or Thresholds()
    active = [c for c in criteria if c.weight > 0]
    subjects = constraint_subjects or observations
    override_pairs = set(overrides)

    # --- one normalisation range per numeric criterion, across the shortlist --
    ranges: dict[str, tuple[float, float]] = {}
    for criterion in active:
        values = [
            obs.value
            for cid in candidates
            if (obs := observations.get(cid, {}).get(criterion.key)) is not None
            and _has_value(obs)
            and obs.value is not None
        ]
        if values:
            ranges[criterion.key] = _range_for(values, limits)

    results: list[CandidateScore] = []
    for cid in candidates:
        cells: dict[str, Cell] = {}
        weighted_sum = 0.0
        # Denominator of the score: includes an unknown's residual certainty,
        # which is how its weight gets redistributed across what *is* known.
        weight_used = 0.0
        # Numerator of coverage: only cells that actually hold a value. Counting
        # an unknown's 0.5 here would report a candidate nobody researched as
        # 75 % covered, which is precisely the reassurance this figure exists to
        # withhold.
        known_weight = 0.0
        applicable_weight = 0.0
        best_sum = 0.0
        worst_sum = 0.0
        band_weight = 0.0

        for criterion in active:
            observation = observations.get(cid, {}).get(criterion.key) or Observation()
            status = observation.status

            if status == "not_applicable":
                # Neither for nor against, and out of the coverage denominator:
                # scoring "engine displacement" on an electric car in either
                # direction is meaningless.
                cells[criterion.key] = Cell(
                    criterion.key, status, None, 0.0, observation.display, False, None, None
                )
                continue

            applicable_weight += criterion.weight
            band_weight += criterion.weight

            if _has_value(observation):
                if observation.value is not None and criterion.key in ranges:
                    lo, hi = ranges[criterion.key]
                    utility = _numeric_utility(observation.value, criterion, lo, hi)
                else:
                    utility = _text_utility(observation, criterion) or 0.0
                certainty = _effective_certainty(observation, limits)
                weighted_sum += criterion.weight * certainty * utility
                weight_used += criterion.weight * certainty
                known_weight += criterion.weight * certainty
                best_sum += criterion.weight * utility
                worst_sum += criterion.weight * utility
            else:
                # Unknown, unparsed, or absent.
                match unknown_policy:
                    case "pessimistic":
                        utility, certainty = 0.0, 1.0
                    case "exclude":
                        utility, certainty = 0.0, 0.0
                    case _:
                        utility, certainty = 0.5, limits.certainty_unknown
                weighted_sum += criterion.weight * certainty * utility
                weight_used += criterion.weight * certainty
                # The band is the honest statement of what is still a guess.
                best_sum += criterion.weight * 1.0
                worst_sum += criterion.weight * 0.0

            cells[criterion.key] = Cell(
                criterion_key=criterion.key,
                status=status,
                u=utility,
                certainty=certainty,
                display=observation.display,
                stale=observation.stale,
                source_id=observation.source_id,
                fetched_at=observation.fetched_at,
            )

        # Deliberately unrounded. Rounding here made `best - worst` disagree
        # with the weight that was actually unresolved, and the API is the right
        # place to decide how many digits a human sees.
        total = weighted_sum / weight_used if weight_used > 0 else None
        coverage = known_weight / applicable_weight if applicable_weight > 0 else 0.0
        best = best_sum / band_weight if band_weight > 0 else None
        worst = worst_sum / band_weight if band_weight > 0 else None

        constraint_results: list[ConstraintResult] = []
        excluded = False
        for constraint in constraints:
            outcome = _evaluate_constraint(
                constraint, subjects.get(cid, {}).get(constraint.subject)
            )
            overridden = (constraint.id, cid) in override_pairs
            constraint_results.append(
                ConstraintResult(constraint.id, constraint.label, outcome, overridden)
            )
            if outcome == "fail" and constraint.hard and not overridden:
                excluded = True

        results.append(
            CandidateScore(
                candidate_id=cid,
                score=total,
                coverage=coverage,
                best=best,
                worst=worst,
                cells=cells,
                constraints=tuple(constraint_results),
                excluded=excluded,
            )
        )

    # A candidate with no score sorts last, but is still listed: "nothing is
    # known about this yet" is a state worth seeing, not one to drop.
    ranked = sorted(
        (r for r in results if not r.excluded),
        key=lambda r: (r.score is None, -(r.score or 0.0)),
    )
    excluded_list = tuple(r for r in results if r.excluded)

    too_close = False
    if len(ranked) >= 2 and ranked[0].score is not None and ranked[1].score is not None:
        too_close = (ranked[0].score - ranked[1].score) < limits.tie_band

    return Scorecard(
        ranked=tuple(ranked),
        excluded=excluded_list,
        ranges=ranges,
        too_close=too_close,
    )
