"""The ranking. Every test here is about a way a score could quietly lie."""

from __future__ import annotations

import pytest

from shortlist.decide.scoring import (
    Constraint,
    Criterion,
    Observation,
    Thresholds,
    score,
)


def known(value: float, **kw: object) -> Observation:
    return Observation(status="known", value=value, display=str(value), **kw)  # type: ignore[arg-type]


BATTERY = Criterion(key="battery", label="Battery life", weight=10)
PRICE = Criterion(key="price", label="Price", weight=5, direction="lower_better")


def test_higher_and_lower_better_point_opposite_ways() -> None:
    card = score(
        candidates=[1, 2],
        criteria=[BATTERY, PRICE],
        observations={
            1: {"battery": known(30), "price": known(3000)},
            2: {"battery": known(20), "price": known(2000)},
        },
    )
    cells = {c.candidate_id: c.cells for c in card.ranked}
    assert cells[1]["battery"].u == 1.0 and cells[2]["battery"].u == 0.0
    assert cells[1]["price"].u == 0.0 and cells[2]["price"].u == 1.0


def test_a_criterion_nobody_differs_on_is_neutral_for_everyone() -> None:
    """hi == lo carries no signal; half for all beats a coin toss on FP noise."""
    card = score(
        candidates=[1, 2],
        criteria=[BATTERY],
        observations={1: {"battery": known(30)}, 2: {"battery": known(30)}},
    )
    assert all(c.cells["battery"].u == 0.5 for c in card.ranked)
    assert all(c.score == 0.5 for c in card.ranked)


def test_target_direction_scores_distance_from_the_target() -> None:
    size = Criterion(
        key="size", label="Screen", weight=5, direction="target", target_value=14, tolerance=2
    )
    card = score(
        candidates=[1, 2, 3],
        criteria=[size],
        observations={1: {"size": known(14)}, 2: {"size": known(15)}, 3: {"size": known(17)}},
    )
    by_id = {c.candidate_id: c.cells["size"].u for c in card.ranked}
    assert by_id[1] == 1.0
    assert by_id[2] == pytest.approx(0.5)
    assert by_id[3] == 0.0  # beyond tolerance, clamped rather than negative


def test_enum_uses_the_preferred_order() -> None:
    connector = Criterion(
        key="connector",
        label="Connector",
        weight=5,
        direction="preferred_order",
        preferred_order=["usb-c", "micro-usb", "proprietary"],
    )
    obs = {
        1: {"connector": Observation(status="known", text="USB-C", display="USB-C")},
        2: {"connector": Observation(status="known", text="Micro-USB", display="Micro-USB")},
        3: {"connector": Observation(status="known", text="Lightning", display="Lightning")},
    }
    card = score(candidates=[1, 2, 3], criteria=[connector], observations=obs)
    by_id = {c.candidate_id: c.cells["connector"].u for c in card.ranked}
    assert by_id[1] == 1.0
    assert by_id[2] == pytest.approx(0.5)
    assert by_id[3] == 0.0  # not in the list at all


def test_booleans_are_one_or_zero() -> None:
    anc = Criterion(key="anc", label="Noise cancelling", weight=8)
    card = score(
        candidates=[1, 2],
        criteria=[anc],
        observations={
            1: {"anc": Observation(status="known", boolean=True, display="Yes")},
            2: {"anc": Observation(status="known", boolean=False, display="No")},
        },
    )
    assert card.ranked[0].candidate_id == 1
    assert card.ranked[0].score == 1.0
    assert card.ranked[1].score == 0.0


def test_an_outlier_does_not_flatten_the_rest_of_the_field() -> None:
    """One absurd price must not compress every real difference to nothing."""
    prices = {1: 300.0, 2: 320.0, 3: 340.0, 4: 360.0, 5: 4000.0}
    card = score(
        candidates=list(prices),
        criteria=[PRICE],
        observations={cid: {"price": known(p)} for cid, p in prices.items()},
    )
    _lo, hi = card.ranges["price"]
    assert hi < 4000.0, "the outlier should not set the top of the scale"
    spread = {c.candidate_id: c.cells["price"].u for c in card.ranked}
    assert spread[1] == 1.0
    # Without the fence this was 0.98 vs 0.02 — indistinguishable in a bar.
    assert spread[4] == pytest.approx(0.5)
    assert spread[5] == 0.0, "the outlier is still last, just not the whole scale"


def test_the_fence_never_widens_a_genuinely_spread_field() -> None:
    prices = {1: 100.0, 2: 500.0, 3: 900.0, 4: 1300.0, 5: 1700.0}
    card = score(
        candidates=list(prices),
        criteria=[PRICE],
        observations={cid: {"price": known(p)} for cid, p in prices.items()},
    )
    assert card.ranges["price"] == (100.0, 1700.0)


def test_an_unknown_redistributes_weight_rather_than_scoring_zero() -> None:
    """The central promise. Candidate 2 knows only one thing, and is scored on
    that one thing — not punished, not rewarded, but visibly less covered."""
    card = score(
        candidates=[1, 2],
        criteria=[BATTERY, PRICE],
        observations={
            1: {"battery": known(30), "price": known(3000)},
            2: {"battery": known(30)},  # price unknown
        },
    )
    by_id = {c.candidate_id: c for c in card.ranked}
    assert by_id[2].cells["price"].status == "unknown"
    assert by_id[2].cells["price"].certainty == 0.5
    # Battery is equal, so the price cell is all that separates them, and the
    # unknown lands between the extremes rather than at one of them.
    assert by_id[2].score is not None
    assert 0.0 < by_id[2].score < 1.0
    assert by_id[2].coverage < by_id[1].coverage


def test_coverage_counts_only_what_is_actually_known() -> None:
    """An unknown's residual certainty redistributes weight in the *score*; it
    must not also count toward coverage, or a candidate nobody researched reads
    as 83 % covered instead of 67 %."""
    card = score(
        candidates=[1],
        criteria=[BATTERY, PRICE],
        observations={1: {"battery": known(30)}},  # price unknown
    )
    only = card.ranked[0]
    assert only.coverage == pytest.approx(10 / 15)


def test_the_band_states_what_is_still_a_guess() -> None:
    card = score(
        candidates=[1],
        criteria=[BATTERY, PRICE],
        observations={1: {"battery": known(30)}},
    )
    only = card.ranked[0]
    assert only.worst is not None and only.best is not None
    assert only.best - only.worst == pytest.approx(5 / 15), "price's whole weight is unresolved"


def test_pessimistic_policy_treats_an_unknown_as_a_strike() -> None:
    card = score(
        candidates=[1],
        criteria=[BATTERY],
        observations={1: {}},
        unknown_policy="pessimistic",
    )
    assert card.ranked[0].score == 0.0


def test_exclude_policy_drops_the_criterion_entirely() -> None:
    card = score(
        candidates=[1],
        criteria=[BATTERY, PRICE],
        observations={1: {"battery": known(30)}},
        unknown_policy="exclude",
    )
    assert card.ranked[0].cells["price"].certainty == 0.0


def test_a_candidate_with_nothing_known_has_no_score_rather_than_zero() -> None:
    card = score(
        candidates=[1],
        criteria=[BATTERY],
        observations={1: {}},
        unknown_policy="exclude",
    )
    assert card.ranked[0].score is None
    assert card.ranked[0].coverage == 0.0


def test_not_applicable_leaves_the_coverage_denominator() -> None:
    """Scoring engine displacement on an electric car is meaningless either way."""
    card = score(
        candidates=[1],
        criteria=[BATTERY, PRICE],
        observations={
            1: {"battery": known(30), "price": Observation(status="not_applicable", display="n/a")}
        },
    )
    assert card.ranked[0].coverage == 1.0
    assert card.ranked[0].cells["price"].certainty == 0.0


def test_stale_and_conflicting_both_discount_the_same_cell() -> None:
    card = score(
        candidates=[1],
        criteria=[BATTERY],
        observations={1: {"battery": Observation(status="conflicting", value=30, stale=True)}},
    )
    # min(0.6 conflicting, 0.5 stale) — the caps compose rather than the last
    # branch winning.
    assert card.ranked[0].cells["battery"].certainty == 0.5


def test_a_failed_hard_constraint_excludes_but_does_not_hide() -> None:
    budget = Constraint(id=1, label="Under 3000 kr", subject="price", op="max", value_num=3000)
    card = score(
        candidates=[1, 2],
        criteria=[PRICE],
        observations={1: {"price": known(2500)}, 2: {"price": known(4000)}},
        constraints=[budget],
    )
    assert [c.candidate_id for c in card.ranked] == [1]
    assert [c.candidate_id for c in card.excluded] == [2]
    failed = card.excluded[0].constraints[0]
    assert failed.outcome == "fail" and failed.label == "Under 3000 kr"


def test_an_override_puts_a_failing_candidate_back_in() -> None:
    budget = Constraint(id=1, label="Under 3000 kr", subject="price", op="max", value_num=3000)
    card = score(
        candidates=[2],
        criteria=[PRICE],
        observations={2: {"price": known(3200)}},
        constraints=[budget],
        overrides=[(1, 2)],
    )
    assert [c.candidate_id for c in card.ranked] == [2]
    assert card.ranked[0].constraints[0].overridden is True


def test_a_constraint_never_silently_passes_on_a_missing_value() -> None:
    budget = Constraint(id=1, label="Under 3000 kr", subject="price", op="max", value_num=3000)
    card = score(
        candidates=[1],
        criteria=[PRICE],
        observations={1: {}},
        constraints=[budget],
    )
    assert card.ranked[0].constraints[0].outcome == "unknown"
    assert card.ranked[0].excluded is False


def test_a_soft_constraint_is_reported_but_does_not_exclude() -> None:
    soft = Constraint(
        id=1, label="Prefer under 3000", subject="price", op="max", value_num=3000, hard=False
    )
    card = score(
        candidates=[1],
        criteria=[PRICE],
        observations={1: {"price": known(4000)}},
        constraints=[soft],
    )
    assert card.ranked[0].excluded is False
    assert card.ranked[0].constraints[0].outcome == "fail"


def test_min_max_amplifies_a_tiny_raw_difference_to_the_whole_range() -> None:
    """Not a bug — the property the UI has to explain.

    Scores answer "which of these", so with two candidates the better one is
    always 1.0 and the other 0.0 on every criterion, however close the raw
    numbers are. `ranges` is reported precisely so the gap can be seen for what
    it is: 0.1 of an hour, not a landslide.
    """
    card = score(
        candidates=[1, 2],
        criteria=[BATTERY],
        observations={1: {"battery": known(30)}, 2: {"battery": known(29.9)}},
    )
    assert card.ranked[0].score == 1.0
    assert card.ranked[1].score == 0.0
    assert card.ranges["battery"] == (29.9, 30.0)


def test_too_close_to_call() -> None:
    """Ranks 1 and 2 inside the tie band are not presented as a winner."""
    card = score(
        candidates=[1, 2],
        criteria=[BATTERY, PRICE],
        observations={
            # One wins on battery, the other on price, at equal-ish weight —
            # so the totals land a hair apart.
            1: {"battery": known(30), "price": known(3000)},
            2: {"battery": known(29), "price": known(2900)},
        },
        thresholds=Thresholds(tie_band=0.5),
    )
    assert card.too_close is True


def test_a_clear_winner_is_not_reported_as_a_tie() -> None:
    card = score(
        candidates=[1, 2],
        criteria=[BATTERY, PRICE],
        observations={
            1: {"battery": known(30), "price": known(2000)},
            2: {"battery": known(20), "price": known(3000)},
        },
    )
    assert card.too_close is False
    assert card.ranked[0].candidate_id == 1


def test_ranges_are_reported_so_a_screenshot_is_reconstructable() -> None:
    card = score(
        candidates=[1, 2],
        criteria=[BATTERY],
        observations={1: {"battery": known(30)}, 2: {"battery": known(20)}},
    )
    assert card.ranges["battery"] == (20.0, 30.0)


def test_zero_weight_criteria_are_ignored_entirely() -> None:
    muted = Criterion(key="muted", label="Ignored", weight=0)
    card = score(
        candidates=[1],
        criteria=[BATTERY, muted],
        observations={1: {"battery": known(30), "muted": known(1)}},
    )
    assert "muted" not in card.ranked[0].cells


def test_a_single_candidate_scores_without_a_range_to_compare_against() -> None:
    card = score(candidates=[1], criteria=[BATTERY], observations={1: {"battery": known(30)}})
    assert card.ranked[0].score == 0.5  # nothing to be better than
    assert card.too_close is False
