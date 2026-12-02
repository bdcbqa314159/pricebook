"""T88 — R2.1: the bump primitive (L1). A perturbed market is a NEW snapshot, never a mutated one.

The snapshot is frozen by design (§3.3), so a scenario or a greek is a **reprice against a new
snapshot** rather than a mutation plus a restore. R1.5 demonstrated that at test level; this is the
primitive, and its central obligation is **isolation**: the base snapshot a greek differences against
must be bit-identical afterwards, or every number measured from it is suspect in a way that surfaces
months later.
"""

from __future__ import annotations

import math
from dataclasses import FrozenInstanceError
from datetime import date, timedelta

import pytest

from pricebook.foundation.day_count import DayCountConvention
from pricebook.foundation.money import Currency
from pricebook.market import CurveKey, CurveRole, CurveSet, DiscountCurve, MarketSnapshot
from pricebook.market.bump import bumped_equity_spot
from pricebook.market.equity import EquityAsset, EquityUnderlying

VAL = date(2026, 1, 15)
DC = DayCountConvention.ACT_365_FIXED
USD = Currency("USD")
ACME = EquityAsset("ACME")
OTHER = EquityAsset("OTHR")
SPOT, OTHER_SPOT = 100.0, 55.0


def _market() -> MarketSnapshot:
    return MarketSnapshot(
        valuation_date=VAL,
        curves=CurveSet({CurveKey(CurveRole.DISCOUNT, USD): DiscountCurve.flat(VAL, 0.03, DC)}),
        equities={
            ACME: EquityUnderlying(spot=SPOT, repo_rate=0.01),
            OTHER: EquityUnderlying(spot=OTHER_SPOT, repo_rate=0.02),
        },
    )


def test_the_bump_SHIFTS_the_named_assets_spot_by_exactly_the_size():
    bumped = bumped_equity_spot(_market(), ACME, 0.5)
    assert bumped.equities[ACME].spot == SPOT + 0.5


def test_a_NEGATIVE_size_shifts_down_so_one_function_serves_both_sides_of_a_central_difference():
    bumped = bumped_equity_spot(_market(), ACME, -0.5)
    assert bumped.equities[ACME].spot == SPOT - 0.5


def test_the_BASE_snapshot_is_UNTOUCHED_which_is_the_primitive_s_whole_obligation():
    """A bump that leaked into the base would corrupt the very value a greek differences against.

    Asserted on the base object *and* on its underlying, because a shallow copy that rebuilt the
    mapping while sharing the `EquityUnderlying` would pass the first check and fail the second.
    """
    base = _market()
    before = base.equities[ACME]
    bumped_equity_spot(base, ACME, 10.0)
    assert base.equities[ACME].spot == SPOT
    assert base.equities[ACME] is before
    assert before.spot == SPOT


def test_the_bumped_snapshot_is_a_DIFFERENT_object_and_still_FROZEN():
    base = _market()
    bumped = bumped_equity_spot(base, ACME, 1.0)
    assert bumped is not base
    assert bumped.equities is not base.equities
    with pytest.raises(FrozenInstanceError):
        setattr(bumped.equities[ACME], "spot", 1.0)


def test_EVERY_OTHER_asset_and_field_rides_through_unchanged():
    """The premise behind a single-factor greek: bumping one asset must move exactly one thing.

    Were the bump to rebuild the other underlyings (dropping their repo rates, say), a two-asset
    book's delta would silently pick up a second sensitivity.
    """
    base = _market()
    bumped = bumped_equity_spot(base, ACME, 1.0)
    assert bumped.equities[OTHER] == base.equities[OTHER]
    assert bumped.valuation_date == base.valuation_date
    assert bumped.curves is base.curves
    assert bumped.equities[ACME].repo_rate == base.equities[ACME].repo_rate
    assert set(bumped.equities) == set(base.equities)


def test_bumping_an_asset_the_snapshot_does_not_carry_is_REFUSED():
    """A silent no-op would read as a zero greek — a number, and the wrong one.

    This is L1, not an engine, so it raises rather than returning a failure value: §3.4's
    failure-is-a-value rule governs `price()`, and a market-data constructor with a bad key is the
    `Money` currency-mixing case, where raising is the house convention.
    """
    with pytest.raises(KeyError, match="MISSING"):
        bumped_equity_spot(_market(), EquityAsset("MISSING"), 1.0)


def test_a_NON_FINITE_bump_size_is_REFUSED_BY_THE_BUMP_not_by_the_underlying():
    """A `nan` spot prices to `nan`, and a `nan` greek is the hardest kind of wrong to trace.

    **The assertion names WHICH guard refused** (§4's refusal-oracle clause), and the sweep proved
    that necessary here one tranche after the clause graduated: `EquityUnderlying` *also* validates
    its spot, with a message that also contains the word "finite", so an oracle matching `"finite"`
    passed with this check deleted — the refusal came from the constructor downstream instead. The
    distinguishing phrase is asserted, and so is the absence of the other guard's wording.
    """
    for size in (math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError, match="a bump size must be finite") as caught:
            bumped_equity_spot(_market(), ACME, size)
        assert "spot" not in str(caught.value), str(caught.value)


def test_the_SIZE_is_validated_BEFORE_the_asset_is_looked_up():
    """A second killer for the size guard, by pinning the ORDER of the two refusals.

    Hand it both faults at once — a non-finite size *and* an asset the snapshot does not carry — and
    the size guard must be the one that fires. Independent of the message-matching oracle above: were
    the size check removed, this raises `KeyError` instead of `ValueError`, so the two tests fail for
    different reasons and neither alone is the hole's only cover (§9's second-killer preference).
    """
    with pytest.raises(ValueError, match="a bump size must be finite"):
        bumped_equity_spot(_market(), EquityAsset("MISSING"), math.nan)


def test_a_ZERO_bump_is_ACCEPTED_and_is_the_IDENTITY_at_a_real_call_site_T94():
    """The shift validator's second killer, asserted where it is actually used (T94, F-11.4).

    `checked_shift` allows zero and `checked_step` does not, and that asymmetry had exactly one
    killer — the atom's own unit test (§9's single-point-of-failure flag). This is the same contract
    seen from a caller: a zero shift must return an equal snapshot rather than be refused, which is
    what makes the identity perturbation askable. A validator swapped for the step one fails here
    too, so the asymmetry survives either test being deleted.
    """
    base = _market()
    unmoved = bumped_equity_spot(base, ACME, 0.0)
    assert unmoved.equities[ACME].spot == base.equities[ACME].spot
    assert unmoved is not base  # still a fresh snapshot — the primitive never mutates (above)


def test_repeated_bumps_COMPOSE_from_the_base_rather_than_accumulating_in_it():
    """Two one-unit bumps of the base give the same snapshot twice, not a two-unit drift."""
    base = _market()
    once = bumped_equity_spot(base, ACME, 1.0)
    again = bumped_equity_spot(base, ACME, 1.0)
    assert once.equities[ACME].spot == again.equities[ACME].spot == SPOT + 1.0
    # and bumping the BUMPED one does compose, which is what makes a second-order greek possible
    twice = bumped_equity_spot(once, ACME, 1.0)
    assert twice.equities[ACME].spot == SPOT + 2.0

    # A second killer for the whole-mapping obligation, from composition rather than from one bump:
    # were the bump to keep only the bumped asset, the second bump would still succeed but the other
    # asset would be gone, and a two-asset book's greek would then fail on a missing underlying.
    assert twice.equities[OTHER].spot == OTHER_SPOT
    assert len(twice.equities) == 2
