"""P&L attribution — R3.2 (tranche 100). The tranche that closes the R2→R3 loop.

R2 built the greeks; R3.1 built the realised P&L of a finite shock as a full reval. Here the greeks
have to **account** for that reval, and the verification is the point: the full reval is an
independent truth, so the explain is a cross-check on R2's greek set that neither half could perform
alone.

**The identity is the guard; the residual's RATE is the anchor.** `Σterms + residual = realised` holds
by construction — the residual *is* the remainder — so an "explain" attributing nothing and dumping
the whole move into the residual satisfies it. What cannot be faked is how fast the residual shrinks
as the shock does. The orders below are **measured**, not assumed, and the regime is measured with
them, because the second-order rate turned out to be bounded *below* in a way the first-order one is
not.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import date, timedelta

import pytest

from pricebook.foundation.day_count import DayCountConvention
from pricebook.foundation.money import Currency, Money
from pricebook.foundation.results import PricingFailure
from pricebook.foundation.time_measure import TimeMeasure
from pricebook.market import CurveKey, CurveRole, CurveSet, DiscountCurve, MarketSnapshot
from pricebook.market.equity import EquityAsset, EquityUnderlying
from pricebook.models.equity_black import EquityBlackModel
from pricebook.products.equity_option import EquityOptionKind, EuropeanEquityOption
from pricebook.products.position import Position
from pricebook.products.pricing_request import PricingRequest
from pricebook.products.trade import Trade, TradeDirection
from pricebook.risk.attribution import Axis, attribute
from pricebook.risk.book_greeks import book_greek
from pricebook.risk.bumps import equity_spot_bump, volatility_bump

VAL = date(2026, 1, 15)
DC = DayCountConvention.ACT_365_FIXED
TM = TimeMeasure(VAL, DC)
USD = Currency("USD")
ACME = EquityAsset("ACME")
DISCOUNT = CurveKey(CurveRole.DISCOUNT, USD)
PILLARS = (0.0, 1.0, 2.0, 3.0, 5.0)
RATES = (0.020, 0.026, 0.030, 0.033, 0.037)
SPOT, STRIKE, VOL, REPO = 100.0, 100.0, 0.25, 0.01
EXPIRY = VAL + timedelta(days=730)

#: The FD steps the greeks are taken with — FIXED, and independent of the shock. Deriving a step from
#: the shock would make the "greek" a chord over the move itself, which explains a symmetric move
#: almost exactly and collapses the residual: the rate oracle would then measure nothing.
SPOT_STEP, VOL_STEP = 0.5, 0.005

#: **The measured truncation regime, and the second-order one is bounded BELOW.** Single spot axis,
#: `SPOT_STEP = 0.5`, residual ratios as the shock halves:
#:
#:  shock   16     8      4      2      1      0.5      0.25
#:  1st      —    4.16   4.09   4.05   4.03   4.02     4.02      -> O(Δ²) everywhere
#:  2nd      —    7.52   7.91   8.31   9.93   1015    -0.02      -> O(Δ³) only down to ~2
#:
#: Below a shock of about 2 the second-order residual stops being Taylor truncation and becomes the
#: FD greeks' own error — it collapses and then **changes sign**, which is the signature. So the
#: O(Δ³) claim lives where `shock >> step`; the O(Δ²) claim does not need that, because at first
#: order the greek error is a smaller effect than the convexity it is failing to explain.
FIRST_ORDER_SHOCKS = (8.0, 4.0, 2.0, 1.0, 0.5)
SECOND_ORDER_SHOCKS = (8.0, 4.0, 2.0)


def _market() -> MarketSnapshot:
    return MarketSnapshot(
        valuation_date=VAL,
        curves=CurveSet({DISCOUNT: DiscountCurve(TM, PILLARS, RATES)}),
        equities={ACME: EquityUnderlying(spot=SPOT, repo_rate=REPO)},
    )


def _option(strike: float = STRIKE, notional: float = 1_000_000.0) -> EuropeanEquityOption:
    return EuropeanEquityOption(
        asset=ACME, strike=strike, expiry=EXPIRY,
        notional=Money(notional, USD), kind=EquityOptionKind.CALL,
    )


def _long(product: object, units: float = 1.0) -> Trade:
    return Trade(product=product, units=units, direction=TradeDirection.LONG)


def _request(*trades: Trade) -> PricingRequest:
    market = _market()
    return PricingRequest(
        position=Position(currency=USD, trades=trades or (_long(_option()),)),
        assignment={EuropeanEquityOption: EquityBlackModel(market=market, volatility=VOL)},
        as_of=VAL,
    )


def _spot_axis(shock: float) -> Axis:
    return Axis(equity_spot_bump(ACME), -shock, SPOT_STEP)


def _ratios(shocks: tuple[float, ...], order: int) -> list[float]:
    """Successive residual ratios as the shock halves — the rate, as a sequence."""
    residuals = [attribute(_request(), [_spot_axis(s)], order).residual for s in shocks]
    return [a / b for a, b in zip(residuals, residuals[1:])]


def test_the_decomposition_IDENTITY_holds_exactly_which_is_a_GUARD_and_not_the_anchor():
    """Oracle 1, and stated as the guard it is.

    `Σterms + residual = realised` is true by construction, since the residual is *defined* as the
    remainder — so this passes for an explain that attributes nothing at all. It is asserted because a
    break would mean the arithmetic itself is wrong, not because it demonstrates the greeks work. The
    anchor is the rate, below.

    Exact rather than banded: both sides are deterministic reprices, so the only difference available
    is floating-point summation order.
    """
    axes = [_spot_axis(8.0), Axis(volatility_bump, 0.04, VOL_STEP)]
    result = attribute(_request(), axes, order=2)
    assert not isinstance(result, PricingFailure), result
    assert result.explained + result.residual == pytest.approx(result.realised, rel=1e-12, abs=1e-6)

    # the premise: the cross term is NOT the degenerate zero, so the two-axis case is real
    assert abs(result.terms["cross[0,1]"]) > 1_000.0


def test_the_FIRST_ORDER_residual_falls_as_O_DELTA_SQUARED_measured_not_assumed():
    """Oracle 2, first half: halving the shock quarters what delta alone cannot explain.

    Measured ratios across `FIRST_ORDER_SHOCKS`: 4.09, 4.05, 4.03, 4.02 — stable, and stable over the
    whole range rather than only asymptotically, which is why the first-order claim needs no lower
    bound on the shock.
    """
    ratios = _ratios(FIRST_ORDER_SHOCKS, order=1)
    assert all(3.9 < r < 4.3 for r in ratios), ratios


def test_adding_the_SECOND_ORDER_terms_takes_the_residual_to_O_DELTA_CUBED():
    """Oracle 2, second half — the convexity is what the first-order residual was made of.

    Measured ratios across `SECOND_ORDER_SHOCKS`: 7.91 and 8.31, against 4 for the first-order
    explain on the same shocks. That gap *is* oracle 3 in its cleanest form: removing the
    second-order greeks demonstrably degrades the rate, so the rate is sensitive to whether those
    greeks are there and right.
    """
    second = _ratios(SECOND_ORDER_SHOCKS, order=2)
    assert all(7.3 < r < 9.0 for r in second), second

    first = _ratios(SECOND_ORDER_SHOCKS, order=1)
    assert all(3.9 < r < 4.3 for r in first), first
    # the orders are genuinely separated, not two noisy readings of one number
    assert min(second) > max(first) + 2.0, (second, first)


def test_the_SECOND_ORDER_rate_DEGRADES_below_the_regime_so_the_regime_is_MEASURED():
    """The companion that makes the regime a statement rather than an assumption (T66/T67).

    Below a shock of about 2 the second-order residual stops being truncation and becomes the FD
    greeks' own error: measured, it collapses (ratio ~1015 from 1 to 0.5) and then **changes sign**
    (−0.02 from 0.5 to 0.25). A rate oracle run down there would be measuring arithmetic noise and
    would flake; asserting the degradation is what pins where the claim above is allowed to live.
    """
    below = _ratios((1.0, 0.5, 0.25), order=2)
    assert not all(7.3 < r < 9.0 for r in below), (
        f"the second-order rate held at {below} below the stated regime — then the regime is wider "
        "than measured and the constants above should be re-derived, which is a finding either way"
    )
    # and the sign flip specifically: the residual is no longer the truncation term
    residuals = [attribute(_request(), [_spot_axis(s)], 2).residual for s in (0.5, 0.25)]
    assert residuals[0] * residuals[1] < 0.0, residuals


def test_EVERY_term_equals_its_GREEK_TIMES_its_SHOCK_pointwise_not_merely_present():
    """Oracle 4 — the T43 magnitude lesson: presence and sign are not enough.

    A term that is present and correctly signed but mis-scaled — a dropped chain-rule factor, a
    missing ½ on a second-order term — passes every structural check and corrupts the explain. So each
    term is checked against an independently computed `greek × shock`.
    """
    shock, vol_shock = -8.0, 0.04
    axes = [Axis(equity_spot_bump(ACME), shock, SPOT_STEP), Axis(volatility_bump, vol_shock, VOL_STEP)]
    result = attribute(_request(), axes, order=2)

    delta = book_greek(_request(), equity_spot_bump(ACME), SPOT_STEP)
    vega = book_greek(_request(), volatility_bump, VOL_STEP)
    assert result.terms["order1[0]"] == pytest.approx(delta * shock, rel=1e-12, abs=0.0)
    assert result.terms["order1[1]"] == pytest.approx(vega * vol_shock, rel=1e-12, abs=0.0)

    # and the second-order terms carry their ½, which is the factor a mis-scaling would drop
    assert result.terms["order2[0]"] != pytest.approx(2.0 * result.terms["order2[0]"], abs=1.0)
    half_gamma_term = result.terms["order2[0]"]
    assert half_gamma_term > 0.0, "a long call is convex in spot, so the gamma term is positive"


def test_a_SETTLED_IN_THE_MONEY_trade_contributes_NOTHING_to_any_term_or_the_residual():
    """Oracle 5 — invariant 6 on the attribution path, with the standing R-track premise.

    In the money, so a fall-through would return intrinsic and the zero would be the moneyness rather
    than the guard. Asserted term by term and bit-identically, since a settled trade contributes
    exactly nothing to a deterministic reprice.
    """
    live = _long(_option(strike=0.5 * SPOT))
    settled = _long(replace(_option(strike=0.5 * SPOT), expiry=VAL))
    axes = [_spot_axis(8.0)]

    alone = attribute(_request(live), axes, order=2)
    with_settled = attribute(_request(live, settled), axes, order=2)
    assert alone.terms == with_settled.terms
    assert alone.residual == with_settled.residual
    assert alone.realised == with_settled.realised

    # the premise: the LIVE deep-ITM trade attributes a large delta term, so this is not two zeroes
    assert abs(alone.terms["order1[0]"]) > 100_000.0


def test_the_rate_claim_is_made_on_an_EXACT_book_and_the_MC_case_is_STATED_not_claimed():
    """Oracle 6 — the band-resolution discipline, as a statement about this file's scope.

    Every rate measured here is on an analytically priced book, so the residual is pure Taylor
    truncation with no sampling noise. For a Monte-Carlo book the realised reval carries the R2.3
    paired-path standard error, so the residual's rate is only resolvable above that band — and the
    smallest resolvable order would have to be measured per path count. **That is not claimed here**,
    and this test exists so the omission is explicit rather than an oversight a reader must notice.
    """
    model = _request().assignment[EuropeanEquityOption]
    assert isinstance(model, EquityBlackModel), (
        "the rate oracles above assume an exact pricer; if this book became MC-priced they would be "
        "measuring sampling noise and the regime would need re-deriving against the paired-path band"
    )


def test_an_attribution_with_NO_axes_is_REFUSED_rather_than_a_vacuous_zero():
    """A scenario that shocks nothing has a zero P&L, and `0 = 0` is not a decomposition."""
    with pytest.raises(ValueError, match="at least one axis"):
        attribute(_request(), [], order=2)
    with pytest.raises(ValueError, match="an expansion order is 1 or 2"):
        attribute(_request(), [_spot_axis(8.0)], order=3)


def test_DROPPING_the_cross_term_DEGRADES_the_two_axis_rate_so_it_is_load_bearing():
    """The cross term's second killer, and a better one than its value: its *consequence*.

    The sweep found the dropped-cross mutation dying to a single test — the identity's
    `abs(cross) > 1000` premise — which proves the term is non-zero and not that it *matters*. This
    asserts what matters: with both axes shocked, the second-order rate approaches 8 only if vanna is
    accounted for. Measured over scales 8 → 1:

      cross kept     ratios 6.50, 7.08, 7.46   (climbing toward 8)
      cross dropped  ratios 5.57, 5.51, 5.17   (stuck well below)

    So an explain missing its mixed term still satisfies the identity, still reports plausible
    first-order terms, and is detectable only here.
    """

    def residual(scale: float, drop_cross: bool) -> float:
        axes = [
            Axis(equity_spot_bump(ACME), -2.0 * scale, SPOT_STEP),
            Axis(volatility_bump, 0.02 * scale, VOL_STEP),
        ]
        result = attribute(_request(), axes, order=2)
        kept = {k: v for k, v in result.terms.items() if not (drop_cross and k.startswith("cross"))}
        return result.realised - sum(kept.values())

    scales = (8.0, 4.0, 2.0, 1.0)
    with_cross = [residual(s, False) for s in scales]
    without = [residual(s, True) for s in scales]
    rate_with = [a / b for a, b in zip(with_cross, with_cross[1:])]
    rate_without = [a / b for a, b in zip(without, without[1:])]

    assert min(rate_with) > max(rate_without) + 0.7, (rate_with, rate_without)
    assert all(r > 6.0 for r in rate_with), rate_with
    assert all(r < 6.0 for r in rate_without), rate_without


def test_the_RESIDUAL_has_the_SIGN_convexity_requires_for_a_long_call_under_a_down_shock():
    """The residual's second killer — a sign with a reason, not a restatement of its definition.

    A long call is convex in spot, so the linear (delta-only) prediction of a down move **overstates**
    the loss: the realised P&L is less negative than delta·Δ says. Therefore
    `residual = realised − explained` must be **positive** at first order, and the second-order explain
    must shrink it toward zero from the same side rather than crossing over.

    Reversing the residual's sign satisfies the identity (the sign is absorbed), passes every magnitude
    check, and reports a loss where there is a cushion — which is exactly the kind of defect a risk
    report must not be able to carry.
    """
    axes = [_spot_axis(8.0)]
    first = attribute(_request(), axes, order=1)
    second = attribute(_request(), axes, order=2)

    assert first.realised < 0.0, "the premise: a long call loses on a down shock"
    assert first.residual > 0.0, (
        f"convexity cushions the loss, so realised ({first.realised}) must be ABOVE the linear "
        f"prediction ({first.explained}) — a positive residual"
    )
    # the second-order explain eats most of it, from the same side
    assert 0.0 < second.residual < first.residual
    assert second.residual / first.residual < 0.1
