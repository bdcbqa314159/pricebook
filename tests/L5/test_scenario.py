"""The scenario primitive — R3.1 (tranche 99).

A scenario is a **finite** market shock and a reprice under it, which makes its oracle an *identity*
rather than a tolerance: no approximation is involved, so the shocked value must equal a reprice
against an independently-built shocked snapshot to floating-point noise. That is the whole reason R3
is cheap to verify where R2 needed convergence rates — a greek is a limit, a scenario is just a
different market.

Structural arc, so the oracle is the **verified catalogue**: the shocked reprice goes through the same
engines, and what is asserted is that the composition behaves like a market transformation should —
order-independent where factors do not interact, interacting measurably where they do, and leaving the
base untouched.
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
from pricebook.market.bump import bumped_equity_spot, bumped_zero_rates
from pricebook.market.equity import EquityAsset, EquityUnderlying
from pricebook.models.equity_black import EquityBlackModel
from pricebook.products.equity_option import EquityOptionKind, EuropeanEquityOption
from pricebook.products.position import Position
from pricebook.products.pricing_request import PricingRequest
from pricebook.products.trade import Trade, TradeDirection
from pricebook.risk.bumps import curve_bump, equity_spot_bump, volatility_bump
from pricebook.risk.scenario import Scenario, scenario_pnl, scenario_value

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

#: FINITE and MATERIAL, per the spec's premise: a greek-sized shock is R3.2's story, not R3.1's.
#: A fifth off the spot is a stress; 0.01% would be a derivative in disguise.
SPOT_SHOCK = -20.0
VOL_SHOCK = 0.10
CURVE_SHOCK = 0.0050


def _market(spot: float = SPOT) -> MarketSnapshot:
    return MarketSnapshot(
        valuation_date=VAL,
        curves=CurveSet({DISCOUNT: DiscountCurve(TM, PILLARS, RATES)}),
        equities={ACME: EquityUnderlying(spot=spot, repo_rate=REPO)},
    )


def _option(strike: float = STRIKE, notional: float = 1_000_000.0) -> EuropeanEquityOption:
    return EuropeanEquityOption(
        asset=ACME, strike=strike, expiry=EXPIRY,
        notional=Money(notional, USD), kind=EquityOptionKind.CALL,
    )


def _long(product: object, units: float = 1.0) -> Trade:
    return Trade(product=product, units=units, direction=TradeDirection.LONG)


def _request(*trades: Trade, market: MarketSnapshot | None = None) -> PricingRequest:
    snapshot = market if market is not None else _market()
    return PricingRequest(
        position=Position(currency=USD, trades=trades or (_long(_option()),)),
        assignment={EuropeanEquityOption: EquityBlackModel(market=snapshot, volatility=VOL)},
        as_of=VAL,
    )


def test_a_scenario_reprice_is_an_EXACT_IDENTITY_against_a_hand_built_shocked_market():
    """Oracle 1, and the reason R3 is cheap where R2 was not.

    A greek is a limit and needs a convergence rate; a scenario is just a *different market*, so the
    shocked value must equal a reprice against an independently-constructed shocked snapshot — built
    by a different code path, applying the same shift by hand — to floating-point noise. Not banded:
    a finite deterministic reprice has no sampling error, so a tolerance would be hiding something.
    """
    request = _request()
    shocked = scenario_value(request, Scenario().then(equity_spot_bump(ACME), SPOT_SHOCK))
    assert not isinstance(shocked, PricingFailure), shocked

    by_hand = _request(market=bumped_equity_spot(_market(), ACME, SPOT_SHOCK))
    reference = scenario_value(by_hand, Scenario())
    assert not isinstance(reference, PricingFailure), reference

    assert shocked.pv.amount == pytest.approx(reference.pv.amount, rel=1e-12, abs=0.0)


def test_composing_INDEPENDENT_factors_is_ORDER_INDEPENDENT():
    """Oracle 2, first half. Spot and the curve do not interact through this payoff's vol."""
    request = _request()
    spot_then_curve = Scenario().then(equity_spot_bump(ACME), SPOT_SHOCK).then(curve_bump, CURVE_SHOCK)
    curve_then_spot = Scenario().then(curve_bump, CURVE_SHOCK).then(equity_spot_bump(ACME), SPOT_SHOCK)

    a = scenario_value(request, spot_then_curve)
    b = scenario_value(request, curve_then_spot)
    assert not isinstance(a, PricingFailure) and not isinstance(b, PricingFailure)
    assert a.pv.amount == pytest.approx(b.pv.amount, rel=1e-12, abs=0.0)

    # the premise: BOTH shocks move the book, or order-independence is vacuous
    base = scenario_value(request, Scenario())
    only_spot = scenario_value(request, Scenario().then(equity_spot_bump(ACME), SPOT_SHOCK))
    only_curve = scenario_value(request, Scenario().then(curve_bump, CURVE_SHOCK))
    assert abs(only_spot.pv.amount - base.pv.amount) > 1_000.0
    assert abs(only_curve.pv.amount - base.pv.amount) > 1.0


def test_INTERACTING_factors_do_NOT_add_and_the_interaction_is_MEASURED_not_hidden():
    """Oracle 2, second half — and the one that makes the first half mean something.

    Spot and volatility interact on a convex book: the vol shock's value effect depends on where the
    spot is. So the joint shock must differ from the sum of the singles, and the difference is the
    interaction term — asserted as a real, named quantity rather than left as an unexplained residual.
    A scenario engine that quietly linearised would pass the order-independence test and fail here.
    """
    request = _request()
    base = scenario_value(request, Scenario()).pv.amount
    spot_only = scenario_value(request, Scenario().then(equity_spot_bump(ACME), SPOT_SHOCK)).pv.amount
    vol_only = scenario_value(request, Scenario().then(volatility_bump, VOL_SHOCK)).pv.amount
    joint = scenario_value(
        request, Scenario().then(equity_spot_bump(ACME), SPOT_SHOCK).then(volatility_bump, VOL_SHOCK)
    ).pv.amount

    sum_of_singles = (spot_only - base) + (vol_only - base)
    interaction = (joint - base) - sum_of_singles
    assert abs(interaction) > 1.0, (
        f"the joint shock equals the sum of singles (interaction {interaction}) — the scenario is "
        "behaving linearly, which a real reprice under a convex payoff cannot"
    )
    # and it is order-independent even so: composition order never matters, interaction or not
    other_order = scenario_value(
        request, Scenario().then(volatility_bump, VOL_SHOCK).then(equity_spot_bump(ACME), SPOT_SHOCK)
    ).pv.amount
    assert joint == pytest.approx(other_order, rel=1e-12, abs=0.0)


def test_the_BASE_is_UNTOUCHED_so_a_shock_cannot_leak_into_the_next_reprice():
    """Oracle 3 — the isolation obligation, on the scenario path.

    Every number measured from a drifting base is wrong in a way that surfaces months later. The
    snapshot is frozen, so this should be free; it is asserted because "should be free" is how a
    mutate-and-restore path gets introduced later without anyone noticing.
    """
    request = _request()
    before = scenario_value(request, Scenario()).pv.amount
    scenario_value(request, Scenario().then(equity_spot_bump(ACME), SPOT_SHOCK).then(volatility_bump, VOL_SHOCK))
    after = scenario_value(request, Scenario()).pv.amount

    assert after == before, "the shock leaked into the base market"
    model = request.assignment[EuropeanEquityOption]
    assert model.market.equities[ACME].spot == SPOT
    assert model.volatility == VOL


def test_the_scenario_PNL_is_the_difference_and_the_EMPTY_scenario_is_exactly_ZERO():
    """Oracle 4 — it moves the book, and the identity scenario moves it by nothing at all."""
    request = _request()
    pnl = scenario_pnl(request, Scenario().then(equity_spot_bump(ACME), SPOT_SHOCK))
    assert not isinstance(pnl, PricingFailure), pnl
    assert pnl.currency == USD
    # a long call loses on a 20-point drop, and by a material amount — the non-degeneracy premise
    assert pnl.amount < -1_000.0

    nothing = scenario_pnl(request, Scenario())
    assert nothing.amount == 0.0, "the identity scenario must be exactly zero, not merely small"


def test_a_SETTLED_IN_THE_MONEY_trade_contributes_ZERO_scenario_PNL():
    """Oracle 5 — invariant 6 on the scenario path, with the standing R-track premise.

    In the money, so the fall-through would return intrinsic: zero is the guard speaking, not the
    moneyness. And asserted as a bit-identical book comparison rather than "close to zero", since a
    settled trade contributes exactly nothing to a deterministic reprice.
    """
    live = _long(_option(strike=0.5 * SPOT))
    settled = _long(replace(_option(strike=0.5 * SPOT), expiry=VAL))
    scenario = Scenario().then(equity_spot_bump(ACME), SPOT_SHOCK)

    alone = scenario_pnl(_request(live), scenario)
    with_settled = scenario_pnl(_request(live, settled), scenario)
    assert not isinstance(alone, PricingFailure) and not isinstance(with_settled, PricingFailure)
    assert with_settled.amount == alone.amount

    # the premise: the LIVE deep-ITM trade moves a lot, so the equality is not two zeroes agreeing
    assert alone.amount < -10_000.0


def test_a_book_that_cannot_be_SHOCKED_is_a_RETURNED_failure():
    """The refusal contract (a) reaching the scenario path, which is why R3.1 closed it first."""

    class _StubHandle:
        def __init__(self) -> None:
            self.time_measure = TM

        def df(self, d: date) -> float:
            return 1.0

        def df_at(self, t: float) -> float:
            return 1.0

    market = MarketSnapshot(
        valuation_date=VAL,
        curves=CurveSet({DISCOUNT: _StubHandle()}),
        equities={ACME: EquityUnderlying(spot=SPOT, repo_rate=REPO)},
    )
    failure = scenario_value(_request(market=market), Scenario().then(curve_bump, CURVE_SHOCK))
    assert isinstance(failure, PricingFailure), failure
    assert "cannot be" in failure.reason, failure.reason

    # the premise: the same book with no curve shock prices perfectly well, so the refusal is the
    # SHOCK being impossible and not the book being unpriceable
    priced = scenario_value(_request(market=market), Scenario())
    assert not isinstance(priced, PricingFailure), priced


def test_a_MALFORMED_MODEL_still_RAISES_and_is_not_laundered_into_a_failure_value():
    """The killer for the narrow `except`, and the mutation sweep is why it exists.

    Both refusal conversions catch **only** `CurveNotBumpable`, and the docstrings say why: a bare
    `except TypeError` would swallow a malformed model and report it as a confident `PricingFailure` —
    the catch-what-you-cannot-handle mistake. That was **prose with no oracle**: widening either
    `except` to `(CurveNotBumpable, TypeError)` survived the whole suite, because nothing supplied a
    plain `TypeError` to tell the two apart.

    So the input that discriminates: a model carrying a real snapshot (so it passes the market guard
    and reaches the rebuild) but which is **not a frozen dataclass**, so `_rebuilt` raises a plain
    `TypeError`. A programming error must stay loud; only the market-cannot-be-bumped condition
    becomes a value.
    """

    class _NotADataclass:
        """Passes `_market_of` — it has a real market — and fails the rebuild."""

        def __init__(self, market: MarketSnapshot) -> None:
            self.market = market
            self.volatility = VOL

    request = PricingRequest(
        position=Position(currency=USD, trades=(_long(_option()),)),
        assignment={EuropeanEquityOption: _NotADataclass(_market())},
        as_of=VAL,
    )

    # RAISES — it is a defect in the model, not an answer about the market
    with pytest.raises(TypeError, match="not a frozen dataclass"):
        scenario_value(request, Scenario().then(volatility_bump, VOL_SHOCK))

    # the premise that makes this a discriminator rather than a restatement: the malformed-model
    # error is NOT the market-cannot-be-bumped one, so a narrow `except` cannot catch it and a wide
    # one would
    from pricebook.market.bump import CurveNotBumpable
    from pricebook.risk.bumps import _rebuilt

    with pytest.raises(TypeError) as caught:
        _rebuilt(_NotADataclass(_market()), volatility=0.3)
    assert not isinstance(caught.value, CurveNotBumpable)


def test_a_shock_NO_model_carries_is_REFUSED_while_one_SOME_carry_applies_R3_3():
    """The per-model/per-book split R3.3 forced, pinned in both directions.

    R3.1 refused any shock a model could not take, arguing that skipping part of a stress reports a
    scenario that was never run. The capstone showed that breaks every mixed book: shocking equity vol
    on a book holding a commodity spread must move the equity model and leave the spread alone.

    So the tolerance is **per model** and the refusal is **per book** — and both halves need pinning,
    because keeping only the tolerance would let a stress naming a factor nothing in the book carries
    report a confident P&L of zero.
    """
    from pricebook.models.commodity_spread import CommoditySpreadModel
    from pricebook.products.commodity_spread import CommoditySpreadOption, SpreadLegs
    from pricebook.market.commodity import CommodityAsset, CommodityUnderlying
    from pricebook.products.commodity_option import CommodityOptionKind
    from pricebook.risk.bumps import FactorNotApplicable, volatility_bump

    wti, brent = CommodityAsset("WTI"), CommodityAsset("BRENT")
    market = MarketSnapshot(
        valuation_date=VAL,
        curves=CurveSet({DISCOUNT: DiscountCurve(TM, PILLARS, RATES)}),
        equities={ACME: EquityUnderlying(spot=SPOT, repo_rate=REPO)},
        commodities={wti: CommodityUnderlying(wti, 82.0, 0.012),
                     brent: CommodityUnderlying(brent, 76.5, 0.028)},
    )
    spread = CommoditySpreadOption(
        legs=SpreadLegs(long=wti, short=brent), strike=5.0, expiry=EXPIRY,
        notional=Money(500_000.0, USD), kind=CommodityOptionKind.CALL,
    )

    # SOME models carry a volatility -> the stress applies to those and skips the rest
    mixed = PricingRequest(
        position=Position(currency=USD, trades=(_long(_option()), _long(spread))),
        assignment={
            EuropeanEquityOption: EquityBlackModel(market=market, volatility=VOL),
            CommoditySpreadOption: CommoditySpreadModel(
                market=market, vol_long=0.34, vol_short=0.26, correlation=0.45
            ),
        },
        as_of=VAL,
    )
    moved = scenario_pnl(mixed, Scenario().then(volatility_bump, 0.04))
    assert not isinstance(moved, PricingFailure), moved
    assert moved.amount != 0.0, "the equity leg carries a vol, so the stress must move the book"

    # NO model carries it -> refused, because a zero P&L would be a number where a refusal belongs
    spread_only = PricingRequest(
        position=Position(currency=USD, trades=(_long(spread),)),
        assignment={
            CommoditySpreadOption: CommoditySpreadModel(
                market=market, vol_long=0.34, vol_short=0.26, correlation=0.45
            )
        },
        as_of=VAL,
    )
    # T103 closed this: the per-book refusal is now a **returned** `PricingFailure`, because
    # `scenario_pnl` is typed `| PricingFailure` and §3.4 makes that a promise. The refusal itself is
    # unchanged — a stress nothing in the book responds to is still refused rather than reported as a
    # zero P&L; only the mechanism crossed from raise to value.
    refused = scenario_pnl(spread_only, Scenario().then(volatility_bump, 0.04))
    assert isinstance(refused, PricingFailure), refused


def test_the_two_ABSENCE_ROUTES_now_AGREE_which_T102_recorded_and_T103_fixed():
    """What was T102's finding 4, now its closure — and the tripwire fired exactly as intended.

    T102 recorded that "this factor is absent" had **two** exception types and only one was tolerated:
    an absent *field* raised `FactorNotApplicable` (tolerated per model, refused per book) while an
    absent *asset* raised a bare `KeyError` that neither tolerated, so a mixed book could not survive a
    stress naming an asset one of its models had never heard of. That test asserted the *broken*
    behaviour and said it would fail when the limitation was lifted. **It did** — which is why this one
    asserts the fixed behaviour instead, and why writing the tripwire was worth more than a note.

    T103 gave the absent asset its own typed sibling, `AssetNotInMarket` — a `KeyError` subclass, so
    R2.1's single-trade loudness and every existing `pytest.raises(KeyError)` oracle are untouched —
    and `applied_to` tolerates it per model exactly as it does the absent field. Both routes now reach
    the same per-book decision, and that decision is a **returned** failure.
    """
    from pricebook.market.bump import AssetNotInMarket, bumped_equity_spot
    from pricebook.market.commodity import CommodityAsset, CommodityUnderlying
    from pricebook.models.commodity_spread import CommoditySpreadModel
    from pricebook.products.commodity_option import CommodityOptionKind
    from pricebook.products.commodity_spread import CommoditySpreadOption, SpreadLegs
    from pricebook.risk.bumps import FactorNotApplicable

    wti, brent = CommodityAsset("WTI"), CommodityAsset("BRENT")
    market = MarketSnapshot(
        valuation_date=VAL,
        curves=CurveSet({DISCOUNT: DiscountCurve(TM, PILLARS, RATES)}),
        commodities={wti: CommodityUnderlying(wti, 82.0, 0.012),
                     brent: CommodityUnderlying(brent, 76.5, 0.028)},
    )
    spread = CommoditySpreadOption(
        legs=SpreadLegs(long=wti, short=brent), strike=5.0, expiry=EXPIRY,
        notional=Money(500_000.0, USD), kind=CommodityOptionKind.CALL,
    )
    request = PricingRequest(
        position=Position(currency=USD, trades=(_long(spread),)),
        assignment={
            CommoditySpreadOption: CommoditySpreadModel(
                market=market, vol_long=0.34, vol_short=0.26, correlation=0.45
            )
        },
        as_of=VAL,
    )

    # the absent FIELD route and the absent ASSET route now reach the same boundary decision
    for scenario in (Scenario().then(volatility_bump, 0.04),
                     Scenario().then(equity_spot_bump(ACME), -8.0)):
        refused = scenario_pnl(request, scenario)
        assert isinstance(refused, PricingFailure), refused

    # the three absences remain SEPARABLE types, which is what keeps them distinguishable at L5
    assert issubclass(AssetNotInMarket, KeyError)
    assert not issubclass(AssetNotInMarket, FactorNotApplicable)
    assert not issubclass(FactorNotApplicable, AssetNotInMarket)

    # and the single-trade path is still LOUD — only the book boundary tolerates (R2.1)
    with pytest.raises(AssetNotInMarket, match="cannot bump ACME"):
        bumped_equity_spot(market, ACME, -8.0)

    # the premise: a factor the book DOES carry still works, so neither refusal is about the book
    # being unshockable in general
    moved = scenario_pnl(request, Scenario().then(curve_bump, 0.0050))
    assert not isinstance(moved, PricingFailure), moved
    assert moved.amount != 0.0
