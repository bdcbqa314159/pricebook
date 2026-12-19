"""The mixed-book stress capstone — R3.3 (tranche 102), and R3's close.

The module under test is three lines of composition, so these oracles *are* the tranche. What they
have to establish is that the whole position's greeks account for a joint move on a book mixed enough
to break a naive implementation: trades that respond to different factors, one that responds to almost
none of them, and one that has already settled.

**Two of the spec's premises turned out to be unsatisfiable with today's representation, and both are
raised rather than quietly dropped** (thread 0540). They are recorded in the tests that would have
carried them, so the gap is visible here and not only in a thread:

* `test_the_book_CANNOT_hold_an_analytic_AND_an_MC_priced_trade_FINDING`
* `test_a_COMMODITY_leg_cannot_be_SHOCKED_in_its_own_factor_FINDING`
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
from pricebook.market.commodity import CommodityAsset, CommodityUnderlying
from pricebook.market.equity import EquityAsset, EquityUnderlying
from pricebook.models.commodity_spread import CommoditySpreadModel
from pricebook.models.equity_black import EquityBlackModel
from pricebook.models.equity_black_mc import EquityBlackMonteCarloModel
from pricebook.models.black_mc import MonteCarloConfig
from pricebook.products.commodity_option import CommodityOptionKind
from pricebook.products.commodity_spread import CommoditySpreadOption, SpreadLegs
from pricebook.products.equity_option import EquityOptionKind, EuropeanEquityOption
from pricebook.products.position import Position
from pricebook.products.pricing_request import PricingRequest
from pricebook.products.trade import Trade, TradeDirection
from pricebook.risk.attribution import Axis, attribute
from pricebook.risk.bumps import curve_bump, equity_spot_bump, volatility_bump
from pricebook.risk.scenario import Scenario, scenario_pnl
from pricebook.risk.scenario_report import scenario_report

VAL = date(2026, 1, 15)
DC = DayCountConvention.ACT_365_FIXED
TM = TimeMeasure(VAL, DC)
USD = Currency("USD")
ACME = EquityAsset("ACME")
WTI, BRENT = CommodityAsset("WTI"), CommodityAsset("BRENT")
DISCOUNT = CurveKey(CurveRole.DISCOUNT, USD)
PILLARS = (0.0, 1.0, 2.0, 3.0, 5.0)
RATES = (0.020, 0.026, 0.030, 0.033, 0.037)
SPOT, STRIKE, VOL, REPO = 100.0, 100.0, 0.25, 0.01
EXPIRY = VAL + timedelta(days=730)

#: Different carries, vols and a non-zero correlation, so no leg-confusing mutation survives by
#: symmetry (carried from the commodity arc's own fixture discipline).
SPOT_LONG, CONV_LONG = 82.0, 0.012
SPOT_SHORT, CONV_SHORT = 76.5, 0.028
VOL_LONG, VOL_SHORT, RHO = 0.34, 0.26, 0.45

SPOT_STEP, VOL_STEP, CURVE_STEP = 0.5, 0.005, 0.0001


def _market() -> MarketSnapshot:
    return MarketSnapshot(
        valuation_date=VAL,
        curves=CurveSet({DISCOUNT: DiscountCurve(TM, PILLARS, RATES)}),
        equities={ACME: EquityUnderlying(spot=SPOT, repo_rate=REPO)},
        commodities={
            WTI: CommodityUnderlying(WTI, SPOT_LONG, CONV_LONG),
            BRENT: CommodityUnderlying(BRENT, SPOT_SHORT, CONV_SHORT),
        },
    )


def _equity(strike: float = STRIKE, notional: float = 1_000_000.0) -> EuropeanEquityOption:
    return EuropeanEquityOption(
        asset=ACME, strike=strike, expiry=EXPIRY,
        notional=Money(notional, USD), kind=EquityOptionKind.CALL,
    )


def _spread(strike: float = 5.0) -> CommoditySpreadOption:
    return CommoditySpreadOption(
        legs=SpreadLegs(long=WTI, short=BRENT), strike=strike, expiry=EXPIRY,
        notional=Money(500_000.0, USD), kind=CommodityOptionKind.CALL,
    )


def _long(product: object, units: float = 1.0) -> Trade:
    return Trade(product=product, units=units, direction=TradeDirection.LONG)


def _short(product: object, units: float = 1.0) -> Trade:
    return Trade(product=product, units=units, direction=TradeDirection.SHORT)


def _request(*trades: Trade, market: MarketSnapshot | None = None) -> PricingRequest:
    snapshot = market if market is not None else _market()
    return PricingRequest(
        position=Position(currency=USD, trades=trades),
        assignment={
            EuropeanEquityOption: EquityBlackModel(market=snapshot, volatility=VOL),
            CommoditySpreadOption: CommoditySpreadModel(
                market=snapshot, vol_long=VOL_LONG, vol_short=VOL_SHORT, correlation=RHO
            ),
        },
        as_of=VAL,
    )


def _mixed() -> PricingRequest:
    """**A genuinely mixed book**, and every part of the mixture is load-bearing.

    Two asset classes, three trades, and deliberately heterogeneous exposure:

    * the **equity call** responds to every axis — spot, vol and the curve;
    * the **commodity spread** responds only to the *curve*, because no commodity-spot bump exists
      (see the recorded finding) — which makes it the strongest possible additivity fixture: a trade
      that must contribute exactly zero to two of the three axes and something real to the third;
    * the **short equity** position, so the book is not uniform in sign and a dropped or doubled trade
      cannot hide in a sum of like-signed terms (the T92/T33b family).
    """
    return _request(_long(_equity()), _short(_equity(strike=1.2 * STRIKE), units=0.6), _long(_spread()))


def _stresses(scale: float = 1.0) -> dict[str, list[Axis]]:
    """A named stress set, with one scenario moving two INTERACTING factors."""
    return {
        "equity -8%": [Axis(equity_spot_bump(ACME), -8.0 * scale, SPOT_STEP)],
        "vol +4pts": [Axis(volatility_bump, 0.04 * scale, VOL_STEP)],
        # the multi-factor one: spot and vol interact on a convex book, so the cross terms are live
        "risk-off": [
            Axis(equity_spot_bump(ACME), -8.0 * scale, SPOT_STEP),
            Axis(volatility_bump, 0.04 * scale, VOL_STEP),
            Axis(curve_bump, 0.0050 * scale, CURVE_STEP),
        ],
    }


def test_each_row_FORWARDS_the_reprice_and_the_explain_which_is_the_GUARD():
    """Oracle 1, named as the guard it is: the report calls those functions, so this telescopes.

    It would pass for a report that forwarded correctly and explained nothing. Asserted because a
    break means the composition is wired wrong, not because it shows the greeks work.
    """
    report = scenario_report(_mixed(), _stresses())
    assert set(report) == {"equity -8%", "vol +4pts", "risk-off"}

    for name, axes in _stresses().items():
        scenario = Scenario()
        for axis in axes:
            scenario = scenario.then(axis.bump, axis.shock)
        independent = scenario_pnl(_mixed(), scenario)
        assert report[name].realised == pytest.approx(independent.amount, rel=1e-12, abs=1e-6)
        assert report[name].explained + report[name].residual == pytest.approx(
            report[name].realised, rel=1e-12, abs=1e-6
        )


def test_the_MIXED_book_residual_still_falls_at_the_SECOND_ORDER_rate_with_cross_terms_live():
    """**The correctness anchor**: the whole position's greeks account for a joint move.

    The multi-factor stress moves spot, vol and the curve together on a three-trade, two-asset-class
    book, so the explain's cross terms are live and the aggregation is real. If the rate held only on a
    single-trade single-factor book, the capstone would be proving nothing R3.2 had not.

    The shock range honours the T100 expansion-order clause — the second-order rate needs
    `shock >> FD-step`, so the sequence stays well above the steps and is not re-tested below them,
    where the rate reads "verified" off finite-difference noise.
    """
    residuals = []
    for scale in (4.0, 2.0, 1.0):
        axes = _stresses(scale)["risk-off"]
        residuals.append(attribute(_mixed(), axes, order=2).residual)
    ratios = [a / b for a, b in zip(residuals, residuals[1:])]

    first_order = []
    for scale in (4.0, 2.0, 1.0):
        axes = _stresses(scale)["risk-off"]
        first_order.append(attribute(_mixed(), axes, order=1).residual)
    first_ratios = [a / b for a, b in zip(first_order, first_order[1:])]

    # the orders are separated on the MIXED book, which is the claim
    assert all(r > 5.5 for r in ratios), ratios
    assert all(3.0 < r < 4.6 for r in first_ratios), first_ratios
    assert min(ratios) > max(first_ratios) + 1.0, (ratios, first_ratios)


def test_the_book_is_ADDITIVE_across_trades_including_the_one_that_is_INERT():
    """Oracle 3, and the inert trade is what makes it sharp.

    Greeks and P&L are additive, so the book's attribution must equal the sum of its trades'. The
    commodity spread responds to *none* of the equity axes, so it must contribute **exactly zero** to
    those terms — which catches a dropped or doubled trade that a uniformly-exposed book would hide.
    """
    trades = [_long(_equity()), _short(_equity(strike=1.2 * STRIKE), units=0.6), _long(_spread())]
    axes = _stresses()["risk-off"]

    whole = attribute(_request(*trades), axes, order=2)
    parts = [attribute(_request(t), axes, order=2) for t in trades]

    for key in whole.terms:
        assert whole.terms[key] == pytest.approx(
            sum(p.terms[key] for p in parts), rel=1e-9, abs=1e-6
        ), key
    assert whole.realised == pytest.approx(sum(p.realised for p in parts), rel=1e-9, abs=1e-6)

    # the premise: the trades are NOT uniform — one is inert to the equity axes, one is short
    spread_only = parts[2]
    assert spread_only.terms["order1[0]"] == 0.0, "the spread must be inert to the equity spot axis"
    assert spread_only.terms["order1[1]"] == 0.0, "and to the equity vol axis"
    assert spread_only.terms["order1[2]"] != 0.0, "but NOT to the curve, or it is inert to everything"
    assert parts[0].terms["order1[0]"] * parts[1].terms["order1[0]"] < 0.0, "signs must differ"


def test_a_SETTLED_IN_THE_MONEY_trade_changes_NO_row_of_the_report():
    """Oracle 4 — invariant 6 across the whole report, in the money so zero is the guard."""
    live = _long(_equity(strike=0.5 * SPOT))
    settled = _long(replace(_equity(strike=0.5 * SPOT), expiry=VAL))

    without = scenario_report(_request(live, _long(_spread())), _stresses())
    with_settled = scenario_report(_request(live, _long(_spread()), settled), _stresses())

    for name in without:
        assert with_settled[name].terms == without[name].terms, name
        assert with_settled[name].residual == without[name].residual, name
        assert with_settled[name].realised == without[name].realised, name

    # the premise: the live deep-ITM trade moves the report a lot, so these are not equal zeroes
    assert abs(without["equity -8%"].realised) > 10_000.0


def test_an_EMPTY_stress_set_is_REFUSED_and_one_bad_scenario_fails_the_WHOLE_report():
    """A report with a silently missing row is worse than no report — `book_risk`'s reasoning."""
    with pytest.raises(ValueError, match="at least one scenario"):
        scenario_report(_mixed(), {})

    class _StubHandle:
        def __init__(self) -> None:
            self.time_measure = TM

        def df(self, d: date) -> float:
            return 1.0

        def df_at(self, t: float) -> float:
            return 1.0

    unshockable = MarketSnapshot(
        valuation_date=VAL,
        curves=CurveSet({DISCOUNT: _StubHandle()}),
        equities={ACME: EquityUnderlying(spot=SPOT, repo_rate=REPO)},
        commodities={WTI: CommodityUnderlying(WTI, SPOT_LONG, CONV_LONG),
                     BRENT: CommodityUnderlying(BRENT, SPOT_SHORT, CONV_SHORT)},
    )
    failure = scenario_report(_request(_long(_equity()), market=unshockable), _stresses())
    assert isinstance(failure, PricingFailure), failure
    # it names WHICH scenario failed, not merely that one did (§4's refusal-oracle clause)
    assert "risk-off" in failure.reason or "equity -8%" in failure.reason, failure.reason


def test_the_book_CANNOT_hold_an_analytic_AND_an_MC_priced_trade_FINDING():
    """**A spec premise that today's representation cannot satisfy** — recorded, not dropped.

    R3.3's spec asks for a book with at least one analytic and at least one Monte-Carlo-priced trade,
    so that the MC band discipline is exercised on a mixed book. It is not expressible:
    `PricingRequest.assignment` is keyed by **product type**, and `EquityBlackMonteCarloModel` is the
    only registered MC model — pricing the very `EuropeanEquityOption` that `EquityBlackModel` does.
    One type cannot map to two models, so the two trades cannot coexist.

    This test pins the constraint so the premise's absence is visible in the suite rather than only in
    a thread, and fails loudly if a second MC model ever makes the mixture possible — at which point
    the oracle the spec wanted should be written.
    """
    market = _market()
    assignment: dict[type, object] = {
        EuropeanEquityOption: EquityBlackModel(market=market, volatility=VOL),
    }
    # the mapping is keyed by type, so assigning the MC model REPLACES the analytic one
    assignment[EuropeanEquityOption] = EquityBlackMonteCarloModel(
        market=market, volatility=VOL, config=MonteCarloConfig(paths=2_000, seed=7)
    )
    assert len(assignment) == 1, "if this grew, a per-trade override exists and the premise is live"
    assert isinstance(assignment[EuropeanEquityOption], EquityBlackMonteCarloModel)

    # and the MC path works on its own — so what is missing is the MIXTURE, not the capability
    mc_request = PricingRequest(
        position=Position(currency=USD, trades=(_long(_equity()),)),
        assignment=assignment,
        as_of=VAL,
    )
    outcome = attribute(mc_request, _stresses()["equity -8%"], order=1)
    assert not isinstance(outcome, PricingFailure), outcome
    assert outcome.realised != 0.0


def test_a_COMMODITY_leg_cannot_be_SHOCKED_in_its_own_factor_FINDING():
    """**The second unsatisfiable premise**: no commodity-spot bump exists, so the spread's own
    two-underlying cross-gamma cannot be exercised by any scenario.

    The spec asks for a two-underlying trade "so cross-gamma is live". The bump surface is
    `equity_spot_bump`, `volatility_bump`, `curve_bump`, `valuation_date_bump` — nothing moves a
    commodity spot, a single leg's vol, or the correlation. So the spread responds only to the curve
    and the valuation date, and the cross terms the capstone *can* exercise are between the equity's
    spot and vol (which R3.2 already covers) plus the curve.

    Pinned here so the limit is visible, and so adding a commodity-spot bump fails this test and
    prompts the oracle the spec intended.
    """
    from pricebook.risk import bumps

    factors = {name for name in vars(bumps) if name.endswith("_bump")}
    assert factors == {
        "equity_spot_bump",
        "volatility_bump",
        "curve_bump",
        "valuation_date_bump",
        # Added by FX4 (tranche 114). **This tripwire fired exactly as designed** — its whole purpose
        # is that a new bump forces this limit to be re-examined rather than quietly outgrown. It was
        # re-examined: neither new bump moves a *commodity* spot, so the finding below is unchanged
        # and the spread is still inert to its own underlyings. The two are recorded here so the next
        # addition trips it again.
        "fx_spot_bump",
        "currency_curve_bump",
    }, (
        f"the bump surface changed to {sorted(factors)} — if a commodity-spot bump was added, the "
        "spread's own cross-gamma is now shockable and R3.3's premise can finally be written"
    )

    # the consequence, measured: the spread is inert to every equity axis
    spread_only = attribute(_request(_long(_spread())), _stresses()["risk-off"], order=2)
    assert spread_only.terms["order1[0]"] == 0.0
    assert spread_only.terms["order1[1]"] == 0.0
    assert spread_only.terms["order1[2]"] != 0.0, "the curve is the only axis it feels"
