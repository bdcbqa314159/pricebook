"""T93 — R2.5's capstone: a mixed book's full greek report. The "risk a position" line, concrete.

One call over a `PricingRequest` returns the book's mark **and** its sensitivities: delta and gamma
per equity asset, vega, the parallel rho, theta per day, and the key-rate buckets. Built entirely on
R2.4's `book_greek` — this adds a report, not a new way to differentiate, which is why its oracles are
reconciliations rather than new convergence claims.

**What the report does NOT carry, and the reason is structural.** A per-greek **band** for a *mixed*
book would need the per-path protocol from every engine in it, and only the equity Monte-Carlo engine
implements one (T92). So an all-MC book's banded greek is `paired_book_mc_greek`'s business, and this
report carries the means. Banding a mixed book by combining what is available would be the
quadrature mistake T92 measured as wrong in both directions.
"""

from __future__ import annotations

import math
from datetime import date, timedelta

import pytest

from pricebook.foundation.day_count import DayCountConvention
from pricebook.foundation.money import Currency, Money
from pricebook.foundation.results import PricingFailure
from pricebook.foundation.schedule import CouponSchedule
from pricebook.foundation.tenor import Tenor
from pricebook.foundation.time_measure import TimeMeasure
from pricebook.market import CurveKey, CurveRole, CurveSet, DiscountCurve, MarketSnapshot
from pricebook.market.curve_set import ProjectionKey
from pricebook.market.equity import EquityAsset, EquityUnderlying
from pricebook.models.discounting_model import DiscountingModel
from pricebook.models.equity_black import EquityBlackModel
from pricebook.products.equity_option import EquityOptionKind, EuropeanEquityOption
from pricebook.products.interest_rate_swap import InterestRateSwap, SwapDirection
from pricebook.products.position import Position
from pricebook.products.pricing_request import PricingRequest
from pricebook.products.trade import Trade, TradeDirection
from pricebook.risk.analytic_greeks import equity_option_delta, equity_option_vega
from pricebook.risk.book_greeks import book_greek, bucketed_curve_greek
from pricebook.risk.book_risk import BookRisk, book_risk
from pricebook.risk.bumps import curve_bump, equity_spot_bump

VAL = date(2026, 1, 15)
DC = DayCountConvention.ACT_365_FIXED
TM = TimeMeasure(VAL, DC)
USD = Currency("USD")
ACME = EquityAsset("ACME")
SIX_MONTH = Tenor(months=6)
PILLARS = (0.0, 1.0, 2.0, 3.0, 5.0)
RATES = (0.020, 0.026, 0.030, 0.033, 0.037)
SPOT, STRIKE, VOL, REPO = 100.0, 100.0, 0.25, 0.01
EXPIRY = VAL + timedelta(days=730)
SWAP_SCHEDULE = CouponSchedule(tuple(VAL + timedelta(days=182 * i) for i in range(7)), DC)

SWAP = InterestRateSwap(
    schedule=SWAP_SCHEDULE, fixed_rate=0.030, notional=Money(10_000_000.0, USD),
    tenor=SIX_MONTH, direction=SwapDirection.PAYER,
)


def _market() -> MarketSnapshot:
    curve = DiscountCurve(TM, PILLARS, RATES)
    return MarketSnapshot(
        valuation_date=VAL,
        curves=CurveSet({CurveKey(CurveRole.DISCOUNT, USD): curve},
                        projections={ProjectionKey(USD, SIX_MONTH): curve}),
        equities={ACME: EquityUnderlying(spot=SPOT, repo_rate=REPO)},
    )


def _option(strike: float = STRIKE, notional: float = 1_000.0) -> EuropeanEquityOption:
    return EuropeanEquityOption(
        asset=ACME, strike=strike, expiry=EXPIRY,
        notional=Money(notional, USD), kind=EquityOptionKind.CALL,
    )


def _request(*trades: Trade) -> PricingRequest:
    market = _market()
    return PricingRequest(
        position=Position(currency=USD, trades=trades),
        assignment={
            InterestRateSwap: DiscountingModel(market),
            EuropeanEquityOption: EquityBlackModel(market=market, volatility=VOL),
        },
        as_of=VAL,
    )


def _long(product: object, units: float = 1.0) -> Trade:
    return Trade(product=product, units=units, direction=TradeDirection.LONG)


def _short(product: object, units: float = 1.0) -> Trade:
    return Trade(product=product, units=units, direction=TradeDirection.SHORT)


def _mixed() -> PricingRequest:
    """A swap AND two equity options at different strikes, long and short.

    The premises all at once: **more than one trade**, trades with **different greeks** (a swap has no
    delta or vega at all, the options have no meaningful key-rate profile), **both directions**, and
    **different magnitudes** — so a dropped, doubled or misrouted term moves a row unmistakably.
    """
    return _request(_long(SWAP), _long(_option()), _short(_option(strike=110.0), units=2.0))


# ============================================================================================
# 1. The report's shape and its reconciliations.
# ============================================================================================


def test_the_report_carries_the_MARK_the_GREEKS_the_BUCKETS_and_the_DATE():
    report = book_risk(_mixed())
    assert isinstance(report, BookRisk), report
    assert report.as_of == VAL
    assert report.mark.pv.currency == USD
    assert set(report.buckets) == set(PILLARS)
    for label in ("spot:ACME", "gamma:ACME", "volatility", "curve_parallel", "theta_per_day"):
        assert label in report.greeks, (label, sorted(report.greeks))


def test_the_reports_MARK_is_the_BOOKS_value_which_telescopes_and_is_the_GUARD():
    """The report and `value()` are two views of one computation, so this is the guard, not the test.

    Asserted anyway because it is what makes "the report does not re-price" a fact: a report that
    recomputed the mark its own way could drift from the number the desk marks against.
    """
    from pricebook.engine.pricing_request import value

    request = _mixed()
    report = book_risk(request)
    scalar = value(request)
    assert isinstance(report, BookRisk) and not isinstance(scalar, PricingFailure)
    assert report.mark.pv == scalar.pv


def test_each_GREEK_ROW_equals_the_book_greek_computed_DIRECTLY():
    """The reconciliation that matters: every row must be the R2.4 number, not a reimplementation."""
    request = _mixed()
    report = book_risk(request)
    assert isinstance(report, BookRisk), report

    direct_spot = book_greek(request, equity_spot_bump(ACME), 0.5)
    direct_curve = book_greek(request, curve_bump, 1e-4)
    assert isinstance(direct_spot, float) and isinstance(direct_curve, float)
    assert report.greeks["spot:ACME"] == pytest.approx(direct_spot, rel=1e-12, abs=0.0)
    assert report.greeks["curve_parallel"] == pytest.approx(direct_curve, rel=1e-12, abs=0.0)


def test_the_BUCKETS_row_equals_the_bucketed_greek_computed_DIRECTLY_and_SUMS_to_the_parallel_rho():
    request = _mixed()
    report = book_risk(request)
    direct = bucketed_curve_greek(request, 1e-4)
    assert isinstance(report, BookRisk) and isinstance(direct, dict)
    for pillar in PILLARS:
        assert report.buckets[pillar] == pytest.approx(direct[pillar], rel=1e-12, abs=0.0)
    assert math.fsum(report.buckets.values()) == pytest.approx(
        report.greeks["curve_parallel"], rel=1e-9, abs=0.0
    )


def test_the_DELTA_and_VEGA_rows_reconcile_with_the_ANALYTIC_set():
    """Against the exact targets R2.2 built — the catalogue as the oracle, across a mixed book.

    The swap contributes nothing to either row (no equity exposure), which is itself the check that
    the report is routing factors to the trades that have them.
    """
    request = _mixed()
    report = book_risk(request)
    assert isinstance(report, BookRisk), report

    model = EquityBlackModel(market=_market(), volatility=VOL)
    analytic_delta = (
        equity_option_delta(_option(), model)
        - 2.0 * equity_option_delta(_option(strike=110.0), model)
    )
    analytic_vega = (
        equity_option_vega(_option(), model)
        - 2.0 * equity_option_vega(_option(strike=110.0), model)
    )
    assert report.greeks["spot:ACME"] == pytest.approx(analytic_delta, rel=1e-4, abs=0.0)
    assert report.greeks["volatility"] == pytest.approx(analytic_vega, rel=1e-4, abs=0.0)


def test_the_GREEK_ROWS_are_ADDITIVE_across_trades():
    """T92's additivity, one report up: each row is the sum of the single-trade reports' rows."""
    trades = (_long(SWAP), _long(_option()), _short(_option(strike=110.0), units=2.0))
    whole = book_risk(_request(*trades))
    assert isinstance(whole, BookRisk), whole

    for label in ("spot:ACME", "volatility", "curve_parallel", "theta_per_day"):
        parts = 0.0
        for trade in trades:
            single = book_risk(_request(trade))
            assert isinstance(single, BookRisk), single
            parts += single.greeks[label]
        assert whole.greeks[label] == pytest.approx(parts, rel=1e-9, abs=1e-9), label


def test_a_SETTLED_trade_contributes_ZERO_to_EVERY_row():
    """Invariant 6 across the whole report, with the fixture IN THE MONEY (T88's lesson)."""
    settled = EuropeanEquityOption(
        asset=ACME, strike=0.5 * SPOT, expiry=VAL,
        notional=Money(1_000.0, USD), kind=EquityOptionKind.CALL,
    )
    base = book_risk(_mixed())
    with_settled = book_risk(
        _request(_long(SWAP), _long(_option()), _short(_option(strike=110.0), units=2.0),
                 _long(settled))
    )
    assert isinstance(base, BookRisk) and isinstance(with_settled, BookRisk)
    for label in base.greeks:
        assert with_settled.greeks[label] == pytest.approx(
            base.greeks[label], rel=1e-9, abs=1e-9
        ), label
    for pillar in PILLARS:
        assert with_settled.buckets[pillar] == pytest.approx(
            base.buckets[pillar], rel=1e-9, abs=1e-9
        )


def test_the_SWAP_has_NO_equity_rows_and_the_OPTIONS_have_a_thin_bucket_profile():
    """The premise behind the mixed fixture: the two legs exercise genuinely different rows.

    A book where every trade responded to every factor could not catch a report that routed a factor
    to the wrong trades — the uniform-population degeneracy, at report level.
    """
    swap_only = book_risk(_request(_long(SWAP)))
    option_only = book_risk(_request(_long(_option())))
    assert isinstance(swap_only, BookRisk) and isinstance(option_only, BookRisk)
    assert swap_only.greeks["spot:ACME"] == 0.0
    assert swap_only.greeks["volatility"] == 0.0
    assert abs(option_only.greeks["spot:ACME"]) > 1.0
    # and the swap's curve exposure dwarfs the option's, so the rows are not interchangeable
    assert abs(swap_only.greeks["curve_parallel"]) > 100.0 * abs(
        option_only.greeks["curve_parallel"]
    )


def test_GAMMA_is_a_SECOND_difference_and_is_POSITIVE_for_the_long_option_book():
    """The report's one second-order row, and it must not be a first difference wearing the name."""
    report = book_risk(_request(_long(_option())))
    assert isinstance(report, BookRisk), report
    assert report.greeks["gamma:ACME"] > 0.0
    # a short position flips it, which a first-difference-by-mistake would not do this way
    short = book_risk(_request(_short(_option())))
    assert isinstance(short, BookRisk), short
    assert short.greeks["gamma:ACME"] == pytest.approx(
        -report.greeks["gamma:ACME"], rel=1e-9, abs=0.0
    )


def test_THETA_is_NEGATIVE_for_a_long_option_book_and_is_PER_DAY():
    report = book_risk(_request(_long(_option())))
    assert isinstance(report, BookRisk), report
    per_day = report.greeks["theta_per_day"]
    assert per_day < 0.0
    # per DAY, not per year: the annualised figure is 365x larger, which pins the convention
    assert abs(per_day) < 1.0
    assert abs(per_day * 365.0) > 1.0


def test_an_EMPTY_book_reports_ZERO_everywhere_and_not_a_failure():
    report = book_risk(_request())
    assert isinstance(report, BookRisk), report
    assert report.mark.pv.amount == 0.0
    assert set(report.greeks.values()) == {0.0}
    assert set(report.buckets.values()) == {0.0}


def test_one_UNPRICEABLE_trade_fails_the_WHOLE_report():
    """§3.4 one layer up: a risk report silently omitting a position is worse than no report."""
    request = PricingRequest(
        position=Position(currency=USD, trades=(_long(_option()),)), assignment={}, as_of=VAL
    )
    outcome = book_risk(request)
    assert isinstance(outcome, PricingFailure)
    assert "assigns no model" in outcome.reason, outcome.reason


def test_the_report_is_FROZEN_so_a_desk_cannot_edit_a_row_it_was_handed():
    report = book_risk(_mixed())
    assert isinstance(report, BookRisk), report
    from dataclasses import FrozenInstanceError

    with pytest.raises(FrozenInstanceError):
        setattr(report, "as_of", VAL + timedelta(days=1))
