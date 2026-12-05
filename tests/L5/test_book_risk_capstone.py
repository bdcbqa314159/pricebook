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
from pricebook.market.bump import CurveNotBumpable, bumped_zero_rates
from pricebook.risk.bumps import FactorNotApplicable, curve_bump, equity_spot_bump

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
#: **Starts ten days AFTER the valuation date, deliberately.** A schedule beginning *at* `VAL` makes
#: theta's backward leg cross a settlement boundary: rolling to `VAL − 1` pulls the first date into
#: the future and adds a whole coupon, so the central difference measures a **jump** rather than a
#: derivative (measured: −25,325 against a true −325 per day). That is T90's smooth-versus-discrete
#: separation arriving through the fixture, and it is the charter's own tenth-shape degeneracy — a
#: schedule that begins at the valuation date — seen from the theta side rather than the accrual side.
SWAP_SCHEDULE = CouponSchedule(
    tuple(VAL + timedelta(days=10 + 182 * i) for i in range(7)), DC
)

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
            # a row absent from a single-trade book contributes nothing to the whole — which is the
            # same statement as a zero row, and the reason the rows are per-product
            parts += single.greeks.get(label, 0.0)
        assert whole.greeks[label] == pytest.approx(parts, rel=1e-9, abs=1e-9), label


def test_a_SETTLED_trade_contributes_ZERO_to_EVERY_row():
    """Invariant 6 across the whole report, with the fixture IN THE MONEY (T88's lesson)."""
    # Settled THIRTY DAYS ago, not exactly at `VAL`, and the distinction is load-bearing for the
    # theta row: a one-day backward roll of a trade expiring *on* the valuation date makes it live
    # again, so its contribution to theta is a jump rather than zero. The guard itself is oracled at
    # the exact boundary elsewhere (T88, T90); this test is about every row being additive, which
    # needs the settled trade to be settled with room.
    settled = EuropeanEquityOption(
        asset=ACME, strike=0.5 * SPOT, expiry=VAL - timedelta(days=30),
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
    # ABSENT, not zero: the rows are read off the products the book holds, so a book with no equity
    # has no `spot:` row at all. A zero row would read as "measured, no exposure" where the truth is
    # "this factor is not in this book" — a different statement, and the one a desk would misread.
    assert "spot:ACME" not in swap_only.greeks, sorted(swap_only.greeks)
    assert "gamma:ACME" not in swap_only.greeks
    # vega IS a row (every book has one) and is zero, because a swap has no volatility to bump
    assert swap_only.greeks["volatility"] == 0.0
    assert abs(option_only.greeks["spot:ACME"]) > 1.0
    # and the swap's curve exposure dwarfs the option's, so the rows are not interchangeable
    assert abs(swap_only.greeks["curve_parallel"]) > 100.0 * abs(
        option_only.greeks["curve_parallel"]
    )


def test_the_GAMMA_row_reconciles_with_the_ANALYTIC_gamma_by_VALUE():
    """The survivor the sweep found: positivity and the short-flip are satisfied by **delta** too.

    A long call's delta is positive and a short's is its negative, so both of the properties I had
    asserted hold of the wrong quantity — the gamma row could have been filled with the delta, or
    mis-scaled by a factor of two, and passed. That is §4's standing lesson: requirement oracles do
    not replace a **pointwise** value check, and here the value is available exactly (R2.2's analytic
    gamma), so there was no excuse for only asserting properties.
    """
    from pricebook.risk.analytic_greeks import equity_option_delta, equity_option_gamma

    report = book_risk(_request(_long(_option())))
    assert isinstance(report, BookRisk), report
    model = EquityBlackModel(market=_market(), volatility=VOL)
    analytic = equity_option_gamma(_option(), model)
    assert not isinstance(analytic, PricingFailure), analytic
    assert report.greeks["gamma:ACME"] == pytest.approx(analytic, rel=1e-3, abs=0.0)

    # the premise that makes it a real discriminator: gamma and delta are nothing like each other
    delta = equity_option_delta(_option(), model)
    assert abs(analytic) < 0.05 * abs(delta), (analytic, delta)

    # and the properties still hold, now as companions rather than as the whole oracle
    assert report.greeks["gamma:ACME"] > 0.0
    short = book_risk(_request(_short(_option())))
    assert isinstance(short, BookRisk), short
    assert short.greeks["gamma:ACME"] == pytest.approx(
        -report.greeks["gamma:ACME"], rel=1e-9, abs=0.0
    )


def test_the_GAMMA_row_is_ADDITIVE_BY_VALUE_across_two_different_options():
    """A second killer for the gamma row, by value across a two-trade book.

    Independent of the single-option reconciliation: this sums two *different* analytic gammas and
    compares against the book's row, so a row filled with the delta fails (the deltas sum to
    something else entirely) **and** a row mis-scaled by two fails (the reference does not scale with
    it). Both single-killers the sweep flagged die here as well as there.
    """
    from pricebook.risk.analytic_greeks import equity_option_gamma

    trades = (_long(_option()), _short(_option(strike=115.0), units=3.0))
    report = book_risk(_request(*trades))
    assert isinstance(report, BookRisk), report

    model = EquityBlackModel(market=_market(), volatility=VOL)
    expected = (
        equity_option_gamma(_option(), model)
        - 3.0 * equity_option_gamma(_option(strike=115.0), model)
    )
    assert report.greeks["gamma:ACME"] == pytest.approx(expected, rel=2e-3, abs=0.0)

    # the premise: the two legs' gammas do NOT cancel, so the sum is a real discriminator
    assert abs(expected) > 1e-3, expected


def test_THETA_is_NEGATIVE_and_PER_DAY_reconciled_against_the_ANALYTIC_theta():
    """The convention pinned by a reconciliation rather than by a guess at the magnitude.

    `theta_per_day × 365` must be the analytic theta per year (R2.2b) — which fixes the unit without
    asserting a bound I would be inventing. An earlier draft guessed `|per_day| < 1`, which is simply
    false for a 1,000-notional option (it is ~11 per day); the analytic value is the right reference.
    """
    from pricebook.risk.analytic_greeks import equity_option_theta

    report = book_risk(_request(_long(_option())))
    assert isinstance(report, BookRisk), report
    per_day = report.greeks["theta_per_day"]
    assert per_day < 0.0

    analytic_per_year = equity_option_theta(
        _option(), EquityBlackModel(market=_market(), volatility=VOL)
    )
    assert not isinstance(analytic_per_year, PricingFailure), analytic_per_year
    assert per_day * 365.0 == pytest.approx(analytic_per_year, rel=1e-5, abs=0.0)


def test_a_NON_BUMPABLE_handle_is_a_RETURNED_failure_and_not_a_raise_R3_1():
    """The refusal contract `book_risk`'s own type signature promises (R3.1, ruled 0516).

    This test previously pinned the opposite — that the report *raises* — because it did, and T94
    recorded the real behaviour rather than the intended one. A function typed
    `-> BookRisk | PricingFailure` makes §3.4's failure-is-a-value promise and must keep it; R3
    reprices books through this path, so the boundary is settled before scenario work is built on it.

    **Which exception the L1 narrowing raises is load-bearing, and the spec's preferred mechanism
    would have been wrong.** Raising `FactorNotApplicable` — the catchable, typed condition — looks
    right, but `where_applicable` catches exactly that and returns the model *unchanged*, so a
    malformed market would contribute **zero** to the book's rho rather than refuse: the "number
    where a refusal belongs" defect that F-11.6 just fixed one function over. The two conditions are
    genuinely different and need different exceptions:

    * `FactorNotApplicable` — this *trade's model* has no such factor (a swap has no volatility), so
      its contribution is zero and the arithmetic says the right thing;
    * `CurveNotBumpable` — this *market* cannot be bumped at all, so no contribution is computable
      and the only honest answer is a refusal.

    So the narrowing raises `CurveNotBumpable`, a sibling of `FactorNotApplicable` under `TypeError`
    (which keeps every existing `pytest.raises(TypeError)` oracle green), `where_applicable` does
    **not** catch it, and L5 converts it to a returned failure at its boundary.
    """

    class _StubHandle:
        def __init__(self) -> None:
            self.time_measure = TimeMeasure(VAL, DC)

        def df(self, d: date) -> float:
            return 1.0

        def df_at(self, t: float) -> float:
            return 1.0

    market = MarketSnapshot(
        valuation_date=VAL,
        curves=CurveSet({CurveKey(CurveRole.DISCOUNT, USD): _StubHandle()}),
        equities={ACME: EquityUnderlying(spot=SPOT, repo_rate=REPO)},
    )
    request = PricingRequest(
        position=Position(currency=USD, trades=(_long(_option()),)),
        assignment={EuropeanEquityOption: EquityBlackModel(market=market, volatility=VOL)},
        as_of=VAL,
    )

    report = book_risk(request)
    assert isinstance(report, PricingFailure), f"book_risk raised or returned a report: {report}"
    # names WHICH condition refused, not merely that something did (§4's refusal-oracle clause)
    assert "cannot be bumped" in report.reason, report.reason
    assert "pillars" in report.reason, report.reason

    # and the bumping primitive still refuses LOUDLY at L1 — a raise is right there, since a
    # non-bumpable handle reaching a bump is a malformed market, not a missing factor
    with pytest.raises(CurveNotBumpable, match="pillars to shift in parallel"):
        bumped_zero_rates(market, 0.0001)
    # the premise that keeps the two conditions separate: it is NOT the factor-absent condition,
    # so `where_applicable` cannot swallow it into a confident zero
    assert not isinstance(CurveNotBumpable("x"), FactorNotApplicable)
    assert isinstance(CurveNotBumpable("x"), TypeError)


def test_an_EMPTY_book_reports_ZERO_everywhere_and_not_a_failure():
    report = book_risk(_request())
    assert isinstance(report, BookRisk), report
    assert report.mark.pv.amount == 0.0
    assert set(report.greeks.values()) == {0.0}
    # EMPTY, not zeroed: an empty book reaches no market, so there is no pillar set to report. A
    # dict of zeros would claim a measured profile over pillars nobody named.
    assert report.buckets == {}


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


def test_book_risk_CANNOT_see_a_malformed_model_at_a_bump_which_is_why_ONE_home_covers_both():
    """Why this file carries no narrow-`except` killer of its own, recorded rather than left puzzling.

    The obvious killer — a malformed model must still *raise* rather than be laundered into a failure
    value — cannot be written here: `book_risk` computes the **mark first**, and a model that fails
    `_rebuilt` also fails `price()`, so the mark returns a `PricingFailure` before any bump runs. The
    malformed model never reaches the conversion, so no input discriminates a narrow `except` from a
    wide one at this call site. The mutation sweep found exactly that: widening it survived.

    The remedy was structural rather than another fixture — the conversion is **single-homed** in
    `risk.bumps.refusal_as_value`, whose killer lives in `tests/L5/test_scenario.py` (where the bump
    runs *before* pricing, so a plain `TypeError` does reach it). One home, one killer, both sites.
    This test pins the premise that makes that argument true.
    """

    class _NotADataclass:
        def __init__(self, market: MarketSnapshot) -> None:
            self.market = market
            self.volatility = VOL

    request = PricingRequest(
        position=Position(currency=USD, trades=(_long(_option()),)),
        assignment={EuropeanEquityOption: _NotADataclass(_market())},
        as_of=VAL,
    )
    # the mark refuses FIRST — so the bump, and therefore the conversion, is never reached
    outcome = book_risk(request)
    assert isinstance(outcome, PricingFailure), outcome
    assert "cannot be bumped" not in outcome.reason, (
        "the refusal came from the bump conversion after all — then this file DOES need its own "
        "narrow-except killer, and the single-home argument above is wrong"
    )


def test_refusal_as_value_CONVERTS_one_condition_and_PROPAGATES_everything_else_R3_1():
    """The single home's second killer, taken at the home itself rather than through a caller.

    The first killer reaches `refusal_as_value` through `scenario_value` (`tests/L5/test_scenario.py`),
    which made it a single-killer oracle — and §9 flags those, because deleting that one test reopens
    the hole for *both* call sites at once now that the conversion is single-homed. This is the same
    contract asserted directly: a different file and a different entry point, so neither deletion
    silences it.

    The contract is a discrimination, not a behaviour: **exactly one** condition becomes a value, and
    every other exception goes straight through.
    """
    from pricebook.market.bump import CurveNotBumpable
    from pricebook.risk.bumps import refusal_as_value

    def cannot_bump() -> str:
        raise CurveNotBumpable("the curve at USD carries no zero-rate pillars to shift")

    converted = refusal_as_value("risked", cannot_bump)
    assert isinstance(converted, PricingFailure), converted
    assert "cannot be risked" in converted.reason

    # a MALFORMED MODEL is a programming error and must stay loud — the exact widening the sweep
    # found surviving, now pinned at the home
    def malformed() -> str:
        raise TypeError("X is not a frozen dataclass instance, so it cannot be rebuilt")

    with pytest.raises(TypeError, match="not a frozen dataclass"):
        refusal_as_value("risked", malformed)

    # and nothing unrelated is swallowed either, in either direction
    def unrelated() -> str:
        raise ValueError("a curve shift must be finite")

    with pytest.raises(ValueError):
        refusal_as_value("risked", unrelated)

    # the happy path returns the computed value untouched
    assert refusal_as_value("risked", lambda: "the report") == "the report"
