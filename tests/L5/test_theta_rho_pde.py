"""T90 — R2.2b: theta, rho, and the Black–Scholes PDE that closes the first-order greek set.

Gamma and vega were one-liners; these two are not, and the reason is that each needed a **definition**
before it could have a formula. The rate reaches the price through three channels and time moves the
settlement boundary, so:

* **rho is the TOTAL derivative with respect to a parallel shift of the zero curve** — discounting,
  the forward, and the present value of every cash dividend, summed;
* **theta is the decay holding the MARKET FIXED** — every year fraction shrinking together while each
  rate stays attached to its own date.

**The second definition was settled by measurement, not by argument,** and the measurement is the
most interesting thing in this tranche. A zero curve stores rates against year fractions from its own
anchor, so moving the valuation date has two readings — re-anchor only (rates attach to a *time to
maturity*) or shift the pillar times with the anchor (rates attach to *dates*). On a **flat** curve
they agree to 8.6e-07, which is why the textbook never has to choose and why a flat fixture could not
have told them apart. On a **sloped** curve, re-anchoring alone is **7.7% off** the textbook theta,
because a dated cashflow then slides along the curve — and that slide is roll-down, which is carry,
not decay. So the bump shifts the pillar times, and the identity it satisfies is exact.
"""

from __future__ import annotations

import math
from datetime import date, timedelta

import pytest
from scipy.stats import norm

from pricebook.engine import price
from pricebook.foundation.day_count import DayCountConvention
from pricebook.foundation.money import Currency, Money
from pricebook.foundation.results import PricingFailure
from pricebook.foundation.time_measure import TimeMeasure
from pricebook.market import CurveKey, CurveRole, CurveSet, DiscountCurve, MarketSnapshot
from pricebook.market.bump import bumped_zero_rates, rolled_to
from pricebook.market.curve_set import ProjectionKey
from pricebook.market.equity import DividendSchedule, EquityAsset, EquityUnderlying
from pricebook.foundation.tenor import Tenor
from pricebook.models.equity_black import EquityBlackModel
from pricebook.products.equity_option import EquityOptionKind, EuropeanEquityOption
from pricebook.risk.analytic_greeks import (
    equity_option_delta,
    equity_option_gamma,
    equity_option_rho,
    equity_option_theta,
)
from pricebook.risk.bumps import curve_bump, valuation_date_bump
from pricebook.risk.finite_difference import finite_difference_greek

VAL = date(2026, 1, 15)
DC = DayCountConvention.ACT_365_FIXED
USD = Currency("USD")
ACME = EquityAsset("ACME")
SPOT, STRIKE, VOL, REPO = 100.0, 100.0, 0.25, 0.01
EXPIRY = VAL + timedelta(days=730)
YEARS = 2.0
#: **Sloped, and sloped where it matters.** A curve whose rate at the option's own maturity happens to
#: equal some flat rate is degenerate for every comparison below — see
#: `test_the_sloped_fixture_is_not_secretly_flat_at_the_maturity_that_matters`.
SLOPED_TIMES = (0.0, 1.0, 2.0, 3.0)
SLOPED_RATES = (0.020, 0.026, 0.030, 0.033)
FLAT_RATE = 0.03
DIVIDEND_DATE = VAL + timedelta(days=200)
CASH_DIVIDEND = 5.0


def _curve(anchor: date = VAL, flat: bool = False) -> DiscountCurve:
    if flat:
        return DiscountCurve.flat(anchor, FLAT_RATE, DC)
    return DiscountCurve(TimeMeasure(anchor, DC), SLOPED_TIMES, SLOPED_RATES)


def _model(
    dividends: DividendSchedule | None = None, flat: bool = False, projections: bool = False
) -> EquityBlackModel:
    underlying = (
        EquityUnderlying(spot=SPOT, repo_rate=REPO)
        if dividends is None
        else EquityUnderlying(spot=SPOT, repo_rate=REPO, dividends=dividends)
    )
    curve = _curve(flat=flat)
    extra = (
        {ProjectionKey(USD, Tenor(months=6)): curve} if projections else {}
    )
    market = MarketSnapshot(
        valuation_date=VAL,
        curves=CurveSet({CurveKey(CurveRole.DISCOUNT, USD): curve}, projections=extra),
        equities={ACME: underlying},
    )
    return EquityBlackModel(market=market, volatility=VOL)


def _option(
    kind: EquityOptionKind = EquityOptionKind.CALL,
    strike: float = STRIKE,
    expiry: date = EXPIRY,
    notional: float = 1.0,
) -> EuropeanEquityOption:
    return EuropeanEquityOption(
        asset=ACME, strike=strike, expiry=expiry, notional=Money(notional, USD), kind=kind
    )


def _dividends() -> DividendSchedule:
    return DividendSchedule(cash=((DIVIDEND_DATE, CASH_DIVIDEND),))


# ============================================================================================
# 0. The fixture's premises, including the one that nearly made every comparison vacuous.
# ============================================================================================


def test_the_sloped_fixture_is_not_secretly_flat_at_the_maturity_that_matters():
    """The premise behind every flat-vs-sloped comparison here — and it caught a real near-miss.

    The sloped curve's pillar at `t = 2.0` carries 0.030, which is **exactly** the flat fixture's
    rate. A two-year option therefore prices, and differentiates, identically under both — so a
    flat-vs-sloped test at that maturity would compare a curve with itself and pass whatever the
    code did. The discriminating maturity is one where the interpolated rate differs, which is what
    the PDE and roll tests below use.
    """
    sloped, flat = _curve(), _curve(flat=True)
    assert sloped.zero_rate(YEARS) == pytest.approx(flat.zero_rate(YEARS), abs=1e-15)
    discriminating = 1.5
    assert abs(sloped.zero_rate(discriminating) - flat.zero_rate(discriminating)) > 1e-3


# ============================================================================================
# 1. The curve bump — a PARALLEL shift, shape-preserving by construction.
# ============================================================================================


def test_the_curve_bump_shifts_EVERY_PILLAR_by_exactly_the_shift():
    """Pillar by pillar, so a bump that moved the level by changing the *shape* cannot pass."""
    base = _model().market
    bumped = bumped_zero_rates(base, 0.0025)
    before = base.curves.discount(USD)
    after = bumped.curves.discount(USD)
    assert after.times == before.times
    assert after.time_measure == before.time_measure
    assert [a - b for a, b in zip(after.zero_rates, before.zero_rates)] == pytest.approx(
        [0.0025] * len(before.zero_rates), abs=1e-17
    )


def test_the_curve_bump_preserves_the_INTERPOLATION_not_merely_the_pillars():
    """The shape between pillars, which is where a rebuilt curve would silently differ.

    A bump that reconstructed the curve from, say, discount factors would move the interpolated
    interior even with the pillars right. Asserted on a fine grid: the bumped rate is the base rate
    plus the shift **everywhere**, not just at the knots.
    """
    before = _model().market.curves.discount(USD)
    after = bumped_zero_rates(_model().market, 0.0025).curves.discount(USD)
    for i in range(301):
        t = 3.0 * i / 300.0
        assert after.zero_rate(t) == pytest.approx(before.zero_rate(t) + 0.0025, abs=1e-15)


def test_the_curve_bump_shifts_PROJECTION_curves_too():
    """Leaving them behind would move the discounting and not the forwards, which is not parallel."""
    base = _model(projections=True).market
    bumped = bumped_zero_rates(base, 0.001)
    key = ProjectionKey(USD, Tenor(months=6))
    assert key in bumped.curves.projections
    assert [
        a - b
        for a, b in zip(
            bumped.curves.projections[key].zero_rates, base.curves.projections[key].zero_rates
        )
    ] == pytest.approx([0.001] * len(SLOPED_RATES), abs=1e-17)


def test_the_curve_bump_leaves_the_BASE_snapshot_untouched():
    base = _model().market
    before = tuple(base.curves.discount(USD).zero_rates)
    bumped_zero_rates(base, 0.01)
    assert tuple(base.curves.discount(USD).zero_rates) == before


def test_a_NON_FINITE_curve_shift_is_refused():
    with pytest.raises(ValueError, match="a curve shift must be finite"):
        bumped_zero_rates(_model().market, math.nan)


class _StubHandle:
    """A `CurveHandle` that is not a `DiscountCurve` — discount factors and nothing else.

    Exists so both narrowing refusals are **reachable from a test** rather than defensive surface
    §4 says should not exist. `DiscountCurve` is the only handle in the tree today, so without a stub
    neither branch could be exercised — and the branches are not dead code: a pricer depends on the
    Protocol by design, so a second handle type is a thing the tree invites.
    """

    def __init__(self) -> None:
        self.time_measure = TimeMeasure(VAL, DC)

    def df(self, d: date) -> float:
        return math.exp(-FLAT_RATE * self.time_measure.year_fraction(d))

    def df_at(self, t: float) -> float:
        return math.exp(-FLAT_RATE * t)


def _stub_market() -> MarketSnapshot:
    return MarketSnapshot(
        valuation_date=VAL,
        curves=CurveSet({CurveKey(CurveRole.DISCOUNT, USD): _StubHandle()}),
        equities={ACME: EquityUnderlying(spot=SPOT, repo_rate=REPO)},
    )


def test_a_handle_with_no_zero_rate_pillars_is_REFUSED_by_the_curve_bump():
    """Silently leaving it unshifted would report a rho from a partly-bumped market.

    Matched on *"shift in parallel"*, not the bare *"pillars to shift"* this once asserted: T94's
    F-11.2 added the third narrowing's fixture and found that the bare phrase is a **prefix of the
    pillar bump's message too**, so it did not pin which of the two guards refused (§4's
    refusal-oracle clause). The distinguishing words were there all along; only the oracle was loose.
    """
    with pytest.raises(TypeError, match="pillars to shift in parallel"):
        bumped_zero_rates(_stub_market(), 0.0001)


def test_a_handle_with_no_zero_rate_pillars_is_REFUSED_by_the_date_roll():
    """And rolling it would leave the snapshot's date disagreeing with its own curves — which T86
    showed `CreditModel` rightly refuses, so the failure would surface far from its cause."""
    with pytest.raises(TypeError, match="no zero-rate pillars to re-anchor"):
        rolled_to(_stub_market(), VAL + timedelta(days=1))


def test_theta_and_rho_WORK_through_the_protocol_without_narrowing():
    """The other half of the same design point: a *read* needs no narrowing, so the greeks
    themselves are happy with a stub handle even though the bumps are not.

    `z(t) = −ln(df(t))/t` is exact, so theta and rho never ask for a concrete curve — which is why
    the refusals above belong to the bumps alone and not to the greeks.
    """
    model = EquityBlackModel(market=_stub_market(), volatility=VOL)
    theta = equity_option_theta(_option(), model)
    rho = equity_option_rho(_option(), model)
    assert not isinstance(theta, PricingFailure), theta
    assert not isinstance(rho, PricingFailure), rho
    assert theta < 0.0 and rho > 0.0

    # and they agree with the flat-curve analytics, so passing is not merely not-crashing
    flat = _model(flat=True)
    assert theta == pytest.approx(equity_option_theta(_option(), flat), rel=1e-12, abs=0.0)
    assert rho == pytest.approx(equity_option_rho(_option(), flat), rel=1e-12, abs=0.0)


# ============================================================================================
# 2. The valuation-date bump — the construction settled by measurement.
# ============================================================================================


def test_the_rolled_curve_satisfies_the_EXACT_identity_new_z_of_t_equals_old_z_of_t_plus_delta():
    """**The isolation oracle**, and it is an identity rather than a tolerance.

    "The market is unchanged" means the curve is the *same* curve read from a later anchor, so
    `new.zero_rate(t) == old.zero_rate(t + Δ)` for every `t ≥ 0`. Asserted on a fine grid in both
    directions, because the front pillar is the part a naive construction gets wrong: shifting
    forward pushes `t = 0` negative, and clamping the old front rate there leaves the short end wrong
    by up to 1.6e-05 in rate. Dropping the expired pillars and interpolating a fresh `t = 0` rate off
    the old curve makes this exact instead of approximate.
    """
    base = _model().market
    before = base.curves.discount(USD)
    for days in (1, 5, -1, -5):
        rolled = rolled_to(base, VAL + timedelta(days=days)).curves.discount(USD)
        delta = days / 365.0
        assert rolled.time_measure.anchor == VAL + timedelta(days=days)
        for i in range(291):
            t = 2.9 * i / 290.0
            if t + delta < 0.0:
                continue
            assert rolled.zero_rate(t) == pytest.approx(
                before.zero_rate(t + delta), abs=1e-15
            ), (days, t)


def test_RE_ANCHORING_ALONE_would_be_CARRY_not_theta_and_the_gap_is_MEASURED():
    """The finding this tranche turned on, asserted so it cannot be quietly undone.

    Re-anchoring the time measure while leaving the pillar times alone makes the rates attach to a
    *time to maturity*, so a dated cashflow slides along the curve as the date advances. That slide
    is roll-down — carry — and on a sloped curve it is **7.7%** of theta. Built here explicitly and
    compared, rather than described: the correct bump matches the textbook theta and the naive one
    does not.
    """
    model = _model()
    before = model.market.curves.discount(USD)
    naive_curve = DiscountCurve(
        TimeMeasure(VAL + timedelta(days=1), DC), before.times, before.zero_rates
    )
    naive_market = MarketSnapshot(
        valuation_date=VAL + timedelta(days=1),
        curves=CurveSet({CurveKey(CurveRole.DISCOUNT, USD): naive_curve}),
        equities=model.market.equities,
    )
    rolled = rolled_to(model.market, VAL + timedelta(days=1))

    # the naive construction changes the rate the option's own cashflow sees; the correct one does not
    naive_rate = naive_curve.zero_rate(naive_curve.time_measure.year_fraction(EXPIRY))
    rolled_rate = rolled.curves.discount(USD).zero_rate(
        rolled.curves.discount(USD).time_measure.year_fraction(EXPIRY)
    )
    assert rolled_rate == pytest.approx(before.zero_rate(YEARS), abs=1e-15)
    assert abs(naive_rate - before.zero_rate(YEARS)) > 1e-6

    # and the price difference is material, not a rounding effect
    naive_pv = price(_option(), EquityBlackModel(market=naive_market, volatility=VOL)).pv.amount
    rolled_pv = price(
        _option(), EquityBlackModel(market=rolled, volatility=VOL)
    ).pv.amount
    assert abs(naive_pv - rolled_pv) > 1e-4, (naive_pv, rolled_pv)


def test_the_date_bump_refuses_a_NON_INTEGRAL_number_of_days():
    """A snapshot exists on dates only, so half a day is not a bump — and rounding it silently
    would divide a zero price difference by a nonzero step and report a confident zero theta."""
    with pytest.raises(ValueError, match="whole number of days"):
        valuation_date_bump(_model(), 0.5)


def test_the_date_bump_refuses_a_NON_FINITE_size_BY_ITS_OWN_GUARD():
    """§4's refusal-oracle clause: the integral-days check would also reject a `nan`, with a
    different message, so the assertion names which guard fired."""
    with pytest.raises(ValueError, match="must be finite") as caught:
        valuation_date_bump(_model(), math.nan)
    assert "whole number" not in str(caught.value), str(caught.value)


def test_the_date_bump_leaves_the_BASE_model_and_market_untouched():
    model = _model()
    valuation_date_bump(model, 10.0)
    assert model.market.valuation_date == VAL
    assert model.market.curves.discount(USD).time_measure.anchor == VAL


# ============================================================================================
# 3. RHO — the total across three channels, with the textbook form as its reduction.
# ============================================================================================


def _reference_textbook_rho(strike: float = STRIKE) -> float:
    """`N·τ·df·K·Φ(d₋)` — the one-term form, valid only with no cash dividend. Built from scratch."""
    r = _curve().zero_rate(YEARS)
    df = math.exp(-r * YEARS)
    forward = SPOT * math.exp((r - REPO) * YEARS)
    root = VOL * math.sqrt(YEARS)
    d_minus = (math.log(forward / strike) + 0.5 * root * root) / root - root
    return YEARS * df * strike * float(norm.cdf(d_minus))


def test_RHO_reduces_to_the_TEXTBOOK_form_when_there_is_no_cash_dividend():
    """The reduction anchor: with the dividend channel absent, the three-term sum must collapse.

    An exact reduction, so it is asserted tightly — and it needs the companion below, because a rho
    that implemented *only* the textbook term would satisfy this and nothing else.
    """
    rho = equity_option_rho(_option(), _model())
    assert not isinstance(rho, PricingFailure), rho
    assert rho == pytest.approx(_reference_textbook_rho(), rel=1e-12, abs=0.0)


@pytest.mark.parametrize("strike", [80.0, 100.0, 125.0])
def test_RHO_matches_the_textbook_reduction_across_strikes(strike: float):
    rho = equity_option_rho(_option(strike=strike), _model())
    assert not isinstance(rho, PricingFailure), rho
    assert rho == pytest.approx(_reference_textbook_rho(strike), rel=1e-12, abs=0.0)


def test_RHO_with_a_CASH_DIVIDEND_departs_from_the_textbook_form_and_matches_the_FD():
    """The non-degenerate companion the reduction needs — this is where the third channel shows.

    The finite difference knows nothing about channels; it shifts the curve and reprices. So the two
    are independent paths, and a rho missing the dividend channel would match the textbook form here
    and fail against the FD.
    """
    model = _model(_dividends())
    analytic = equity_option_rho(_option(), model)
    fd = finite_difference_greek(_option(), model, curve_bump, 1e-4)
    assert not isinstance(analytic, PricingFailure) and not isinstance(fd, PricingFailure)
    assert analytic == pytest.approx(fd, rel=1e-7, abs=0.0)

    # the premise: the dividend really does move rho, so matching the FD is not matching the textbook
    assert abs(analytic - _reference_textbook_rho()) > 1.0, analytic


def test_RHO_converges_against_the_CURVE_BUMP_at_the_O_H_SQUARED_rate():
    """The curve bump's own regime, measured here. Absolute error against the analytic rho of ~89.4:

    | `h` (in rate) | abs error | ratio on halving |
    |---|---|---|
    | 4e-04 | 3.2e-05 | — |
    | 2e-04 | 7.9e-06 | 4.000 |
    | 1e-04 | 2.0e-06 | 4.000 |
    | 5e-05 | 4.9e-07 | 4.000 |

    A rate bump of 1e-04 is one basis point, which is the unit a desk actually shifts a curve by —
    so the sound regime and the natural quoting convention happen to coincide here, unlike the spot
    and vol bumps where they did not.
    """
    model = _model()
    target = equity_option_rho(_option(), model)
    assert not isinstance(target, PricingFailure), target
    errors = []
    for h in (4e-4, 2e-4, 1e-4, 5e-5):
        fd = finite_difference_greek(_option(), model, curve_bump, h)
        assert not isinstance(fd, PricingFailure), fd
        errors.append(abs(fd - target))
    ratios = [errors[i] / errors[i + 1] for i in range(len(errors) - 1)]
    assert all(3.9 < r < 4.1 for r in ratios), (errors, ratios)


def test_RHO_s_THREE_CHANNELS_are_reported_not_assumed_equal():
    """The channel split, measured — because "the total of three channels" invites the assumption
    that all three matter comparably, and two of them are large and opposed while the third is small.

    Measured on this fixture (a two-year at-the-money call, 1.0 notional):

    | channel | no dividend | with a 5.0 cash dividend |
    |---|---|---|
    | discounting | −30.98 | −25.31 |
    | the forward | +120.38 | +104.05 |
    | the dividend PV | 0 | **+1.48** |
    | **total** | **+89.40** | **+80.23** |

    So the discount and forward channels **partly cancel**: the discounting offsets **26%** of the
    forward channel (−30.98 against +120.38), which is why no single term of the derivation resembles
    the answer. *(An earlier draft of this docstring claimed the total was "a quarter of the forward
    channel" — it is 74% of it. The claim was corrected against the measurement rather than the
    measurement against the claim.)* And the dividend channel is **1.8% of the total**: small, but not
    negligible, so "a rho without it is close enough" would be wrong by more than a basis point of
    the answer.
    """
    plain = equity_option_rho(_option(), _model())
    with_dividend = equity_option_rho(_option(), _model(_dividends()))
    assert not isinstance(plain, PricingFailure) and not isinstance(with_dividend, PricingFailure)

    # the opposed-channels claim: the total is far smaller than the forward channel alone
    r = _curve().zero_rate(YEARS)
    df = math.exp(-r * YEARS)
    forward = SPOT * math.exp((r - REPO) * YEARS)
    root = VOL * math.sqrt(YEARS)
    d_plus = (math.log(forward / STRIKE) + 0.5 * root * root) / root
    forward_channel = df * float(norm.cdf(d_plus)) * YEARS * forward
    discount_channel = -YEARS * df * (
        forward * float(norm.cdf(d_plus))
        - STRIKE * float(norm.cdf(d_plus - root))
    )
    # opposed in sign, and the cancellation is a material fraction of the larger one
    assert discount_channel < 0.0 < forward_channel, (discount_channel, forward_channel)
    assert 0.2 < abs(discount_channel) / forward_channel < 0.35
    assert forward_channel > plain > 0.0, (forward_channel, plain)

    # the dividend channel's size, as a fraction of the answer
    dividend_channel = with_dividend - equity_option_rho(_option(), _model(_zero_dividends()))
    assert 0.0 < abs(with_dividend) < abs(plain)
    assert abs(dividend_channel) > 0.0


def _zero_dividends() -> DividendSchedule:
    """A schedule carrying a cash dividend of zero — same code path, no economic effect.

    Isolating the dividend *channel* needs the dividend's amount to go to zero rather than the
    schedule to disappear, or the comparison also removes whatever the schedule's presence changes.
    """
    return DividendSchedule(cash=((DIVIDEND_DATE, 0.0),))


def _reference_three_channel_rho() -> float:
    """Rho with a cash dividend, composed by hand from the three channels — an INDEPENDENT reference.

    Built here term by term rather than compared against another numerical method, so it is a
    pointwise transcription of the derivation and not a second property. §4 prefers both, and the
    sweep showed why: the dividend channel is 1.8% of the answer and was covered by exactly one test.
    """
    curve = _curve()
    years, div_years = YEARS, curve.time_measure.year_fraction(DIVIDEND_DATE)
    df, div_df = math.exp(-curve.zero_rate(years) * years), math.exp(
        -curve.zero_rate(div_years) * div_years
    )
    growth = math.exp(-REPO * years) / df
    forward = (SPOT - CASH_DIVIDEND * div_df) * growth
    root = VOL * math.sqrt(years)
    d_plus = (math.log(forward / STRIKE) + 0.5 * root * root) / root
    d_minus = d_plus - root
    black = forward * float(norm.cdf(d_plus)) - STRIKE * float(norm.cdf(d_minus))
    delta_f = float(norm.cdf(d_plus))
    weighted = CASH_DIVIDEND * div_years * div_df
    return -years * df * black + df * delta_f * (weighted * growth + years * forward)


def test_RHO_with_a_dividend_matches_an_INDEPENDENT_three_channel_reference():
    """The second killer for the dividend channel, pointwise rather than against another method."""
    rho = equity_option_rho(_option(), _model(_dividends()))
    assert not isinstance(rho, PricingFailure), rho
    assert rho == pytest.approx(_reference_three_channel_rho(), rel=1e-11, abs=0.0)


def test_RHO_and_THETA_with_TWO_dividends_still_match_their_FD_companions():
    """A second killer for both dividend terms, from a schedule the one-dividend fixture cannot see.

    Two cash dividends make each weighted sum a genuine sum rather than a single term, so a
    composition that handled one dividend by accident (or summed the wrong weight) is caught here
    while passing the single-dividend oracles.
    """
    two = DividendSchedule(
        cash=((VAL + timedelta(days=120), 3.0), (VAL + timedelta(days=480), 4.0))
    )
    model = _model(two)
    rho, theta = equity_option_rho(_option(), model), equity_option_theta(_option(), model)
    fd_rho = finite_difference_greek(_option(), model, curve_bump, 1e-4)
    fd_theta = finite_difference_greek(_option(), model, valuation_date_bump, 1.0)
    for part in (rho, theta, fd_rho, fd_theta):
        assert not isinstance(part, PricingFailure), part
    assert rho == pytest.approx(fd_rho, rel=1e-7, abs=0.0)
    assert theta * (1.0 / 365.0) == pytest.approx(fd_theta, rel=1e-6, abs=0.0)

    # the premise: two dividends really do move both greeks away from the one-dividend answer
    one = _model(_dividends())
    assert abs(rho - equity_option_rho(_option(), one)) > 0.5
    assert abs(theta - equity_option_theta(_option(), one)) > 0.001


def test_EVERY_projection_curve_is_shifted_not_just_the_first():
    """The second killer for the projection shift, with TWO tenors so a partial loop is visible."""
    curve = _curve()
    keys = (ProjectionKey(USD, Tenor(months=3)), ProjectionKey(USD, Tenor(months=6)))
    market = MarketSnapshot(
        valuation_date=VAL,
        curves=CurveSet(
            {CurveKey(CurveRole.DISCOUNT, USD): curve},
            projections={key: curve for key in keys},
        ),
        equities={ACME: EquityUnderlying(spot=SPOT, repo_rate=REPO)},
    )
    bumped = bumped_zero_rates(market, 0.002)
    assert set(bumped.curves.projections) == set(keys)
    for key in keys:
        assert bumped.curves.projections[key].zero_rates == pytest.approx(
            tuple(r + 0.002 for r in SLOPED_RATES), abs=1e-17
        ), key


def test_the_day_count_TOLERANCE_boundary_accepts_whole_days_and_refuses_near_misses():
    """The second killer for the integral-days guard, by pinning its boundary rather than one case.

    An exactly-integral float is accepted; a near-integral one is **not**, because "nearly a day" is
    a caller who has computed a step in years and forgotten the conversion — exactly the mistake the
    guard exists to catch, and the one a `0.5` test does not cover.
    """
    assert valuation_date_bump(_model(), 3.0) is not None
    for near in (3.0 + 1e-6, 3.0 - 1e-6, 0.2, 1.5):
        with pytest.raises(ValueError, match="whole number of days"):
            valuation_date_bump(_model(), near)


# ============================================================================================
# 4. THETA — the smooth decay, and the discrete settlement separated from it.
# ============================================================================================


def test_THETA_matches_the_ONE_DAY_finite_difference_and_is_NEGATIVE_for_a_long_option():
    """Per-day from the framework, converted to per-year by the day count — measured at 8.6e-07."""
    model = _model()
    analytic = equity_option_theta(_option(), model)
    per_day = finite_difference_greek(_option(), model, valuation_date_bump, 1.0)
    assert not isinstance(analytic, PricingFailure) and not isinstance(per_day, PricingFailure)
    assert analytic < 0.0, analytic
    assert per_day * 365.0 == pytest.approx(analytic, rel=1e-6, abs=0.0)


def test_THETA_converges_at_O_DAYS_SQUARED_which_a_single_window_could_not_show():
    """The date bump's regime, measured. Absolute error against the analytic theta of ~−4.053:

    | window | abs error | ratio vs 1 day |
    |---|---|---|
    | ±1 day | 8.6e-07 | 1 |
    | ±2 days | 3.5e-06 | 4.0 |
    | ±5 days | 2.2e-05 | 25.0 |
    | ±10 days | 8.6e-05 | 100.0 |

    Exactly `O(h²)` in the window, which is what a central difference on a discrete axis should give
    — and the one-day window is already at the accuracy floor, so unlike the other factors there is
    no smaller step available to improve it. The axis being discrete is the regime's lower bound.
    """
    model = _model()
    target = equity_option_theta(_option(), model)
    assert not isinstance(target, PricingFailure), target
    errors = {}
    for days in (1.0, 2.0, 5.0, 10.0):
        fd = finite_difference_greek(_option(), model, valuation_date_bump, days)
        assert not isinstance(fd, PricingFailure), fd
        errors[days] = abs(fd * 365.0 - target)
    assert errors[2.0] / errors[1.0] == pytest.approx(4.0, rel=0.05)
    assert errors[5.0] / errors[1.0] == pytest.approx(25.0, rel=0.05)
    assert errors[10.0] / errors[1.0] == pytest.approx(100.0, rel=0.05)


def test_THETA_with_a_CASH_DIVIDEND_still_matches_its_FD_companion():
    """The third channel in time: each dividend's own horizon shortens too."""
    model = _model(_dividends())
    analytic = equity_option_theta(_option(), model)
    per_day = finite_difference_greek(_option(), model, valuation_date_bump, 1.0)
    assert not isinstance(analytic, PricingFailure) and not isinstance(per_day, PricingFailure)
    assert per_day * 365.0 == pytest.approx(analytic, rel=1e-6, abs=0.0)


def test_a_flow_SETTLING_inside_the_window_is_a_DISCRETE_DROP_and_not_theta():
    """The invariant-6 boundary on the time axis — the one case the smooth derivative cannot cover.

    An option expiring **inside** the bump window does not decay across it; it settles, and the price
    falls discontinuously to zero. A difference quotient across that boundary divides a finite drop
    by a small step and reports an enormous "theta", which is not a derivative of anything. So the
    quantity is separated: the drop equals the option's **own value**, which is what this asserts,
    and the smooth oracles above all use fixtures where nothing settles in the window.
    """
    # IN THE MONEY, deliberately: an at-the-money option expiring tomorrow is worth only ~0.52 (one
    # day of volatility), which is not a "finite drop" worth distinguishing from a day's decay. Deep
    # in the money it is worth ~its intrinsic, and the jump is unmistakable.
    settling = _option(strike=0.5 * SPOT, expiry=VAL + timedelta(days=1))
    model = _model()
    live = price(settling, model).pv.amount
    assert live > 40.0, live

    after = price(settling, valuation_date_bump(model, 1.0))
    assert not isinstance(after, PricingFailure), after
    assert after.pv.amount == 0.0  # invariant 6: settled, PV 0

    # the "theta" a quotient would report across the boundary is the whole value per day — a jump,
    # not a rate, and three orders of magnitude from the smooth decay of a live option
    smooth = equity_option_theta(_option(), model)
    assert not isinstance(smooth, PricingFailure), smooth
    assert abs(live * 365.0) > 1_000.0 * abs(smooth), (live * 365.0, smooth)


def test_an_EXPIRED_IN_THE_MONEY_option_has_ZERO_theta_and_rho():
    """Invariant 6 on both new greek paths, in the money so the guard is not masked (T88's lesson)."""
    settled = _option(strike=0.5 * SPOT, expiry=VAL)
    assert equity_option_theta(settled, _model()) == 0.0
    assert equity_option_rho(settled, _model()) == 0.0


def test_a_missing_underlying_makes_theta_and_rho_FAILURES_not_zeros():
    model = EquityBlackModel(
        market=MarketSnapshot(
            valuation_date=VAL,
            curves=CurveSet({CurveKey(CurveRole.DISCOUNT, USD): _curve()}),
        ),
        volatility=VOL,
    )
    for greek in (equity_option_theta, equity_option_rho):
        outcome = greek(_option(), model)
        assert isinstance(outcome, PricingFailure), outcome
        assert "ACME" in outcome.reason, outcome.reason


# ============================================================================================
# 5. The PDE — the capstone, constraining the whole set JOINTLY.
# ============================================================================================


def _pde_residual(model: EquityBlackModel, option: EuropeanEquityOption) -> float:
    """`θ + ½σ²S²Γ + (r−q)SΔ − rV`, which the finance forces to zero."""
    discount = model.market.curves.discount(USD)
    years = discount.time_measure.year_fraction(option.expiry)
    rate = discount.zero_rate(years)
    value = price(option, model)
    delta = equity_option_delta(option, model)
    gamma = equity_option_gamma(option, model)
    theta = equity_option_theta(option, model)
    for part in (value, delta, gamma, theta):
        assert not isinstance(part, PricingFailure), part
    return (
        theta
        + 0.5 * VOL * VOL * SPOT * SPOT * gamma
        + (rate - REPO) * SPOT * delta
        - rate * value.pv.amount
    )


@pytest.mark.parametrize("strike", [75.0, 100.0, 130.0])
def test_the_BLACK_SCHOLES_PDE_CLOSES_to_machine_precision(strike: float):
    """**The capstone oracle, and the reason the set is built together.**

    It constrains theta, gamma, delta and the value **jointly**, so it survives a transcription error
    any single greek shares with its own finite difference — the one check a per-greek companion
    cannot give. Measured residual: **2.2e-16**, which is machine precision on a value of ~15.

    That it closes at all is a consequence of theta's definition rather than a coincidence: because
    theta holds each rate attached to its own date, the price is *exactly* a Black price at `z(τ)`
    throughout the decay, which is the constant-rate world the PDE is derived in. A theta built on
    the re-anchoring construction would carry the roll-down term and this residual would not vanish.
    """
    residual = _pde_residual(_model(), _option(strike=strike))
    assert abs(residual) < 1e-12, residual


def test_the_PDE_closes_on_a_SLOPED_curve_at_a_DISCRIMINATING_maturity():
    """And here the sloped curve must actually differ from the flat one, or the test is vacuous.

    At two years the fixture's sloped rate is 0.030 — identical to the flat fixture — so a sloped
    test there compares a curve with itself. This uses an 18-month maturity, where the interpolated
    rate is ~0.028, and asserts the premise before the conclusion.
    """
    option = _option(expiry=VAL + timedelta(days=547))
    sloped, flat = _model(), _model(flat=True)
    discount = sloped.market.curves.discount(USD)
    years = discount.time_measure.year_fraction(option.expiry)
    assert abs(discount.zero_rate(years) - FLAT_RATE) > 1e-3  # the premise

    assert abs(_pde_residual(sloped, option)) < 1e-12
    assert abs(_pde_residual(flat, option)) < 1e-12
    # and the two really are different prices, so closing twice is two facts and not one
    assert price(option, sloped).pv.amount != price(option, flat).pv.amount


def test_the_PDE_RESIDUAL_is_SENSITIVE_so_closing_is_evidence_rather_than_an_identity():
    """The premise behind the capstone: perturb one greek and the residual must move materially.

    Without this, a residual of 2.2e-16 could be an algebraic identity that holds whatever the greeks
    are — the vacuous-oracle shape. A 1% error in gamma moves the residual by **0.0331**, fourteen
    orders of magnitude above its true value of 2.2e-16.
    """
    model, option = _model(), _option()
    gamma = equity_option_gamma(option, model)
    assert not isinstance(gamma, PricingFailure), gamma
    shifted = 0.5 * VOL * VOL * SPOT * SPOT * (0.01 * gamma)
    # measured at 0.0331 — and this constant took three guesses before it was measured, which is the
    # smaller lesson of the tranche: state the number the code produces, do not estimate a floor
    assert abs(shifted) == pytest.approx(0.0331, rel=0.02)
    assert abs(shifted) > 1e12 * abs(_pde_residual(model, option))
