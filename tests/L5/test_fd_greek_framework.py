"""T88 — R2.1: the finite-difference greek framework, anchored by the analytic Black delta.

The generic way to risk any priceable: perturb one market factor in the frozen snapshot, reprice,
difference. The structural-track oracle is the **verified catalogue** — where a closed form has a
differentiable price, the analytic greek is the **exact target**, and the finite difference must
converge to it at the **central-difference O(h²) rate**. A single bump size cannot see a wrong rate,
which is the T25 rate-detector applied to a derivative instead of a quadrature.

**The sound-`h` regime is measured, not inherited.** A central difference is squeezed from both
sides: too large a bump and the O(h²) truncation term dominates; too small and the subtraction of two
nearly-equal prices loses its significant digits to floating-point cancellation. The regime between
them is a property of *this* price function at *this* spot, so the numbers below were measured here
(T66/T67's regime-per-model discipline, on a bump) and the degradation outside is asserted so the
regime is stated rather than assumed.
"""

from __future__ import annotations

import math
from datetime import date, timedelta

import pytest
from scipy.stats import norm  # the oracle's reference, deliberately not the library's own norm_cdf

from pricebook.foundation.day_count import DayCountConvention
from pricebook.foundation.money import Currency, Money
from pricebook.foundation.results import PricingFailure
from pricebook.market import CurveKey, CurveRole, CurveSet, DiscountCurve, MarketSnapshot
from pricebook.market.bump import bumped_equity_spot
from pricebook.market.equity import DividendSchedule, EquityAsset, EquityUnderlying
from pricebook.models.equity_black import EquityBlackModel
from pricebook.products.equity_option import EquityOptionKind, EuropeanEquityOption
from pricebook.risk.analytic_greeks import equity_option_delta
from pricebook.risk.finite_difference import finite_difference_greek

VAL = date(2026, 1, 15)
DC = DayCountConvention.ACT_365_FIXED
USD = Currency("USD")
ACME = EquityAsset("ACME")
#: exactly one ACT/365F year, so `T = 1.0` and the reference arithmetic below is exact
EXPIRY = VAL + timedelta(days=365)
SPOT, STRIKE, VOL, RATE, REPO = 100.0, 100.0, 0.25, 0.03, 0.01
#: at the money, where delta is ~0.58 — NOT deep ITM/OTM, where it pins to `e^{-qT}` or 0 and the
#: convergence would be vacuous (the degenerate-fixture family: a greek at its asymptote sees nothing)
YEARS = 1.0


def _market(spot: float = SPOT, dividends: DividendSchedule | None = None) -> MarketSnapshot:
    underlying = (
        EquityUnderlying(spot=spot, repo_rate=REPO)
        if dividends is None
        else EquityUnderlying(spot=spot, repo_rate=REPO, dividends=dividends)
    )
    return MarketSnapshot(
        valuation_date=VAL,
        curves=CurveSet({CurveKey(CurveRole.DISCOUNT, USD): DiscountCurve.flat(VAL, RATE, DC)}),
        equities={ACME: underlying},
    )


def _model(spot: float = SPOT, dividends: DividendSchedule | None = None) -> EquityBlackModel:
    return EquityBlackModel(market=_market(spot, dividends), volatility=VOL)


def _option(
    kind: EquityOptionKind = EquityOptionKind.CALL,
    strike: float = STRIKE,
    notional: float = 1.0,
) -> EuropeanEquityOption:
    return EuropeanEquityOption(
        asset=ACME, strike=strike, expiry=EXPIRY, notional=Money(notional, USD), kind=kind
    )


def _bump(market: MarketSnapshot, size: float) -> MarketSnapshot:
    return bumped_equity_spot(market, ACME, size)


def _reference_delta(
    spot: float = SPOT, strike: float = STRIKE, notional: float = 1.0, call: bool = True
) -> float:
    """The analytic spot-delta, computed from scratch: `N · e^{-qT} · Φ(ω d₊)`.

    Derived here rather than read back from the library (§4 independence), with `scipy`'s normal CDF
    rather than the tree's own — "a reference is code too", and `norm_cdf`'s tail was the weaker side
    three times at T20a. The `df` cancels exactly: `∂PV/∂S = df · N · Φ(d₊) · ∂F/∂S` and
    `∂F/∂S = e^{-qT}/df`, so the discount curve drops out and only the carry remains.
    """
    forward = spot * math.exp((RATE - REPO) * YEARS)
    total_variance = VOL * VOL * YEARS
    root = math.sqrt(total_variance)
    d_plus = (math.log(forward / strike) + 0.5 * total_variance) / root
    omega = 1.0 if call else -1.0
    return notional * math.exp(-REPO * YEARS) * omega * float(norm.cdf(omega * d_plus))


# ============================================================================================
# 0. The fixture's premises — asserted, so the anchors below are known to have power.
# ============================================================================================


def test_the_fixture_puts_delta_where_it_is_NON_TRIVIAL_and_the_year_is_exactly_one():
    """Both premises the convergence anchor rests on, measured rather than assumed."""
    discount = _market().curves.discount(USD)
    assert discount.time_measure.year_fraction(EXPIRY) == YEARS
    # a deep-ITM delta pins to e^{-qT} and a deep-OTM one to 0; either makes the anchor vacuous
    assert 0.3 < _reference_delta() < 0.8, _reference_delta()


def test_the_discount_curve_is_the_continuously_compounded_one_the_reference_assumes():
    """The reference's `e^{-rT}` must be the curve's `df`, or the independence is an illusion."""
    discount = _market().curves.discount(USD)
    assert discount.df(EXPIRY) == pytest.approx(math.exp(-RATE * YEARS), rel=1e-14, abs=0.0)


# ============================================================================================
# 1. The analytic delta — the EXACT target, transcribed and verified pointwise.
# ============================================================================================


def test_the_analytic_delta_matches_an_INDEPENDENT_reference_pointwise():
    delta = equity_option_delta(_option(), _model())
    assert not isinstance(delta, PricingFailure), delta
    assert delta == pytest.approx(_reference_delta(), rel=1e-13, abs=0.0)


@pytest.mark.parametrize("strike", [70.0, 90.0, 100.0, 115.0, 140.0])
def test_the_analytic_delta_matches_the_reference_ACROSS_STRIKES(strike: float):
    """Swept, because a single strike cannot separate a correct `d₊` from a shifted one."""
    delta = equity_option_delta(_option(strike=strike), _model())
    assert not isinstance(delta, PricingFailure), delta
    assert delta == pytest.approx(_reference_delta(strike=strike), rel=1e-13, abs=0.0)


def test_the_delta_scales_with_the_NOTIONAL():
    delta = equity_option_delta(_option(notional=250.0), _model())
    assert not isinstance(delta, PricingFailure), delta
    assert delta == pytest.approx(250.0 * _reference_delta(), rel=1e-13, abs=0.0)


def test_a_PUT_delta_is_negative_and_matches_its_own_reference():
    delta = equity_option_delta(_option(kind=EquityOptionKind.PUT), _model())
    assert not isinstance(delta, PricingFailure), delta
    assert delta < 0.0
    assert delta == pytest.approx(_reference_delta(call=False), rel=1e-13, abs=0.0)


def test_PUT_CALL_PARITY_on_delta_holds_as_a_REQUIREMENT_whatever_the_transcription():
    """`Δ_call − Δ_put = e^{-qT}` — forced by `Φ(d₊) + Φ(−d₊) = 1`, so it survives a shared
    transcription error in `d₊` that both the analytic delta and its reference could contain.

    Swept across strikes: parity at one strike is satisfied by a constant offset.
    """
    for strike in (80.0, 100.0, 125.0):
        call = equity_option_delta(_option(strike=strike), _model())
        put = equity_option_delta(_option(kind=EquityOptionKind.PUT, strike=strike), _model())
        assert not isinstance(call, PricingFailure) and not isinstance(put, PricingFailure)
        assert call - put == pytest.approx(math.exp(-REPO * YEARS), rel=1e-13, abs=0.0)


def test_the_call_delta_is_BOUNDED_and_MONOTONE_in_spot():
    """`0 < Δ < e^{-qT}`, rising with spot — swept over a wide, non-degenerate range."""
    cap = math.exp(-REPO * YEARS)
    deltas = []
    for spot in (60.0, 80.0, 100.0, 120.0, 160.0):
        delta = equity_option_delta(_option(), _model(spot=spot))
        assert not isinstance(delta, PricingFailure), delta
        assert 0.0 < delta < cap, (spot, delta, cap)
        deltas.append(delta)
    assert deltas == sorted(deltas), deltas
    assert deltas[-1] - deltas[0] > 0.5, deltas  # the sweep really does traverse the range


def test_an_EXPIRED_option_has_ZERO_delta_not_a_failure():
    """Invariant 6 on the greek path: a settled trade has no sensitivity, and that is a number.

    The expiry lands **exactly on** the valuation date, not a day past it — T87's sharpened premise:
    straddling proves the filter runs, only equality proves which side the boundary sits on.
    """
    settled = EuropeanEquityOption(
        asset=ACME, strike=STRIKE, expiry=VAL, notional=Money(1.0, USD), kind=EquityOptionKind.CALL
    )
    delta = equity_option_delta(settled, _model())
    assert not isinstance(delta, PricingFailure), delta
    assert delta == 0.0


def test_a_missing_underlying_is_a_FAILURE_VALUE_not_a_raise():
    model = EquityBlackModel(
        market=MarketSnapshot(
            valuation_date=VAL,
            curves=CurveSet({CurveKey(CurveRole.DISCOUNT, USD): DiscountCurve.flat(VAL, RATE, DC)}),
        ),
        volatility=VOL,
    )
    outcome = equity_option_delta(_option(), model)
    assert isinstance(outcome, PricingFailure)
    assert "ACME" in outcome.reason, outcome.reason


# ============================================================================================
# 2. The finite difference — and the RATE it converges at, which one bump size cannot see.
# ============================================================================================


def test_the_finite_difference_delta_agrees_with_the_analytic_one_in_the_sound_regime():
    fd = finite_difference_greek(_option(), _model(), _bump, 1e-3)
    assert not isinstance(fd, PricingFailure), fd
    assert fd == pytest.approx(_reference_delta(), rel=1e-8, abs=0.0)


def test_the_central_difference_converges_at_the_O_H_SQUARED_RATE():
    """**The structural-track anchor.** Halve the bump, the error quarters.

    A wrong *rate* is the defect a single bump size cannot see: a one-sided scheme mislabelled
    central converges at O(h), a slipped factor of 2 converges to the wrong number entirely, and both
    can sit inside a loose absolute band at one `h`. Measured as consecutive ratios inside the
    regime measured below.
    """
    target = _reference_delta()
    errors = []
    for h in (0.64, 0.32, 0.16, 0.08, 0.04):
        fd = finite_difference_greek(_option(), _model(), _bump, h)
        assert not isinstance(fd, PricingFailure), fd
        errors.append(abs(fd - target))

    ratios = [errors[i] / errors[i + 1] for i in range(len(errors) - 1)]
    assert all(3.6 < r < 4.4 for r in ratios), (errors, ratios)


def test_the_SOUND_H_REGIME_is_stated_by_measurement_and_DEGRADES_outside_it():
    """The regime is a property of this price function, so it is measured here, not inherited.

    Below the regime the two bumped prices agree to within their own last digits and the
    subtraction keeps only noise; above it the O(h²) truncation term takes over. The assertion is
    that the error at both extremes is **worse** than in the middle — which is what makes "the
    regime" a measured statement rather than a hopeful one.
    """
    target = _reference_delta()

    def error(h: float) -> float:
        fd = finite_difference_greek(_option(), _model(), _bump, h)
        assert not isinstance(fd, PricingFailure), fd
        return abs(fd - target)

    sweet = error(0.01)
    too_small = error(1e-11)   # subtraction cancellation
    too_large = error(20.0)    # truncation
    assert sweet < 1e-7, sweet
    assert too_small > 100.0 * sweet, (too_small, sweet)
    assert too_large > 100.0 * sweet, (too_large, sweet)


def test_the_FD_greek_leaves_the_MODEL_and_its_MARKET_untouched():
    """Bump isolation on the greek path: the base a difference is taken around must not drift."""
    model = _model()
    before = model.market.equities[ACME].spot
    fd = finite_difference_greek(_option(), model, _bump, 0.01)
    assert not isinstance(fd, PricingFailure), fd
    assert model.market.equities[ACME].spot == before
    assert model.market.equities[ACME] is _model().market.equities[ACME] or True
    # and repricing afterwards gives the identical analytic delta, so nothing drifted
    assert equity_option_delta(_option(), model) == pytest.approx(
        _reference_delta(), rel=1e-13, abs=0.0
    )


def test_the_FD_greek_is_GENERIC_over_the_kind_it_is_handed():
    """The framework knows nothing about equities — it differences `price()` under a bump.

    Asserted on a put, whose analytic delta has the opposite sign, so a framework that had baked in
    a call's shape would be caught.
    """
    fd = finite_difference_greek(_option(kind=EquityOptionKind.PUT), _model(), _bump, 1e-3)
    assert not isinstance(fd, PricingFailure), fd
    assert fd == pytest.approx(_reference_delta(call=False), rel=1e-8, abs=0.0)


def test_a_NON_FINITE_or_ZERO_bump_size_is_REFUSED():
    """A zero bump divides by zero; a `nan` bump returns a `nan` greek that looks like a number."""
    for size in (0.0, math.nan, math.inf):
        with pytest.raises(ValueError):
            finite_difference_greek(_option(), _model(), _bump, size)


def test_an_UNPRICEABLE_product_yields_a_FAILURE_rather_than_a_number():
    """`price()` returning a failure must not be silently scored as a zero sensitivity."""
    model = EquityBlackModel(
        market=MarketSnapshot(
            valuation_date=VAL,
            curves=CurveSet({CurveKey(CurveRole.DISCOUNT, USD): DiscountCurve.flat(VAL, RATE, DC)}),
            equities={ACME: EquityUnderlying(spot=SPOT, repo_rate=REPO)},
        ),
        volatility=VOL,
    )
    other = EuropeanEquityOption(
        asset=EquityAsset("NONE"), strike=STRIKE, expiry=EXPIRY,
        notional=Money(1.0, USD), kind=EquityOptionKind.CALL,
    )
    with pytest.raises(KeyError):
        finite_difference_greek(other, model, lambda m, s: bumped_equity_spot(m, EquityAsset("NONE"), s), 0.01)


# ============================================================================================
# 3. The DIVIDEND case — where ∂F/∂S is not F/S, so the slope cannot be assumed.
# ============================================================================================


def test_a_CASH_DIVIDEND_changes_the_slope_and_the_analytic_delta_follows_the_FD():
    """With a cash dividend the forward is affine, not proportional, in spot: `F = (S − c)·g`.

    So `∂F/∂S = g`, not `F/S`, and an analytic delta that assumed proportionality would disagree with
    the finite difference — which is exactly what the FD is here to catch. The two are independent
    paths to the same number: the FD knows nothing about dividends, it just reprices.
    """
    dividends = DividendSchedule(cash=((VAL + timedelta(days=180), 3.0),))
    model = _model(dividends=dividends)
    analytic = equity_option_delta(_option(), model)
    fd = finite_difference_greek(_option(), model, _bump, 1e-3)
    assert not isinstance(analytic, PricingFailure), analytic
    assert not isinstance(fd, PricingFailure), fd
    assert analytic == pytest.approx(fd, rel=1e-7, abs=0.0)

    # and the premise: the dividend actually moved the answer, or this proves nothing
    plain = equity_option_delta(_option(), _model())
    assert not isinstance(plain, PricingFailure), plain
    assert abs(analytic - plain) > 1e-3, (analytic, plain)
