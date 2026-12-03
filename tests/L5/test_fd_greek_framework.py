"""T88 — R2.1: the finite-difference greek framework, anchored by the analytic Black delta.

The generic way to risk any priceable: perturb one market factor in the frozen snapshot, reprice,
difference. The structural-track oracle is the **verified catalogue** — where a closed form has a
differentiable price, the analytic greek is the **exact target**, and the finite difference must
converge to it at the **central-difference O(h²) rate**. A single bump size cannot see a wrong rate,
which is the T25 rate-detector applied to a derivative instead of a quadrature.

**The sound-`h` regime is MEASURED, not inherited**, and here is the measurement. A central
difference is squeezed from both sides: too large a bump and the `O(h²)` truncation term dominates,
too small and subtracting two nearly-equal prices keeps only the cancellation noise. The regime
between them belongs to *this* price function at *this* spot, so inheriting a bump size from another
model is what T66/T67 forbid. Measured on this fixture (absolute error against the analytic delta of
`0.5754307621821474`):

| `h` | abs error | consecutive ratio on halving |
|---|---|---|
| 0.64 | 1.92e-05 | — |
| 0.32 | 4.81e-06 | 4.000 |
| 0.16 | 1.20e-06 | 4.000 |
| 0.08 | 3.00e-07 | 4.000 |
| 0.04 | 7.51e-08 | 4.000 |
| 0.02 | 1.88e-08 | 4.000 |
| 0.01 | 4.69e-09 | 4.000 |
| 0.005 | 1.17e-09 | 3.997 |
| 0.0025 | 2.96e-10 | 3.966 ← the rate starts to go |
| ~3e-04 | ~1.3e-11 | the error FLOOR, ~2e-11 relative |
| 1e-04 and below | rises again | cancellation noise dominates |

So the sound regime is **`h` ≈ 5e-3 to 1**, where the ratio is 4.000 to three decimals; the optimum
sits near `3e-4` at an error of ~1e-11, and below `1e-4` the difference is measuring floating-point
noise rather than a derivative. The rate is asserted inside that regime and the degradation at both
ends is asserted too, so the boundary is **stated** rather than hoped for.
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
from pricebook.risk.bumps import curve_bump, equity_spot_bump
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


#: The spot perturbation, as a **model** bump. R2.2 widened the framework's `Bump` from a snapshot
#: perturbation to a model one, because `volatility` is a model field and a vega expressed as a
#: snapshot bump cannot exist — so this adapter reaches through the model's own market (§3 inv. 2).
_bump = equity_spot_bump(ACME)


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


def test_an_EXPIRED_IN_THE_MONEY_option_has_ZERO_delta_not_a_failure():
    """Invariant 6 on the greek path: a settled trade has no sensitivity, and that is a number.

    **Two premises, and the sweep proved the second one is load-bearing.** The expiry lands *exactly
    on* the valuation date (T87: straddling proves the filter runs, only equality proves which side
    the boundary sits on) — **and the option is deep IN THE MONEY.** An at-the-money fixture cannot
    see this guard at all: with the guard bypassed, `total_variance = 0` and `black_delta` returns the
    intrinsic `1 if ω(F−K) > 0 else 0`, which for `F == K` is **0.0** — the very answer the guard
    gives. A dropped invariant-6 guard survived on the ATM fixture, which is the charter's named
    option-bypass shape (the straddle is necessary, not sufficient; the fall-through must differ).
    """
    settled = EuropeanEquityOption(
        asset=ACME, strike=0.5 * SPOT, expiry=VAL,
        notional=Money(1.0, USD), kind=EquityOptionKind.CALL,
    )
    delta = equity_option_delta(settled, _model())
    assert not isinstance(delta, PricingFailure), delta
    assert delta == 0.0

    # the premise, asserted: a LIVE option this deep in the money has a delta near its cap, so the
    # fall-through would have returned something far from zero
    live_itm = EuropeanEquityOption(
        asset=ACME, strike=0.5 * SPOT, expiry=EXPIRY,
        notional=Money(1.0, USD), kind=EquityOptionKind.CALL,
    )
    live = equity_option_delta(live_itm, _model())
    assert not isinstance(live, PricingFailure), live
    assert live > 0.9, live


def test_an_EXPIRED_IN_THE_MONEY_PUT_also_has_ZERO_delta():
    """The second killer for the invariant-6 guard, from the other side of the payoff.

    A put in the money at expiry has intrinsic delta `−1`, not `+1`, so the fall-through returns a
    *different* non-zero number than the call's — which makes this an independent cover rather than
    the same assertion twice, and either test alone would leave the guard a single-killer.
    """
    settled = EuropeanEquityOption(
        asset=ACME, strike=2.0 * SPOT, expiry=VAL,
        notional=Money(1.0, USD), kind=EquityOptionKind.PUT,
    )
    delta = equity_option_delta(settled, _model())
    assert not isinstance(delta, PricingFailure), delta
    assert delta == 0.0

    # the premise: a LIVE put this deep in the money has a delta near −1, far from zero
    live = equity_option_delta(
        EuropeanEquityOption(
            asset=ACME, strike=2.0 * SPOT, expiry=EXPIRY,
            notional=Money(1.0, USD), kind=EquityOptionKind.PUT,
        ),
        _model(),
    )
    assert not isinstance(live, PricingFailure), live
    assert live < -0.9, live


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
    # measured at 4.000 to three decimals across this range (see the module docstring), so the
    # band is tight enough to catch a one-sided scheme (which would give ~2) or a slipped factor
    assert all(3.9 < r < 4.1 for r in ratios), (errors, ratios)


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

    sweet = error(0.01)        # measured 4.69e-09
    too_small = error(1e-11)   # subtraction cancellation: the two prices are identical
    too_large = error(20.0)    # truncation: measured ~1e-02
    assert sweet < 1e-8, sweet
    assert too_small > 1_000.0 * sweet, (too_small, sweet)
    assert too_large > 1_000.0 * sweet, (too_large, sweet)

    # and the floor is real, not an artefact of the two extremes chosen: pushing h BELOW the
    # optimum makes the error worse rather than better, which is the signature of cancellation
    # rather than of truncation
    assert error(1e-5) > error(1e-3), (error(1e-5), error(1e-3))


def test_the_FD_greek_leaves_the_MODEL_and_its_MARKET_untouched():
    """Bump isolation on the greek path: the base a difference is taken around must not drift."""
    model = _model()
    before = model.market.equities[ACME].spot
    fd = finite_difference_greek(_option(), model, _bump, 0.01)
    assert not isinstance(fd, PricingFailure), fd
    assert model.market.equities[ACME].spot == before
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
        finite_difference_greek(other, model, equity_spot_bump(EquityAsset("NONE")), 0.01)


def test_a_model_carrying_NO_MARKET_is_refused_BY_THE_SPOT_BUMP_with_a_reason():
    """§3 invariant 2 makes the market the model's own; a spot bump has no second way in.

    The guard moved into the bump adapter at R2.2, which is where it belongs: the framework no longer
    knows that a market exists, and only a bump that reaches through one can care. Reachable from a
    test rather than defensive surface that cannot be exercised (§4's third survivor kind).
    """

    class _NoMarket:
        volatility = VOL

    with pytest.raises(TypeError, match="no MarketSnapshot"):
        finite_difference_greek(_option(), _NoMarket(), _bump, 0.01)


def test_the_CURVE_bump_reaches_the_SAME_single_home_which_is_its_second_killer_T94():
    """A second, independent killer for `_market_of` (T94: the sweep read **one**).

    The test above reaches the guard through a *spot* bump; this reaches it through a *curve* bump,
    so deleting either test leaves the guard covered — which is the point, since a single-killer
    oracle on a shared helper reopens the hole for all four of its callers at once (§9).

    It also pins the **caller's own wording**, which is what single-homing a guard must not
    single-home: `_market_of` takes what-cannot-be-bumped as an argument precisely so the four
    refusals stay distinguishable (§4's refusal-oracle clause).
    """

    class _NoMarket:
        volatility = VOL

    with pytest.raises(TypeError, match="so its curves cannot be bumped"):
        curve_bump(_NoMarket(), 0.0001)
    # and the spot bump's wording differs, so the two callers are separable
    with pytest.raises(TypeError, match="so its spot cannot be bumped"):
        equity_spot_bump(ACME)(_NoMarket(), 0.01)


def test_a_model_that_is_NOT_A_FROZEN_DATACLASS_is_refused_with_a_reason():
    """It cannot be rebuilt around a bumped factor, and mutating it is what §3.3 forbids.

    Carries a real `MarketSnapshot`, so it passes the first guard and reaches the second — otherwise
    the second branch would be unreachable and the test would assert the first one twice. The
    assertion names **which** guard refused (§4's refusal-oracle clause), since both raise `TypeError`.
    """

    class _NotADataclass:
        def __init__(self) -> None:
            self.market = _market()
            self.volatility = VOL

    with pytest.raises(TypeError, match="not a frozen dataclass") as caught:
        finite_difference_greek(_option(), _NotADataclass(), _bump, 0.01)
    assert "MarketSnapshot" not in str(caught.value), str(caught.value)


# ============================================================================================
# 3. The DIVIDEND case — where ∂F/∂S is not F/S, so the slope cannot be assumed.
# ============================================================================================


def test_the_slope_is_the_GROWTH_FACTOR_alone_under_cash_AND_proportional_dividends():
    """A second, independent killer for the slope — by its *value*, not by FD agreement.

    `F = (S − c)·g`, so `∂F/∂S = g` exactly: the cash term shifts the forward but not its slope,
    while a proportional dividend and the carry scale it. Asserted against a reference built here,
    with **both** dividend kinds present so a slope that forgot to strip the cash term (or that
    scaled by the wrong factor) is caught by a number rather than by a second numerical method.
    """
    cash_date, prop_date = VAL + timedelta(days=90), VAL + timedelta(days=200)
    dividends = DividendSchedule(cash=((cash_date, 4.0),), proportional=((prop_date, 0.02),))
    model = _model(dividends=dividends)

    discount = model.market.curves.discount(USD)
    growth = 0.98 * math.exp(-REPO * YEARS) / discount.df(EXPIRY)
    cash_pv = 4.0 * discount.df(cash_date)
    forward = (SPOT - cash_pv) * growth
    total_variance = VOL * VOL * YEARS
    d_plus = (math.log(forward / STRIKE) + 0.5 * total_variance) / math.sqrt(total_variance)
    expected = discount.df(EXPIRY) * float(norm.cdf(d_plus)) * growth

    delta = equity_option_delta(_option(), model)
    assert not isinstance(delta, PricingFailure), delta
    assert delta == pytest.approx(expected, rel=1e-12, abs=0.0)

    # the premise: the cash term really does move the slope's input, so stripping it matters
    assert abs(forward - SPOT * growth) > 3.0, (forward, SPOT * growth)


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
