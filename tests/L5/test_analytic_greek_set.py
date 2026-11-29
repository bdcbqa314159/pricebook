"""T89 — R2.2: the analytic Black gamma and vega, and the factors they differentiate.

R2.1 anchored *delta* on `N(d₁)` and measured the spot bump's sound-`h` regime. R2.2 adds the two
greeks that are **exact in this tree's general market**: gamma (`∂²PV/∂S²`) and vega (`∂PV/∂σ`).

**Each factor's regime is measured on its own.** A volatility bump is not a spot bump with different
units: `σ ≈ 0.25` where `S = 100`, so an absolute bump of the same size is four hundred times larger
in relative terms, and the truncation and cancellation boundaries sit somewhere else entirely.
Inheriting R2.1's spot regime is precisely what T66/T67 forbid, so vega's is measured here and
recorded below.

**Theta and rho are NOT in this tranche, and the reason is measured rather than preferential.** The
spec expected four one-liners; gamma and vega are, and theta and rho are not. In this tree's general
market `r` enters the price through the discount factor, through the forward, *and* through the
present value of every cash dividend, so the textbook `K·T·e^{−rT}Φ(d₂)` holds only for a flat curve
with no cash dividends. Their finite-difference companions need the two expensive bumps as well — a
curve shift (a new curve object, not a scalar edit) and a valuation-date shift (which moves the
settlement boundary *and* re-anchors every curve's `TimeMeasure`). They are their own tranche, where
the Black–Scholes PDE can pin them jointly — which is the oracle that makes them worth building
together rather than one at a time.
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
from pricebook.market.equity import DividendSchedule, EquityAsset, EquityUnderlying
from pricebook.models.equity_black import EquityBlackModel
from pricebook.products.equity_option import EquityOptionKind, EuropeanEquityOption
from pricebook.risk.analytic_greeks import equity_option_gamma, equity_option_vega
from pricebook.risk.bumps import equity_spot_bump, volatility_bump
from pricebook.risk.finite_difference import finite_difference_greek

VAL = date(2026, 1, 15)
DC = DayCountConvention.ACT_365_FIXED
USD = Currency("USD")
ACME = EquityAsset("ACME")
SPOT, STRIKE, VOL, RATE, REPO = 100.0, 100.0, 0.25, 0.03, 0.01
#: **Deliberately NOT one year.** At `T = 1` the `√T` conversion between vega-per-root-variance and
#: vega-per-σ is the identity, so a one-year fixture cannot tell the two parameterisations apart —
#: the degenerate-fixture shape on the time axis. 730 days is exactly 2.0 under ACT/365F, so `√T`
#: is `√2` and the reference arithmetic stays exact.
YEARS = 2.0
EXPIRY = VAL + timedelta(days=730)
_SPOT_BUMP = equity_spot_bump(ACME)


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


def _model(vol: float = VOL, dividends: DividendSchedule | None = None) -> EquityBlackModel:
    return EquityBlackModel(market=_market(dividends=dividends), volatility=vol)


def _option(
    kind: EquityOptionKind = EquityOptionKind.CALL,
    strike: float = STRIKE,
    notional: float = 1.0,
) -> EuropeanEquityOption:
    return EuropeanEquityOption(
        asset=ACME, strike=strike, expiry=EXPIRY, notional=Money(notional, USD), kind=kind
    )


def _d_plus(strike: float = STRIKE, vol: float = VOL) -> tuple[float, float]:
    forward = SPOT * math.exp((RATE - REPO) * YEARS)
    root = vol * math.sqrt(YEARS)
    return (math.log(forward / strike) + 0.5 * root * root) / root, forward


def _reference_gamma(strike: float = STRIKE, notional: float = 1.0, vol: float = VOL) -> float:
    """`Γ = e^{−qT}·φ(d₊)/(S·σ√T)` — built from scratch, with the `e^{−qT}` the carry forces.

    Derived rather than read back: `∂²PV/∂S² = df·N·[φ(d₊)/(F·σ√T)]·g²` and `g = e^{−qT}/df`, so
    `df·g² = e^{−2qT}/df`, and with `F = S·e^{(r−q)T}` the whole thing collapses to
    `e^{−qT}φ(d₊)/(Sσ√T)`.
    """
    d_plus, _ = _d_plus(strike, vol)
    return (
        notional
        * math.exp(-REPO * YEARS)
        * float(norm.pdf(d_plus))
        / (SPOT * vol * math.sqrt(YEARS))
    )


def _reference_vega(strike: float = STRIKE, notional: float = 1.0, vol: float = VOL) -> float:
    """`vega = S·e^{−qT}·φ(d₊)·√T` — the textbook form, derived here independently."""
    d_plus, _ = _d_plus(strike, vol)
    return (
        notional
        * SPOT
        * math.exp(-REPO * YEARS)
        * float(norm.pdf(d_plus))
        * math.sqrt(YEARS)
    )


# ============================================================================================
# 0. The fixture's premises — including the one that makes vega's conversion visible.
# ============================================================================================


def test_the_maturity_is_TWO_years_so_the_root_T_conversion_is_NOT_the_identity():
    """The premise vega's oracle rests on: at `T = 1` a missing `√T` would be invisible."""
    discount = _market().curves.discount(USD)
    assert discount.time_measure.year_fraction(EXPIRY) == YEARS
    assert YEARS != 1.0 and math.sqrt(YEARS) != 1.0


def test_gamma_and_vega_are_NON_TRIVIAL_on_this_fixture():
    """Both vanish deep ITM and deep OTM, where any convergence claim would be vacuous."""
    assert _reference_gamma() > 1e-3, _reference_gamma()
    assert _reference_vega() > 1.0, _reference_vega()


# ============================================================================================
# 1. Pointwise against an independent reference — the exact targets.
# ============================================================================================


@pytest.mark.parametrize("strike", [70.0, 90.0, 100.0, 115.0, 140.0])
def test_the_analytic_GAMMA_matches_an_independent_reference_across_strikes(strike: float):
    gamma = equity_option_gamma(_option(strike=strike), _model())
    assert not isinstance(gamma, PricingFailure), gamma
    assert gamma == pytest.approx(_reference_gamma(strike=strike), rel=1e-12, abs=0.0)


@pytest.mark.parametrize("strike", [70.0, 90.0, 100.0, 115.0, 140.0])
def test_the_analytic_VEGA_matches_an_independent_reference_across_strikes(strike: float):
    vega = equity_option_vega(_option(strike=strike), _model())
    assert not isinstance(vega, PricingFailure), vega
    assert vega == pytest.approx(_reference_vega(strike=strike), rel=1e-12, abs=0.0)


@pytest.mark.parametrize("vol", [0.1, 0.25, 0.6])
def test_both_greeks_match_their_references_ACROSS_VOLATILITIES(vol: float):
    """Swept in `σ` as well as in strike: a `σ` that entered the wrong power is invisible at one vol."""
    gamma = equity_option_gamma(_option(), _model(vol=vol))
    vega = equity_option_vega(_option(), _model(vol=vol))
    assert not isinstance(gamma, PricingFailure) and not isinstance(vega, PricingFailure)
    assert gamma == pytest.approx(_reference_gamma(vol=vol), rel=1e-12, abs=0.0)
    assert vega == pytest.approx(_reference_vega(vol=vol), rel=1e-12, abs=0.0)


def test_both_greeks_scale_with_the_NOTIONAL():
    gamma = equity_option_gamma(_option(notional=400.0), _model())
    vega = equity_option_vega(_option(notional=400.0), _model())
    assert not isinstance(gamma, PricingFailure) and not isinstance(vega, PricingFailure)
    assert gamma == pytest.approx(400.0 * _reference_gamma(), rel=1e-12, abs=0.0)
    assert vega == pytest.approx(400.0 * _reference_vega(), rel=1e-12, abs=0.0)


# ============================================================================================
# 2. The parity REQUIREMENTS — forced by the finance, so they survive a shared transcription error.
# ============================================================================================


def test_GAMMA_is_IDENTICAL_for_a_call_and_a_put():
    """`call − put = df·N·(F − K)` is linear in `F`, so its second derivative vanishes exactly.

    A requirement oracle: it holds whatever `d₊` is, so it survives a transcription error the
    analytic gamma and its reference could share. Asserted as bit-equality, not a tolerance — the two
    go through the identical code path, so anything but equality would be a real asymmetry.
    """
    for strike in (80.0, 100.0, 130.0):
        call = equity_option_gamma(_option(strike=strike), _model())
        put = equity_option_gamma(_option(kind=EquityOptionKind.PUT, strike=strike), _model())
        assert not isinstance(call, PricingFailure) and not isinstance(put, PricingFailure)
        assert call == put, (strike, call, put)


def test_VEGA_is_IDENTICAL_for_a_call_and_a_put():
    """Same reason: the call−put difference does not depend on `σ` at all."""
    for strike in (80.0, 100.0, 130.0):
        call = equity_option_vega(_option(strike=strike), _model())
        put = equity_option_vega(_option(kind=EquityOptionKind.PUT, strike=strike), _model())
        assert not isinstance(call, PricingFailure) and not isinstance(put, PricingFailure)
        assert call == put, (strike, call, put)


def test_both_greeks_are_POSITIVE_for_a_vanilla_and_PEAK_near_the_money():
    """Sign and shape: gamma and vega are positive for a long vanilla and largest near the money.

    The peak is the non-degeneracy premise made into an assertion — were the fixture deep ITM, the
    convergence anchors below would be measuring a number near zero.
    """
    strikes = (60.0, 85.0, 100.0, 120.0, 170.0)
    gammas = [equity_option_gamma(_option(strike=k), _model()) for k in strikes]
    vegas = [equity_option_vega(_option(strike=k), _model()) for k in strikes]
    assert all(isinstance(g, float) and g > 0.0 for g in gammas), gammas
    assert all(isinstance(v, float) and v > 0.0 for v in vegas), vegas
    assert max(vegas) in vegas[1:4], vegas  # the peak is interior, not at an extreme strike


# ============================================================================================
# 3. The finite-difference companions — each on the factor its greek differentiates.
# ============================================================================================


def _second_difference(model: EquityBlackModel, h: float, option: EuropeanEquityOption) -> float:
    """`[V(S+h) − 2V(S) + V(S−h)] / h²` — the companion a SECOND-order greek needs.

    The first-difference framework cannot serve gamma: a second derivative needs three prices, not
    two, and dividing by `h²` rather than `2h` moves its whole error profile (its cancellation floor
    arrives at a much larger `h`). A different instrument, built here rather than bent out of the
    R2.1 one — which is also why `finite_difference_greek` is left alone by this tranche.
    """
    from pricebook.engine import price

    up = price(option, _SPOT_BUMP(model, h))
    mid = price(option, model)
    down = price(option, _SPOT_BUMP(model, -h))
    for priced in (up, mid, down):
        assert not isinstance(priced, PricingFailure), priced
    return (up.pv.amount - 2.0 * mid.pv.amount + down.pv.amount) / (h * h)


def test_GAMMA_equals_a_SECOND_difference_of_the_price_in_spot():
    """At `h = 0.0625`, inside the regime measured below (relative error ~9e-08)."""
    second = _second_difference(_model(), 0.0625, _option())
    assert second == pytest.approx(_reference_gamma(), rel=1e-6, abs=0.0)


def test_the_SECOND_difference_has_its_OWN_regime_and_converges_at_O_H_SQUARED():
    """Measured here, because a second difference's regime is **not** the first difference's.

    Absolute error against the analytic gamma of ~0.0106:

    | `h` (in spot) | abs error | ratio on halving |
    |---|---|---|
    | 8.0 → 0.125 | 1.6e-05 → 4.0e-09 | **4.000** |
    | 0.0625 | 9.8e-10 | 4.022 |
    | 0.015 | 5.2e-11 | the error **floor**, ~5e-09 relative |
    | 0.008 and below | rises again | cancellation, amplified by the `1/h²` |

    So the sound regime is **`h` ≈ 0.015 to 8** — three orders of magnitude *larger* at the small end
    than the first difference's `5e-3`, because dividing by `h²` amplifies the cancellation noise
    twice over. Inheriting R2.1's spot regime would have put the bump near the floor rather than in
    the middle of it, which is exactly why each instrument's regime is measured on its own.
    """
    target = _reference_gamma()
    errors = [abs(_second_difference(_model(), h, _option()) - target)
              for h in (4.0, 2.0, 1.0, 0.5, 0.25)]
    ratios = [errors[i] / errors[i + 1] for i in range(len(errors) - 1)]
    assert all(3.9 < r < 4.1 for r in ratios), (errors, ratios)

    # The floor is real, and the comparison has to be against the OPTIMUM, not against a
    # truncation-dominated point: at `h = 0.25` truncation still dominates, so an `h` past the floor
    # is *better* than it while being worse than the floor itself. Measured: 5.2e-11 at the optimum
    # `h = 0.015`, rising to 1.5e-10 at `h = 0.004` as the `1/h²` amplifies the cancellation.
    at_optimum = abs(_second_difference(_model(), 0.015, _option()) - target)
    past_floor = abs(_second_difference(_model(), 0.004, _option()) - target)
    assert past_floor > 2.0 * at_optimum, (past_floor, at_optimum)
    assert at_optimum < errors[-1], (at_optimum, errors[-1])


def test_VEGA_equals_the_FD_greek_on_the_VOLATILITY_bump():
    """The vol bump is the one that forced the framework to perturb the MODEL, not the snapshot."""
    fd = finite_difference_greek(_option(), _model(), volatility_bump, 1e-4)
    assert not isinstance(fd, PricingFailure), fd
    assert fd == pytest.approx(_reference_vega(), rel=1e-7, abs=0.0)


def test_the_VOLATILITY_bump_has_its_OWN_sound_h_regime_measured_here():
    """**Not inherited from the spot bump**, and the numbers show why it could not be.

    Measured on this fixture (absolute error against the analytic vega of ~54.4):

    | `h` (in `σ`) | abs error | ratio on halving |
    |---|---|---|
    | 0.04 | 1.1e-02 | — |
    | 0.02 | 2.7e-03 | 4.00 |
    | 0.01 | 6.8e-04 | 4.00 |
    | 0.005 | 1.7e-04 | 4.00 |
    | 0.0025 | 4.2e-05 | 4.00 |

    The `O(h²)` rate holds cleanly over this range. Note the *scale*: a `σ` bump of 0.01 is 4% of the
    volatility, where a spot bump of 0.01 is 0.01% of the spot — so "the same `h`" means something
    completely different on the two factors, which is the whole reason each regime is measured
    separately rather than inherited.
    """
    target = _reference_vega()
    errors = []
    for h in (0.04, 0.02, 0.01, 0.005, 0.0025):
        fd = finite_difference_greek(_option(), _model(), volatility_bump, h)
        assert not isinstance(fd, PricingFailure), fd
        errors.append(abs(fd - target))
    ratios = [errors[i] / errors[i + 1] for i in range(len(errors) - 1)]
    assert all(3.9 < r < 4.1 for r in ratios), (errors, ratios)

    # and the relative scale premise, asserted rather than left in the prose above
    assert 0.01 / VOL > 100.0 * (0.01 / SPOT)


def test_the_VOL_bump_moves_ONLY_the_volatility_and_leaves_the_market_ALONE():
    """Bump isolation on the model axis: the snapshot is shared, not rebuilt, and the base is intact."""
    base = _model()
    bumped = volatility_bump(base, 0.05)
    assert bumped.volatility == pytest.approx(VOL + 0.05, rel=1e-15, abs=0.0)
    assert base.volatility == VOL
    assert bumped.market is base.market  # the market is untouched, not even copied
    assert bumped is not base


def test_a_vol_bump_on_a_model_with_NO_volatility_is_refused():
    """A silent no-op would report a zero vega, which is a number and the wrong one."""

    class _NoVol:
        market = _market()

    with pytest.raises(TypeError, match="no float `volatility`"):
        volatility_bump(_NoVol(), 0.01)


def test_the_vol_bump_validates_the_SIZE_before_the_MODEL():
    """A second killer for the size guard, by pinning the ORDER of the two refusals.

    Hand it both faults — a non-finite size *and* a model with no volatility — and the size guard
    must fire. Independent of the message-matching oracle below: were the size check removed, this
    raises `TypeError` instead of `ValueError`, so the two tests fail for different reasons and
    neither is the hole's only cover (§9's second-killer preference).
    """

    class _NoVol:
        market = _market()

    with pytest.raises(ValueError, match="a volatility bump size must be finite"):
        volatility_bump(_NoVol(), math.nan)


def test_a_NON_DATACLASS_model_is_refused_on_the_VOL_path_too():
    """A second killer for the frozen-dataclass guard, reaching it through a different bump.

    The other cover goes through `equity_spot_bump`; this one carries a real float `volatility` so it
    passes the vol check and reaches `_rebuilt` from the model axis instead of the market axis.
    """

    class _NotADataclass:
        def __init__(self) -> None:
            self.market = _market()
            self.volatility = VOL

    with pytest.raises(TypeError, match="not a frozen dataclass"):
        volatility_bump(_NotADataclass(), 0.01)


def test_a_NON_FINITE_vol_bump_is_refused_BY_THE_BUMP_not_downstream():
    """§4's refusal-oracle clause: pin which guard refused, since a `nan` vol would also be caught
    downstream by the pricer's own domain checks with a different message."""
    with pytest.raises(ValueError, match="a volatility bump size must be finite") as caught:
        volatility_bump(_model(), math.nan)
    assert "spot" not in str(caught.value), str(caught.value)


# ============================================================================================
# 4. The dividend case — where the chain rule enters SQUARED and `F/S` would be wrong.
# ============================================================================================


def test_GAMMA_under_a_CASH_DIVIDEND_follows_the_SECOND_DIFFERENCE_not_an_F_over_S_form():
    """`∂²/∂S² = g²·∂²/∂F²`, and `g ≠ F/S` once a cash dividend exists.

    The second difference knows nothing about dividends — it just reprices — so the two are
    independent paths to the same number, and a gamma using `(F/S)²` would disagree by
    `(S/(S−PV_cash))²`, which this fixture makes a ~6% effect rather than a rounding one.
    """
    dividends = DividendSchedule(cash=((VAL + timedelta(days=200), 6.0),))
    model = _model(dividends=dividends)
    analytic = equity_option_gamma(_option(), model)
    assert not isinstance(analytic, PricingFailure), analytic

    second = _second_difference(model, 0.0625, _option())
    assert analytic == pytest.approx(second, rel=1e-6, abs=0.0)

    # the premise: an `(F/S)²` form would be visibly wrong here, not equivalent
    discount = model.market.curves.discount(USD)
    cash_pv = 6.0 * discount.df(VAL + timedelta(days=200))
    assert (SPOT / (SPOT - cash_pv)) ** 2 > 1.05


def test_an_EXPIRED_IN_THE_MONEY_option_has_ZERO_gamma_and_vega():
    """Invariant 6 on both greek paths, with the fixture **in the money** so the guard is visible.

    T88's sweep proved that premise load-bearing for delta: at `total_variance = 0` the fall-through
    returns the intrinsic, which for an at-the-money option is zero — the same answer the guard
    gives. Gamma and vega happen to return 0 at zero variance anyway, so this asserts the *guard*
    rather than the coincidence, and the live comparison below is what gives it power.
    """
    settled = EuropeanEquityOption(
        asset=ACME, strike=0.5 * SPOT, expiry=VAL,
        notional=Money(1.0, USD), kind=EquityOptionKind.CALL,
    )
    assert equity_option_gamma(settled, _model()) == 0.0
    assert equity_option_vega(settled, _model()) == 0.0

    # the premise: a LIVE option on the same strike has a non-zero vega, so zero is not trivial
    live = equity_option_vega(
        EuropeanEquityOption(
            asset=ACME, strike=0.5 * SPOT, expiry=EXPIRY,
            notional=Money(1.0, USD), kind=EquityOptionKind.CALL,
        ),
        _model(),
    )
    assert not isinstance(live, PricingFailure), live
    assert live > 1.0, live


def test_a_missing_underlying_makes_both_greeks_a_FAILURE_not_a_zero():
    model = EquityBlackModel(
        market=MarketSnapshot(
            valuation_date=VAL,
            curves=CurveSet({CurveKey(CurveRole.DISCOUNT, USD): DiscountCurve.flat(VAL, RATE, DC)}),
        ),
        volatility=VOL,
    )
    for greek in (equity_option_gamma, equity_option_vega):
        outcome = greek(_option(), model)
        assert isinstance(outcome, PricingFailure), outcome
        assert "ACME" in outcome.reason, outcome.reason
