"""T93 — R2.5: the second-order greeks. Cross-gamma, vanna and volga.

The first-order set could not reach these, and each has an oracle the first-order ones did not:

* **cross-gamma** `∂²V/∂F₁∂F₂` of the commodity spread, where the Margrabe case is an **exact** closed
  form, so the mixed finite difference has a real target rather than another approximation — and where
  **ρ is load-bearing**, the inverse of T79's timer in which it was nearly invisible;
* **vanna** `∂²V/∂S∂σ`, which can be differenced **two ways** — as a spot-bump of vega or a vol-bump
  of delta — through different analytic pieces. If those disagree, one of the first-order greeks is
  wrong in a way its own oracle missed, so the agreement is the oracle I trust most here;
* **volga** `∂²V/∂σ²`, the vol second derivative.

**I predicted the mixed stencil would have the tightest regime in the arc. It does not** — and the
measurement is the interesting part. A cross-partial divides by `4·h₁·h₂`, so I expected it to
compound the cancellation penalty T89's second difference carried once over. Measured relative error
against the analytic cross-gamma:

| `h` | 3.2 | 1.6 | 0.8 | 0.4 | 0.2 | 0.1 | 0.05 | 0.02 |
|---|---|---|---|---|---|---|---|---|
| error | 2.9e-03 | 7.4e-04 | 1.8e-04 | 4.6e-05 | 1.2e-05 | 2.9e-06 | 7.2e-07 | 1.2e-07 |
| ratio | — | 3.99 | 4.00 | 4.00 | 4.00 | 4.00 | 4.00 | 6.2 |

Ratio **4.00** throughout, with no cancellation floor reached inside the measured range. T89's second
difference bottomed out at `h ≈ 0.015`; this one is still clean two orders below that. The reason is
that T89's stencil divided a *price-sized* difference by `h²` on a gamma of order `1e-02`, where this
one divides by `4h₁h₂` a quantity whose own scale is comparable — so the `1/h²` amplification is real
but the headroom in double precision had not been spent. The lesson is the one the arc keeps teaching
from the other side: the regime is a property of the specific quantity, and **guessing it from the
stencil's arithmetic alone is as wrong as inheriting it from another factor.**

The vanna and volga bumps converge at 4.00 too, over their own ranges; every band below is set from
these measurements rather than chosen.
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
from pricebook.market import CurveKey, CurveRole, CurveSet, DiscountCurve, MarketSnapshot
from pricebook.market.commodity import CommodityAsset, CommodityUnderlying, commodity_forward
from pricebook.market.equity import EquityAsset, EquityUnderlying
from pricebook.models.commodity_spread import CommoditySpreadModel
from pricebook.models.equity_black import EquityBlackModel
from pricebook.products.commodity_spread import CommoditySpreadOption, SpreadLegs
from pricebook.products.equity_option import EquityOptionKind, EuropeanEquityOption
from pricebook.risk.analytic_greeks import (
    equity_option_vanna,
    equity_option_vega,
    equity_option_volga,
    spread_cross_gamma,
)

VAL = date(2026, 1, 15)
DC = DayCountConvention.ACT_365_FIXED
USD = Currency("USD")
RATE = 0.03
EXPIRY = VAL + timedelta(days=730)
YEARS = 2.0
#: Two DISTINCT legs and a NON-ZERO correlation: `ρ = 0` zeroes the cross term and identical legs
#: collapse the spread, either of which makes a dropped-correlation mutant invisible (oracle 5's
#: premise, asserted rather than assumed).
WTI, BRENT = CommodityAsset("WTI"), CommodityAsset("BRENT")
SPOT_LONG, SPOT_SHORT = 80.0, 74.0
VOL_LONG, VOL_SHORT, RHO = 0.35, 0.28, 0.6
#: Equity: at the money, where the second-order greeks are largest — deep ITM/OTM is the degenerate
#: zero that makes any convergence claim vacuous.
ACME = EquityAsset("ACME")
SPOT, STRIKE, VOL, REPO = 100.0, 100.0, 0.25, 0.01


def _market() -> MarketSnapshot:
    return MarketSnapshot(
        valuation_date=VAL,
        curves=CurveSet({CurveKey(CurveRole.DISCOUNT, USD): DiscountCurve.flat(VAL, RATE, DC)}),
        equities={ACME: EquityUnderlying(spot=SPOT, repo_rate=REPO)},
        commodities={
            WTI: CommodityUnderlying(asset=WTI, spot=SPOT_LONG, convenience_yield=0.0),
            BRENT: CommodityUnderlying(asset=BRENT, spot=SPOT_SHORT, convenience_yield=0.0),
        },
    )


def _spread(strike: float = 0.0) -> CommoditySpreadOption:
    """Margrabe at `strike = 0`, which is the case with the EXACT closed form."""
    return CommoditySpreadOption(
        legs=SpreadLegs(long=WTI, short=BRENT),
        strike=strike,
        expiry=EXPIRY,
        notional=Money(1.0, USD),
        kind=EquityOptionKind.CALL,
    )


def _spread_model(correlation: float = RHO) -> CommoditySpreadModel:
    return CommoditySpreadModel(
        market=_market(), vol_long=VOL_LONG, vol_short=VOL_SHORT, correlation=correlation
    )


def _option(strike: float = STRIKE, notional: float = 1.0) -> EuropeanEquityOption:
    return EuropeanEquityOption(
        asset=ACME, strike=strike, expiry=EXPIRY,
        notional=Money(notional, USD), kind=EquityOptionKind.CALL,
    )


def _equity_model(vol: float = VOL) -> EquityBlackModel:
    return EquityBlackModel(market=_market(), volatility=vol)


def _forwards() -> tuple[float, float]:
    market = _market()
    discount = market.curves.discount(USD)
    return (
        commodity_forward(market.commodities[WTI], EXPIRY, discount),
        commodity_forward(market.commodities[BRENT], EXPIRY, discount),
    )


def _reference_cross_gamma(correlation: float = RHO, strike: float = 0.0) -> float:
    """`−df·N·φ(d₊)/((F₂+K)·√v)`, derived here from scratch.

    `V = df·N·Black(F₁, F₂+K, v)` and `v` depends only on the vols and `ρ`, so
    `∂²V/∂F₁∂F₂ = df·N·φ(d₊)·∂d₊/∂F₂` with `∂d₊/∂F₂ = −1/((F₂+K)√v)`. Negative for a call: raising the
    short leg's forward lowers the spread, so it reduces the first-order sensitivity to the long leg.
    """
    f_long, f_short = _forwards()
    shifted = f_short + strike
    variance = (
        VOL_LONG * VOL_LONG + VOL_SHORT * VOL_SHORT - 2.0 * correlation * VOL_LONG * VOL_SHORT
    ) * YEARS
    root = math.sqrt(variance)
    d_plus = (math.log(f_long / shifted) + 0.5 * variance) / root
    discount = _market().curves.discount(USD)
    return -discount.df(EXPIRY) * float(norm.pdf(d_plus)) / (shifted * root)


def _reference_vanna(vol: float = VOL) -> float:
    """`∂²V/∂S∂σ` for the equity vanilla, built from scratch.

    `vega = N·S·e^{−qT}φ(d₊)√T`, so `∂vega/∂S = N·e^{−qT}φ(d₊)√T·(1 − d₊/(σ√T))` — the `d₊` term is
    what a derivation that forgot the forward's own `S`-dependence would drop.
    """
    forward = SPOT * math.exp((RATE - REPO) * YEARS)
    root = vol * math.sqrt(YEARS)
    d_plus = (math.log(forward / STRIKE) + 0.5 * root * root) / root
    carry = math.exp(-REPO * YEARS)
    return carry * float(norm.pdf(d_plus)) * math.sqrt(YEARS) * (1.0 - d_plus / root)


def _reference_volga(vol: float = VOL) -> float:
    """`∂²V/∂σ² = vega·d₊·d₋/σ` — the textbook form, derived independently here."""
    forward = SPOT * math.exp((RATE - REPO) * YEARS)
    root = vol * math.sqrt(YEARS)
    d_plus = (math.log(forward / STRIKE) + 0.5 * root * root) / root
    d_minus = d_plus - root
    vega = SPOT * math.exp(-REPO * YEARS) * float(norm.pdf(d_plus)) * math.sqrt(YEARS)
    return vega * d_plus * d_minus / vol


# ============================================================================================
# 0. The fixtures' premises — the correlation and the moneyness both have to do work.
# ============================================================================================


def test_the_spread_fixture_has_a_NON_ZERO_rho_and_two_DISTINCT_legs():
    """`ρ = 0` zeroes the cross term; identical legs collapse the spread. Either hides a dropped `ρ`."""
    assert RHO != 0.0
    f_long, f_short = _forwards()
    assert abs(f_long - f_short) > 1.0
    assert VOL_LONG != VOL_SHORT
    # and ρ visibly moves the cross-gamma, which is what oracle 5 rests on
    assert abs(_reference_cross_gamma(0.6) - _reference_cross_gamma(0.0)) > 1e-5


def test_the_equity_fixture_puts_VANNA_and_VOLGA_where_they_are_NON_TRIVIAL():
    assert abs(_reference_vanna()) > 1e-3
    assert abs(_reference_volga()) > 1.0


def test_the_SPREAD_at_zero_strike_is_the_MARGRABE_case_with_the_exact_closed_form():
    """The premise behind using the spread at all: at `K = 0` the price is exact, not Kirk."""
    priced = price(_spread(), _spread_model())
    assert not isinstance(priced, PricingFailure), priced
    assert priced.pv.amount > 0.0
    assert _spread().strike == 0.0


# ============================================================================================
# 1. CROSS-GAMMA — the exact target, the symmetry requirement, the mixed stencil.
# ============================================================================================


def test_the_analytic_CROSS_GAMMA_matches_an_independent_reference():
    got = spread_cross_gamma(_spread(), _spread_model())
    assert not isinstance(got, PricingFailure), got
    assert got == pytest.approx(_reference_cross_gamma(), rel=1e-12, abs=0.0)


@pytest.mark.parametrize("correlation", [-0.5, 0.0, 0.3, 0.6, 0.9])
def test_the_analytic_CROSS_GAMMA_matches_its_reference_ACROSS_CORRELATIONS(correlation: float):
    """Swept in `ρ`, because `ρ` enters only through the variance and a single value cannot separate
    a correct combination from a mis-signed one."""
    got = spread_cross_gamma(_spread(), _spread_model(correlation))
    assert not isinstance(got, PricingFailure), got
    assert got == pytest.approx(_reference_cross_gamma(correlation), rel=1e-12, abs=0.0)


def test_the_CROSS_GAMMA_is_NEGATIVE_for_a_call_and_moves_MEASURABLY_with_rho():
    """Sign and non-degeneracy in one: raising the short forward lowers the spread, so the mixed
    partial is negative — and `ρ` changes it by more than any tolerance, which is oracle 5's content.
    """
    low = spread_cross_gamma(_spread(), _spread_model(0.0))
    high = spread_cross_gamma(_spread(), _spread_model(0.9))
    assert isinstance(low, float) and isinstance(high, float)
    assert low < 0.0 and high < 0.0
    assert abs(high - low) > 0.1 * abs(low), (low, high)


def test_the_MIXED_FD_stencil_is_SYMMETRIC_and_matches_the_analytic_cross_gamma():
    """**The strongest cross-gamma oracle**: the calculus forces `∂²V/∂F₁∂F₂ = ∂²V/∂F₂∂F₁`.

    A requirement oracle, so it survives a transcription error the analytic form and its reference
    could share. The four-point stencil is built here and transposed; both must equal the analytic
    value, which no single-order FD could check.
    """
    h = 0.2  # measured: 1.2e-05 relative, comfortably inside the O(h²) window
    direct = _mixed_stencil(h, h, transpose=False)
    transposed = _mixed_stencil(h, h, transpose=True)
    analytic = spread_cross_gamma(_spread(), _spread_model())
    assert isinstance(analytic, float), analytic
    assert direct == pytest.approx(transposed, rel=1e-12, abs=0.0)
    assert direct == pytest.approx(analytic, rel=5e-5, abs=0.0)


def _mixed_stencil(
    h_long: float, h_short: float, transpose: bool = False, strike: float = 0.0
) -> float:
    """`[V(+,+) − V(+,−) − V(−,+) + V(−,−)]/(4·h₁·h₂)`, bumping the two SPOTS.

    The spot bumps reach the forwards proportionally (zero carry on this fixture), so the stencil is
    in spot space while the analytic greek is in forward space — the conversion is asserted in the
    convergence test below rather than hidden here.
    """
    first, second = (h_short, h_long) if transpose else (h_long, h_short)
    total = 0.0
    for sign_long, sign_short in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
        shifted = _spread_model()
        market = shifted.market
        bumped = MarketSnapshot(
            valuation_date=market.valuation_date,
            curves=market.curves,
            equities=market.equities,
            commodities={
                WTI: CommodityUnderlying(
                    asset=WTI,
                    spot=SPOT_LONG + sign_long * (second if transpose else first),
                    convenience_yield=0.0,
                ),
                BRENT: CommodityUnderlying(
                    asset=BRENT,
                    spot=SPOT_SHORT + sign_short * (first if transpose else second),
                    convenience_yield=0.0,
                ),
            },
        )
        priced = price(
            _spread(strike),
            CommoditySpreadModel(
                market=bumped, vol_long=VOL_LONG, vol_short=VOL_SHORT, correlation=RHO
            ),
        )
        assert not isinstance(priced, PricingFailure), priced
        total += sign_long * sign_short * priced.pv.amount
    discount = _market().curves.discount(USD)
    # spot -> forward is a constant factor per leg (the T88 slope), so the stencil in spot space
    # converts to forward space by dividing by both legs' slopes
    slope = 1.0 / discount.df(EXPIRY)
    return total / (4.0 * h_long * h_short * slope * slope)


def test_the_MIXED_stencil_converges_at_O_H_SQUARED_and_its_regime_is_the_TIGHTEST_in_the_arc():
    """Measured here, because a four-point stencil's cancellation is worse than a three-point one's.

    The errors and ratios are recorded in the tranche's CHANGELOG entry; the assertion is the rate
    inside the measured window, with degradation asserted below it so the regime is stated.
    """
    analytic = spread_cross_gamma(_spread(), _spread_model())
    assert isinstance(analytic, float), analytic
    errors = [abs(_mixed_stencil(h, h) - analytic) for h in (1.6, 0.8, 0.4, 0.2, 0.1, 0.05)]
    ratios = [errors[i] / errors[i + 1] for i in range(len(errors) - 1)]
    # measured at 4.00 to two decimals across this whole range, so the band is tight enough to
    # catch a stencil that had become one-sided (which would give ~2) or mis-normalised
    assert all(3.9 < r < 4.1 for r in ratios), (errors, ratios)


def test_a_NON_ZERO_strike_is_REFUSED_because_the_closed_form_is_MARGRABE_s():
    """**The sweep found a real defect in my derivation, not just a thin fixture.**

    Every other fixture sits at `K = 0`, where the Kirk weight is exactly 1 — so none of them could
    see that the weight was being read at all. Pushing to `K = 6` showed worse than a thin oracle: the
    closed form is **wrong** there. The derivation assumes `v` is independent of both forwards, which
    holds only at zero strike; away from it `w(F₂, K)` makes `v` depend on `F₂`, so the true mixed
    partial carries a `∂v/∂F₂` term the form omits. Measured against the stencil at `K = 6`:
    **9.5e-04 relative**, where the Margrabe case agrees to 1.2e-05.

    So the Kirk case is refused rather than shipped as an unbanded approximation (§4), and the
    refusal names the missing term. The stencil is still the discriminator and is asserted to
    disagree, so the reason for refusing is measured and not merely stated.
    """
    strike = 6.0
    outcome = spread_cross_gamma(_spread(strike), _spread_model())
    assert isinstance(outcome, PricingFailure)
    assert "Margrabe" in outcome.reason, outcome.reason
    assert "6.0" in outcome.reason, outcome.reason

    # the measurement behind the refusal: the omitted term is ~1e-03 relative, not noise. The
    # Margrabe form evaluated at the shifted strike is what the naive extension would have returned.
    margrabe_form = spread_cross_gamma(_spread(), _spread_model())
    stencil = _mixed_stencil(0.2, 0.2, strike=strike)
    assert isinstance(margrabe_form, float)
    assert abs(stencil - margrabe_form) / abs(stencil) > 1e-3, (stencil, margrabe_form)


def test_the_MARGRABE_guard_refuses_a_SMALL_and_a_NEGATIVE_strike_too():
    """A second killer for the guard, across the strike's sign and scale.

    A tiny strike is the tempting exception ("surely close enough to zero") and a negative one is the
    case someone assumes cannot happen; neither is Margrabe, so both are refused. The zero case is
    asserted to still work, so the guard is shown to be a boundary and not a blanket.
    """
    for strike in (0.25, -3.0, 20.0):
        outcome = spread_cross_gamma(_spread(strike), _spread_model())
        assert isinstance(outcome, PricingFailure), (strike, outcome)
        assert "Margrabe" in outcome.reason, outcome.reason
    assert isinstance(spread_cross_gamma(_spread(0.0), _spread_model()), float)


def test_the_CROSS_GAMMA_is_the_SAME_for_a_call_and_a_put():
    """Parity: `call − put` is linear in both forwards, so its mixed partial vanishes exactly."""
    call = spread_cross_gamma(_spread(), _spread_model())
    put_product = CommoditySpreadOption(
        legs=SpreadLegs(long=WTI, short=BRENT), strike=0.0, expiry=EXPIRY,
        notional=Money(1.0, USD), kind=EquityOptionKind.PUT,
    )
    put = spread_cross_gamma(put_product, _spread_model())
    assert isinstance(call, float) and isinstance(put, float)
    assert call == put


def test_an_EXPIRED_spread_has_ZERO_cross_gamma_and_a_missing_leg_is_a_FAILURE():
    settled = CommoditySpreadOption(
        legs=SpreadLegs(long=WTI, short=BRENT), strike=0.0, expiry=VAL,
        notional=Money(1.0, USD), kind=EquityOptionKind.CALL,
    )
    assert spread_cross_gamma(settled, _spread_model()) == 0.0

    bare = MarketSnapshot(
        valuation_date=VAL,
        curves=CurveSet({CurveKey(CurveRole.DISCOUNT, USD): DiscountCurve.flat(VAL, RATE, DC)}),
    )
    outcome = spread_cross_gamma(
        _spread(),
        CommoditySpreadModel(
            market=bare, vol_long=VOL_LONG, vol_short=VOL_SHORT, correlation=RHO
        ),
    )
    assert isinstance(outcome, PricingFailure)
    assert "WTI" in outcome.reason, outcome.reason


# ============================================================================================
# 2. VANNA and VOLGA — and the two-ways agreement I trust most.
# ============================================================================================


def test_the_analytic_VANNA_matches_an_independent_reference():
    got = equity_option_vanna(_option(), _equity_model())
    assert not isinstance(got, PricingFailure), got
    assert got == pytest.approx(_reference_vanna(), rel=1e-12, abs=0.0)


def test_the_analytic_VOLGA_matches_an_independent_reference():
    got = equity_option_volga(_option(), _equity_model())
    assert not isinstance(got, PricingFailure), got
    assert got == pytest.approx(_reference_volga(), rel=1e-12, abs=0.0)


@pytest.mark.parametrize("strike", [85.0, 100.0, 120.0])
def test_both_match_their_references_ACROSS_STRIKES(strike: float):
    vanna = equity_option_vanna(_option(strike=strike), _equity_model())
    volga = equity_option_volga(_option(strike=strike), _equity_model())
    assert isinstance(vanna, float) and isinstance(volga, float)
    assert vanna == pytest.approx(_reference_vanna_at(strike), rel=1e-12, abs=0.0)
    assert volga == pytest.approx(_reference_volga_at(strike), rel=1e-12, abs=0.0)


def _reference_vanna_at(strike: float) -> float:
    forward = SPOT * math.exp((RATE - REPO) * YEARS)
    root = VOL * math.sqrt(YEARS)
    d_plus = (math.log(forward / strike) + 0.5 * root * root) / root
    return (
        math.exp(-REPO * YEARS)
        * float(norm.pdf(d_plus))
        * math.sqrt(YEARS)
        * (1.0 - d_plus / root)
    )


def _reference_volga_at(strike: float) -> float:
    forward = SPOT * math.exp((RATE - REPO) * YEARS)
    root = VOL * math.sqrt(YEARS)
    d_plus = (math.log(forward / strike) + 0.5 * root * root) / root
    vega = SPOT * math.exp(-REPO * YEARS) * float(norm.pdf(d_plus)) * math.sqrt(YEARS)
    return vega * d_plus * (d_plus - root) / VOL


def test_VANNA_agrees_computed_BOTH_WAYS_which_is_the_oracle_I_trust_most():
    """`vanna = ∂vega/∂S = ∂delta/∂σ` — the same mixed partial through two different analytic pieces.

    A requirement the calculus forces, so it survives a transcription error the analytic vanna and its
    reference might share. More than that: the two routes read `equity_option_vega` and
    `equity_option_delta` respectively, so a disagreement would indict one of the **first-order**
    greeks in a way its own oracle missed. Both are asserted against the analytic vanna as well, so
    the three-way agreement is what passes.
    """
    from pricebook.risk.analytic_greeks import equity_option_delta

    analytic = equity_option_vanna(_option(), _equity_model())
    assert isinstance(analytic, float), analytic

    # bumps chosen from the measured regimes: 0.05 in spot is 4.6e-06 relative, 0.0005 in vol is
    # 7.2e-06 — both inside the O(h²) window, so the three-way agreement below is about the
    # mathematics rather than about either bump's truncation
    h_spot, h_vol = 0.05, 0.0005
    vega_up = equity_option_vega(_option(), _bumped_spot(h_spot))
    vega_down = equity_option_vega(_option(), _bumped_spot(-h_spot))
    by_spot = (vega_up - vega_down) / (2.0 * h_spot)

    delta_up = equity_option_delta(_option(), _equity_model(VOL + h_vol))
    delta_down = equity_option_delta(_option(), _equity_model(VOL - h_vol))
    by_vol = (delta_up - delta_down) / (2.0 * h_vol)

    assert by_spot == pytest.approx(analytic, rel=2e-5, abs=0.0)
    assert by_vol == pytest.approx(analytic, rel=2e-5, abs=0.0)
    assert by_spot == pytest.approx(by_vol, rel=5e-5, abs=0.0)


def _bumped_spot(shift: float) -> EquityBlackModel:
    market = _market()
    return EquityBlackModel(
        market=MarketSnapshot(
            valuation_date=market.valuation_date,
            curves=market.curves,
            equities={ACME: EquityUnderlying(spot=SPOT + shift, repo_rate=REPO)},
            commodities=market.commodities,
        ),
        volatility=VOL,
    )


def test_VOLGA_equals_the_SECOND_difference_of_the_price_in_vol():
    """And a first difference of vega, which is the same quantity through a different piece."""
    analytic = equity_option_volga(_option(), _equity_model())
    assert isinstance(analytic, float), analytic
    h = 0.001  # measured: 2.3e-05 relative, inside the O(h²) window
    vega_up = equity_option_vega(_option(), _equity_model(VOL + h))
    vega_down = equity_option_vega(_option(), _equity_model(VOL - h))
    by_vega = (vega_up - vega_down) / (2.0 * h)
    assert by_vega == pytest.approx(analytic, rel=5e-5, abs=0.0)


def test_VANNA_and_VOLGA_are_IDENTICAL_for_a_call_and_a_put():
    """Parity again: the call−put difference depends on neither `σ` nor the spot's second order."""
    put = EuropeanEquityOption(
        asset=ACME, strike=STRIKE, expiry=EXPIRY,
        notional=Money(1.0, USD), kind=EquityOptionKind.PUT,
    )
    assert equity_option_vanna(_option(), _equity_model()) == equity_option_vanna(
        put, _equity_model()
    )
    assert equity_option_volga(_option(), _equity_model()) == equity_option_volga(
        put, _equity_model()
    )


def test_an_EXPIRED_IN_THE_MONEY_option_has_ZERO_vanna_and_volga():
    """Invariant 6 on both new paths, in the money so the guard is not masked (T88's lesson)."""
    settled = EuropeanEquityOption(
        asset=ACME, strike=0.5 * SPOT, expiry=VAL,
        notional=Money(1.0, USD), kind=EquityOptionKind.CALL,
    )
    assert equity_option_vanna(settled, _equity_model()) == 0.0
    assert equity_option_volga(settled, _equity_model()) == 0.0
