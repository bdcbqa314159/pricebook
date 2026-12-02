"""Analytic greeks of a priced product (L5) — the EXACT targets a finite difference answers to.

Where the price is a closed form, its derivatives are too, and that makes them **exact** anchors
rather than tolerances: the finite-difference framework converges to these numbers at a measured
`O(h²)` rate, and the rate is what catches a wrong difference scheme. Delta landed at R2.1; **gamma
and vega** join at R2.2.

**The chain rule is where the work is, and `∂F/∂S` is NOT `F/S`.** `models.black` differentiates with
respect to the **forward**; a product's greek is with respect to the **spot**. The forward is
`F = (S − PV_cash) · Π(1−rate) · e^{−(q+repo)T} / df(T)` — **affine** in spot, not proportional — so
the slope is the growth factor `g` alone, and a greek assuming `F/S` is wrong by `S/(S − PV_cash)`
whenever a cash dividend exists. Rather than restate that composition (two copies of the dividend
conventions is how two copies come to disagree — C16/C17), `g` is obtained as **the forward of one
unit of stock paying no cash dividend**, which *is* `g`: one call, no subtraction, exact across all
three conventions, computed by the function that owns them. *(Ruled 0479(a). An earlier
`F(S=1) − F(S=0)` formulation is algebraically identical and wrong in practice —
`EquityUnderlying` rightly refuses a zero spot.)*

**The order of the derivative is the power on that slope.** `∂/∂S = g · ∂/∂F` and
`∂²/∂S² = g² · ∂²/∂F²`, the second with no extra term because an affine forward has `∂²F/∂S² = 0`
exactly. So delta carries `g` and gamma carries `g²` — not `(F/S)²`.

**Vega is not a spot greek and needs its own conversion.** `black_vega` reports `∂price/∂√(V²)`, per
unit of *root variance*, because `black_price` is told a total variance and never `σ` and `T`
separately. The product knows both, so `V² = σ²T` gives `∂√(V²)/∂σ = √T` and the conversion belongs
here.

**Theta and rho are the three-channel greeks, and each needed a DEFINITION before a formula.** The
rate reaches the price through the **discount factor**, through the **forward**, and through the
**present value of every cash dividend**; the textbook one-term closed forms are the degenerate case
where the last two vanish. So:

* **rho is the TOTAL derivative with respect to a parallel shift of the zero curve** — all three
  channels summed, not a single-channel discount-rho. Two of them partly cancel (a higher rate
  discounts harder but grows the forward), which is why the textbook `K·τ·df·Φ(d₋)` is far smaller
  than either term alone;
* **theta is the decay holding the MARKET FIXED** — every year fraction shrinking together while each
  rate stays attached to its own date. That is not the same as leaving a curve's pillar times alone,
  and the difference is measured, not argued: see `market.bump.rolled_to`.

Both are exact for any curve shape and any dividend schedule. What they do **not** cover is a flow
*settling* inside a difference window, which is a discontinuous jump rather than a derivative — the
invariant-6 boundary on the time axis, separated by its own oracle. *(Ruled 0483/0484.)*

Provenance:
  stock:  none — architecture-first
  source: CLAUDE.md §2 (L5 risk); these are derivatives of the Black price this tree already verified
          against its own held source, so no new citation — the price's provenance carries them
  oracle: tests/L5/test_fd_greek_framework.py (delta) and tests/L5/test_analytic_greek_set.py (gamma,
          vega) — each pointwise against an independent scipy-based reference across strikes, the
          parity requirements (gamma and vega identical for call and put), agreement with the finite
          difference at its measured O(h²) rate on the factor each greek differentiates, and
          invariant 6 at the exact boundary with an in-the-money fixture
  crosscheck: QuantLib BlackCalculator delta/gamma/vega — deferred (dev-only tier, §8)
  slice:  tranche 88 — R2.1, delta; tranche 89 — R2.2, gamma and vega; tranche 90 — theta and rho;
          tranche 93 — R2.5, the second order: vanna, volga and the spread's cross-gamma
"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable
from dataclasses import replace
from typing import Concatenate, ParamSpec

from pricebook.foundation.results import PricingFailure
from pricebook.foundation.time_measure import is_historical
from pricebook.market.curve_set import CurveHandle
from pricebook.engine.commodity_spread import spread_total_variance
from pricebook.foundation.distributions import norm_pdf
from pricebook.market.commodity import commodity_forward
from pricebook.market.equity import dividend_forward
from pricebook.models.black import (
    OptionDirection,
    black_delta,
    black_gamma,
    black_price,
    black_vega,
)
from pricebook.models.commodity_spread import CommoditySpreadModel
from pricebook.models.equity_black import EquityBlackModel
from pricebook.products.commodity_spread import CommoditySpreadOption
from pricebook.products.equity_option import EuropeanEquityOption

#: `(forward, total_variance, years, discount, forward_slope)` — everything a greek of this product
#: needs, prepared once. Extracted at its THIRD consumer (delta, gamma, vega), so the rule-of-two is
#: met by a shared shape rather than a shared word: all three read exactly these five quantities.
_Prepared = tuple[float, float, float, CurveHandle, float]

_Rest = ParamSpec("_Rest")


def _on_prepared(
    greek: Callable[Concatenate[EuropeanEquityOption, EquityBlackModel, _Prepared, _Rest], float],
) -> Callable[Concatenate[EuropeanEquityOption, EquityBlackModel, _Rest], float | PricingFailure]:
    """`greek`, called only when `_prepare` produced the quantities it needs (tranche 94, F-11.5).

    `_prepare` answers three ways and all six greeks dispatched on them identically: a
    `PricingFailure` propagates, `None` is **zero** rather than a failure (invariant 6 — a settled
    option is not sensitive, and that is a number), and a tuple is the work. Six hand-written copies
    of that dispatch is §6's rule-of-two five times over, and a copy is where the `None`-is-zero half
    goes missing: it is the branch no ordinary fixture reaches, so a copy that returned `prepared`
    instead of `0.0` would read as working.

    Single-homing it also makes the invariant-6 answer testable **once** instead of six times, which
    is the §4 reachability argument — the branch now has one place a mutation can be aimed at.
    """

    @functools.wraps(greek)
    def with_prepared(
        product: EuropeanEquityOption,
        model: EquityBlackModel,
        *args: _Rest.args,
        **kwargs: _Rest.kwargs,
    ) -> float | PricingFailure:
        prepared = _prepare(product, model)
        if isinstance(prepared, PricingFailure):
            return prepared
        if prepared is None:
            return 0.0
        return greek(product, model, prepared, *args, **kwargs)

    return with_prepared


def equity_option_delta(
    product: EuropeanEquityOption, model: EquityBlackModel
) -> float | PricingFailure:
    """`∂PV/∂S` — exact, not differenced. The slope enters to the first power."""
    return _spot_greek(product, model, black_delta, order=1)


def equity_option_gamma(
    product: EuropeanEquityOption, model: EquityBlackModel
) -> float | PricingFailure:
    """`∂²PV/∂S²` — exact, and the chain rule enters SQUARED.

    Gamma is the same for a call and a put, which is put-call parity rather than a coincidence:
    `call − put = df·N·(F − K)` is *linear* in `F`, so its second derivative vanishes. The oracle
    asserts the two agree rather than leaving a reader to trust that sentence.
    """
    return _spot_greek(product, model, black_gamma, order=2)


@_on_prepared
def equity_option_vega(
    product: EuropeanEquityOption, model: EquityBlackModel, prepared: _Prepared
) -> float:
    """`∂PV/∂σ` — per unit of **volatility**, which `black_vega` is not.

    The `√T` conversion is invisible at `T = 1`, where the two parameterisations agree, so the oracle
    sweeps a maturity away from one year — the degenerate-fixture shape on the time axis rather than
    on a value. Vega is identical for a call and a put, for the same parity reason as gamma: their
    difference does not depend on `σ` at all.
    """
    forward, total_variance, years, discount, _ = prepared
    return (
        discount.df(product.expiry)
        * product.notional.amount
        * black_vega(forward, product.strike, total_variance, product.kind)
        * math.sqrt(years)
    )


@_on_prepared
def _spot_greek(
    product: EuropeanEquityOption,
    model: EquityBlackModel,
    prepared: _Prepared,
    forward_greek: Callable[[float, float, float, OptionDirection], float],
    order: int,
) -> float:
    """`df · N · (∂^order Black/∂F^order) · g^order` — the chain rule for an affine forward."""
    forward, total_variance, _, discount, forward_slope = prepared
    return (
        discount.df(product.expiry)
        * product.notional.amount
        * forward_greek(forward, product.strike, total_variance, product.kind)
        * forward_slope**order
    )


def _prepare(
    product: EuropeanEquityOption, model: EquityBlackModel
) -> _Prepared | PricingFailure | None:
    """The quantities every greek of this product needs, or why it has none.

    `None` means **no sensitivity**, which is a number and not a failure: an expired option is the
    shell's business (invariant 6), checked before any market lookup so a settled trade needs no
    equity data at all. A missing underlying *is* a failure value, because a risk report must never
    read "could not be valued" as "not sensitive".
    """
    market = model.market
    if is_historical(product.expiry, market.valuation_date):
        return None

    underlying = market.equities.get(product.asset)
    if underlying is None:
        return PricingFailure(
            f"no equity data for {product.asset.ticker} in the snapshot, so its greeks are unknown "
            "rather than zero"
        )
    try:
        discount = market.curves.discount(product.notional.currency)
    except KeyError as exc:
        return PricingFailure(f"cannot differentiate the equity option: {exc}")

    years = discount.time_measure.year_fraction(product.expiry)
    forward = dividend_forward(underlying, product.expiry, discount)
    total_variance = model.volatility * model.volatility * years

    # `g`, read off the forward's own definition: the cash term is the only part that is not
    # proportional to spot, so the forward of ONE unit of cash-dividend-free stock IS the slope.
    cash_free = replace(underlying, spot=1.0, dividends=replace(underlying.dividends, cash=()))
    forward_slope = dividend_forward(cash_free, product.expiry, discount)

    return forward, total_variance, years, discount, forward_slope


@_on_prepared
def equity_option_rho(
    product: EuropeanEquityOption, model: EquityBlackModel, prepared: _Prepared
) -> float:
    """`∂PV/∂ε` for a parallel shift `ε` of the zero curve — the TOTAL rho, all three channels.

        ∂PV/∂ε = N · [ −τ·df·Black + df · (∂Black/∂F) · (D·g + τ·F) ],   D ≡ Σ aᵢ tᵢ df(tᵢ)

    Channel by channel: `−τ·df·Black` is the **discounting** (a higher rate is a smaller PV);
    `df·Δ_F·τ·F` is the **forward** (a higher rate grows the forward, since financing the spot costs
    more); and `df·Δ_F·D·g` is the **cash-dividend** channel (a higher rate shrinks each dividend's
    present value, so less is subtracted from the amount that can be financed — raising the forward
    again). The first two have opposite signs and largely cancel, which is why the textbook form is
    so much smaller than either.

    With no cash dividends `D = 0` and this reduces to `N·τ·df·K·Φ(d₋)` for a call — the textbook
    rho, asserted as a reduction rather than assumed.
    """
    forward, total_variance, years, discount, slope = prepared
    underlying = model.market.equities[product.asset]

    # `D` — the rate-weighted present value of the cash dividends, which is the third channel. Each
    # dividend's own year fraction and discount factor, read from the same curve the price uses.
    weighted = math.fsum(
        amount * discount.time_measure.year_fraction(when) * discount.df(when)
        for when, amount in underlying.dividends.cash
        if when <= product.expiry
    )
    undiscounted = black_price(forward, product.strike, total_variance, product.kind)
    delta_f = black_delta(forward, product.strike, total_variance, product.kind)
    df = discount.df(product.expiry)
    return product.notional.amount * (
        -years * df * undiscounted + df * delta_f * (weighted * slope + years * forward)
    )


@_on_prepared
def equity_option_theta(
    product: EuropeanEquityOption, model: EquityBlackModel, prepared: _Prepared
) -> float:
    """`∂PV/∂t` — the one-year-rate decay with the **market held fixed**, so it is negative for a long
    option.

        ∂PV/∂τ = N · [ −z·df·Black + df · ( Δ_F · ∂F/∂τ + vega_√V · σ/(2√τ) ) ]
        ∂F/∂τ  = E·g + F·(z − y − repo),   E ≡ Σ aᵢ z(tᵢ) df(tᵢ)

    and `θ = −∂PV/∂τ`, because calendar time advancing is the year fraction shrinking.

    Three channels again, now in time: the discount factor unwinds at the zero rate `z`; the forward
    grows at `z − y − repo` and loses the financing of each cash dividend as its own horizon shortens
    (`E`); and the **variance itself shrinks**, which is the `σ/(2√τ)` term and the one a rate-only
    derivation forgets. `black_vega` is per unit of *root* variance, which is exactly the
    parameterisation that term needs — no `√T` conversion here, unlike `equity_option_vega`.

    **This is the smooth decay only.** A flow settling inside a difference window is a discontinuous
    drop, not a derivative, and is separated by its own oracle (invariant 6 on the time axis).
    """
    forward, total_variance, years, discount, slope = prepared
    underlying = model.market.equities[product.asset]
    schedule = underlying.dividends

    zero = _zero_rate(discount, years)
    financing = math.fsum(
        amount * _zero_rate(discount, discount.time_measure.year_fraction(when)) * discount.df(when)
        for when, amount in schedule.cash
        if when <= product.expiry
    )
    carry = schedule.continuous_yield + underlying.repo_rate
    forward_drift = financing * slope + forward * (zero - carry)

    df = discount.df(product.expiry)
    undiscounted = black_price(forward, product.strike, total_variance, product.kind)
    delta_f = black_delta(forward, product.strike, total_variance, product.kind)
    vega_root = black_vega(forward, product.strike, total_variance, product.kind)
    d_variance = model.volatility / (2.0 * math.sqrt(years))

    d_pv_d_tau = product.notional.amount * (
        -zero * df * undiscounted + df * (delta_f * forward_drift + vega_root * d_variance)
    )
    return -d_pv_d_tau


def _zero_rate(discount: CurveHandle, years: float) -> float:
    """`z(t) = −ln(df(t))/t`, read through the handle PROTOCOL rather than off a concrete curve.

    `CurveSet` stores curves as `CurveHandle`, which offers discount factors and a time measure and
    deliberately not a zero-rate accessor — a pricer should depend on the shape, not the class. The
    rate is recoverable exactly from the factor (`df = e^{−zt}` by construction), so narrowing to
    `DiscountCurve` to read `zero_rate` would buy nothing and would make these greeks refuse any
    future handle that is not one. A parallel *shift* genuinely has to construct a curve and does
    narrow — see `market.bump.bumped_zero_rates` — but a *read* does not.
    """
    return -math.log(discount.df_at(years)) / years


@_on_prepared
def equity_option_vanna(
    product: EuropeanEquityOption, model: EquityBlackModel, prepared: _Prepared
) -> float:
    """`∂²PV/∂S∂σ` — the same mixed partial whichever order it is taken in, which is its own oracle.

        vanna = N · e^{−qT} · φ(d₊) · √T · (1 − d₊/(σ√T))

    Derived as `∂vega/∂S`, and the `d₊/(σ√T)` term is exactly what a derivation forgetting that `d₊`
    itself depends on the spot would drop — leaving a vanna that looks like vega over spot. The
    oracle differences it **both ways** (a spot bump of vega, a vol bump of delta) and asserts the two
    agree with each other *and* with this form, so a disagreement indicts one of the first-order
    greeks rather than only this one.

    Identical for a call and a put: their difference depends on neither `σ` nor the spot's second
    order, so the mixed partial of the difference vanishes.
    """
    forward, total_variance, years, discount, slope = prepared
    root = math.sqrt(total_variance)
    d_plus = (math.log(forward / product.strike) + 0.5 * total_variance) / root
    return (
        discount.df(product.expiry)
        * product.notional.amount
        * norm_pdf(d_plus)
        * math.sqrt(years)
        * slope
        * (1.0 - d_plus / root)
    )


@_on_prepared
def equity_option_volga(
    product: EuropeanEquityOption, model: EquityBlackModel, prepared: _Prepared
) -> float:
    """`∂²PV/∂σ² = vega · d₊·d₋ / σ` — the vol convexity.

    It vanishes where `d₊d₋ = 0` and changes sign across it, which is why the fixture sits near the
    money rather than at the exact strike where one of them is zero: a greek oracled only at its own
    root cannot see a scale error.
    """
    forward, total_variance, years, discount, _ = prepared
    root = math.sqrt(total_variance)
    d_plus = (math.log(forward / product.strike) + 0.5 * total_variance) / root
    d_minus = d_plus - root
    vega = (
        discount.df(product.expiry)
        * product.notional.amount
        * black_vega(forward, product.strike, total_variance, product.kind)
        * math.sqrt(years)
    )
    return vega * d_plus * d_minus / model.volatility


def spread_cross_gamma(
    product: CommoditySpreadOption, model: CommoditySpreadModel
) -> float | PricingFailure:
    """`∂²V/∂F₁∂F₂` for the commodity spread — the mixed partial across two underlyings.

        ∂²V/∂F₁∂F₂ = −df · N · φ(d₊) / ((F₂ + K)·√v)

    The derivation is short because the spread's variance `v = σ₁² + (wσ₂)² − 2ρσ₁(wσ₂)` depends on
    the vols and the correlation and **not** on either forward: so `V = df·N·Black(F₁, F₂+K, v)` and
    the mixed partial is `df·N·φ(d₊)·∂d₊/∂F₂` with `∂d₊/∂F₂ = −1/((F₂+K)√v)`.

    **Negative for a call, and ρ is load-bearing** — the inverse of T79's timer, where the correlation
    was nearly invisible in the price. Here it enters through `v` and moves the cross-gamma
    measurably, so a mutation dropping the correlation term dies. The fixture carries `ρ ≠ 0` and two
    distinct legs, because either degeneracy would collapse the cross term and hide exactly that.

    **It is the MARGRABE cross-gamma, and a non-zero strike is refused — found by the sweep, not
    assumed.** The derivation above rests on `v` being independent of both forwards, which is true at
    `K = 0` where the Kirk weight is exactly 1. Away from zero the weight is `w(F₂, K)`, so `v`
    depends on `F₂` and the true mixed partial carries an additional `∂v/∂F₂` term this form omits.
    Measured: at `K = 6` on the tranche's fixture the omission is **9.5e-04 relative**, which the
    mixed stencil sees and no `K = 0` fixture could. Rather than ship an approximation with no error
    argument (§4 — nothing lands without a named green oracle), the Kirk case is **refused**; the
    weight is therefore not read here at all, because a parameter pinned to 1 by a guard upstream
    would be surface no test could exercise.

    The same for a call and a put: `call − put` is linear in both forwards, so its mixed partial is
    exactly zero.
    """
    market = model.market
    if is_historical(product.expiry, market.valuation_date):
        return 0.0

    legs = product.legs
    for asset in (legs.long, legs.short):
        if asset not in market.commodities:
            return PricingFailure(
                f"no commodity data for {asset.symbol} in the snapshot, so the spread's cross-gamma "
                "is unknown rather than zero"
            )
    try:
        discount = market.curves.discount(product.notional.currency)
    except KeyError as exc:
        return PricingFailure(f"cannot differentiate the spread option: {exc}")

    forward_long = commodity_forward(market.commodities[legs.long], product.expiry, discount)
    forward_short = commodity_forward(market.commodities[legs.short], product.expiry, discount)
    shifted = forward_short + product.strike
    if shifted <= 0.0:
        return PricingFailure(
            f"the shifted short forward {forward_short} + {product.strike} = {shifted} is "
            "non-positive, so there is no lognormal to differentiate"
        )

    if product.strike != 0.0:
        return PricingFailure(
            f"the spread's cross-gamma is derived for the Margrabe case (zero strike) and this "
            f"option's strike is {product.strike}: away from zero the Kirk weight depends on the "
            "short forward, so the mixed partial carries a term this closed form omits (measured at "
            "9.5e-04 relative). Refused rather than returned as an unbanded approximation"
        )

    years = discount.time_measure.year_fraction(product.expiry)
    # Weight 1.0 explicitly: this is Margrabe by the guard above, so reading `kirk_weight` would be
    # a call whose answer is pinned — surface no test could exercise, which §4 says should not exist.
    total_variance = spread_total_variance(
        model.vol_long, model.vol_short, model.correlation, 1.0, years
    )
    root = math.sqrt(total_variance)
    d_plus = (math.log(forward_long / shifted) + 0.5 * total_variance) / root
    return (
        -discount.df(product.expiry)
        * product.notional.amount
        * norm_pdf(d_plus)
        / (shifted * root)
    )
