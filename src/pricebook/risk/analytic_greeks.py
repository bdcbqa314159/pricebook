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

**What is NOT here: theta and rho.** Their textbook forms are one-liners only in a restricted regime
— a flat curve and no cash dividends — while in this tree's general market `r` enters the price
through the discount factor *and* through the forward *and* through the present value of each cash
dividend. They are their own tranche, with the Black–Scholes PDE as the cross-greek oracle that
pins them jointly (raised at build, 0480's pre-authorised split).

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
  slice:  tranche 88 — R2.1, the first analytic-anchored greek; tranche 89 — R2.2, gamma and vega
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import replace

from pricebook.foundation.results import PricingFailure
from pricebook.foundation.time_measure import is_historical
from pricebook.market.curve_set import CurveHandle
from pricebook.market.equity import dividend_forward
from pricebook.models.black import OptionDirection, black_delta, black_gamma, black_vega
from pricebook.models.equity_black import EquityBlackModel
from pricebook.products.equity_option import EuropeanEquityOption

#: `(forward, total_variance, years, discount, forward_slope)` — everything a greek of this product
#: needs, prepared once. Extracted at its THIRD consumer (delta, gamma, vega), so the rule-of-two is
#: met by a shared shape rather than a shared word: all three read exactly these five quantities.
_Prepared = tuple[float, float, float, CurveHandle, float]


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


def equity_option_vega(
    product: EuropeanEquityOption, model: EquityBlackModel
) -> float | PricingFailure:
    """`∂PV/∂σ` — per unit of **volatility**, which `black_vega` is not.

    The `√T` conversion is invisible at `T = 1`, where the two parameterisations agree, so the oracle
    sweeps a maturity away from one year — the degenerate-fixture shape on the time axis rather than
    on a value. Vega is identical for a call and a put, for the same parity reason as gamma: their
    difference does not depend on `σ` at all.
    """
    prepared = _prepare(product, model)
    if isinstance(prepared, PricingFailure):
        return prepared
    if prepared is None:
        return 0.0
    forward, total_variance, years, discount, _ = prepared
    return (
        discount.df(product.expiry)
        * product.notional.amount
        * black_vega(forward, product.strike, total_variance, product.kind)
        * math.sqrt(years)
    )


def _spot_greek(
    product: EuropeanEquityOption,
    model: EquityBlackModel,
    forward_greek: Callable[[float, float, float, OptionDirection], float],
    order: int,
) -> float | PricingFailure:
    """`df · N · (∂^order Black/∂F^order) · g^order` — the chain rule for an affine forward."""
    prepared = _prepare(product, model)
    if isinstance(prepared, PricingFailure):
        return prepared
    if prepared is None:
        return 0.0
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
