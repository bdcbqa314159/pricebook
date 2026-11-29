"""Analytic greeks of a priced product (L5) — the EXACT targets a finite difference answers to. R2.1.

Where the price is a closed form, its derivative is one too, and that makes it the **exact** anchor
rather than a tolerance: the finite-difference framework converges to this number at a measured
`O(h²)` rate, and the rate is what catches a wrong difference scheme. One greek here — the equity
option's spot delta, the one R2.1 needs to anchor the framework; the set (gamma, vega, theta, rho)
arrives at R2.2 (§6: nothing speculative).

**The chain rule is where the work is, and `∂F/∂S` is NOT `F/S`.** `models.black.black_delta` gives
`∂Black/∂F`; the product's delta is `df(T) · N · ∂Black/∂F · ∂F/∂S`. The forward is
`F = (S − PV_cash) · Π(1−rate) · e^{−(q+repo)T} / df(T)` — **affine** in spot, not proportional, so
with a cash dividend the slope is the growth factor alone and a delta assuming `F/S` is wrong by
`S/(S − PV_cash)`. Rather than re-derive that factor (and duplicate the dividend conventions, which
is how two copies come to disagree), the slope is read off the affinity itself: **`∂F/∂S = F(S=1) −
F(S=0)`**, exact in exact arithmetic for all three conventions at once, computed by the one function
that owns them.

With no dividends the whole thing collapses to the textbook `e^{−qT}Φ(d₁)`, because `df · ∂F/∂S` is
`e^{−qT}` exactly — the discount curve cancels, which is a useful structural check on the composition
and is asserted as such.

Provenance:
  stock:  none — architecture-first
  source: CLAUDE.md §2 (L5 risk); the analytic greek is the derivative of the Black price this tree
          already verified against its own held source, so no new citation (the price's own
          provenance carries it)
  oracle: tests/L5/test_fd_greek_framework.py — pointwise against an independent scipy-based
          reference across strikes, put-call parity on delta (a requirement that survives a shared
          transcription error), bounds and monotonicity, invariant 6 at the exact boundary, and
          agreement with the finite difference in the dividend case where the slope is not `F/S`
  crosscheck: QuantLib BlackCalculator delta — deferred (dev-only tier, §8)
  slice:  tranche 88 — R2.1, the first analytic-anchored greek
"""

from __future__ import annotations

from dataclasses import replace

from pricebook.foundation.results import PricingFailure
from pricebook.foundation.time_measure import is_historical
from pricebook.market.equity import dividend_forward
from pricebook.models.black import black_delta
from pricebook.models.equity_black import EquityBlackModel
from pricebook.products.equity_option import EuropeanEquityOption


def equity_option_delta(
    product: EuropeanEquityOption, model: EquityBlackModel
) -> float | PricingFailure:
    """`∂PV/∂S` for a European equity option under Black — exact, not differenced.

    The guards mirror the pricer's, in the same order and for the same reasons: an expired option is
    the shell's business and has **no sensitivity**, which is a `0.0` and not a failure (invariant 6
    on the greek path, checked before any market lookup); a missing underlying is a failure *value*,
    because a risk report must not read "could not be valued" as "not sensitive".
    """
    market = model.market
    if is_historical(product.expiry, market.valuation_date):
        return 0.0

    underlying = market.equities.get(product.asset)
    if underlying is None:
        return PricingFailure(
            f"no equity data for {product.asset.ticker} in the snapshot, so its delta is unknown "
            "rather than zero"
        )
    try:
        discount = market.curves.discount(product.notional.currency)
    except KeyError as exc:
        return PricingFailure(f"cannot differentiate the equity option: {exc}")

    years = discount.time_measure.year_fraction(product.expiry)
    forward = dividend_forward(underlying, product.expiry, discount)
    total_variance = model.volatility * model.volatility * years

    # `∂F/∂S`, read off the forward's own definition rather than restated. `F = (S − c)·g`, so the
    # slope is the growth factor `g` alone — and `g` is what the forward of **one unit of stock
    # paying no cash dividend** evaluates to, since the cash term is the only part that is not
    # proportional to spot. One call, no subtraction (so no cancellation), exact for the cash,
    # proportional and continuous conventions at once, and computed by the single function that owns
    # them: a second copy of the dividend composition is how two copies come to disagree (C16/C17).
    #
    # The earlier formulation `F(S=1) − F(S=0)` is algebraically the same thing and is wrong in
    # practice — `EquityUnderlying` rightly refuses a zero spot, which is the guard working.
    cash_free = replace(underlying, spot=1.0, dividends=replace(underlying.dividends, cash=()))
    forward_slope = dividend_forward(cash_free, product.expiry, discount)

    sensitivity = (
        discount.df(product.expiry)
        * product.notional.amount
        * black_delta(forward, product.strike, total_variance, product.kind)
        * forward_slope
    )
    return sensitivity
