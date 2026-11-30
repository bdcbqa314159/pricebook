"""The equity vanilla priced by simulation (L4). R2.3.

The same product, the same market reading and the same invariant-6 boundary as the analytic engine —
only the last step differs, and it returns an estimate rather than a number. That makes this the
tree's first engine whose `PricingResult` carries a **standard error** for an equity product, and
therefore the first priceable a greek can be differenced off while remaining an estimate.

**The projection is §3's, not this engine's invention.** `MonteCarloEstimate` is the L0 statistical
primitive the estimator produces; `PricingResult` is the engine's return. The engine holds the
estimate internally and projects it: `pv = mean × df × notional`, and the standard error likewise,
because scaling an estimate scales its band. The charter spells this out precisely so that an engine
does not return the primitive and leave every caller to convert.

Provenance:
  stock:  none — architecture-first
  source: CLAUDE.md §3.7 and its MonteCarloEstimate→PricingResult projection rule; the simulated
          Black price is `models.black_mc`, verified against the closed form at its own tranche
  oracle: tests/L5/test_mc_estimate_greeks.py — within 4·SE of the closed form, the band scaling with
          the notional, determinism under §3.1, and invariant 6 with an in-the-money expired fixture
  crosscheck: none — the closed-form engine IS the cross-check, and it is exact
  slice:  tranche 91 — R2.3, the MC-priced equity vanilla
"""

from __future__ import annotations

from pricebook.engine.registry import register
from pricebook.foundation.money import Money
from pricebook.foundation.results import PricingFailure, PricingResult
from pricebook.foundation.time_measure import is_historical
from pricebook.market.equity import dividend_forward
from pricebook.models.black_mc import black_mc_price
from pricebook.models.equity_black_mc import EquityBlackMonteCarloModel
from pricebook.products.equity_option import EuropeanEquityOption


@register(EuropeanEquityOption, EquityBlackMonteCarloModel)
def price_european_equity_option_mc(
    product: EuropeanEquityOption, model: EquityBlackMonteCarloModel
) -> PricingResult | PricingFailure:
    """`df(T) · N · E[max(ω(F_T − K), 0)]` by simulation, with the estimate's error projected."""
    market = model.market
    currency = product.notional.currency

    # Invariant 6, checked before any market lookup — identical to the analytic engine's, because it
    # is the same boundary and not a per-engine opinion.
    if is_historical(product.expiry, market.valuation_date):
        return PricingResult(pv=Money(0.0, currency))

    underlying = market.equities.get(product.asset)
    if underlying is None:
        return PricingFailure(f"no equity data for {product.asset.ticker} in the snapshot")
    try:
        discount = market.curves.discount(currency)
    except KeyError as exc:
        return PricingFailure(f"cannot price the equity option by simulation: {exc}")

    years = discount.time_measure.year_fraction(product.expiry)
    forward = dividend_forward(underlying, product.expiry, discount)
    estimated = black_mc_price(
        forward, product.strike, model.volatility * model.volatility * years, product.kind,
        model.config,
    )
    scale = discount.df(product.expiry) * product.notional.amount
    return PricingResult(
        pv=Money(scale * estimated.mean, currency),
        standard_error=scale * estimated.standard_error,
    )
