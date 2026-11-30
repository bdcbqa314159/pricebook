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
from pricebook.models.black_mc import black_mc_payoffs, black_mc_price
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


def per_path_payoffs(
    product: EuropeanEquityOption, model: EquityBlackMonteCarloModel
) -> list[float]:
    """The **undiscounted per-path payoffs** this engine averages — the per-path protocol (T92).

    **The abstraction lives on the engine, not on the greek** (ruled 0492), and that line is the
    design: the engine owns its payoff, so a risk function can difference paths without ever knowing
    what a payoff is. L5 stays payoff-agnostic; L4 keeps its own subject matter.

    It exists because a **book's** Monte-Carlo greek cannot be banded any other way. Quadrature of the
    trade standard errors is wrong in both directions — 4.6× to 20.9× too wide when the trades offset,
    and 0.7× (too *narrow*) when they move together, which is the dangerous direction for a risk
    number. Only the standard error of the **summed per-path differences** is right, and that needs
    the paths. T91 reached past `dispatch` for one engine, which §6 permitted as one consumer; the
    book greek is the second, so the reach becomes an interface.

    The samples are undiscounted and per unit of notional, exactly as the price's internals are: the
    caller applies `df · notional`, which is what makes `price()` the projection of these numbers and
    is asserted as such.
    """
    market = model.market
    if is_historical(product.expiry, market.valuation_date):
        return [0.0] * model.config.paths

    underlying = market.equities.get(product.asset)
    if underlying is None:
        raise KeyError(
            f"no equity data for {product.asset.ticker} in the snapshot, so there are no paths to "
            "generate — a greek banded on an empty series would claim a certainty it does not have"
        )
    discount = market.curves.discount(product.notional.currency)
    years = discount.time_measure.year_fraction(product.expiry)
    forward = dividend_forward(underlying, product.expiry, discount)
    return black_mc_payoffs(
        forward, product.strike, model.volatility * model.volatility * years, product.kind,
        model.config,
    )
