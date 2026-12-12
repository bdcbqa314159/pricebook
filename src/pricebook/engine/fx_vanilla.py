"""The European FX option engine (L4) - the covered-interest forward, then verified Black.

Deliberately thin, exactly as `engine/equity_vanilla.py` is: the FX content of a vanilla is **the
forward and the choice of discount curve**, not the option formula. Once `F(T) = S*DF_f/DF_d` is
right, the price is Black's, and Black has been verified since tranche 5. An engine that re-derived
the option formula with two rates folded inside would be a second transcription of something
already proved, with its own chance of being wrong.

**The one convention that must be exactly right.** For a pair `base/quote` the premium is in the
quote currency, so **domestic = quote** and **foreign = base**: `DF_domestic = curves.discount(quote)`
discounts, `DF_foreign = curves.discount(base)` enters the forward, and the notional is a number of
**base** units while the PV is in the **quote** currency. Getting it backwards inverts the forward,
which is what the measure-symmetry oracle is built to catch.

Provenance:
  stock:  none
  source: CLARK-2011-FX (docs/references.md) ch 2 - the European FX option under
          Garman-Kohlhagen; covered-interest parity for the forward
  oracle: tests/L4/test_fx_vanilla.py - the GK closed form transcribed independently in the
          source's own `d+-` shape (so the anchor is the forward, not `black_price`); FX put-call
          parity, which carries the FOREIGN discount on the spot term and is model-free; the
          **domestic/foreign measure symmetry**, which has no equity analogue and is what catches a
          swapped pair; the `r_f -> 0` reduction to equity Black with an `r_f != 0` companion;
          invariant 6 on a straddling, in-the-money fixture; and each refusal naming which input is
          missing
  crosscheck: quantlib AnalyticEuropeanEngine on a GarmanKohlagenProcess - deferred to the optional
          QuantLib tier
  slice:  tranche 109 - FX1: the FX vanilla under Garman-Kohlhagen; the FX arc opens
"""

from __future__ import annotations

from pricebook.engine.registry import register
from pricebook.foundation.money import Money
from pricebook.foundation.results import PricingFailure, PricingResult
from pricebook.foundation.time_measure import is_historical
from pricebook.market.fx import fx_forward
from pricebook.models.black import black_price
from pricebook.models.garman_kohlhagen import GarmanKohlhagenModel
from pricebook.products.fx_vanilla import FXVanillaOption


@register(FXVanillaOption, GarmanKohlhagenModel)
def price_fx_vanilla_option(
    product: FXVanillaOption, model: GarmanKohlhagenModel
) -> PricingResult | PricingFailure:
    """`DF_domestic(T) * N_base * Black(F(T), K, sigma^2 T, omega)`, in the QUOTE currency."""
    market = model.market
    premium_currency = product.pair.quote

    # Invariant 6: a settled option is the shell's business, PV 0, checked before any market lookup
    # so an expired trade needs no FX data at all. The zero carries the PAYOUT currency - the
    # settled path must not be the one place the base/quote convention is dropped.
    if is_historical(product.expiry, market.valuation_date):
        return PricingResult(pv=Money(0.0, premium_currency))

    try:
        forward = fx_forward(market, product.pair, product.expiry)
        domestic = market.curves.discount(premium_currency)
    except KeyError as exc:
        return PricingFailure(f"cannot price the {product.pair.name} option: {exc}")

    years = domestic.time_measure.year_fraction(product.expiry)
    total_variance = model.volatility * model.volatility * years
    undiscounted = black_price(forward, product.strike, total_variance, product.kind)
    return PricingResult(
        pv=Money(
            domestic.df(product.expiry) * product.notional.amount * undiscounted,
            premium_currency,
        )
    )
