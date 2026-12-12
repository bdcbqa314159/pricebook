"""The FX forward as market data (L1) - covered-interest parity on a spot and two curves.

    F(T) = S0 * DF_foreign(T) / DF_domestic(T)

Market data composed from market data, with no model parameter anywhere in it - the same status as
`market/equity.py`'s dividend forward, and placed at L1 for the same reason. The volatility is the
model's; the forward is not.

**Which curve is which is a fact about the PAIR, never about the curve set.** For `base/quote` the
premium is in the quote currency, so *domestic = quote* and *foreign = base*. Both curves sit in the
same `CurveSet` keyed by `Currency`, so nothing in the market data distinguishes them: only the pair
does. Swap the two and the forward inverts to `S * DF_d / DF_f`, which is a plausible-looking number
and a completely wrong one - the reason this is one named function with a direct oracle rather than
two divisions inlined in the engine.

**Covered-interest parity, not a scalar-rate exponential.** `S*exp((r_d - r_f)T)` is the same thing
only on flat curves; written with the discount factors it is correct on any term structure, and the
flat case is then a special case rather than the only one that works.

Provenance:
  stock:  none
  source: CLARK-2011-FX (docs/references.md) ch 2 - the FX forward and covered-interest parity
  oracle: tests/L4/test_fx_vanilla.py - the forward pinned directly against an independent
          `S*DF_f/DF_d`, with the premise that it sits materially off spot (so a swapped pair of
          curves cannot hide in rounding) and the CIP *direction* asserted: the higher-rate currency
          is at a forward discount
  crosscheck: quantlib fxForward / the FX swap-point conventions - deferred to the optional
          QuantLib tier
  slice:  tranche 109 - FX1: the FX vanilla under Garman-Kohlhagen; the FX arc opens
"""

from __future__ import annotations

from datetime import date

from pricebook.foundation.money import CurrencyPair
from pricebook.market.snapshot import MarketSnapshot


def fx_forward(market: MarketSnapshot, pair: CurrencyPair, delivery: date) -> float:
    """`S0 * DF_foreign(T) / DF_domestic(T)` for `pair` delivering at `delivery`.

    Raises `KeyError` on a missing spot or a missing curve rather than defaulting: an FX forward
    with an assumed spot or an assumed flat curve is a wrong number that looks like a right one.
    The engine turns these into `PricingFailure` values, which is where §3.4 puts that decision.
    """
    try:
        spot = market.fx_spots[pair]
    except KeyError:
        raise KeyError(f"no {pair.name} spot in the snapshot") from None
    domestic = market.curves.discount(pair.quote)
    foreign = market.curves.discount(pair.base)
    return spot * foreign.df(delivery) / domestic.df(delivery)
