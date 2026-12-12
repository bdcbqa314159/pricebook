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
  slice:  tranche 109 - FX1: the FX vanilla under Garman-Kohlhagen; the FX arc opens;
          tranche 111 - FX2 adds `FXForwardTerms`, the bundle the delta conventions read
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from pricebook.foundation.money import CurrencyPair
from pricebook.market.snapshot import MarketSnapshot


@dataclass(frozen=True)
class FXForwardTerms:
    """The forward rate and the two discount factors it rests on, for one delivery date.

    **Compelled bundling, which §6 calls vocabulary rather than abstraction.** An FX delta needs the
    forward *and* both discount factors (the pips spot delta carries `DF_f`, the percentage spot
    delta carries `DF_d`), so a convention function taking them loose is at six arguments before
    the strike and the direction arrive - over §7's limit, and §7 says the answer to that is a
    frozen value object, never a raised limit.

    **The spot is DERIVED, not carried.** `S0 = F * DF_d / DF_f` is covered-interest parity read
    backwards, so storing it as a fourth field would be a second copy of a number already here -
    and two copies can disagree, which is the one failure a frozen bundle is supposed to make
    impossible. Three fields, and the fourth quantity anyone wants is a property.

    Market data, no model parameter: the volatility arrives separately, from the model.
    """

    rate: float
    df_domestic: float
    df_foreign: float

    @property
    def spot(self) -> float:
        """`S0 = F * DF_domestic / DF_foreign` - CIP inverted."""
        return self.rate * self.df_domestic / self.df_foreign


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


def fx_forward_terms(
    market: MarketSnapshot, pair: CurrencyPair, delivery: date
) -> FXForwardTerms:
    """`pair`'s forward and both discount factors at `delivery`, from the snapshot.

    **Composed from `fx_forward` rather than re-deriving the rate.** The rate is the quantity
    tranche 109 oracled against covered-interest parity, and a second derivation here would be a
    second chance to get the domestic/foreign assignment backwards - the one error this arc's
    oracles exist to catch. So there is one forward in the tree and this bundles it with the
    discounting the delta conventions need.
    """
    return FXForwardTerms(
        rate=fx_forward(market, pair, delivery),
        df_domestic=market.curves.discount(pair.quote).df(delivery),
        df_foreign=market.curves.discount(pair.base).df(delivery),
    )
