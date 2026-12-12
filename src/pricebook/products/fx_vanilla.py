"""The FX European vanilla (L2) - frozen data, prices nothing.

**The first product in the tree whose notional currency is not its payout currency**, and that is
the FX convention rather than an accident: for a pair `base/quote` the payoff `max(S_T - K, 0)` is
quoted in *quote per base*, so a notional of **base** units gives a **quote**-currency premium. A
notional in the quote currency is a different contract - the quanto family - which `__post_init__`
refuses rather than silently converting.

Provenance:
  stock:  none - the stock's FX products postdate its last audited state; only `CurrencyPair` was
          mined (L0), as content and never as structure (§5)
  source: CLARK-2011-FX (docs/references.md) ch 2 - the European FX option: a pair, a strike in the
          pair's quote convention, an expiry, a direction on the base currency
  oracle: tests/L4/test_fx_vanilla.py - the quote-notional refusal here; everything else through
          the engine, since a product that prices nothing has no numerical content of its own
  crosscheck: none - frozen product data, not a numerical convention a library could implement
          differently
  slice:  tranche 109 - FX1: the FX vanilla under Garman-Kohlhagen; the FX arc opens
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from enum import Enum

from pricebook.foundation.money import CurrencyPair, Money


class FXOptionKind(Enum):
    """`omega = +1` (call) or `omega = -1` (put), **on the base currency**.

    Fixing the direction to the *base* currency is the only reading that is unambiguous: an FX
    option is two options seen from two sides - a USDJPY call on USD is a put on JPY - so "call"
    alone names nothing. Tying it to the base matches how a pair is quoted (`base/quote`, one unit
    of base costing some quote), so the direction and the strike convention agree by construction
    rather than by a comment.

    Its own enum, following `EquityOptionKind`'s and `CapFloorKind`'s precedent: each product names
    its own direction, and what they share is the `omega` *shape*, which is why `black_price`
    depends on `OptionDirection` and not on any one of them (§6 - a shared shape, not a shared
    word).
    """

    CALL = "call"
    PUT = "put"

    @property
    def omega(self) -> float:
        return 1.0 if self is FXOptionKind.CALL else -1.0


@dataclass(frozen=True)
class FXVanillaOption:
    """A European option on a currency pair, struck in the pair's quote convention.

    Five fields, at §7's limit and not over it, each constitutive: the pair identifies *both*
    discount curves and the spot, the strike is quote-per-base, the notional is a number of base
    units, and the direction is on the base currency. Prices nothing, per §2 - the covered-interest
    forward and the discounting live in `engine/fx_vanilla.py`.
    """

    pair: CurrencyPair
    strike: float
    expiry: date
    notional: Money
    kind: FXOptionKind

    def __post_init__(self) -> None:
        if not self.strike > 0.0:
            raise ValueError(
                "an FX strike is the price of one base unit in quote terms, so it must be "
                f"positive, got {self.strike}"
            )
        if self.notional.currency != self.pair.base:
            raise ValueError(
                f"{self.pair.name}'s notional is a number of {self.pair.base.code} (the base) and "
                f"its premium is in {self.pair.quote.code} (the quote), but this notional is "
                f"{self.notional.currency.code}: a notional in the quote currency is a quanto, not "
                "this contract scaled"
            )
