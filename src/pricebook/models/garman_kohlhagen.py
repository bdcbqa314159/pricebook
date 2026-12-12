"""Garman-Kohlhagen: a flat lognormal volatility on an FX rate (L3).

Carries the `MarketSnapshot` it was quoted against, per §3 - the engine reaches market data only
through `model.market`, so a model/market mismatch cannot be expressed.

**Its own type rather than reusing `EquityBlackModel`, on the divergence argument `CommodityBlackModel`
already set.** The three are field-for-field identical today - `(MarketSnapshot, float)` - so §6's
rule-of-two has a case to answer, and the answer is the charter's DRY rule: *two similar-looking
blocks that represent different ideas must not be merged; merging them couples things that will
diverge*. FX diverges harder than the commodity did: FX2 puts the volatility in **delta** space
rather than strike space, with the premium-adjusted and unadjusted delta conventions as part of the
model's identity, and FX3's smile is quoted as risk-reversals and butterflies against those deltas -
none of which an equity flat vol will ever carry. Merging now to save six lines would be undone two
tranches on, and the dispatch would meanwhile read "an FX option is priced with an equity model",
which is false.

**What is genuinely shared is reused, and it is the part that matters:** the option formula itself
is `black_price` unchanged (GK *is* Black-76 on the covered-interest forward), and the forward is
`market/fx.py`'s. This model contributes one number.

Provenance:
  stock:  none
  source: CLARK-2011-FX (docs/references.md) ch 2 - Garman-Kohlhagen on an FX rate with two
          interest rates; the option formula is Black (verified since tranche 5) on the CIP forward
  oracle: tests/L4/test_fx_vanilla.py - the non-negative-volatility refusal here; the model's
          content is exercised through every price in that file, and the `r_f -> 0` reduction shows
          it adds no numerical content of its own beyond the vol
  crosscheck: quantlib GarmanKohlagenProcess / BlackConstantVol - deferred to the optional
          QuantLib tier
  slice:  tranche 109 - FX1: the FX vanilla under Garman-Kohlhagen; the FX arc opens
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from pricebook.market.snapshot import MarketSnapshot


@dataclass(frozen=True)
class GarmanKohlhagenModel:
    """A flat lognormal FX volatility, carrying the snapshot it belongs to."""

    market: MarketSnapshot
    volatility: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.volatility) or self.volatility < 0.0:
            raise ValueError(
                f"the volatility must be finite and non-negative, got {self.volatility}"
            )
