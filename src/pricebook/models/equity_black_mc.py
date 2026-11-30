"""Black for an equity vanilla, priced by simulation (L3). R2.3.

The same model as `EquityBlackModel` plus the **one thing a simulation needs that a closed form does
not**: how many paths, and from which seed. It is a separate type rather than an optional field on
the existing one, because a model is the complete statement of how a price is produced (§3) — "Black,
analytically" and "Black, by 20,000 paths from seed 7" are two such statements, and collapsing them
into one type with a nullable config would make `price()` return an estimate or an exact number
depending on a field being set.

**The config lives here, and that is the answer to the config-dispatch question** deferred from R1
(ruled 0488). There is no dispatch knob and no ambient setting: a test asks for few paths and
production for many by constructing the model they want, exactly as either chooses a market through
`model.market`. The engine reaches the config the same way it reaches market data — through the model
— so nothing extra is threaded through `price()`, and the greek framework passes nothing either.

Provenance:
  stock:  none — architecture-first
  source: CLAUDE.md §3 (the model carries everything the engine needs, and §3.7 — an estimate carries
          its error); the simulated Black price itself is `models.black_mc`, verified against the
          closed form at its own tranche
  oracle: tests/L5/test_mc_estimate_greeks.py — the price inside its own band of the closed form, the
          SE present where the exact model's is `None`, determinism, and the path count reaching the
          engine observably as the band it buys
  crosscheck: none — the model is data; its simulated price is cross-checked against `black_price`
  slice:  tranche 91 — R2.3, the MC-priced equity vanilla
"""

from __future__ import annotations

from dataclasses import dataclass

from pricebook.market.snapshot import MarketSnapshot
from pricebook.models.black_mc import MonteCarloConfig


@dataclass(frozen=True)
class EquityBlackMonteCarloModel:
    """Black with a simulation budget: the market, the volatility, and the paths and seed."""

    market: MarketSnapshot
    volatility: float
    config: MonteCarloConfig
