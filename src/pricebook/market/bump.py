"""Perturbing a market factor (L1) — a bump produces a NEW snapshot, never a mutated one. R2.1.

The `MarketSnapshot` is frozen by design (§3.3), which makes a scenario or a greek a **reprice
against a different snapshot** rather than a mutate-and-restore. That is not a constraint the bump
works around; it is the reason the bump is three lines and has no cleanup path to get wrong. R1.5
built a shocked snapshot by hand to demonstrate the idea; this is the primitive, and its central
obligation is **isolation** — the base a difference is taken around must be untouched afterwards,
because every number measured from a drifting base is wrong in a way that surfaces months later.

**One factor, and only one.** `bumped_equity_spot` is the single bump R2.1 needs to anchor the
finite-difference framework (§6: the vol and curve bumps arrive with the greeks that consume them,
R2.2, not as a speculative set of hooks now).

Provenance:
  stock:  none — architecture-first
  source: CLAUDE.md §2 (L1 market data, immutable) and §3.3 (nothing is mutated), which together
          make a perturbation a constructor rather than an edit
  oracle: tests/L1/test_bump.py — the shift itself, the base left bit-identical, every other asset
          and field riding through, and the refusals (an unknown asset, a non-finite size)
  crosscheck: none — a frozen-snapshot constructor; no library has an equivalent to compare against
  slice:  tranche 88 — R2.1, the bump primitive
"""

from __future__ import annotations

import math
from dataclasses import replace

from pricebook.market.equity import EquityAsset
from pricebook.market.snapshot import MarketSnapshot


def bumped_equity_spot(
    market: MarketSnapshot, asset: EquityAsset, size: float
) -> MarketSnapshot:
    """`market` with `asset`'s spot shifted by `size` — everything else identical.

    A **negative** size shifts down, so one function serves both arms of a central difference rather
    than two near-duplicates that could disagree.

    Both refusals raise rather than returning a value, and that is deliberate: §3.4's
    failure-is-a-value rule governs `price()`, while a market-data constructor handed a key it does
    not carry is the `Money` currency-mixing case, where the house convention is to raise. A silent
    no-op would be worse than either — it reads downstream as a **zero greek**, which is a number,
    and the wrong one.
    """
    if not math.isfinite(size):
        raise ValueError(f"a bump size must be finite, not {size}")
    underlying = market.equities.get(asset)
    if underlying is None:
        raise KeyError(
            f"cannot bump {asset.ticker}: the snapshot carries no equity data for it, and bumping "
            "an absent factor would report a zero sensitivity rather than an error"
        )
    return replace(
        market,
        equities={**market.equities, asset: replace(underlying, spot=underlying.spot + size)},
    )
