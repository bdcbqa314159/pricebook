"""Model perturbations (L5) — the adapters the finite-difference framework differences over. R2.2.

A greek bumps a **factor**, and the tree keeps factors in two different places: the market
(`spot`, the discount curve) and the model (`volatility`). That is not an inconsistency to paper
over — a volatility is a *model parameter*, a calibration output, while a spot is an *observable* —
so the perturbation type has to reach both, and these adapters are what make the framework's single
`Bump` shape serve either.

Each one returns a **new model**, never a mutated one: the market half rebuilds the snapshot through
the L1 primitive and then the model around it, and the model half replaces one field. §3 invariant 3
makes every model a frozen dataclass, which is what makes `replace` the whole implementation.

Provenance:
  stock:  none — architecture-first
  source: CLAUDE.md §2 (L5 risk, consuming L3 models and L1 market) and §3 invariants 2-3 — the
          model carries its market and nothing is mutated, which is what makes a bump a constructor
  oracle: tests/L5/test_analytic_greek_set.py — each bump moving exactly its own factor, leaving the
          model and snapshot it was handed untouched, and driving the FD greek to the analytic target
  crosscheck: none — frozen-model constructors
  slice:  tranche 89 — R2.2, the model-level bump adapters
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import is_dataclass, replace
from typing import Any, cast

from pricebook.market.bump import bumped_equity_spot
from pricebook.market.equity import EquityAsset
from pricebook.market.snapshot import MarketSnapshot


def _rebuilt(model: object, **changes: object) -> object:
    """`model` with `changes` applied — a new frozen instance, never a mutation.

    `model` is `object` because this tree has **no `Priceable` protocol**, a deliberate standing
    decision (recorded in `products/trade.py` and `risk/__init__.py`): the models share no base
    class, only the §3 contract. So the dataclass-ness `replace` needs is a runtime fact, checked
    here rather than asserted by a type, and the `cast` says only that. Nothing is silenced — a
    non-dataclass model raises with its own message.
    """
    if not is_dataclass(model) or isinstance(model, type):
        raise TypeError(
            f"{type(model).__name__} is not a frozen dataclass instance, so it cannot be rebuilt "
            "around a bumped factor — §3 invariant 3 makes every model one, and the alternative "
            "(mutating the model in place) is what invariant 3 exists to forbid"
        )
    # No "does the model have this field?" check, deliberately — it was written and then DELETED,
    # because the sweep showed it unreachable (§4's third survivor kind: an untestable branch is
    # surface that should not exist). Both callers validate the factor they are about to bump before
    # getting here — `volatility_bump` requires a float `volatility`, `equity_spot_bump` a real
    # `MarketSnapshot` — and `dataclasses.replace` raises its own clear `TypeError` for an unknown
    # field anyway. The guard could only have fired for a model that had the attribute without
    # having the field, which no §3 model can be.
    return replace(cast(Any, model), **changes)


def equity_spot_bump(asset: EquityAsset) -> Callable[[object, float], object]:
    """A bump of `asset`'s spot, reaching through the model's own market (§3 invariant 2)."""

    def bump(model: object, size: float) -> object:
        market = getattr(model, "market", None)
        if not isinstance(market, MarketSnapshot):
            raise TypeError(
                f"{type(model).__name__} carries no MarketSnapshot, so its spot cannot be bumped — "
                "§3 invariant 2 makes the market the model's own, and a greek has no second way in"
            )
        return _rebuilt(model, market=bumped_equity_spot(market, asset, size))

    return bump


def volatility_bump(model: object, size: float) -> object:
    """A bump of the model's own `volatility` — the factor that is NOT in the market.

    This is the perturbation that forced the framework's `Bump` to be a model perturbation rather
    than a snapshot one (R2.2): there is no volatility in a `MarketSnapshot` for an
    `EquityBlackModel`, so a vega expressed as a snapshot bump cannot exist. Not a factory, unlike
    the spot bump, because a volatility needs no asset to identify it — the model has exactly one.
    """
    if not math.isfinite(size):
        raise ValueError(f"a volatility bump size must be finite, not {size}")
    current = getattr(model, "volatility", None)
    if not isinstance(current, float):
        raise TypeError(
            f"{type(model).__name__} carries no float `volatility`, so there is no vol to bump"
        )
    return _rebuilt(model, volatility=current + size)
