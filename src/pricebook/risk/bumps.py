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
  slice:  tranche 89 — R2.2, the model-level bump adapters; tranche 90 — curve and date
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import is_dataclass, replace
from typing import Any, TypeVar, cast

from datetime import timedelta

from pricebook.market.bump import (
    bumped_currency_zero_rates,
    bumped_fx_spot,
    CurveNotBumpable,
    bumped_equity_spot,
    bumped_zero_rates,
    rolled_to,
)
from pricebook.foundation.perturbation import checked_shift
from pricebook.foundation.results import PricingFailure
from pricebook.foundation.money import Currency, CurrencyPair
from pricebook.market.equity import EquityAsset
from pricebook.market.snapshot import MarketSnapshot

#: What `refusal_as_value` returns on the happy path — whatever its caller computes.
_T = TypeVar("_T")


class FactorNotApplicable(TypeError):
    """The model carries no such factor — distinct from the model being broken.

    **Why a named exception rather than a bare `TypeError`.** For a *single* priceable the two cases
    are the same mistake: asking for the vega of something with no volatility is a caller error, and
    raising is right. For a **book** they are not. A swap genuinely has no volatility, and a book
    holding one alongside an option has a perfectly good vega — the swap's contribution to it is
    **zero**, not an error. So the book needs to tell "this factor does not apply to this trade" apart
    from "this model is malformed", and a subclass of `TypeError` does that without changing what any
    existing caller sees (§6: the distinction is needed by a present consumer, not invented for one).

    `risk.book_greeks.where_applicable` is the only thing that catches it, and it catches **only**
    this — never a bare `TypeError`, which would be the catch-what-you-cannot-handle smell the
    writing-time defaults warn about.
    """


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
        market = _market_of(model, "its spot")
        return _rebuilt(model, market=bumped_equity_spot(market, asset, size))

    return bump


def fx_spot_bump(pair: CurrencyPair) -> Callable[[object, float], object]:
    """A bump of `pair`'s FX spot, reaching through the model's own market (§3 invariant 2).

    The exact shape of `equity_spot_bump` — a factory parameterised by the key, because the bump
    needs to name *which* spot and the `Bump` protocol takes only `(model, size)`.
    """

    def bump(model: object, size: float) -> object:
        market = _market_of(model, "its FX spot")
        return _rebuilt(model, market=bumped_fx_spot(market, pair, size))

    return bump


def currency_curve_bump(currency: Currency) -> Callable[[object, float], object]:
    """A shift of **one currency's** curves, leaving every other currency untouched.

    **The FX rho's bump, and a sibling of `curve_bump` rather than an argument on it (§6).** The
    parallel `curve_bump` moves every curve together — one risk factor, the rate environment. This
    moves one, and the entire content of the dual rho is that the domestic and foreign curves move
    **independently**: `r_d` reaches the price by discounting while `r_f` reaches it through the
    covered-interest forward. Folding the two behind a defaulted argument would give one function
    whose meaning changes with its arguments, for two factors that will not diverge together.

    An equity option has one rate and so one rho, which is why nothing before FX4 needed this.
    """

    def bump(model: object, size: float) -> object:
        market = _market_of(model, "its curves")
        return _rebuilt(model, market=bumped_currency_zero_rates(market, currency, size))

    return bump


def volatility_bump(model: object, size: float) -> object:
    """A bump of the model's own `volatility` — the factor that is NOT in the market.

    This is the perturbation that forced the framework's `Bump` to be a model perturbation rather
    than a snapshot one (R2.2): there is no volatility in a `MarketSnapshot` for an
    `EquityBlackModel`, so a vega expressed as a snapshot bump cannot exist. Not a factory, unlike
    the spot bump, because a volatility needs no asset to identify it — the model has exactly one.
    """
    checked_shift(size, "a volatility bump size")
    current = getattr(model, "volatility", None)
    if not isinstance(current, float):
        raise FactorNotApplicable(
            f"{type(model).__name__} carries no float `volatility`, so there is no vol to bump"
        )
    return _rebuilt(model, volatility=current + size)


def curve_bump(model: object, size: float) -> object:
    """A **parallel** shift of every zero curve in the model's market, by `size` in rate units.

    Shape-preserving by construction rather than by care — it delegates to the L1 primitive, which
    keeps each curve's time measure and pillar times and moves only the rates.
    """
    market = _market_of(model, "its curves")
    return _rebuilt(model, market=bumped_zero_rates(market, size))


def valuation_date_bump(model: object, size: float) -> object:
    """The market seen `size` **days** later, otherwise unchanged — the bump theta differences over.

    **`size` is in days, not years, and that is forced by the calendar rather than chosen.** A
    valuation date is a date: there is no snapshot half a day forward, so a difference quotient on
    this axis can only step by whole days. A non-integral size is therefore **refused** instead of
    rounded, because silently rounding `0.5` to `0` would divide a zero price difference by a nonzero
    step and report a confident **zero theta**.

    A consequence worth stating: the quotient this drives is a sensitivity **per day**, so a caller
    wanting the per-year convention multiplies by the day count. The alternative — taking years and
    converting here — buries the same rounding problem one level down.
    """
    checked_shift(size, "a valuation-date bump in days")
    days = round(size)
    if abs(size - days) > 1e-9:
        raise ValueError(
            f"a valuation-date bump must be a whole number of days, not {size} — a snapshot exists "
            "on dates only, and rounding this silently would report a zero theta from a zero step"
        )
    market = _market_of(model, "its valuation date")
    return _rebuilt(model, market=rolled_to(market, market.valuation_date + timedelta(days=days)))


def refusal_as_value(what: str, compute: Callable[[], _T]) -> _T | PricingFailure:
    """`compute()`, with a market that cannot be bumped coming back as a **value** (R3.1).

    Two consumers share this shape — `book_risk` and `scenario_value`, both typed
    `-> … | PricingFailure` — so §6's rule-of-two extracts it rather than leaving two copies of a
    `try`/`except` whose narrowness is the whole point.

    **It catches `CurveNotBumpable` and nothing else, and that narrowness needed an oracle rather
    than a comment.** A bare `except TypeError` here would swallow a malformed *model* — a
    programming error — and report it as a confident "could not be valued", which is the
    catch-what-you-cannot-handle mistake. The mutation sweep found that widening it survived the whole
    suite at both call sites, because nothing supplied a plain `TypeError` to tell the two apart; the
    killer is a model that is not a frozen dataclass, which must still **raise**.

    Single-homing also fixed a reachability problem the sweep exposed: `book_risk` computes the mark
    before any bump, so a malformed model fails pricing there and never reaches a bump — meaning its
    own copy of this `except` could not be discriminated by any input. One home, one killer, both
    sites covered.
    """
    try:
        return compute()
    except CurveNotBumpable as refusal:
        return PricingFailure(f"this book cannot be {what}: {refusal}")

def _market_of(model: object, what: str) -> MarketSnapshot:
    market = getattr(model, "market", None)
    if not isinstance(market, MarketSnapshot):
        raise FactorNotApplicable(
            f"{type(model).__name__} carries no MarketSnapshot, so {what} cannot be bumped — §3 "
            "invariant 2 makes the market the model's own, and a greek has no second way in"
        )
    return market
