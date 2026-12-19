"""Perturbing a market factor (L1) — a bump produces a NEW snapshot, never a mutated one. R2.1.

The `MarketSnapshot` is frozen by design (§3.3), which makes a scenario or a greek a **reprice
against a different snapshot** rather than a mutate-and-restore. That is not a constraint the bump
works around; it is the reason the bump is three lines and has no cleanup path to get wrong. R1.5
built a shocked snapshot by hand to demonstrate the idea; this is the primitive, and its central
obligation is **isolation** — the base a difference is taken around must be untouched afterwards,
because every number measured from a drifting base is wrong in a way that surfaces months later.

**One factor per function, each arriving with the greek that consumes it** (§6): the spot at R2.1,
the zero curve and the valuation date at T90, with rho and theta. The volatility is **not** here and
cannot be — it is a model field, not market data, which is what widened the framework's `Bump` to a
model perturbation at R2.2.

Provenance:
  stock:  none — architecture-first
  source: CLAUDE.md §2 (L1 market data, immutable) and §3.3 (nothing is mutated), which together
          make a perturbation a constructor rather than an edit
  oracle: tests/L1/test_bump.py — the shift itself, the base left bit-identical, every other asset
          and field riding through, and the refusals (an unknown asset, a non-finite size)
  crosscheck: none — a frozen-snapshot constructor; no library has an equivalent to compare against
  slice:  tranche 88 — R2.1, the spot bump; tranche 90 — the curve and valuation-date bumps;
          tranche 92 — the single-pillar (key-rate) bump
"""

from __future__ import annotations

from dataclasses import replace

from datetime import date

from pricebook.foundation.money import Currency, CurrencyPair
from pricebook.market.curve import DiscountCurve
from pricebook.market.curve_set import CurveSet
from pricebook.market.equity import EquityAsset
from pricebook.market.snapshot import MarketSnapshot
from pricebook.foundation.time_measure import TimeMeasure
from pricebook.foundation.perturbation import checked_shift


class CurveNotBumpable(TypeError):
    """This *market* cannot be bumped — distinct from a *factor* the model does not carry.

    **Why a named exception rather than the bare `TypeError` this used to raise, and why not
    `FactorNotApplicable` (R3.1).** The two conditions look alike and must not be merged:

    * `risk.bumps.FactorNotApplicable` — the model has no such factor. A swap genuinely has no
      volatility, so its contribution to a book's vega is **zero**, and `where_applicable` turns that
      into the identity perturbation so the arithmetic says the right thing with no special case.
    * `CurveNotBumpable` — the curve handle carries no zero-rate pillars, so there is no bumped market
      to price against at all. **No contribution is computable**, and the only honest answer is a
      refusal.

    Raising `FactorNotApplicable` here would therefore be a silent-zero defect: `where_applicable`
    catches it and returns the model unchanged, so a malformed market would report a confident `0`
    sensitivity — the "number where a refusal belongs" shape that F-11.6 fixed one function over.
    Measured before choosing, not assumed.

    A subclass of `TypeError` so every pre-existing `pytest.raises(TypeError)` oracle stays green, and
    a **sibling** of `FactorNotApplicable` rather than a parent or child, so neither `except` clause
    can catch the other by accident. L5's `book_risk` converts it into a returned `PricingFailure` at
    its own boundary, because a function advertising `| PricingFailure` makes §3.4's
    failure-is-a-value promise and must keep it; the raise stays loud *here*, where a non-bumpable
    handle reaching a bump primitive is a malformed market rather than an expected outcome.
    """

class AssetNotInMarket(KeyError):
    """The snapshot carries no data for this asset — a THIRD absence, distinct from the other two.

    **Why a third exception rather than reusing either (T103, re-audit #12's F-12.7).** Three things
    can be absent when a factor is perturbed, and collapsing any two of them loses a distinction the
    risk layer needs:

    * `risk.bumps.FactorNotApplicable` — the *model* has no such **field**. A swap has no volatility,
      so its vega contribution is zero and `where_applicable` makes the arithmetic say so.
    * `CurveNotBumpable` — the *market* carries a curve handle with no pillars to shift. Nothing is
      computable, so the only honest answer is a refusal.
    * `AssetNotInMarket` — the *market* has no data for this **asset**. For a single trade that is a
      malformed request and must stay loud (R2.1 pins it); for a **book**, a trade whose model never
      heard of the shocked asset has genuinely zero exposure to it, exactly like the absent-field case,
      so the book tolerates it per trade and only refuses when nothing accepts.

    The capstone found this by failing: the base path *returned* a `PricingFailure` while the shocked
    path *raised* `KeyError`, and `scenario_pnl`'s base early-return was the only thing shielding
    callers from the raise — uncovered by any test, which is why re-audit #12's mutation of that early
    return survived.

    **A subclass of `KeyError`** — not of `TypeError` like its two siblings — because that is what the
    absent-asset site already raised, so every pre-existing `pytest.raises(KeyError)` oracle stays
    green and R2.1's loudness is unchanged. It is a *sibling* of the other two, never a parent or
    child: no `except` clause for one may catch another by accident, which is the property that keeps
    the three absences separable at the risk layer.
    """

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
    checked_shift(size, "a bump size")
    underlying = market.equities.get(asset)
    if underlying is None:
        raise AssetNotInMarket(
            f"cannot bump {asset.ticker}: the snapshot carries no equity data for it, and bumping "
            "an absent factor would report a zero sensitivity rather than an error"
        )
    return replace(
        market,
        equities={**market.equities, asset: replace(underlying, spot=underlying.spot + size)},
    )


def bumped_fx_spot(market: MarketSnapshot, pair: CurrencyPair, size: float) -> MarketSnapshot:
    """`market` with `pair`'s FX spot shifted by `size` — everything else identical.

    The exact sibling of `bumped_equity_spot`, and separate from it for the reason §6 gives: an
    equity spot and an FX spot are different market objects keyed differently (an asset vs a
    currency pair), so merging them would couple two stores that share a word and not a shape.

    Refuses an absent pair rather than no-op'ing, because a silent no-op reads downstream as a
    **zero delta** — a number, and the wrong one (the `bumped_equity_spot` reasoning verbatim).
    """
    checked_shift(size, "an FX spot bump")
    if pair not in market.fx_spots:
        raise AssetNotInMarket(
            f"no {pair.name} spot in the snapshot, so it cannot be bumped - a market-data "
            "constructor handed a key it does not carry raises rather than returning an unbumped "
            "market, which would read as a zero delta"
        )
    return replace(market, fx_spots={**market.fx_spots, pair: market.fx_spots[pair] + size})


def bumped_currency_zero_rates(
    market: MarketSnapshot, currency: Currency, shift: float
) -> MarketSnapshot:
    """`market` with **one currency's** curves shifted by `shift` — the others untouched.

    **A sibling of `bumped_zero_rates`, not a parameter on it, and the reason is §6's DRY rule: they
    are different ideas.** A parallel shift of *every* curve is one risk factor — the rate
    environment moving together — and the existing function means exactly that, deliberately
    including projection curves because "a parallel shift that moved discounting and not forwards is
    not a parallel shift of anything". A **single-currency** shift is a different factor: it is the
    FX rho, where the whole content is that the domestic and foreign curves move *independently*.
    Folding one into the other behind a defaulted argument would make a function whose meaning
    changes with its arguments, and the two will not diverge together.

    Shape-preserving by the same delegation, and projection curves for that currency move with it —
    for the same reason the parallel version moves them.
    """
    checked_shift(shift, "a curve shift")
    curves = market.curves
    return replace(
        market,
        curves=CurveSet(
            {
                key: (_shifted(curve, shift, key) if key.currency == currency else curve)
                for key, curve in curves.curves.items()
            },
            survivals=curves.survivals,
            projections={
                key: (_shifted(curve, shift, key) if key.currency == currency else curve)
                for key, curve in curves.projections.items()
            },
        ),
    )


def bumped_zero_rates(market: MarketSnapshot, shift: float) -> MarketSnapshot:
    """`market` with every discount curve's zero rates shifted by `shift` — a PARALLEL shift.

    The shift is **shape-preserving by construction**, not by care: it delegates to
    `DiscountCurve.bumped`, which keeps the time measure and the pillar times and moves only the
    rates, so the interpolation a curve performs is identical before and after. A bump that rebuilt
    the curve from some other representation could change the interpolation rather than the level,
    and the oracle asserts the pillar-by-pillar difference is exactly `shift` so that cannot pass.

    Projection curves are shifted too. Leaving them behind would make a "parallel shift" move the
    discounting and not the forwards, which is not a parallel shift of anything.
    """
    checked_shift(shift, "a curve shift")
    curves = market.curves
    return replace(
        market,
        curves=CurveSet(
            {key: _shifted(curve, shift, key) for key, curve in curves.curves.items()},
            survivals=curves.survivals,
            projections={
                key: _shifted(curve, shift, key) for key, curve in curves.projections.items()
            },
        ),
    )


def _shifted(curve: object, shift: float, key: object) -> DiscountCurve:
    """A zero-rate curve shifted in parallel — narrowing, because a shift must CONSTRUCT a curve.

    `CurveSet` stores `CurveHandle`, which offers discount factors and not the pillar rates a
    parallel shift moves. A *read* needs no narrowing (the rate is recoverable from the factor), but
    building the shifted curve does, so a handle that is not a zero-rate curve is **refused** rather
    than silently left unshifted — which would make a "parallel shift" move some curves and not
    others, and report a rho for a book it had only partly bumped.
    """
    if not isinstance(curve, DiscountCurve):
        raise CurveNotBumpable(
            f"the curve at {key} is a {type(curve).__name__}, which carries no zero-rate pillars to "
            "shift in parallel — leaving it unshifted would report a rho from a partly-bumped market"
        )
    return curve.bumped(shift)


def rolled_to(market: MarketSnapshot, valuation_date: date) -> MarketSnapshot:
    """`market` seen from a different valuation date, **with the market itself unchanged**.

    This is the bump theta needs, and which construction counts as "unchanged" is the whole question
    — measured rather than chosen (T90). A zero curve is stored as rates against *year fractions from
    its anchor*, so moving the anchor has two readings:

    * **re-anchor only**, leaving the pillar times alone. The rates then attach to a *time to
      maturity*, so a dated cashflow slides along the curve as the date moves. Measured against the
      textbook theta on a sloped curve: **7.7% off** — because that slide is roll-down, which is
      carry, not decay.
    * **shift the pillar times with the anchor**, so every rate stays attached to its own *date*.
      Measured: matches the textbook theta to **8.6e-07** (the difference quotient's own truncation)
      on both a flat and a sloped curve.

    The second is what "holding the market fixed" means for a dated cashflow, so it is what this
    does, and the identity it satisfies is exact: **`new.zero_rate(t) == old.zero_rate(t + Δ)`** for
    every `t ≥ 0`. On a flat curve the two readings coincide, which is why the textbook never has to
    choose and why a flat-curve fixture could not have told them apart.

    The front pillar is **interpolated, not clamped**. Shifting forward pushes `t = 0` negative, and
    simply pinning the old front rate at zero leaves the curve wrong by up to 1.6e-05 in rate across
    the short end; dropping the expired pillars and reading a fresh `t = 0` rate off the *old* curve
    makes the identity above hold exactly instead of approximately.

    Fixings, equities, commodities and skews ride through untouched — they are dated observations,
    and a date change does not revise them.
    """
    curves = market.curves
    return replace(
        market,
        valuation_date=valuation_date,
        curves=CurveSet(
            {
                key: _rolled_curve(curve, valuation_date, key)
                for key, curve in curves.curves.items()
            },
            survivals=curves.survivals,
            projections={
                key: _rolled_curve(curve, valuation_date, key)
                for key, curve in curves.projections.items()
            },
        ),
    )


def _rolled_curve(curve: object, valuation_date: date, key: object = None) -> DiscountCurve:
    """The same curve re-expressed from `valuation_date`: `new.zero_rate(t) == old.zero_rate(t + Δ)`."""
    if not isinstance(curve, DiscountCurve):
        raise CurveNotBumpable(
            f"the curve at {key} is a {type(curve).__name__}, which carries no zero-rate pillars to "
            "re-anchor — rolling it would leave the snapshot's date and its curves disagreeing"
        )
    measure = curve.time_measure
    delta = measure.year_fraction(valuation_date)
    kept = [(t - delta, rate) for t, rate in zip(curve.times, curve.zero_rates) if t - delta > 0.0]
    front = curve.zero_rate(delta)
    return DiscountCurve(
        TimeMeasure(valuation_date, measure.day_count),
        (0.0, *(t for t, _ in kept)),
        (front, *(rate for _, rate in kept)),
    )


def bumped_pillar(market: MarketSnapshot, pillar: float, shift: float) -> MarketSnapshot:
    """`market` with **one** zero-rate pillar shifted — the key-rate bump.

    The contrast with `bumped_zero_rates` is the whole point: a parallel shift moves the level and
    answers "what is this book worth if all rates rise?", while this moves one knot and answers
    "which part of the curve is the book exposed to?". Summing the one-pillar sensitivities must
    reproduce the parallel one, and that reconciliation is the tranche's strongest oracle — it ties a
    new decomposition to an aggregate already verified.

    The effect is **local but not pointwise**, and the oracle says so: linear interpolation carries a
    pillar's move across its two adjacent intervals and no further, so the curve away from them is
    bit-identical while the neighbourhood moves. A bump that rebuilt the curve, or that spread one
    pillar's shift across all of them, fails that.

    An absent pillar is **refused**. A silent no-op would report a zero bucket — a number, and the
    wrong one — which is exactly the shape §4 warns about for a bump on a factor that is not there.
    """
    checked_shift(shift, "a pillar shift")
    curves = market.curves
    return replace(
        market,
        curves=CurveSet(
            {key: _shifted_pillar(curve, pillar, shift, key) for key, curve in curves.curves.items()},
            survivals=curves.survivals,
            projections={
                key: _shifted_pillar(curve, pillar, shift, key)
                for key, curve in curves.projections.items()
            },
        ),
    )


def _shifted_pillar(curve: object, pillar: float, shift: float, key: object) -> DiscountCurve:
    """One pillar's rate moved; the times, the measure and every other rate untouched."""
    if not isinstance(curve, DiscountCurve):
        raise CurveNotBumpable(
            f"the curve at {key} is a {type(curve).__name__}, which carries no zero-rate pillars to "
            "shift — leaving it alone would report a key-rate bucket from a partly-bumped market"
        )
    if pillar not in curve.times:
        raise KeyError(
            f"the curve at {key} has no pillar at {pillar}; its pillars are {curve.times}. A bump of "
            "an absent pillar would report a zero bucket, which is a number rather than an error"
        )
    index = curve.times.index(pillar)
    rates = tuple(
        rate + shift if i == index else rate for i, rate in enumerate(curve.zero_rates)
    )
    return DiscountCurve(curve.time_measure, curve.times, rates)
