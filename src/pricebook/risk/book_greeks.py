"""Greeks of a BOOK, and the key-rate decomposition a desk reads (L5). R2.4.

R2.1–R2.3 risked one priceable. This risks a `Position`: bump the shared market once, reprice every
trade through the R1 machinery, sum. Greeks are linear, so the book greek **is** the sum of the trade
greeks — which makes additivity a requirement oracle rather than a numerical hope, and it is what a
mutation dropping or doubling a trade dies against.

**The bucketed half answers a different question from the aggregate.** A parallel shift asks what the
book is worth if all rates rise; a **key-rate** bucket asks *which part of the curve* the book is
exposed to. The decomposition must reconcile with the aggregate T90 verified — the per-pillar
sensitivities summing to the parallel one — and that reconciliation is the strongest oracle here,
because it ties new code to an already-verified number through two code paths that share nothing.

**A book's Monte-Carlo band cannot come from its trades' bands, and that is a correctness matter
rather than a precision one.** Measured on a two-trade equity book:

| book | path-aligned SE | quadrature | quad / aligned |
|---|---|---|---|
| long 100 / short 100.5 | 3.38e-04 | 7.05e-03 | 20.9× too wide |
| long 100 / short 105 | 1.54e-03 | 7.08e-03 | 4.6× too wide |
| long 100 / long 105 | 9.89e-03 | 7.08e-03 | **0.7× — too NARROW** |

The last row is why. When a book's trades move together, quadrature claims **more** precision than
the paths support; overstating a risk band is conservative, understating it is not, and T83 ruled the
book *value*'s standard error linear for exactly this reason. The linear sum is safe but loose (1.0×
aligned, 6.5× too wide offsetting). Only the standard error of the **summed per-path differences** is
right in both directions — so the book reaches for the engine's `per_path_payoffs` protocol, whose
second consumer this is.

**The common seed across the book is automatic, not imposed** (ruled 0494). `PricingRequest.assignment`
is keyed by product *type*, so same-type trades resolve to **one** model carrying **one**
`MonteCarloConfig`; T91 established that one config yields bit-identical draws whatever the inputs. So
the path alignment the band depends on already exists in the tree, and no seed-imposing machinery is
built — which would have been a §6 speculative hook *and* would have fought the by-type assignment.

Provenance:
  stock:  none — architecture-first
  source: CLAUDE.md §2 (L5 risk on the engine), §3.7 (an estimate carries its error) and §4's T17
          clause (a band from the paths the number came from); the R1 representation contract for what
          a book is
  oracle: tests/L5/test_book_level_greeks.py — additivity against per-trade greeks and against the
          analytic set, the buckets reconciling with the parallel rho, bucket localisation beyond the
          last cashflow, the shared stream asserted by identity, and the quadrature-is-wrong-in-both-
          directions measurement
  crosscheck: none — the analytic greek set IS the cross-check, and it is exact
  slice:  tranche 92 — R2.4, book-level and bucketed greeks
"""

from __future__ import annotations

from dataclasses import replace

import math
from typing import cast

from pricebook.engine.equity_vanilla_mc import per_path_payoffs
from pricebook.engine.pricing_request import resolve_models
from pricebook.engine.trade import trade_value
from pricebook.foundation.mc_estimator import MonteCarloEstimate, estimate
from pricebook.foundation.results import PricingFailure
from pricebook.market.bump import AssetNotInMarket, bumped_pillar
from pricebook.market.curve import DiscountCurve
from pricebook.market.equity import EquityAsset
from pricebook.models.equity_black_mc import EquityBlackMonteCarloModel
from pricebook.products.equity_option import EuropeanEquityOption
from pricebook.products.pricing_request import PricingRequest
from pricebook.foundation.perturbation import checked_step
from pricebook.risk.bumps import FactorNotApplicable, _market_of, _rebuilt, equity_spot_bump
from pricebook.risk.finite_difference import Bump


def book_greek(
    request: PricingRequest, bump: Bump, size: float
) -> float | PricingFailure:
    """The whole book's sensitivity: `Σ_trades direction·units·∂price/∂factor`, centrally differenced.

    The bump is applied to **each trade's model**, which for a market-sourced factor reaches through
    `model.market` — so trades resolving to the same model get the identical bumped market, because
    the bump is a pure function of the model. Consistency across the book is therefore a property of
    the bump being pure rather than of a shared mutable snapshot, which is the §3.3 payoff.

    One unpriceable trade fails the **whole** greek. Skipping it and summing the rest would report a
    risk number that silently omits a position, which is worse than no number (§3.4's reasoning, one
    layer up, as `position_value` already applies to the mark).
    """
    checked_step(size)
    models = resolve_models(request)
    if isinstance(models, PricingFailure):
        return models

    tolerant = where_applicable(bump)
    total = 0.0
    for trade, model in zip(request.position.trades, models):
        up = trade_value(trade, tolerant(model, size))
        if isinstance(up, PricingFailure):
            return PricingFailure(
                f"the book's greek is unavailable: {type(trade.product).__name__} — {up.reason}"
            )
        down = trade_value(trade, tolerant(model, -size))
        if isinstance(down, PricingFailure):
            return PricingFailure(
                f"the book's greek is unavailable: {type(trade.product).__name__} — {down.reason}"
            )
        total += (up.pv.amount - down.pv.amount) / (2.0 * size)
    return total


def bucketed_curve_greek(
    request: PricingRequest, size: float
) -> dict[float, float] | PricingFailure:
    """The book's curve sensitivity **per pillar** — the key-rate decomposition.

    One bucket per pillar of the book's discount curve, each from a single-pillar bump. The buckets
    must sum to the parallel rho `book_greek` gives with `curve_bump`, and they must be **zero** where
    the book has no exposure — a 5y bucket on a book whose flows end at three years. Those two
    together catch the two ways a decomposition goes wrong: losing the total, and misattributing
    within it.
    """
    checked_step(size)
    pillars = _pillars(request)
    if isinstance(pillars, PricingFailure):
        return pillars

    buckets: dict[float, float] = {}
    for pillar in pillars:
        bucket = book_greek(request, _pillar_bump(pillar), size)
        if isinstance(bucket, PricingFailure):
            return bucket
        buckets[pillar] = bucket
    return buckets


def paired_book_mc_greek(
    request: PricingRequest, asset: EquityAsset, size: float
) -> MonteCarloEstimate | PricingFailure:
    """The book's spot greek, banded by the standard error of its **summed per-path differences**.

    Every trade must be Monte-Carlo priced: a band computed from part of a book is not that book's
    band, so a mixed book is **refused** rather than banded on a subset — the same move as the generic
    framework refusing an estimate it cannot band (T91).

    The per-path series are summed **before** the standard error is taken, which is the whole content
    of the module docstring's table: taking the standard errors first and combining them is wrong in
    both directions, and understates precisely when a book's trades move together.
    """
    checked_step(size)
    models = resolve_models(request)
    if isinstance(models, PricingFailure):
        return models

    bump = equity_spot_bump(asset)
    series: list[list[float]] = []
    for trade, model in zip(request.position.trades, models):
        if not isinstance(model, EquityBlackMonteCarloModel):
            return PricingFailure(
                f"{type(trade.product).__name__} is not priced by Monte-Carlo, so the book has no "
                "common path series to difference — a band from the Monte-Carlo trades alone would "
                "not be this book's band"
            )
        product = trade.product
        if not isinstance(product, EuropeanEquityOption):
            return PricingFailure(
                f"{type(product).__name__} has no per-path protocol, so the book cannot be banded "
                "from its paths — the protocol is implemented by the engines that price by "
                "simulation, and only the equity vanilla does so far"
            )
        discount = model.market.curves.discount(product.notional.currency)
        scale = (
            trade.direction.sign
            * trade.units
            * discount.df(product.expiry)
            * product.notional.amount
        )
        # The bump rebuilds the model around a bumped market, so it preserves the type by
        # construction. That is a runtime fact the `Bump` signature cannot express — it is
        # `(object, float) -> object`, because this tree has no `Priceable` protocol — so the `cast`
        # states exactly that and nothing more, as `risk.bumps._rebuilt` does for the same reason. An
        # `isinstance` guard here would be the unreachable branch §4 says should not exist, and
        # excusing one with a pragma would be the suppression §7 forbids.
        up = per_path_payoffs(product, cast(EquityBlackMonteCarloModel, bump(model, size)))
        down = per_path_payoffs(product, cast(EquityBlackMonteCarloModel, bump(model, -size)))
        series.append([scale * (u - d) / (2.0 * size) for u, d in zip(up, down)])

    if not series:
        return PricingFailure(
            "an empty book has no paths to difference, so it has no sampling error to report — its "
            "greek is exactly zero, which `book_greek` returns"
        )
    return estimate([math.fsum(per_path) for per_path in zip(*series)])


def _pillars(request: PricingRequest) -> tuple[float, ...] | PricingFailure:
    """The discount curve's pillars, read from the book's own market."""
    models = resolve_models(request)
    if isinstance(models, PricingFailure):
        return models
    if not request.position.trades:
        # An EMPTY book has **nothing** to bucket, which is not the same as being unable to bucket it:
        # no trades means no risk, and zero everywhere is the right answer rather than a refusal.
        # F-11.6's rule distinguishes *cannot bucket* from *bucketed and flat*; execution surfaced
        # this third case, which the ruling did not cover and an empty-book oracle already pinned.
        return ()
    for trade, model in zip(request.position.trades, models):
        market = getattr(model, "market", None)
        currency = getattr(getattr(trade.product, "notional", None), "currency", None)
        if market is None or currency is None:
            continue
        curve = market.curves.discount(currency)
        if isinstance(curve, DiscountCurve):
            return curve.times
    return PricingFailure(
        "no trade in the book resolves to a curve carrying zero-rate pillars, so this book cannot be "
        "bucketed — an empty decomposition would read as 'flat at every pillar', which is a number, "
        "while the parallel rho refuses the same book outright (F-11.6)"
    )


def _pillar_bump(pillar: float) -> Bump:
    """A model bump that moves one pillar of the model's own curve."""

    def bump(model: object, size: float) -> object:
        market = _market_of(model, "its curve pillars")
        return _rebuilt(model, market=bumped_pillar(market, pillar, size))

    return bump


def shifted_request(request: PricingRequest, bump: Bump, size: float) -> PricingRequest:
    """`request` with every assigned model bumped, tolerating a factor a model does not carry.

    **One home, extracted at its second consumer** (§6 rule-of-two). `book_risk` and `attribution`
    each carried a byte-identical private copy — same signature, same three lines — which is the
    F-11.1/F-11.2 shape: a duplicated helper drifts the moment one copy is fixed and the other is
    not. Found by re-audit #12's duplication pass (F-12.2), AST-compared rather than eyeballed.

    It belongs here rather than in either consumer because `where_applicable` is the thing it is
    built from, and both consumers already import that.
    """
    tolerant = where_applicable(bump)
    assignment = {key: tolerant(model, size) for key, model in request.assignment.items()}
    return replace(request, assignment=assignment)

def where_applicable(bump: Bump) -> Bump:
    """`bump`, but a factor the model does not carry leaves it **unchanged** instead of raising.

    A book's vega is a real number even when the book holds a swap: the swap has no volatility, so its
    contribution is **zero**, which falls out of leaving its model alone — the central difference of an
    unbumped model is exactly `0` with no special case anywhere. That is why this is the identity
    rather than a skip: the arithmetic already says the right thing.

    It catches the two **absence** conditions and nothing else. A bare `except TypeError` would
    swallow a malformed model and report a confident zero sensitivity for it, which is the
    catch-what-you-cannot-handle mistake — and the reason the bumps raise named subclasses at all.

    **Both absences, because they mean the same thing to a book** (T104, widened from
    `FactorNotApplicable` alone):

    * `FactorNotApplicable` — the *model* has no such **field**. A swap has no volatility.
    * `AssetNotInMarket` — the *market* has no data for this **asset**. A book of WIDGET options has
      no exposure to an ACME shock.

    Either way the trade's contribution to that factor is **zero**, and the central difference of an
    unbumped model gives exactly that with no special case. What is *not* caught is
    `CurveNotBumpable`: there, nothing is computable at all, so the honest answer is a refusal rather
    than a zero — which is the distinction the three sibling types exist to preserve.

    **Widening this fixed a live gap in `book_greek`, not just a duplication.** Re-audit #12's F-12.1
    asked only that `Scenario.applied_to`'s copy of this tolerance be single-homed here. Routing it
    through revealed that this function caught one absence and the copy caught two — and that
    `book_greek` therefore **raised** on a book whose market lacks the shocked asset, where T103 had
    just taught the scenario layer to return zero. Same defect, one layer over, found by the cleanup
    rather than by the sweep.
    """

    def tolerant(model: object, size: float) -> object:
        try:
            return bump(model, size)
        except (FactorNotApplicable, AssetNotInMarket):
            return model

    return tolerant
