"""A scenario: a FINITE market shock, and the reprice under it (L5). R3.1.

**Why this is L5 and not L1, which is the one design question here.** A scenario transforms a market
and so looks like it belongs beside `market/bump.py`. It cannot: a **volatility** shock is the most
ordinary thing a desk stresses, and volatility is not in a `MarketSnapshot` — it is a model field,
which is exactly what widened R2.2's `Bump` from a snapshot perturbation to a *model* one. A scenario
built on snapshot bumps could not express "vol +10 points", so it is built on the model `Bump`s the
risk layer already owns and lives where they do.

**Why a scenario is cheap to verify where a greek was not.** A greek is a limit, so R2 had to measure
convergence *rates* to prove a finite difference approached an analytic target. A scenario is not a
limit — it is simply a different market — so its oracle is an **identity**: the shocked value equals a
reprice against an independently-built shocked market, to floating-point noise, with no band at all.
A tolerance here would be hiding something rather than accommodating something.

**Composition, and why order cannot matter.** Each shock is applied to the output of the last, so a
`Scenario` is a function composition. The shocks commute because each one replaces a *different*
field on a frozen object (the spot, the volatility, the curve) — none reads what another wrote — so
order-independence is a property of the construction rather than a coincidence worth hoping for. It is
asserted anyway, because the cheapest way to break it would be a future shock that reads a field a
previous one writes, and the test is where that would surface.

Note what order-independence does *not* mean: the shocks still **interact** in the price, because a
convex payoff's response to a vol shock depends on where the spot is. The joint shock therefore
differs from the sum of the singles, and that difference is a real quantity the oracles measure
rather than a residual to explain away. A scenario engine that linearised would be order-independent
and wrong.

Provenance:
  stock:  none — architecture-first (§1 structural arc)
  source: none — the oracle is the verified catalogue (CLAUDE.md §1's two-track rule), not a book:
          the shocked reprice goes through the existing engines and is pinned by the exact-reprice
          and composition identities
  oracle: tests/L5/test_scenario.py — the exact identity against a hand-built shocked market, the
          order-independence of the composition, the measured interaction term, base isolation, the
          identity scenario being exactly zero, and a settled trade contributing nothing
  crosscheck: none — a composition of this tree's own bump primitives; no library has an equivalent
  slice:  tranche 99 — R3.1, the scenario primitive
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from pricebook.engine.pricing_request import value
from pricebook.foundation.money import Money
from pricebook.foundation.results import PricingFailure, PricingResult
from pricebook.products.pricing_request import PricingRequest
from pricebook.market.bump import AssetNotInMarket
from pricebook.risk.bumps import FactorNotApplicable, refusal_as_value
from pricebook.risk.finite_difference import Bump


@dataclass(frozen=True)
class Scenario:
    """A composable, finite market shock: `(bump, size)` pairs applied in order.

    One field, so there is nothing to bundle (§7), and frozen, so composing returns a new scenario
    rather than editing one a caller may still be holding — the same reason the snapshot is frozen.

    Built by composition from the identity: `Scenario().then(equity_spot_bump(ACME), -20.0)`. The
    empty scenario is the identity and must reprice to **exactly** the base, which is asserted — it is
    the cheapest possible check that application is doing nothing it was not asked to.
    """

    shocks: tuple[tuple[Bump, float], ...] = ()

    def then(self, bump: Bump, size: float) -> Scenario:
        """This scenario followed by one more shock. Returns a new `Scenario`."""
        return Scenario(self.shocks + ((bump, size),))

    def applied_to(self, model: object) -> object:
        """`model` with every shock applied in order — a new model, never a mutated one.

        A shock this model does not carry leaves it **unchanged**, which is `where_applicable`'s
        tolerance and is correct for the same reason: *this model has no such factor* means its
        response is zero, not that the stress is malformed.

        **This reverses R3.1's original reasoning, and the capstone is what corrected it (R3.3).** The
        first version refused, arguing that silently skipping part of a shock would report a scenario
        that was never run. That conflated two cases. A stress naming a factor **nothing in the book
        carries** is indeed a caller error — "vol +4pts" on a book of pure swaps describes a market the
        book cannot be in — and `shocked_request` still refuses it. But a stress naming a factor **some
        trades carry** is the ordinary mixed-book case: shocking equity vol on a book holding an equity
        option and a commodity spread must move the first and leave the second alone. Refusing there
        makes a stress report impossible for any book with more than one asset class, which is the
        whole point of R3.3 — and it is exactly the distinction `book_greek` has drawn since R2.4.
        """
        shocked = model
        for bump, size in self.shocks:
            try:
                shocked = bump(shocked, size)
            except (FactorNotApplicable, AssetNotInMarket):
                continue
        return shocked


def shocked_request(request: PricingRequest, scenario: Scenario) -> PricingRequest:
    """`request` with every assigned model shocked — the scenario applied to a whole book.

    The assignment is keyed by product type, so each model is shocked once and every trade pricing
    off it sees the identical shocked market. That consistency is a property of the bump being a pure
    function of the model, not of a shared mutable snapshot — the §3.3 payoff, as at R2.4.
    """
    assignment = {
        product_type: scenario.applied_to(model)
        for product_type, model in request.assignment.items()
    }
    # **The protection `applied_to`'s tolerance would otherwise lose.** Per model, a factor it does not
    # carry is legitimately skipped; across the WHOLE book, a shock nothing accepted means the stress
    # describes a market this book cannot be in — "vol +4pts" on a book of pure swaps — and reporting
    # a P&L of zero for it would be the "number where a refusal belongs" defect. So the tolerance is
    # per-model and the refusal is per-book, which is the only split that serves a mixed position.
    # `assignment` must be non-empty as well as unanimous: `all()` over **zero** models is vacuously
    # true, so a book with nothing assigned used to refuse here with "nothing carries this factor" —
    # pre-empting `value()`'s correct diagnosis, *"the pricing configuration assigns no model to
    # {type}"*, which is the error the caller actually has to fix (F-12.6, re-audit #12). An empty
    # assignment is not a book that ignores the stress; it is a book that cannot be priced at all, and
    # that is the engine's refusal to make, not the scenario layer's.
    if scenario.shocks and assignment and all(
        shocked is request.assignment[product_type]
        for product_type, shocked in assignment.items()
    ):
        raise FactorNotApplicable(
            "no model in this book carries any factor this scenario shocks, so the stress describes "
            "a market the book cannot be in — a P&L of zero for it would be a number where a refusal "
            "belongs"
        )
    return replace(request, assignment=assignment)


def scenario_value(
    request: PricingRequest, scenario: Scenario
) -> PricingResult | PricingFailure:
    """The book's value under `scenario` — a reprice, through the same engines, of a shocked market.

    The refusal conversion mirrors `book_risk`'s and exists for the same reason: this returns
    `| PricingFailure`, so a market that cannot be shocked must come back as a value rather than a
    raise. Only `CurveNotBumpable` is caught — never a bare `TypeError`, which would swallow a
    malformed model and report it as a confident failure.
    """
    # **Both** typed refusals this layer can produce become values here, and nothing else. The
    # per-book `FactorNotApplicable` is raised by `shocked_request` (it cannot return — it builds a
    # request, not a result), so the conversion is this function's job: §3.4's promise is made by the
    # signature, and the signature is here. A bare `except Exception` would swallow a malformed model,
    # which is the catch-what-you-cannot-handle mistake the three typed siblings exist to avoid.
    def shocked_value() -> PricingResult | PricingFailure:
        try:
            return value(shocked_request(request, scenario))
        except FactorNotApplicable as refusal:
            # Nothing in the book responded. If the book cannot be priced at all, the caller needs
            # THAT diagnosis — the base valuation's — rather than a statement about the stress: an
            # unpriceable book is not a book that ignores the shock (F-12.7's base/shocked agreement).
            base = value(request)
            return base if isinstance(base, PricingFailure) else PricingFailure(str(refusal))

    return refusal_as_value("shocked as asked", shocked_value)


def scenario_pnl(request: PricingRequest, scenario: Scenario) -> Money | PricingFailure:
    """`scenario_value − base_value` — the P&L the stress would realise.

    The *attribution* of this number to delta, gamma, vega and the rest is R3.2's job; R3.1 produces
    the number the attribution must sum to. Keeping them apart is what makes R3.2's oracle meaningful:
    a decomposition is only testable against a total that was computed independently of it.
    """
    base = scenario_value(request, Scenario())
    if isinstance(base, PricingFailure):
        return base
    shocked = scenario_value(request, scenario)
    if isinstance(shocked, PricingFailure):
        return shocked
    if shocked.pv.currency != base.pv.currency:
        return PricingFailure(
            f"the shocked book is in {shocked.pv.currency.code} and the base in "
            f"{base.pv.currency.code}, so their difference is not a P&L"
        )
    return Money(shocked.pv.amount - base.pv.amount, base.pv.currency)
