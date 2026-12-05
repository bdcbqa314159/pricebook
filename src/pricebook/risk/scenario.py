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
from pricebook.risk.bumps import refusal_as_value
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

        No `where_applicable` wrapper here, and that is deliberate. For a *greek* a factor absent from
        a trade contributes zero and tolerating it is right; for a **stress** the caller asked for a
        specific market and silently not applying part of it would report a scenario that was never
        run. A shock a model cannot take is a caller error, and it should say so.
        """
        shocked = model
        for bump, size in self.shocks:
            shocked = bump(shocked, size)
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
    return refusal_as_value(
        "shocked as asked", lambda: value(shocked_request(request, scenario))
    )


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
