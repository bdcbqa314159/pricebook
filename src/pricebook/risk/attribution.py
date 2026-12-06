"""P&L attribution — explaining a scenario's realised move with R2's greeks (L5). R3.2.

R3.1 produced the **realised** P&L of a finite shock: a full reval, exact by construction. This module
**explains** it — decomposing the move into the contributions the greeks predict, plus a named
residual — and the point of the exercise is the verification it makes possible. The greeks were built
as the terms of a P&L expansion; here the full reval is the truth they have to converge to, which is a
cross-check neither half could perform alone.

**Why the residual's RATE is the oracle and the identity is not.** `Σterms + residual = realised`
holds by construction, because the residual *is* the remainder — so the identity telescopes and an
"explain" that attributed nothing and dumped the whole move into the residual would satisfy it. What
cannot be faked is how fast the residual shrinks as the shock does: a first-order explain leaves the
convexity behind, and a first-plus-second-order explain leaves one order less. A greek that is wrong
or mis-scaled corrupts that rate while leaving the identity untouched, which is exactly the defect the
identity cannot see.

**Why the FD step must not be derived from the shock.** Tempting, since it would scale per factor for
free. It also destroys the oracle: differencing over `±shock` makes the "delta" a chord rather than a
derivative, and a chord explains a symmetric move almost exactly — collapsing the residual and making
the rate vacuous. The step is therefore fixed, small, and independent of the shock, so that as the
shock shrinks the greek stays put and the residual is pure Taylor truncation.

Provenance:
  stock:  none — architecture-first (§1 structural arc)
  source: none — the oracle is the verified catalogue: R2's greeks as the terms, R3.1's reval as the
          truth, and the residual's convergence rate as the anchor that ties them together
  oracle: tests/L5/test_attribution.py — the decomposition identity (the guard), the residual's
          measured convergence rate in a measured regime (the anchor), a wrong greek breaking that
          rate, each term's value pointwise, and a settled trade contributing nothing
  crosscheck: none — a decomposition of this tree's own greeks against its own reval
  slice:  tranche 100 — R3.2, the P&L attribution
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

from pricebook.foundation.money import Currency
from pricebook.foundation.results import PricingFailure
from pricebook.products.pricing_request import PricingRequest
from pricebook.risk.book_greeks import book_greek, where_applicable
from pricebook.risk.finite_difference import Bump
from pricebook.risk.scenario import Scenario, scenario_pnl


@dataclass(frozen=True)
class Axis:
    """One factor of a scenario: what moves, how far it moves, and how to differentiate it.

    **Compelled bundling, not a speculative abstraction** (§6). A cross term needs two factors, two
    shocks and a step — six arguments with the request, over §7's limit — and the three parts are
    cohesive by nature: a factor's natural differentiation scale belongs with the factor, since a step
    sized for a spot in price units is meaningless for a volatility in vol units. `book_risk` carries
    the same three facts as three separate module constants per factor, which is what this replaces.

    It also solves a problem the alternative designs all had: a parallel array of steps pairs by
    position and silently misaligns, and a label-keyed mapping needs the `Scenario` to know what each
    bump *means*, which a `Bump` (an opaque callable) cannot say. Travelling together, they cannot
    come apart.
    """

    bump: Bump
    #: How far the scenario moves this factor — FINITE and material, not a greek-sized nudge.
    shock: float
    #: The finite-difference step the greeks are taken with. Fixed and independent of `shock`; see the
    #: module docstring for why deriving it from the shock would make the rate oracle vacuous.
    step: float


@dataclass(frozen=True)
class Attribution:
    """A realised move, the terms that explain it, and what is left over.

    `terms` is keyed by the expansion term rather than by a human factor name (`order1[0]`,
    `order2[0]`, `cross[0,1]`), because a `Bump` cannot say what it perturbs — naming the factors is a
    reporting concern, and reporting is R3.3's. The keys are stable and positional, which is what an
    oracle needs.
    """

    terms: Mapping[str, float]
    residual: float
    realised: float
    currency: Currency

    @property
    def explained(self) -> float:
        """The part the greeks account for. `explained + residual == realised` by construction."""
        return sum(self.terms.values())


def attribute(
    request: PricingRequest, axes: Sequence[Axis], order: int = 2
) -> Attribution | PricingFailure:
    """Explain the scenario built from `axes`, to first order (`order=1`) or second (`order=2`).

    `order` is a real parameter rather than a knob: the oracle *needs* both, because the claim is that
    the second-order terms shrink the residual by one further order, and that claim is only testable by
    computing the explain both ways on the same move.
    """
    if order not in (1, 2):
        raise ValueError(f"an expansion order is 1 or 2, not {order}")
    if not axes:
        raise ValueError(
            "an attribution needs at least one axis: with none, the realised P&L is zero and the "
            "decomposition would be a vacuous 0 = 0"
        )

    realised = scenario_pnl(request, _scenario(axes))
    if isinstance(realised, PricingFailure):
        return realised

    terms: dict[str, float] = {}
    for i, axis in enumerate(axes):
        first = book_greek(request, axis.bump, axis.step)
        if isinstance(first, PricingFailure):
            return first
        terms[f"order1[{i}]"] = first * axis.shock

    if order == 2:
        for i, axis in enumerate(axes):
            second = _second_difference(request, axis)
            if isinstance(second, PricingFailure):
                return second
            terms[f"order2[{i}]"] = 0.5 * second * axis.shock * axis.shock
        for i, a in enumerate(axes):
            for j, b in enumerate(axes[i + 1 :], start=i + 1):
                cross = _cross_difference(request, a, b)
                if isinstance(cross, PricingFailure):
                    return cross
                terms[f"cross[{i},{j}]"] = cross * a.shock * b.shock

    explained = sum(terms.values())
    return Attribution(
        terms=terms,
        residual=realised.amount - explained,
        realised=realised.amount,
        currency=realised.currency,
    )


def _scenario(axes: Sequence[Axis]) -> Scenario:
    """The scenario these axes describe — so the realised P&L and the terms cannot disagree.

    The shocks are read from the same objects the greeks are taken from, which removes the way this
    would otherwise go wrong: a scenario and an attribution built from two copies of the magnitudes,
    drifting apart the first time one is edited.
    """
    scenario = Scenario()
    for axis in axes:
        scenario = scenario.then(axis.bump, axis.shock)
    return scenario


def _second_difference(request: PricingRequest, axis: Axis) -> float | PricingFailure:
    """`[g(+h) − g(−h)] / 2h` — the second derivative as a difference of the book's own greeks.

    **Deliberately not shared with `book_risk._second_difference`, which looks identical and is not**
    (§6: no abstraction without a shared *shape*). That one takes its inner difference with a step
    chosen separately from its outer one — a specific choice made for gamma at R2.4, whose value is
    oracled — while this one differentiates on a single per-axis step, because an axis carries exactly
    one scale and a vol derivative taken with a spot-sized step is meaningless. Merging them would
    change a verified number to serve a resemblance.
    """
    up = book_greek(_shifted(request, axis.bump, axis.step), axis.bump, axis.step)
    if isinstance(up, PricingFailure):
        return up
    down = book_greek(_shifted(request, axis.bump, -axis.step), axis.bump, axis.step)
    if isinstance(down, PricingFailure):
        return down
    return (up - down) / (2.0 * axis.step)


def _cross_difference(request: PricingRequest, a: Axis, b: Axis) -> float | PricingFailure:
    """`∂²PV/∂a∂b` — `a`'s greek differenced along `b`.

    Taken as a difference of first greeks rather than a four-point price stencil, for the reason
    `book_risk` gives for gamma: the book's first greek is already a verified quantity, so differencing
    it reuses an oracled number instead of composing a new stencil whose regime would need its own
    measurement.
    """
    up = book_greek(_shifted(request, b.bump, b.step), a.bump, a.step)
    if isinstance(up, PricingFailure):
        return up
    down = book_greek(_shifted(request, b.bump, -b.step), a.bump, a.step)
    if isinstance(down, PricingFailure):
        return down
    return (up - down) / (2.0 * b.step)


def _shifted(request: PricingRequest, bump: Bump, size: float) -> PricingRequest:
    """The request with every assigned model bumped, tolerating a factor a model does not carry."""
    tolerant = where_applicable(bump)
    assignment = {key: tolerant(model, size) for key, model in request.assignment.items()}
    return replace(request, assignment=assignment)
