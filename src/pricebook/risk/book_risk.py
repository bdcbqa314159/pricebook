"""The risk-a-book report (L5) — R2.5's capstone, and the 1.0 purpose's "risk a position" line.

One call over a `PricingRequest` returns the book's mark **and** its sensitivities: delta and gamma
per equity asset, vega, the parallel rho, theta per day, and the key-rate buckets. It adds a
**report**, not a new way to differentiate — every row is R2.4's `book_greek` or
`bucketed_curve_greek` — which is why its oracles are reconciliations against those rather than fresh
convergence claims, and why a row that disagreed with the function it names would be the defect.

**Each factor's bump comes from the regime measured for it, not from a shared default.** The arc
established that the sound `h` is a property of the specific quantity: the spot bump's window is
`5e-3`–`1` (T88), the curve's is around a basis point (T90), the vol's is a few per cent of `σ`
(T89), theta's lower bound is one day because the axis is discrete (T90), and gamma's second
difference wants an `h` three orders *larger* at the small end than a first difference's (T89). Those
numbers are the defaults here, each with the tranche that measured it named.

**What the report does NOT carry: a per-row band.** Banding a *mixed* book needs the per-path protocol
from every engine in it, and only the equity Monte-Carlo engine implements one (T92). An all-MC book's
banded greek is `paired_book_mc_greek`'s business; this report carries the means. Combining whatever
bands happen to be available would be exactly the quadrature mistake T92 measured as wrong in **both**
directions — too wide when a book offsets, too narrow when it aligns — so it is declined rather than
approximated.

Provenance:
  stock:  none — architecture-first
  source: CLAUDE.md §1 (the purpose-defined 1.0: represent, value and **risk** a position) and §2
          (L5 risk on the engine); every row's method is R2.1–R2.4's, already oracled
  oracle: tests/L5/test_book_risk_capstone.py — every row reconciled against the function it names,
          the buckets summing to the parallel rho, delta and vega against the analytic set, additivity
          across trades, a settled trade contributing zero to every row, and the mark telescoping to
          `value`
  crosscheck: none — the analytic greek set IS the cross-check for the rows that have one
  slice:  tranche 93 — R2.5, the risk-a-book capstone
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Mapping

from pricebook.engine.pricing_request import value
from pricebook.foundation.results import PricingFailure, PricingResult
from pricebook.market.equity import EquityAsset
from pricebook.products.pricing_request import PricingRequest
from pricebook.risk.book_greeks import (
    book_greek,
    bucketed_curve_greek,
    shifted_request,
)
from pricebook.risk.bumps import refusal_as_value
from pricebook.risk.finite_difference import Bump
from pricebook.risk.bumps import curve_bump, equity_spot_bump, valuation_date_bump, volatility_bump

#: Each factor's bump, from the tranche that measured its regime — never a shared default.
_SPOT_BUMP = 0.5          # T88: the spot window is 5e-3 to 1
_GAMMA_BUMP = 0.5         # T89: a second difference wants the LARGE end, floor near 0.015
_VOL_BUMP = 0.005         # T89: a few per cent of sigma, ratio 4.00 across 0.04 to 0.0025
_CURVE_BUMP = 1e-4        # T90: one basis point, where the sound regime and the desk's unit coincide
_THETA_DAYS = 1.0         # T90: the axis is discrete, so one day IS the lower bound


@dataclass(frozen=True)
class BookRisk:
    """A book's mark and its sensitivities — frozen, because a desk should not edit a row it was given.

    `greeks` is keyed by a factor **label** rather than by an enum: the set of rows depends on what the
    book holds (one `spot:` row per equity asset it touches), so it is data rather than a fixed
    vocabulary. `buckets` is the key-rate profile, keyed by pillar.
    """

    mark: PricingResult
    greeks: Mapping[str, float]
    buckets: Mapping[float, float]
    as_of: date


def book_risk(request: PricingRequest) -> BookRisk | PricingFailure:
    """The whole report in one call: the mark, every greek row, and the key-rate buckets.

    One unpriceable trade fails the **whole** report — a risk report that silently omitted a position
    would be worse than no report (§3.4's reasoning, as the mark and the book greek already apply).

    **The refusal contract this signature promises, honoured here (R3.1, ruled 0516).** A function
    advertising `| PricingFailure` makes §3.4's failure-is-a-value promise, and until R3.1 this one
    broke it: a non-bumpable curve handle let the L1 narrowing's exception propagate, so the type said
    "a failure comes back" while the behaviour was a raise. R3 reprices books through this path, so the
    boundary is settled before scenario work is built on it.

    The conversion is **here and only here**, and it catches **only** `CurveNotBumpable` — never a bare
    `TypeError`, which would swallow a malformed model and report it as a confident failure (the
    catch-what-you-cannot-handle mistake, and the reason the bumps raise named subclasses at all). The
    raise stays loud at L1, where a non-bumpable handle reaching a bump primitive is a malformed market
    rather than an expected outcome; L5 is where it becomes an answer.
    """
    return refusal_as_value("bumped, so it cannot be risked", lambda: _report(request))


def _report(request: PricingRequest) -> BookRisk | PricingFailure:
    """The report proper. Separated from `book_risk` so the refusal conversion wraps it once."""
    mark = value(request)
    if isinstance(mark, PricingFailure):
        return mark

    greeks: dict[str, float] = {}
    for asset in _equity_assets(request):
        bump = equity_spot_bump(asset)
        delta = book_greek(request, bump, _SPOT_BUMP)
        if isinstance(delta, PricingFailure):
            return delta
        greeks[f"spot:{asset.ticker}"] = delta
        gamma = _second_difference(request, Factor(bump, _SPOT_BUMP), _GAMMA_BUMP)
        if isinstance(gamma, PricingFailure):
            return gamma
        greeks[f"gamma:{asset.ticker}"] = gamma

    for label, bump, size in (
        ("volatility", volatility_bump, _VOL_BUMP),
        ("curve_parallel", curve_bump, _CURVE_BUMP),
        ("theta_per_day", valuation_date_bump, _THETA_DAYS),
    ):
        row = book_greek(request, bump, size)
        if isinstance(row, PricingFailure):
            return row
        greeks[label] = row

    buckets = bucketed_curve_greek(request, _CURVE_BUMP)
    if isinstance(buckets, PricingFailure):
        return buckets
    return BookRisk(mark=mark, greeks=greeks, buckets=buckets, as_of=request.as_of)


@dataclass(frozen=True)
class Factor:
    """A perturbation with **its own** differentiation scale — the pair, never two loose values.

    **Why this exists (F-12.5, re-audit #12).** This module paired a bump with a step **by hand** at
    every call site, from five parallel constants, and nothing made a mis-pairing visible — so one had
    already happened: `_second_difference` took any `bump` it was handed and hardcoded `_SPOT_BUMP` as
    its *inner* step. Correct only because gamma is its sole consumer and the spot step suits it; a
    vol or curve second difference routed through it would have differentiated a volatility on a
    *price*-sized step. Travelling together, the two cannot come apart.

    **Not `Axis`** (R3.2's `(bump, shock, step)`), deliberately. A book greek has no *shock* — it is a
    derivative, not a finite move — and §6 forbids carrying a field nothing reads. The shared shape is
    the factor-with-its-scale; the shock belongs to the attribution and stays there.
    """

    bump: Bump
    #: The central-difference step, measured for *this* factor's units and regime.
    step: float


def _second_difference(
    request: PricingRequest, factor: Factor, outer: float
) -> float | PricingFailure:
    """`[Δ(+h) − Δ(−h)]/2h` — gamma as a difference of the book's deltas.

    A second derivative taken as the difference of two first differences rather than as a three-point
    stencil on the price: the book's delta is already a verified quantity (R2.4), so differencing it
    reuses an oracled number instead of composing a new stencil whose own regime would need measuring.

    The inner step now comes from the `factor` rather than from a module constant, which is what makes
    the mis-pairing F-12.5 found **unexpressible**: whatever factor is differenced, it is differenced
    on its own scale.
    """
    up = book_greek(shifted_request(request, factor.bump, outer), factor.bump, factor.step)
    if isinstance(up, PricingFailure):
        return up
    down = book_greek(shifted_request(request, factor.bump, -outer), factor.bump, factor.step)
    if isinstance(down, PricingFailure):
        return down
    return (up - down) / (2.0 * outer)



def _equity_assets(request: PricingRequest) -> tuple[EquityAsset, ...]:
    """Every equity asset the book's products reference, in a stable order.

    Read off the **products**, not the market: a snapshot may carry data for assets the book does not
    hold, and a report with a `spot:` row for an asset nobody owns is noise that reads like exposure.
    """
    seen: dict[EquityAsset, None] = {}
    for trade in request.position.trades:
        asset = getattr(trade.product, "asset", None)
        if isinstance(asset, EquityAsset):
            seen.setdefault(asset, None)
    return tuple(seen)
