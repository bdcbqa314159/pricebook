"""Finite-difference greeks (L5) — how to risk ANY priceable. R2.1.

One function, and it knows nothing about equities, vols or curves: it perturbs a market factor,
reprices through `price()`, and differences. That genericity is the point — the tree has 45 engines
and this risks all of them without touching one, because §3 guarantees the only three things the
method needs. The model **carries its market** (invariant 2), so a bumped market means a bumped
model; the engine is **referentially transparent** (invariant 1), so two repricings of the same
inputs cannot disagree for reasons of their own; and nothing is **mutated** (invariant 3), so the
base is still there to difference around afterwards.

**Central, not one-sided, and the difference is in the RATE rather than the taste.** A central
difference's leading error term is `O(h²)`, a one-sided one's is `O(h)` — so halving the bump quarters
the error here and merely halves it there. That is the structural-track anchor: the finite difference
is checked against an analytic greek by its *convergence rate*, which a single bump size cannot see
(T25's rate-detector, on a derivative instead of a quadrature).

**The bump size is the caller's, and it has a sound regime that must be MEASURED per price
function.** A central difference is squeezed from both sides — too large and the `O(h²)` truncation
dominates, too small and subtracting two nearly-equal prices keeps only the cancellation noise. There
is no universal good value, and inheriting one from another model is exactly what T66/T67 forbid; the
regime for the equity delta is measured in `tests/L5/test_fd_greek_framework.py`.

Provenance:
  stock:  none — architecture-first
  source: CLAUDE.md §2 (L5 risk, on the engine) and §3 invariants 1-3, which are what make a
          bump-and-reprice sound: a carried market, referential transparency, no mutation
  oracle: tests/L5/test_fd_greek_framework.py — agreement with the analytic Black delta, the O(h²)
          convergence rate, the measured sound-h regime degrading at both ends, bump isolation, and
          a put (so nothing of a call's shape is baked in)
  crosscheck: none — the analytic greek IS the cross-check, and it is exact
  slice:  tranche 88 — R2.1, the finite-difference greek framework
"""

from __future__ import annotations

import math
from collections.abc import Callable

from pricebook.engine.registry import dispatch
from pricebook.foundation.results import PricingFailure

#: A perturbation of the **model**: a model and a signed size in, a new model out.
#:
#: **Widened from a snapshot perturbation at R2.2, and the reason is structural rather than tidiness.**
#: R2.1 typed this `(MarketSnapshot, float) -> MarketSnapshot`, which was right for every factor that
#: lives in the market — and vega's does not. `EquityBlackModel.volatility` is a **model** field, so a
#: vol bump cannot produce "a new snapshot" at all; there is nothing in the snapshot to bump. The two
#: consumers (a spot bump, which reaches through the market, and a vol bump, which does not) share the
#: shape *perturb the model and reprice*, which is §6's rule-of-two met at the second consumer rather
#: than a speculative generalisation. It also moves the `replace`-the-market step into the bump that
#: needs it, so this function no longer has to know that a market exists.
Bump = Callable[[object, float], object]


def finite_difference_greek(
    product: object, model: object, bump: Bump, size: float
) -> float | PricingFailure:
    """`[price(+h) − price(−h)] / 2h` — the sensitivity of the product's PV to the bumped factor.

    Returns a `PricingFailure` if either repricing fails, rather than scoring an unpriceable product
    as a zero sensitivity: a zero is a *number*, and "no sensitivity" and "could not be valued" are
    different answers that a risk report must not confuse (§3.4's reasoning, one layer up).

    A zero or non-finite `size` raises, because neither is a bump: zero divides by zero and a `nan`
    returns a `nan` greek, which looks like a number all the way into a report.
    """
    if not math.isfinite(size) or size == 0.0:
        raise ValueError(f"a bump size must be finite and non-zero, not {size}")

    up = dispatch(product, bump(model, size))
    if isinstance(up, PricingFailure):
        return up
    down = dispatch(product, bump(model, -size))
    if isinstance(down, PricingFailure):
        return down
    return (up.pv.amount - down.pv.amount) / (2.0 * size)
