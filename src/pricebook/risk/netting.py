"""Netting a set of simulated exposures (L5). R4.4, tranche 121 — `EPE(Σ Vᵢ)`, not `Σ EPE(Vᵢ)`.

R2-R3 gave a single trade's CVA. A desk does not hold single trades under single agreements: it holds
a **netting set**, and the entire economic content of one is that exposures **offset before** the
positive part is taken. Because `(Σx)⁺ ≤ Σx⁺` that is a benefit, at every date and therefore in the
adjustment:

    EPE_netted(t) ≤ Σ EPE_standalone(t)   ⟹   CVA_netted ≤ Σ CVA_standalone

with **strict** inequality wherever the trades offset. The failure this module exists to prevent is
the one that looks identical on a careless fixture: truncating per trade and then summing, which
books a counterparty exposure a netting agreement does not carry.

**The netting set is an INPUT, never chosen here** — the third consumer of the line R4.1 and R4.3
established (the shell/aggregation takes computed quantities as inputs and never re-derives them), and
the cleanest case of it, because the reason is **economic rather than mechanical**: a netting set is a
legal agreement a desk has, not a number anyone derives. An aggregation that *selected* which trades
net would be inventing the agreement.

**Why a set must share one simulation, and why both halves are refused rather than coerced.** Netting
is per path per date: path `k` of one trade nets against path `k` of another only if they are the same
scenario. A different **grid** would add exposures at different times; a different **path count**
proves the scenarios are not shared, and a silent truncation to the shorter would net unrelated ones.
Both produce a plausible wrong number, which is the kind this project refuses rather than rounds.

Provenance:
  stock:  none
  source: none - a STRUCTURAL tranche (§1's two-track rule): the oracle is the verified catalogue and
          the netting-benefit requirement, not a book's closed form
  oracle: tests/L5/test_netting_set.py - the exact reduction to a single trade's own exposure (and an
          assertion that the reduction is structurally BLIND to netting, which is why the companion is
          mandatory); the netting-benefit requirement at every date with its MAGNITUDE pinned against
          an independent per-path computation (T43); the netted CVA below the standalone sum; the
          same-sign collapse demonstrated, so the offsetting premise is shown to do work; the set
          proven to be an input by netting two subsets and requiring different answers; and the three
          refusals
  crosscheck: none - an aggregation over exposures the MC estimator already produces, whose own
          numbers are cross-checked where they are made
  slice:  tranche 121 - R4.4: XVA on a netting set
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from pricebook.risk.mc_exposure import SimulatedExposure


def netted_exposure(exposures: Sequence[SimulatedExposure]) -> SimulatedExposure:
    """The netting set's exposure: `Σ Vᵢ` **per path per date**, before any positive part is taken.

    The positive part is deliberately *not* taken here — it belongs to the estimator, which is what
    makes this the netted exposure rather than a netted EPE. Truncating here would bake in the exact
    error the tranche exists to forbid, one layer earlier and harder to see.

    Refuses an empty set rather than netting to zero: no trades is a caller error, and a zero reads
    downstream as "no counterparty risk" — a number, and the wrong one. Refuses a set that does not
    share one simulation, naming which assumption failed (the grid or the path count), because a
    caller told only "cannot net" learns nothing about which to fix.
    """
    if not exposures:
        raise ValueError(
            "a netting set needs at least one exposure: an empty set is a caller error, not an "
            "exposure of zero, and a zero would read downstream as 'no counterparty risk'"
        )

    first = exposures[0]
    for other in exposures[1:]:
        if other.times != first.times:
            raise ValueError(
                f"a netting set must share one time grid: {first.times} against {other.times}. "
                "Netting is per path per date, so summing across grids would add exposures at "
                "different times and produce a plausible wrong number"
            )
        if len(other.values) != len(first.values):
            raise ValueError(
                f"a netting set must share one simulation: {len(first.values)} paths against "
                f"{len(other.values)}. Path k of one trade nets against path k of another only if "
                "they are the same scenario, and different counts prove they are not"
            )

    summed = np.sum(
        [np.asarray(exposure.values, dtype=float) for exposure in exposures], axis=0
    )
    return SimulatedExposure(
        times=first.times, values=tuple(tuple(row) for row in summed)
    )
