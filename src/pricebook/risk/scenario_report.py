"""A mixed book under a named set of stresses (L5). R3.3 — the R3 capstone.

**This module is deliberately thin, and that is the result rather than a shortcut.** R3.1 built the
reprice, R3.2 built the explain, R2.4 made both book-level; a stress report over a set of named
scenarios is their composition and nothing more. If it needed new pricing or a new greek, one of those
three would have been incomplete.

So the tranche's deliverable is the **verification**, not the code: that the whole position's greeks
account for a joint move on a book mixed enough to break a naive implementation — trades that respond
to different factors, one that responds to almost none, and one that has already settled.

**Why the per-scenario value is an `Attribution` and not a pair.** The obvious shape is
`(scenario_pnl, explain)`, and it is wrong: `Attribution.realised` *is* the scenario P&L, so a pair
would carry the same number twice and invite the two copies to disagree. One object answers both
questions, and the forwarding oracle asserts that `realised` equals what `scenario_pnl` returns
independently.

Provenance:
  stock:  none — architecture-first (§1 structural arc)
  source: none — the oracle is the verified catalogue: the forwarding identities as the guard, R3.2's
          residual-rate oracle on a mixed book with cross terms live as the anchor, and additivity
          across trades
  oracle: tests/L5/test_scenario_report.py
  crosscheck: none — a composition of this tree's own scenario and attribution machinery
  slice:  tranche 102 — R3.3, the mixed-book scenario and explain capstone
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from pricebook.foundation.results import PricingFailure
from pricebook.products.pricing_request import PricingRequest
from pricebook.risk.attribution import Attribution, Axis, attribute


def scenario_report(
    request: PricingRequest, scenarios: Mapping[str, Sequence[Axis]], order: int = 2
) -> Mapping[str, Attribution] | PricingFailure:
    """Each named stress, with what it costs the book and what explains the cost.

    A scenario is named by a *set of axes* rather than by a `Scenario`, because the explain needs each
    factor's shock and differentiation step and a `Scenario` cannot say which factor a bump perturbs —
    the same reason `Axis` exists (R3.2). The reprice the P&L comes from is derived from those axes, so
    the number being explained and the number being reported cannot drift apart.

    **The first refusal fails the whole report**, as `book_risk` and `mark_to_market` already do: a
    stress report with one scenario silently missing is worse than no report, because the missing row
    is the one a reader would most want.
    """
    if not scenarios:
        raise ValueError(
            "a stress report needs at least one scenario: an empty report is not a statement about "
            "the book, and returning one would read as 'no scenario moves it'"
        )

    report: dict[str, Attribution] = {}
    for name, axes in scenarios.items():
        outcome = attribute(request, axes, order)
        if isinstance(outcome, PricingFailure):
            return PricingFailure(f"the scenario {name!r} could not be attributed: {outcome.reason}")
        report[name] = outcome
    return report
