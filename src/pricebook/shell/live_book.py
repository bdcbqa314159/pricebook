"""The capstone: a live book over its life, marked and risked at every step (L6). R4.5, tranche 122.

R4's close, and the demonstration the 1.0 purpose has been pointing at since §1 was amended: a
`Position` carried through a **sequence** of lifecycle events — a settlement (R4.1), an observed
fixing (R4.2), an early exercise (R4.3) — with the **mark and the netting-set CVA/FVA** (R4.4) taken
at each step on the book *as it then stands*. It adds no pricing and no lifecycle primitive. Its whole
value is that the machinery holds across a **sequence**, which is what "remember, value and risk a
position **over its life**" means and is the one dimension R1-R3 cannot reach.

**Exposure-as-a-parameter, and why the spec's anchor forced it.** The arc's anchor is that the
exposure shrinks as the book lives — "a settled coupon leaves the exposure". But a settled cashflow
**does not leave the position**: `advance` settles the *flow* into realized cash and the trade stays
held, its remaining flows marking to zero under invariant 6. So the trade set alone cannot carry the
lived state, and the only way this module could shrink an exposure itself would be to **recompute**
it — which §2 forbids at L6 exactly as it forbids re-anchoring a curve.

So a step's exposures arrive **with the step**, as its market does. This is market-as-a-parameter
(R4.1) and decision-as-an-input (R4.3) extended once more, and it keeps the L6 through-line exactly
where the arc put it: **L5 computes the exposures, L6 selects the ones belonging to the trades the
book then holds, and composes.** What this module is responsible for is therefore sharp — using
*this* step's exposures over *this* step's holdings — and that is the claim the oracle anchors.

**The FVA funds the CLEAN mark, not the total — a choice the spec left open.** `total_mark` is
`realized cash + the clean mark`, and realized cash needs no funding: it is money the book already
holds. Funding the total would charge for that cash, and the error would *grow with every
settlement* — backwards for a lifecycle report, and invisible on a book that never settles anything.
So the funding base is `total_mark − realized`, which is arithmetic on quantities the shell already
holds rather than a second derivation of the clean mark.

Provenance:
  stock:  none
  source: none - a STRUCTURAL tranche (§1's two-track rule): the oracle is the verified catalogue and
          the composition/lived-state identities, not a book's closed form
  oracle: tests/L6/test_live_book.py - the forwarding identities as GUARDS (they telescope: the mark
          is `total_mark`'s and the CVA is R4.4's, so a report that merely forwarded would satisfy
          them, and what they pin is WHICH book and WHICH exposures); the lived-state ANCHOR, that the
          XVA shrinks across the life and sits materially below the inception book's (the
          non-telescoping claim, with the lived-vs-inception difference asserted as a premise so the
          mutation cannot survive a fixture whose events do not move the exposure); the FVA funded on
          the clean mark with the realized cash asserted non-zero; settlement and exercise idempotent
          when the life steps again to the same date; the 0596 opening state surviving settlement AND
          fixing AND exercise in one run; and the three refusals
  crosscheck: none - a stateful shell composition over the pure core and the cross-checked XVA surface
  slice:  tranche 122 - R4.5: the capstone, a live book over its life
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date

from pricebook.engine.hw_bermudan import ExerciseDecision
from pricebook.foundation.money import Currency, Money
from pricebook.foundation.results import PricingFailure, PricingResult
from pricebook.market.curve import CurveHandle
from pricebook.market.snapshot import MarketSnapshot
from pricebook.market.survival_curve import SurvivalCurve
from pricebook.products.trade import Trade
from pricebook.risk.funding_valuation_adjustment import funding_valuation_adjustment
from pricebook.risk.mc_exposure import SimulatedExposure, mc_exposure_cva
from pricebook.risk.netting import netted_exposure
from pricebook.shell.lifecycle import LifecycleBook, advance, exercise, total_mark


@dataclass(frozen=True)
class ExerciseEvent:
    """An exercise occurring at a step: what is exercised, what is entered, and the engine's verdict.

    Its own value object rather than three optional fields on `LifeEvent`, which would put that type
    at the five-field limit for one optional occurrence (§7's compelled bundling). The three travel
    together or not at all — `exercise` refuses a partial set by construction, since it cannot act on
    a decision without the products it concerns.
    """

    exercised: object
    entered: object
    decision: ExerciseDecision


@dataclass(frozen=True)
class LifeEvent:
    """One step of a book's life: where it advances to, under which market, with which exposures.

    `exposures` rides here rather than being computed, for the reason in the module docstring: L5
    computes exposures and L6 selects. Keyed by `Trade`, because the same product may be held twice at
    different sizes and a product key would collide — and because the exposures are supplied *at trade
    scale*, so this module never multiplies by units or direction. That projection is `trade_value`'s
    job at L4 (R1.1), and doing it again here would be computing.
    """

    to: date
    market: MarketSnapshot
    exposures: Mapping[Trade, SimulatedExposure]
    exercise: ExerciseEvent | None = None


@dataclass(frozen=True)
class CreditTerms:
    """The counterparty terms one XVA report is taken under: whose survival, which discounting, the
    loss given default, the reporting currency, and the funding spread.

    Compelled bundling (§7): `mc_exposure_cva` takes four of these as loose arguments and the funding
    spread is a fifth, so a report threading them individually would be over the limit before it named
    the book. Unilateral by design — `CreditParties` is the bilateral pair and answers a different
    question; this is the one-sided set a position's CVA/FVA is taken under.
    """

    survival: SurvivalCurve
    discount: CurveHandle
    loss_given_default: float
    currency: Currency
    funding_spread: float


@dataclass(frozen=True)
class LifeStep:
    """What the book was worth and what it was risked at, one step into its life."""

    at: date
    mark: PricingResult
    credit_adjustment: Money
    funding_adjustment: Money


def _exposures_held(book: LifecycleBook, event: LifeEvent) -> list[SimulatedExposure]:
    """This step's exposures for the trades the book **then holds** — the lived-state selection.

    Refuses a held trade with no supplied exposure rather than skipping it. Skipping is the dangerous
    default: the netting set would be short a member and the CVA would **understate**, plausibly and
    silently, which is the class of wrong number this project refuses rather than rounds.
    """
    held = []
    for trade in book.request.position.trades:
        exposure = event.exposures.get(trade)
        if exposure is None:
            raise ValueError(
                f"the step at {event.to} supplies no exposure for a held "
                f"{type(trade.product).__name__}: a netting set short a member understates the CVA "
                "silently, so the missing exposure is refused rather than skipped"
            )
        held.append(exposure)
    return held


def live_book_report(
    book: LifecycleBook,
    events: Sequence[LifeEvent],
    credit: CreditTerms,
) -> tuple[LifeStep, ...]:
    """The book's life: one `LifeStep` per event, each on the book as it then stands.

    Composition only — `advance`, `exercise`, `total_mark` and R4.4's netted CVA, threaded across
    dates. Nothing here re-derives a mark, an exercise decision or an exposure.

    Refuses an empty life: no events is a caller error, and an empty report would read as "nothing
    happened".

    **It does NOT re-check the ordering, and the first draft did** — a loop refusing any step dated
    before the previous one. `advance` already refuses a backward step, and because it sets the book's
    `valuation_date` to `to`, "the previous step's date" *is* the book's own date: the two guards were
    fully equivalent, differing only in their message. The mutation sweep found it by surviving twice
    (bypass the guard, and point it at the inception date instead of the previous step) — both
    survivors, because the other mechanism caught the same input and produced an indistinguishable
    refusal. That is the *agreeing-mechanisms* shape (§4's refusal-identity clause, and the
    redundant-enforcement lesson R4.2 paid for), and a diagnostic nicety is not worth a guard that
    cannot fail. The ordering refusal belongs to `advance`, which owns the invariant.
    """
    if not events:
        raise ValueError(
            "a life needs at least one event: an empty sequence would report nothing happened, "
            "which is a report, and the wrong one"
        )

    steps: list[LifeStep] = []
    current = book
    for event in events:
        current = advance(current, event.to, event.market)
        if event.exercise is not None:
            current = exercise(
                current,
                event.exercise.exercised,
                event.exercise.entered,
                event.exercise.decision,
            )

        mark = total_mark(current)
        if isinstance(mark, PricingFailure):
            # **A refusal is a refusal, and it is load-bearing here** (§3.4, and `total_mark`'s own
            # reasoning): a step whose mark could not be produced has no funding base, so continuing
            # would mean inventing one. Reporting the step with a zero FVA would be a number and the
            # wrong one -- "could not be valued" and "costs nothing to fund" are different answers.
            # Named by step, because a life knows which of its steps failed and the failure alone
            # does not.
            raise ValueError(
                f"the book cannot be marked at {event.to}, so its life cannot be reported from "
                f"there: {mark.reason}"
            )
        netted = netted_exposure(_exposures_held(current, event))
        adjustment = mc_exposure_cva(
            netted,
            credit.survival,
            credit.discount,
            credit.loss_given_default,
            credit.currency,
        )
        # The funding base is the CLEAN mark: realized cash needs no funding (module docstring).
        clean = mark.pv - current.realized
        funding = funding_valuation_adjustment(
            clean.amount, adjustment.pv.amount, credit.funding_spread
        )
        steps.append(
            LifeStep(
                at=event.to,
                mark=mark,
                credit_adjustment=adjustment.pv,
                funding_adjustment=Money(funding, credit.currency),
            )
        )
    return tuple(steps)
