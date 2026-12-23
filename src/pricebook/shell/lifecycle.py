"""The lifecycle book and settlement (L6). R4.1, tranche 117 — the layer's first event.

**Settlement is the event that defines the layer.** Before it a position is a pure reprice: ask for a
mark, get a mark, nothing is carried. After it the position *remembers* — a flow that has paid is no
longer in the mark, and the cash it paid is held. That is the whole of what a shell adds, and it is
why this is the first R4 tranche rather than one of its features.

**The identity the layer must satisfy: value is conserved across the settlement instant.** At a pay
date the discount factor is 1, so the flow's clean-mark PV *equals* its cash amount; settling moves
exactly that amount out of the mark and into realized cash, leaving `realized + clean` unchanged. The
reason this is the correctness anchor rather than another invariant-6 check is that **invariant 6
cannot see what it checks**: invariant 6 only *excludes* a past flow, and has no realized-cash side to
conserve against — so a shell that debited the mark and mis-credited the cash would satisfy every
invariant-6 oracle in the tree while losing value.

**And it is the INSTANT, not the interval.** Advancing *past* a pay date legitimately moves
`realized + clean`: realized cash is held nominal while the remaining mark is a PV at the later date,
so time value accrues. Conservation is the instantaneous identity at the pay date; the oracle asserts
the interval is *not* conserved, so the distinction is measured rather than described.

**Why `advance` returns new state.** §3's no-mutation rule is about the engine, but a stateful layer
is exactly where it stops being free — so each step's state is a frozen value and `advance` produces
the next one. A reprice at step `t` is then the same every time, and a settled flow stays settled: the
double-credit on a second `advance` is the failure a stateful layer invites, and immutability plus
`is_historical` is what forecloses it.

Provenance:
  stock:  none - the archived predecessor had no shell layer; this is the §0 promise built fresh
  source: none - a STRUCTURAL tranche (§1's two-track rule): the oracle is the verified catalogue and
          the conservation identity, not a book's closed form
  oracle: tests/L6/test_lifecycle_shell.py - value conservation across the settlement instant as the
          anchor (with the interval asserted NOT conserved, so the near-miss is pinned); the
          composition identity stated as a telescoping guard; idempotent re-advance and
          path-independence over the settle dates; the straddle premise that the founding fixture
          settles anything at all; a named refusal for a backwards advance; and a failure value, not
          realized cash alone, when the clean mark cannot be produced
  crosscheck: none - a stateful shell over the pure core, with no new numerics: every number is the
          L4 engine's, already cross-checked where it is produced
  slice:  tranche 117 - R4.1: the lifecycle shell and settlement; L6 opens
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date

from pricebook.engine.pricing_request import value
from pricebook.foundation.money import Money
from pricebook.foundation.results import PricingFailure, PricingResult
from pricebook.foundation.time_measure import is_historical
from pricebook.market.snapshot import MarketSnapshot
from pricebook.products.cash import FixedCashflow
from pricebook.products.pricing_request import PricingRequest
from pricebook.risk.bumps import _rebuilt


@dataclass(frozen=True)
class LifecycleBook:
    """A position and what has happened to it: the request, where it stands, and the cash it holds.

    Three fields. `request` carries the position *and* the models (R1's `PricingRequest`), which is
    why the shell does not hold them separately — a second copy of either could disagree with the one
    the mark is actually taken from.

    `valuation_date` is carried **beside** the request rather than read out of it, and that is not
    duplication: the request's `as_of` is what the engine prices at, while this is where the *book*
    stands. They coincide here because `advance` moves both together, and the composition oracle
    asserts exactly that — a shell whose two dates drifted would mark at one date and settle at
    another, which is the defect the pairing exists to make impossible.

    `realized` is `Money`, so the currency-mixing guard is the backstop: realized cash is one
    currency per R1's netting ruling. A cross-currency realized account needs the conversion layer
    FX5 deferred to `to_go_deeper`, and is not invented here.
    """

    request: PricingRequest
    valuation_date: date
    realized: Money

    def __post_init__(self) -> None:
        if self.request.as_of != self.valuation_date:
            raise ValueError(
                f"the book stands at {self.valuation_date} but its request prices as of "
                f"{self.request.as_of}: a shell that marks at one date and settles at another is the "
                "defect pairing the two exists to prevent"
            )


def _due(product: object, through: date) -> Money | None:
    """The cash a product pays on or before `through`, or `None` if it pays none.

    **Narrow on purpose, and the narrowness is the §6 call.** A `FixedCashflow` *is* a cashflow, so
    the shell can settle it without inventing anything; every other product's past flows are already
    excluded from the mark by invariant 6, so nothing is lost today. A general "what does this product
    pay, and when" protocol is what R4.2's remembered fixing and R4.3's exercise will actually pull —
    writing it now would be a speculative extension point for products that cannot yet answer it,
    which is what §6 forbids. The shape is decided at the second real consumer, not here.
    """
    if not isinstance(product, FixedCashflow):
        return None
    flow = product.cashflow
    return flow.amount if is_historical(flow.date, through) else None


def advance(book: LifecycleBook, to: date, market: MarketSnapshot) -> LifecycleBook:
    """The book at `to` under `market`, with every cashflow due by then settled into realized cash.

    **`market` is a parameter because the shell must not invent it, and that was a build finding.**
    A first version advanced only the snapshot's `valuation_date` and kept the curves — which is
    inconsistent, because a `DiscountCurve` carries its own anchored time measure: with a curve
    anchored at the old date, `df` at the new valuation date is `0.990185`, not `1`, so "the flow's PV
    equals its cash at the pay date" silently failed by **2,453.63** on this tranche's fixture. The
    shell cannot fix that by re-anchoring the curve: re-deriving market data *is* computing, which is
    exactly what §2 forbids at L6 (and what §0's pluggability means — a provider supplies the
    snapshot, the library does not synthesise one). So a book advancing through time is handed the
    market as of where it is going.

    Returns **new state**; the book handed in is untouched. A settled flow stays settled because
    settlement is derived from `is_historical` against the *new* date rather than accumulated
    incrementally — so re-advancing to the same date is idempotent by construction and a sequence of
    advances equals one advance to the same point, which is what "remembers" has to mean.

    Refuses a **backwards** advance rather than un-settling: rewinding would have to un-remember cash
    the book received, and a shell that silently did so would report a book that never received money
    it did. A lifecycle runs forwards.
    """
    if to < book.valuation_date:
        raise ValueError(
            f"a lifecycle runs forwards: cannot advance backwards from {book.valuation_date} to "
            f"{to}. Rewinding would have to un-remember settled cash, reporting a book that never "
            "received money it did"
        )

    settled = Money(0.0, book.realized.currency)
    for trade in book.request.position.trades:
        amount = _due(trade.product, to)
        if amount is None:
            continue
        # The direction and size are the trade's, exactly as `trade_value` applies them to a PV --
        # a short receives the negative of what a long receives, and the shell must not invent a
        # second convention for the same multiplier.
        settled = settled + Money(
            trade.direction.sign * trade.units * amount.amount, amount.currency
        )

    return LifecycleBook(
        request=replace(book.request, as_of=to, assignment=_remarketed(book.request, market)),
        valuation_date=to,
        realized=settled,
    )


def _remarketed(request: PricingRequest, market: MarketSnapshot) -> dict:
    """The request's models, each carrying `market` instead of the one it held.

    A model carries the snapshot it was calibrated to (§3), so the shell cannot hand the engine a new
    market by any route except through the models — and it must, or the engine would keep pricing at
    the old date and invariant 6 would never fire for the flows that just settled.

    **Substituting, never deriving.** The shell swaps in the snapshot it was given; it does not
    re-anchor a curve, re-bootstrap, or roll anything forward. That line is what "remembers, never
    computes" means in practice, and the model whose market is replaced is otherwise untouched, so a
    model's own calibrated parameters survive the advance intact.
    """
    # `_rebuilt` is reused rather than re-derived: it already single-homes the one awkward fact that
    # the tree has **no `Priceable` protocol** (a standing decision), so a model's dataclass-ness is a
    # runtime fact rather than a typed one — it checks it, raises with its own message, and confines
    # the `cast` to one place. A second copy here would be the drifted-duplication shape (F-11.1), and
    # it would drift: this one would not know about a future non-dataclass model that one refused.
    return {
        product_type: (_rebuilt(model, market=market) if hasattr(model, "market") else model)
        for product_type, model in request.assignment.items()
    }


def total_mark(book: LifecycleBook) -> PricingResult | PricingFailure:
    """`realized cash + the clean mark` — what the position is worth, life included.

    Where R1's mark was the clean mark alone, a book that has settled flows is worth the cash it holds
    *plus* what remains. **A refusal is a refusal**: if the clean mark cannot be produced the answer is
    a `PricingFailure`, not the realized cash on its own, which would be a number and the wrong one
    (R2's reasoning — "no value" and "could not be valued" are different answers a report must not
    confuse).
    """
    clean = value(book.request)
    if isinstance(clean, PricingFailure):
        return clean
    return PricingResult(
        pv=book.realized + clean.pv,
        accrued=clean.accrued,
        standard_error=clean.standard_error,
    )
