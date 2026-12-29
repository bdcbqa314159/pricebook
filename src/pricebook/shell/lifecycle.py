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

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from datetime import date

from pricebook.engine.pricing_request import value
from pricebook.foundation.inflation import InflationIndex
from pricebook.foundation.money import Money
from pricebook.foundation.results import PricingFailure, PricingResult
from pricebook.foundation.time_measure import is_historical
from pricebook.market.fixing_series import FixingSeries
from pricebook.market.snapshot import MarketSnapshot
from pricebook.products.cash import FixedCashflow
from pricebook.engine.hw_bermudan import ExerciseDecision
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
    #: The index prints this book **observed** at the step that crossed their fixing date (R4.2).
    #: A reset is a projection before its fixing date and a **fact** after it, so the shell owns the
    #: fact the way it owns realized cash: a later market is a projection and may *restate* a past
    #: print, and a remembered fact must not follow a revision. Empty until a reset is crossed, which
    #: is what keeps "past → observed" distinguishable from "future → projected" — a shell that
    #: pre-filled this would be freezing the series rather than remembering anything.
    observed: Mapping[InflationIndex, FixingSeries] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.request.as_of != self.valuation_date:
            raise ValueError(
                f"the book stands at {self.valuation_date} but its request prices as of "
                f"{self.request.as_of}: a shell that marks at one date and settles at another is the "
                "defect pairing the two exists to prevent"
            )


def _due_between(product: object, after: date, through: date) -> Money | None:
    """The cash a product pays **after** `after` and on or before `through`, or `None` for none.

    The window is what makes the credit an increment rather than a restatement, so a book that
    already holds cash keeps it (see `advance`). Both bounds use the same `is_historical` predicate,
    so "settled" means exactly one thing at both ends and the two cannot drift apart.
    """
    due_now = _due(product, through)
    if due_now is None:
        return None
    if _due(product, after) is not None:
        return None          # already settled before this book's current date
    return due_now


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

    # **Incremental, not absolute — an R4.1 defect R4.2's fixture found.** R4.1 set
    # `realized = settled`, where `settled` is the cumulative amount due by `to`. That is correct for
    # a book opening at zero, which every R4.1 fixture did, and it **silently discards** any cash a
    # book already held: a book seeded with 123,456 lost it on the first advance. Losing value without
    # saying so is the worst defect a shell can have, and no R4.1 oracle could see it because no R4.1
    # fixture both held opening cash *and* advanced.
    #
    # So the increment is derived from the two dates — what is due by `to` minus what was due by the
    # date the book already stands at — and added to what it holds. Both R4.1 properties survive
    # because the increment is a *difference of derived cumulatives*: re-advancing to the same date
    # adds exactly zero (idempotent), and a sequence of advances telescopes to one (path-independent).
    settled = Money(0.0, book.realized.currency)
    for trade in book.request.position.trades:
        amount = _due_between(trade.product, book.valuation_date, to)
        if amount is None:
            continue
        # The direction and size are the trade's, exactly as `trade_value` applies them to a PV --
        # a short receives the negative of what a long receives, and the shell must not invent a
        # second convention for the same multiplier.
        settled = settled + Money(
            trade.direction.sign * trade.units * amount.amount, amount.currency
        )

    observed = _observed_through(book.observed, market, to)
    return LifecycleBook(
        request=replace(
            book.request,
            as_of=to,
            assignment=_remarketed(book.request, _with_observed(market, observed)),
        ),
        valuation_date=to,
        realized=book.realized + settled,
        observed=observed,
    )


def _observed_through(
    already: Mapping[InflationIndex, FixingSeries],
    market: MarketSnapshot,
    to: date,
) -> Mapping[InflationIndex, FixingSeries]:
    """The prints this book has observed, extended with those now historical under `market`.

    **Observe once.** A print already remembered is never overwritten, which is the whole of what
    "a fixing is a fact after its fixing date" means operationally: a later market may *restate* it
    (statistical offices revise), and following the revision would make the shell's memory a
    projection again. So the earlier observation wins, and the only prints added are ones this book
    had not seen.

    Only reference months on or before `to` are observed — a future print in the supplied series is a
    **projection**, not a fact, and taking it would freeze the curve rather than remember a reset.
    """
    # **One guard, not two.** A first version enforced observe-once *twice* — the filter skipped a
    # month already seen, and the merge then let `seen` win anyway — so a mutation removing either
    # was a no-op and **survived the suite**. Two mechanisms for one rule is the shape §6 calls a
    # defect waiting to be found: neither is testable while the other stands, and the day one is
    # "simplified away" the rule quietly leaves with it. So the merge order is the single guard
    # (`seen` last, so the remembered print wins), and the filter speaks only about *facts versus
    # projections* — one condition, one reason, each killable.
    extended = dict(already)
    for index, series in market.fixings.items():
        # **Composing the atom, not restating it (F-14.3, re-audit #14).** This was written
        # `month <= to` — the same comparison `is_historical` *is*, written out — which cost twice
        # over: the site sat outside the standing proactive invariant-6 run (whose enumeration is
        # the atom's CALL sites, so it was complete over callers and not over the boundary), and its
        # own boundary went unoracled, a `<=`→`<` flip surviving the whole suite. The atom exists
        # precisely so a divergence between consumers is inexpressible; a site that never looks the
        # boundary up is outside that guarantee entirely (C10's T41b addendum, now on a fixing
        # rather than a flow).
        facts = {
            month: level
            for month, level in series.prints.items()
            if is_historical(month, to)
        }
        if not facts:
            continue
        seen = dict(extended[index].prints) if index in extended else {}
        extended[index] = FixingSeries(prints={**facts, **seen})
    return extended


def _with_observed(
    market: MarketSnapshot, observed: Mapping[InflationIndex, FixingSeries]
) -> MarketSnapshot:
    """`market` with this book's remembered prints laid **over** its own.

    The shell supplies state it owns; it does not re-derive market data (§2, and R4.1's
    market-as-a-parameter ruling). The remembered print wins where the two disagree — that is the
    point — while every print the shell has not observed comes from the provider untouched, so future
    resets still project.
    """
    if not observed:
        return market
    merged = dict(market.fixings)
    for index, series in observed.items():
        provider = dict(merged[index].prints) if index in merged else {}
        merged[index] = FixingSeries(prints={**provider, **dict(series.prints)})
    return replace(market, fixings=merged)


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


def exercise(
    book: LifecycleBook,
    exercised: object,
    entered: object,
    decision: ExerciseDecision,
) -> LifecycleBook:
    """`book` with `exercised` replaced by `entered` — the first event that changes what a book HOLDS.

    R4.1 settled flows into cash and R4.2 remembered a fixing; both changed what a book *holds*
    without changing *what it is*. This replaces one trade with another, and the discipline that keeps
    it shell work rather than engine work is that **the shell does not decide**.

    **Decision-as-an-input, the sibling of market-as-a-parameter (ruled 0599).** Deciding an exercise
    policy is *computing*, which §2 forbids at L6 exactly as it forbids re-anchoring a curve. So the
    caller supplies the engine's verdict and the shell performs the transition. The general line this
    came from: **the shell takes the engine's computed quantities as inputs and contributes only
    remembered state.**

    **And it is not decision-UNCHECKED.** The parameter is the engine's own `ExerciseDecision` — the
    type `exercise_decision` returns, carrying both values — and a decision whose `exercise` is false
    is refused. A caller therefore cannot hand the shell an exercise the induction would not have
    made, because the only thing it accepts is the induction's own verdict. Structural rather than
    asserted, which is the stronger form: there is no shape for the lie to take.

    The entering trade **inherits the exercised one's size and direction** — a transition, not a new
    position taken at a size nobody chose — and every other holding, the realized cash and the
    observed fixings are carried through untouched (the R4 opening-state premise, 0596: this is the
    event where state could most easily be dropped on the floor).
    """
    if not decision.exercise:
        raise ValueError(
            f"the engine's decision at this state is to hold: a continuation value of "
            f"{decision.continuation_value} exceeds the exercise value of "
            f"{decision.exercise_value}, so exercising here is sub-optimal and the shell will not do "
            "it — the decision is the engine's and the shell reads it, never overrides it"
        )

    trades = book.request.position.trades
    matched = [trade for trade in trades if trade.product is exercised]
    if not matched:
        raise ValueError(
            f"this book does not hold {type(exercised).__name__}, so there is nothing to exercise; "
            "a shell that appended the entered trade anyway would grow a position nobody took"
        )
    original = matched[0]

    replaced = tuple(
        replace(trade, product=entered) if trade is original else trade for trade in trades
    )
    return LifecycleBook(
        request=replace(
            book.request, position=replace(book.request.position, trades=replaced)
        ),
        valuation_date=book.valuation_date,
        realized=book.realized,
        observed=book.observed,
    )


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
