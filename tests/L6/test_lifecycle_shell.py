"""The lifecycle shell: settlement, and value conserved across it — R4.1 (tranche 117), **L6 opens**.

The first stateful layer, and the imperative shell §0 has promised from the start around the pure
core. It is also the one dimension of "risk a position" still missing: **over its life**. A position
has been markable, riskable and stressable since R1-R3; until now it could not *remember* anything.

**The discipline the layer must hold (§2): L6 remembers, never computes.** The shell holds state and
calls the L4 engine for the mark; it prices nothing itself, and nothing below L6 imports it — which is
what keeps §3's statelessness validation (the parallel suite) intact above a layer that is, by
design, stateful.

**The anchor is VALUE CONSERVATION across the settlement instant, and the reason it is the anchor is
that invariant 6 cannot see what it checks.** At the pay date the discount factor is 1, so a flow's
clean-mark PV *equals* its cash amount; settling moves exactly that amount out of the mark and into
realized cash, leaving `realized + clean` unchanged across the instant. Invariant 6 only ever
*excludes* a past flow — it has no realized-cash side to conserve against — so a shell that debited
the mark and mis-credited (or dropped) the cash would satisfy every invariant-6 oracle in the tree.

**What conservation is NOT, stated because the near-miss is tempting.** It is not an identity across a
time *advance*. Advancing past a pay date correctly introduces time value: realized cash is held
nominal while the remaining mark is a PV at the later date, so `realized + clean` legitimately moves.
The identity is **instantaneous, at the pay date** — pin the instant, not the interval.
"""

from datetime import date, timedelta

import pytest

from pricebook.engine.pricing_request import value
from pricebook.foundation.cashflow import Cashflow
from pricebook.foundation.day_count import DayCountConvention
from pricebook.foundation.money import Currency, Money
from pricebook.foundation.results import PricingFailure, PricingResult
from pricebook.market import CurveKey, CurveRole, CurveSet, DiscountCurve, MarketSnapshot
from pricebook.models.discounting_model import DiscountingModel
from pricebook.products.cash import FixedCashflow
from pricebook.products.position import Position
from pricebook.products.pricing_request import PricingRequest
from pricebook.products.trade import Trade, TradeDirection
from pricebook.shell.lifecycle import LifecycleBook, advance, total_mark

LONG = TradeDirection.LONG
USD = Currency("USD")
DC = DayCountConvention.ACT_365_FIXED
START = date(2026, 1, 15)
RATE = 0.04

#: **The straddle is the shell's founding fixture** (§4, the T40/F-1.2 family). Flows due *strictly
#: between* the old and the new valuation date are what `advance` has to settle; a fixture whose first
#: pay date is the start date settles nothing and every oracle below goes vacuous — the systemic
#: fixture-convention warning, in the layer's very first test file.
FIRST_PAY = START + timedelta(days=90)
SECOND_PAY = START + timedelta(days=180)
LATER_PAY = START + timedelta(days=400)

#: Non-zero flows AND a non-zero remaining mark, so conservation is a real `a = a` across a
#: non-trivial split rather than `0 = 0`; and **three** flows so a per-flow settle loop is exercised
#: rather than a single-flow path (the T30 duplicated-guard / single-period family).
FLOWS = (
    Cashflow(date=FIRST_PAY, amount=Money(250_000.0, USD)),
    Cashflow(date=SECOND_PAY, amount=Money(400_000.0, USD)),
    Cashflow(date=LATER_PAY, amount=Money(1_000_000.0, USD)),
)


def _market(valuation_date: date = START) -> MarketSnapshot:
    return MarketSnapshot(
        valuation_date=valuation_date,
        curves=CurveSet(
            {CurveKey(CurveRole.DISCOUNT, USD): DiscountCurve.flat(valuation_date, RATE, DC)}
        ),
    )


def _request(valuation_date: date = START) -> PricingRequest:
    return PricingRequest(
        position=Position(
            trades=tuple(
                Trade(product=FixedCashflow(cashflow=flow), units=1.0, direction=LONG)
                for flow in FLOWS
            ),
            currency=USD,
        ),
        assignment={FixedCashflow: DiscountingModel(market=_market(valuation_date))},
        as_of=valuation_date,
    )


def _book(valuation_date: date = START) -> LifecycleBook:
    return LifecycleBook(
        request=_request(valuation_date),
        valuation_date=valuation_date,
        realized=Money(0.0, USD),
    )


# =============================================================================================
# 1. The anchor — value conserved across the settlement INSTANT.
# =============================================================================================

def test_VALUE_IS_CONSERVED_across_the_settlement_INSTANT():
    """**The correctness anchor.** Advance to a pay date exactly: at that instant `df = 1`, so the
    flow's clean PV is its cash amount, and settling moves precisely that amount from the mark into
    realized cash. `realized + clean` is therefore unchanged **across the instant**.

    Measured as an **absolute** band against the notional scale, not a relative one: the conserved
    difference *is* zero, and a relative tolerance on an exactly-zero quantity is vacuous (the T55
    lesson — `rel` on a difference-of-equals fails on pure noise).
    """
    before = _book()
    at_pay = advance(before, FIRST_PAY)

    start_total = total_mark(before)
    settled_total = total_mark(at_pay)
    assert isinstance(start_total, PricingResult) and isinstance(settled_total, PricingResult)

    notional = sum(abs(flow.amount.amount) for flow in FLOWS)
    assert settled_total.pv.amount == pytest.approx(
        start_total.pv.amount, abs=1e-6 * notional
    ), (start_total.pv.amount, settled_total.pv.amount)

    # the premise: the split is REAL -- cash actually moved, and a mark actually remains
    assert at_pay.realized.amount == pytest.approx(250_000.0, rel=1e-12)
    clean = value(at_pay.request)
    assert isinstance(clean, PricingResult) and clean.pv.amount > 1_000_000.0


def test_the_conservation_oracle_SEES_what_invariant_6_CANNOT():
    """The reason conservation is the anchor rather than a second invariant-6 check.

    Invariant 6 only *excludes* a past flow: it has no realized-cash side. So a shell that debited the
    clean mark and credited the **wrong amount** to realized cash satisfies every invariant-6 oracle
    in the tree while losing value. Here the two halves are asserted against each other — the amount
    leaving the mark and the amount entering cash are the *same* number, measured independently.
    """
    before, at_pay = _book(), advance(_book(), FIRST_PAY)
    clean_before, clean_after = value(before.request), value(at_pay.request)
    assert isinstance(clean_before, PricingResult) and isinstance(clean_after, PricingResult)

    left_the_mark = clean_before.pv.amount - clean_after.pv.amount
    entered_cash = at_pay.realized.amount - before.realized.amount
    assert entered_cash == pytest.approx(left_the_mark, abs=1e-6 * 250_000.0)

    # and it is a material amount, so a mis-credit of any plausible size is visible
    assert entered_cash > 200_000.0


def test_conservation_is_the_INSTANT_not_the_INTERVAL_and_that_is_asserted_both_ways():
    """The near-miss the spec names, pinned so a later reader cannot mistake one for the other.

    Advancing *past* a pay date correctly moves `realized + clean`: realized cash is held nominal
    while the remaining mark is a PV at the later date, so time value accrues and conservation does
    **not** hold across the interval. Asserting only the instant would leave the stronger-looking
    claim available to someone who had not thought about it; asserting the interval *fails* is what
    makes the distinction a measurement rather than a comment.
    """
    at_pay = advance(_book(), FIRST_PAY)
    later = advance(_book(), SECOND_PAY)
    held_at_pay, held_later = total_mark(at_pay), total_mark(later)
    assert isinstance(held_at_pay, PricingResult) and isinstance(held_later, PricingResult)

    # the interval is NOT conserved -- the remaining flows are worth more, nearer
    assert held_later.pv.amount > held_at_pay.pv.amount
    gain = held_later.pv.amount - held_at_pay.pv.amount
    assert gain > 1_000.0, gain   # material time value, not rounding


# =============================================================================================
# 2. The consistency guard — stated as telescoping (§4).
# =============================================================================================

def test_the_COMPOSITION_identity_holds_and_is_a_GUARD_not_the_anchor():
    """Advancing the shell and marking equals marking at that date with the settled flows historical.

    Its docstring is the point: **both routes go through `is_historical`**, so this telescopes and is
    satisfied by a shell that excludes the right flows while crediting cash wrongly or not at all.
    It is the consistency guard; the anchor is conservation above.
    """
    advanced = advance(_book(), SECOND_PAY)
    clean = value(advanced.request)
    direct = value(_request(SECOND_PAY))
    assert isinstance(clean, PricingResult) and isinstance(direct, PricingResult)
    assert clean.pv.amount == pytest.approx(direct.pv.amount, rel=1e-12)


# =============================================================================================
# 3. The shell remembers, and advancing is idempotent (§3 lifted to L6).
# =============================================================================================

def test_ADVANCING_TWICE_to_the_same_date_changes_NOTHING():
    """§3's no-mutation and referential transparency, lifted to the shell. A settled flow stays
    settled: a mutation that let `advance` credit a flow again on a second call dies here, and that
    is the failure a stateful layer invites."""
    once = advance(_book(), SECOND_PAY)
    twice = advance(once, SECOND_PAY)
    assert twice.realized == once.realized
    assert twice.valuation_date == once.valuation_date

    first, second = total_mark(once), total_mark(twice)
    assert isinstance(first, PricingResult) and isinstance(second, PricingResult)
    assert second.pv.amount == first.pv.amount


def test_advance_RETURNS_NEW_STATE_and_never_mutates_the_book_it_was_given():
    """The immutability the layer rests on: each step's state is a value, so a reprice at step `t` is
    the same every time. The original book must be untouched after an advance."""
    original = _book()
    before_realized, before_date = original.realized, original.valuation_date
    advance(original, LATER_PAY)
    assert original.realized == before_realized
    assert original.valuation_date == before_date

    with pytest.raises(Exception):
        original.realized = Money(1.0, USD)   # type: ignore[misc]


def test_a_SEQUENCE_of_advances_equals_ONE_advance_to_the_same_date():
    """Path independence over the settle dates, which is what "remembers" has to mean: walking
    through both pay dates accumulates the same cash as jumping straight to the second, because the
    flows settled are the same set either way."""
    stepwise = advance(advance(_book(), FIRST_PAY), SECOND_PAY)
    direct = advance(_book(), SECOND_PAY)
    assert stepwise.realized.amount == pytest.approx(direct.realized.amount, rel=1e-12)
    assert stepwise.realized.amount == pytest.approx(650_000.0, rel=1e-12)


# =============================================================================================
# 4. The premises, and the refusals.
# =============================================================================================

def test_the_FIXTURE_STRADDLES_the_advance_or_every_oracle_above_is_VACUOUS():
    """The founding premise, asserted rather than assumed (§4, the T40/F-1.2 family). If no flow fell
    strictly between the old and the new valuation date, `advance` would settle nothing and every
    conservation oracle would be `0 = 0`. The systemic warning is the sharp one: a shell fixture whose
    first pay date *is* the start date never settles anything."""
    assert START < FIRST_PAY < SECOND_PAY, (START, FIRST_PAY, SECOND_PAY)
    assert FIRST_PAY != START, "a flow due AT the start date would never exercise the settle"
    assert advance(_book(), FIRST_PAY).realized.amount > 0.0
    # and a flow remains unsettled, so the clean mark is non-zero -- the other half of the premise
    assert LATER_PAY > SECOND_PAY

    # three flows, so the per-flow loop is exercised rather than a single-flow path
    assert len(FLOWS) >= 3


def test_advancing_BACKWARDS_is_REFUSED_rather_than_silently_unsettling():
    """A lifecycle runs forwards. Rewinding would have to *un*-remember settled cash, and a shell that
    silently did so would report a book that had never received money it did receive — so this is a
    refusal, named, rather than a reverse-settle nobody asked for."""
    advanced = advance(_book(), SECOND_PAY)
    with pytest.raises(ValueError, match="backwards"):
        advance(advanced, FIRST_PAY)


def test_an_UNPRICEABLE_book_is_a_FAILURE_VALUE_not_a_mark_missing_its_cash():
    """§3.4 at the shell: the total is `realized + clean`, and if the clean mark cannot be produced
    the answer is a refusal — **not** the realized cash alone, which would be a number, and the wrong
    one (R2's reasoning: 'no value' and 'could not be valued' are different answers)."""
    bare = MarketSnapshot(valuation_date=START, curves=CurveSet({}))
    book = LifecycleBook(
        request=PricingRequest(
            position=_request().position,
            assignment={FixedCashflow: DiscountingModel(market=bare)},
            as_of=START,
        ),
        valuation_date=START,
        realized=Money(500_000.0, USD),
    )
    outcome = total_mark(book)
    assert isinstance(outcome, PricingFailure), outcome
