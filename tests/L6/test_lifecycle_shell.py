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

from dataclasses import FrozenInstanceError
from datetime import date, timedelta
from typing import Any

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

LONG, SHORT = TradeDirection.LONG, TradeDirection.SHORT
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


#: **The trade sizes and directions are NON-DEGENERATE, and the first fixture was not.** With every
#: trade `LONG` at `units=1.0`, `direction.sign * units` is `+1 * 1` — so a shell ignoring both
#: factors entirely credits the same cash, and the mutation dropping them **survived the whole file**.
#: The "a one makes a factor invisible" shape (§4's degenerate-fixture family), in the layer's first
#: fixture: a short leg and a non-unit size are what make the multiplier load-bearing.
SIZES = ((3.0, LONG), (2.0, SHORT), (1.0, LONG))


def _request(valuation_date: date = START) -> PricingRequest:
    return PricingRequest(
        position=Position(
            trades=tuple(
                Trade(product=FixedCashflow(cashflow=flow), units=units, direction=direction)
                for flow, (units, direction) in zip(FLOWS, SIZES)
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

def test_VALUE_IS_CONSERVED_as_the_valuation_date_APPROACHES_the_pay_date_at_a_MEASURED_RATE():
    """**The correctness anchor — and its FORM is a build finding, not the spec's guess.**

    The spec named the obligation ("value is conserved across the settle") and left the form to the
    build, which is §4's obligation-not-form rule. The form the mathematics supplies is **not** an
    exact identity at the pay date, because **invariant 6 excludes a flow due *on or before* the
    valuation date**: the moment the book stands at the pay date the engine has already dropped the
    flow, so there is no instant at which it sits in the mark at par to be conserved against. A first
    attempt asserted exactly that and failed by the flow's whole face.

    What does hold is a **limit**: as the valuation date approaches the pay date from below, the clean
    mark approaches `realized + clean` at the pay date, and the gap is the interval's time value — so
    it closes at **first order in the gap**. Measured: halving the gap halves the error, ratios
    **1.999, 2.000, 2.000, 2.000** over 16 → 1 days, and at one day out the gap is **133.32** against a
    book of 1,216,465 at 4%, which is one day's carry on the whole book to the cent.

    So the anchor is the **rate** (the T25 detector, now at the shell), not an exact zero — and a
    mutation that credits the wrong cash breaks the limit it converges to, which is what gives this
    oracle its power. A flat band would have absorbed exactly the defect it is here to catch.
    """
    at_pay = advance(_book(), FIRST_PAY, _market(FIRST_PAY))
    settled_total = total_mark(at_pay)
    assert isinstance(settled_total, PricingResult), settled_total

    errors = []
    for gap in (16, 8, 4, 2, 1):
        approaching = value(_request(FIRST_PAY - timedelta(days=gap)))
        assert isinstance(approaching, PricingResult), approaching
        errors.append(abs(approaching.pv.amount - settled_total.pv.amount))

    ratios = [a / b for a, b in zip(errors, errors[1:])]
    for ratio in ratios:
        assert 1.8 < ratio < 2.2, (ratios, errors)

    # and the limit it converges TO is the settled total, not merely *some* number: one day out the
    # gap is the book's own one-day carry, which is what makes this the conservation statement and
    # not an arbitrary convergence
    one_day_carry = settled_total.pv.amount * RATE / 365.0
    assert errors[-1] == pytest.approx(one_day_carry, rel=0.02), (errors[-1], one_day_carry)


def test_the_CREDITED_CASH_is_the_FLOWS_FACE_which_invariant_6_CANNOT_see():
    """The half invariant 6 is structurally blind to, and the reason conservation is the anchor.

    Invariant 6 only ever *excludes* a past flow — it has **no realized-cash side**. So a shell that
    excluded exactly the right flows while crediting the **wrong amount** (the PV discounted from the
    old date rather than the face, say — which is 247,546.37 against 250,000.00 on this fixture, the
    2,453.63 a first build of this tranche actually produced) satisfies every invariant-6 oracle in
    the tree while losing value.

    So the credited cash is pinned against the flows' **face amounts** directly, computed here from the
    fixture rather than read back from the shell (§4 independence), with the trade's sign and units
    applied as `trade_value` applies them to a PV — a shell inventing a second convention for the same
    multiplier is the other way this goes wrong.
    """
    at_pay = advance(_book(), FIRST_PAY, _market(FIRST_PAY))
    expected = sum(
        direction.sign * units * flow.amount.amount
        for flow, (units, direction) in zip(FLOWS, SIZES)
        if flow.date <= FIRST_PAY
    )
    assert at_pay.realized.amount == pytest.approx(expected, rel=1e-12)
    assert at_pay.realized.currency == USD

    # the premise that makes it discriminating: face and discounted-PV are MATERIALLY apart here, so
    # crediting the wrong one of the two cannot hide in a tolerance
    discounted = expected * DiscountCurve.flat(START, RATE, DC).df(FIRST_PAY)
    assert abs(expected - discounted) > 2_000.0, (expected, discounted)


def test_conservation_is_the_INSTANT_not_the_INTERVAL_and_that_is_asserted_both_ways():
    """The near-miss the spec names, pinned so a later reader cannot mistake one for the other.

    Advancing *past* a pay date correctly moves `realized + clean`: realized cash is held nominal
    while the remaining mark is a PV at the later date, so time value accrues and conservation does
    **not** hold across the interval. Asserting only the instant would leave the stronger-looking
    claim available to someone who had not thought about it; asserting the interval *fails* is what
    makes the distinction a measurement rather than a comment.
    """
    at_pay = advance(_book(), FIRST_PAY, _market(FIRST_PAY))
    later = advance(_book(), SECOND_PAY, _market(SECOND_PAY))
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
    advanced = advance(_book(), SECOND_PAY, _market(SECOND_PAY))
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
    once = advance(_book(), SECOND_PAY, _market(SECOND_PAY))
    twice = advance(once, SECOND_PAY, _market(SECOND_PAY))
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
    advance(original, LATER_PAY, _market(LATER_PAY))
    assert original.realized == before_realized
    assert original.valuation_date == before_date

    # Assigned through a deliberately loose alias, not a `type: ignore` — the charter forbids
    # suppressions (§7) and the `debt` gate counts them (§8, which caught this line's first draft, as
    # it caught the same slip at T109's L0 test). pyright's static refusal is exercised in CI; what a
    # runtime test can add is that bypassing it still fails loudly.
    mutable: Any = original
    with pytest.raises(FrozenInstanceError):
        mutable.realized = Money(1.0, USD)


def test_a_SEQUENCE_of_advances_equals_ONE_advance_to_the_same_date():
    """Path independence over the settle dates, which is what "remembers" has to mean: walking
    through both pay dates accumulates the same cash as jumping straight to the second, because the
    flows settled are the same set either way."""
    stepwise = advance(advance(_book(), FIRST_PAY, _market(FIRST_PAY)), SECOND_PAY, _market(SECOND_PAY))
    direct = advance(_book(), SECOND_PAY, _market(SECOND_PAY))
    assert stepwise.realized.amount == pytest.approx(direct.realized.amount, rel=1e-12)
    # 3 x 250,000 long, then 2 x 400,000 SHORT -- so the second settle REDUCES the cash,
    # which a sign-blind shell could not reproduce
    assert stepwise.realized.amount == pytest.approx(3.0 * 250_000.0 - 2.0 * 400_000.0, rel=1e-12)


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
    assert advance(_book(), FIRST_PAY, _market(FIRST_PAY)).realized.amount > 0.0
    # and a flow remains unsettled, so the clean mark is non-zero -- the other half of the premise
    assert LATER_PAY > SECOND_PAY

    # three flows, so the per-flow loop is exercised rather than a single-flow path
    assert len(FLOWS) >= 3


def test_advancing_BACKWARDS_is_REFUSED_rather_than_silently_unsettling():
    """A lifecycle runs forwards. Rewinding would have to *un*-remember settled cash, and a shell that
    silently did so would report a book that had never received money it did receive — so this is a
    refusal, named, rather than a reverse-settle nobody asked for."""
    advanced = advance(_book(), SECOND_PAY, _market(SECOND_PAY))
    with pytest.raises(ValueError, match="backwards"):
        advance(advanced, FIRST_PAY, _market(FIRST_PAY))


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


def test_a_backwards_advance_is_REFUSED_from_a_MULTI_STEP_history_too():
    """The **second independent killer** for the backwards refusal, which the sweep flagged as a
    single-killer (§9 records those because a later *test* deletion silently reopens the hole).

    Not a restatement: the first case rewinds one step from a single advance, this one rewinds past
    an *intermediate* settle to before the whole history — the case where un-remembering would discard
    cash from two different settles rather than one, and where a shell that compared against only the
    most recent step's date would wrongly allow it.
    """
    walked = advance(
        advance(_book(), FIRST_PAY, _market(FIRST_PAY)), SECOND_PAY, _market(SECOND_PAY)
    )
    assert walked.realized.amount != 0.0, "the premise: there is cash to un-remember"

    with pytest.raises(ValueError, match="backwards"):
        advance(walked, START, _market(START))

    # and the refusal names BOTH dates, so a reader learns what it was asked to do (§4's refusal
    # clause: naming which bound, not merely that one was hit)
    with pytest.raises(ValueError) as refusal:
        advance(walked, FIRST_PAY, _market(FIRST_PAY))
    assert str(SECOND_PAY) in str(refusal.value) and str(FIRST_PAY) in str(refusal.value)


def test_the_TOTAL_IS_realized_PLUS_clean_and_a_book_that_HELD_cash_before_shows_it():
    """The **second killer** for the total's composition, which the sweep flagged as a single-killer.

    Distinct from the conservation rate, which is structurally blind to it: that oracle compares an
    approaching clean mark against `total_mark`, so a total that silently dropped realized cash still
    converges — to a different limit, at the same first-order rate, with the carry check scaling along
    with it. The rate says the *shape* is right and cannot say the total is *complete*.

    So this pins the composition directly, on a book that **already holds cash before any advance** —
    which no other test here has, since the others start at zero and accumulate. A shell whose total
    forgets realized cash reports a book poorer than it is by exactly what it has been paid.
    """
    held = LifecycleBook(
        request=_request(START), valuation_date=START, realized=Money(777_000.0, USD)
    )
    total, clean = total_mark(held), value(held.request)
    assert isinstance(total, PricingResult) and isinstance(clean, PricingResult)

    assert total.pv.amount == pytest.approx(777_000.0 + clean.pv.amount, rel=1e-12)
    assert total.pv.currency == USD
    # the premise: the cash is a material share of the total, so dropping it is not a rounding matter
    assert 777_000.0 > 0.3 * abs(total.pv.amount)


def test_ADVANCING_a_book_that_ALREADY_HOLDS_CASH_does_not_DISCARD_it():
    """**An R4.1 defect, found by R4.2's fixture and fixed there — pinned here, where it belongs.**

    R4.1 set `realized = settled`, the cumulative amount due by the new date. That is correct for a
    book opening at zero, which every R4.1 fixture did — and it **silently discarded** any cash a book
    already held: a book seeded with 123,456 lost it on the first advance. No R4.1 oracle could see it
    because no R4.1 fixture both **held opening cash and advanced**; the degeneracy was in the
    fixtures' shared shape, not in any one of them (the F-1.2 systemic-convention family, in the
    layer's first tranche).

    Losing value without saying so is the worst thing a shell can do, so the credit is now an
    increment derived from the two dates — and the two R4.1 properties are asserted here alongside it,
    because an increment is exactly what could break them.
    """
    seeded = LifecycleBook(
        request=_request(START), valuation_date=START, realized=Money(123_456.0, USD)
    )
    after = advance(seeded, FIRST_PAY, _market(FIRST_PAY))
    assert after.realized.amount == pytest.approx(123_456.0 + 3.0 * 250_000.0, rel=1e-12)

    # idempotent: re-advancing adds exactly zero, not another settle
    again = advance(after, FIRST_PAY, _market(FIRST_PAY))
    assert again.realized.amount == pytest.approx(after.realized.amount, rel=1e-12)

    # and path-independent: the increments telescope to one advance
    direct = advance(seeded, SECOND_PAY, _market(SECOND_PAY))
    stepwise = advance(after, SECOND_PAY, _market(SECOND_PAY))
    assert stepwise.realized.amount == pytest.approx(direct.realized.amount, rel=1e-12)
