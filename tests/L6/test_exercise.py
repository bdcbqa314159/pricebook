"""Early exercise — R4.3 (tranche 120): the first lifecycle event that changes what a book HOLDS.

R4.1 settled flows into cash and R4.2 remembered a fixing; both changed what a book *holds* without
changing *what it is*. Exercise is the first event that replaces one trade with another — and the
discipline that makes it L6 work rather than engine work is that **the shell does not decide**.

**Decision-as-an-input, the sibling of market-as-a-parameter (ruled 0599).** Deciding an exercise
policy is *computing*, which §2 forbids at L6 exactly as it forbids re-anchoring a curve. So the shell
is **told** "this exercised, into that, at this value" and performs the transition. The through-line
Cowork drew from it is the one to remember: **the shell takes the engine's computed quantities as
inputs and contributes only remembered state.**

**And decision-as-an-input is not decision-unchecked.** The shell accepts the engine's own
`ExerciseDecision` — the type `exercise_decision` returns, carrying both values — and refuses to act
on one whose `exercise` is false. A caller therefore cannot hand it an exercise the induction would
not have made, because the only thing it accepts is the induction's own verdict. That is structural
rather than asserted, which is the stronger form.
"""

from datetime import date, timedelta

import pytest

from pricebook.engine.hw_bermudan import BermudanTerms, ExerciseDecision, exercise_decision
from pricebook.foundation.day_count import DayCountConvention
from pricebook.foundation.money import Currency, Money
from pricebook.foundation.results import PricingResult
from pricebook.market import CurveKey, CurveRole, CurveSet, DiscountCurve, MarketSnapshot
from pricebook.market.fixing_series import FixingSeries
from pricebook.models.hull_white import HullWhiteParams
from pricebook.products.cash import FixedCashflow
from pricebook.products.position import Position
from pricebook.products.pricing_request import PricingRequest
from pricebook.products.trade import Trade, TradeDirection
from pricebook.shell.lifecycle import LifecycleBook, exercise, total_mark
from pricebook.foundation.cashflow import Cashflow
from pricebook.foundation.inflation import IndexInterpolation, InflationIndex
from pricebook.models.discounting_model import DiscountingModel

LONG = TradeDirection.LONG
USD = Currency("USD")
DC = DayCountConvention.ACT_365_FIXED
START = date(2026, 1, 15)
EXERCISE_DATE = START + timedelta(days=365)

PARAMS = HullWhiteParams(kappa=0.05, sigma=0.01)
TERMS = BermudanTerms(exercises=(1.0, 2.0, 3.0), settlements=(2.0, 3.0, 4.0, 5.0), strike=0.03)
#: Deep in the money, so the induction's verdict is EXERCISE — measured, not assumed (the probe at
#: build read E=0.055 against C=0.035 here, and the companion below sits where it continues).
EXERCISING_STATE = 0.02
#: At the money, where the induction CONTINUES (E=0.0024 against C=0.0080) — the companion that makes
#: oracle 2 a distinction rather than a one-sided check.
CONTINUING_STATE = 0.0

#: **The R4 opening-state premise (0596): the book holds non-zero remembered state before the event.**
#: R4.1 shipped a silent value-loss precisely because every fixture opened at zero, so a transition
#: that must *preserve* prior state is only tested against a book whose state is non-trivial.
OPENING_CASH = Money(250_000.0, USD)
INDEX = InflationIndex(name="HICPxT", publication_lag=3, interpolation=IndexInterpolation.FLAT)
OPENING_FIXINGS = {INDEX: FixingSeries(prints={date(2025, 7, 1): 103.5})}

#: The trade that exercises, and the one it enters. Both are plain cashflows here, which is a
#: deliberate fixture choice: R4.3's subject is the **transition**, and a cashflow is the one holdable
#: thing whose mark needs no model beyond discounting — so the oracle reads the transition rather than
#: two pricers' agreement. (Pairing the HW Bermudan's clean decision with a holdable product is
#: `to_go_deeper`, declined at 0599 as new pricing with no puller.)
OPTION = FixedCashflow(cashflow=Cashflow(date=EXERCISE_DATE + timedelta(days=700), amount=Money(900_000.0, USD)))
ENTERED = FixedCashflow(cashflow=Cashflow(date=EXERCISE_DATE + timedelta(days=400), amount=Money(640_000.0, USD)))
OTHER = FixedCashflow(cashflow=Cashflow(date=EXERCISE_DATE + timedelta(days=900), amount=Money(310_000.0, USD)))


def _market(valuation_date: date = EXERCISE_DATE) -> MarketSnapshot:
    return MarketSnapshot(
        valuation_date=valuation_date,
        curves=CurveSet(
            {CurveKey(CurveRole.DISCOUNT, USD): DiscountCurve.flat(valuation_date, 0.03, DC)}
        ),
        fixings=OPENING_FIXINGS,
    )


def _book(valuation_date: date = EXERCISE_DATE) -> LifecycleBook:
    """A book holding the option, a second trade, and **non-zero opening state** (0596's premise)."""
    return LifecycleBook(
        request=PricingRequest(
            position=Position(
                trades=(
                    Trade(product=OPTION, units=1.0, direction=LONG),
                    Trade(product=OTHER, units=2.0, direction=LONG),
                ),
                currency=USD,
            ),
            assignment={FixedCashflow: DiscountingModel(market=_market(valuation_date))},
            as_of=valuation_date,
        ),
        valuation_date=valuation_date,
        realized=OPENING_CASH,
        observed=OPENING_FIXINGS,
    )


def _decision(state: float) -> ExerciseDecision:
    """The induction's verdict, read from the engine — never constructed by hand in the tests that
    assert the shell honours it, so the oracle cannot drift from what the engine actually says."""
    curve = DiscountCurve.flat(START, 0.03, DC)
    return exercise_decision(PARAMS, TERMS, curve, state, 2.0)


# =============================================================================================
# 1. The transition, and what it must preserve.
# =============================================================================================

def test_EXERCISING_REPLACES_the_trade_and_leaves_EVERY_OTHER_holding_alone():
    """The transition itself: the exercised trade is gone, what it entered is there, and the rest of
    the book is untouched. A mutation replacing the wrong trade, or dropping the others, dies here."""
    after = exercise(_book(), OPTION, ENTERED, _decision(EXERCISING_STATE))
    held = [trade.product for trade in after.request.position.trades]

    assert OPTION not in held, "the exercised trade must be gone"
    assert ENTERED in held, "and what it entered must be held"
    assert OTHER in held, "every other holding is untouched"
    assert len(held) == 2, held

    # the entering trade inherits the exercised one's size and direction -- a transition, not a
    # new position taken at a size nobody chose
    entered_trade = next(t for t in after.request.position.trades if t.product is ENTERED)
    original = next(t for t in _book().request.position.trades if t.product is OPTION)
    assert entered_trade.units == original.units
    assert entered_trade.direction == original.direction


def test_the_REMEMBERED_STATE_SURVIVES_the_transition():
    """**The R4 opening-state premise (0596) at the event it was ruled for.** R4.1 shipped a silent
    value loss because no fixture held opening state across a transition; exercise changes what the
    book *is*, which is exactly where cash and fixings could be dropped on the floor.

    Both are asserted, because they are remembered by different mechanisms and a transition could
    preserve one while losing the other."""
    after = exercise(_book(), OPTION, ENTERED, _decision(EXERCISING_STATE))
    assert after.realized == OPENING_CASH
    assert dict(after.observed[INDEX].prints) == dict(OPENING_FIXINGS[INDEX].prints)
    assert after.valuation_date == EXERCISE_DATE

    # the premise: the opening state is MATERIAL, so losing it would be a visible number
    assert OPENING_CASH.amount > 100_000.0 and OPENING_FIXINGS


def test_the_TRANSITION_IS_VALUED_as_the_book_that_HOLDS_what_was_entered():
    """The post-exercise book marks as the book it has become — the entered trade plus the untouched
    rest plus the preserved cash. Computed independently from the fixture rather than read back."""
    after = exercise(_book(), OPTION, ENTERED, _decision(EXERCISING_STATE))
    marked = total_mark(after)
    assert isinstance(marked, PricingResult), marked

    equivalent = total_mark(
        LifecycleBook(
            request=PricingRequest(
                position=Position(
                    trades=(
                        Trade(product=ENTERED, units=1.0, direction=LONG),
                        Trade(product=OTHER, units=2.0, direction=LONG),
                    ),
                    currency=USD,
                ),
                assignment=_book().request.assignment,
                as_of=EXERCISE_DATE,
            ),
            valuation_date=EXERCISE_DATE,
            realized=OPENING_CASH,
            observed=OPENING_FIXINGS,
        )
    )
    assert isinstance(equivalent, PricingResult)
    assert marked.pv.amount == pytest.approx(equivalent.pv.amount, rel=1e-12)

    # and the mark MOVED, so the transition is not a relabelling: the entered trade is worth
    # materially less than the option it replaced
    before = total_mark(_book())
    assert isinstance(before, PricingResult)
    assert abs(marked.pv.amount / before.pv.amount - 1.0) > 0.05


# =============================================================================================
# 2. Decision-as-an-input is not decision-UNCHECKED (oracle 2).
# =============================================================================================

def test_the_shell_REFUSES_a_decision_the_INDUCTION_WOULD_NOT_HAVE_MADE():
    """**The faithfulness guard, and it is structural rather than asserted.** The shell accepts the
    engine's own `ExerciseDecision` and refuses one whose `exercise` is false — so a caller cannot
    hand it an exercise the induction would not make, because the only thing it accepts is the
    induction's verdict.

    The companion state is what makes this a distinction: at `CONTINUING_STATE` the induction says
    continue, and the refusal names that rather than merely rejecting."""
    continuing = _decision(CONTINUING_STATE)
    assert not continuing.exercise, (
        "the premise: the induction must actually say CONTINUE here, or this oracle is one-sided"
    )
    with pytest.raises(ValueError, match="continuation"):
        exercise(_book(), OPTION, ENTERED, continuing)


def test_the_two_fixture_states_GENUINELY_STRADDLE_the_exercise_boundary():
    """The degeneracy premise behind oracle 2 (§4): one state must exercise and the other continue, or
    the refusal above and the transition below are testing the same branch. Measured from the engine,
    not assumed from the strike."""
    exercising, continuing = _decision(EXERCISING_STATE), _decision(CONTINUING_STATE)
    assert exercising.exercise and not continuing.exercise

    # and both margins are material, so neither sits on the boundary where a tiny change flips it
    assert exercising.exercise_value > 1.2 * exercising.continuation_value
    assert continuing.continuation_value > 1.5 * max(continuing.exercise_value, 1e-12)


def test_exercising_a_trade_the_book_DOES_NOT_HOLD_is_REFUSED():
    """A transition names a holding; naming one the book does not have is a caller error, and a shell
    that silently appended the entered trade would grow a position nobody took."""
    absent = FixedCashflow(
        cashflow=Cashflow(date=EXERCISE_DATE + timedelta(days=30), amount=Money(1.0, USD))
    )
    with pytest.raises(ValueError, match="does not hold"):
        exercise(_book(), absent, ENTERED, _decision(EXERCISING_STATE))


def test_exercise_RETURNS_NEW_STATE_and_does_not_mutate_the_book_it_was_given():
    """§3's no-mutation at L6, as `advance` holds it: each step's state is a value."""
    original = _book()
    before = tuple(t.product for t in original.request.position.trades)
    exercise(original, OPTION, ENTERED, _decision(EXERCISING_STATE))
    assert tuple(t.product for t in original.request.position.trades) == before
    assert original.realized == OPENING_CASH


def test_the_faithfulness_gate_also_refuses_a_HAND_BUILT_continue_verdict():
    """The **second killer** for the faithfulness gate, which the sweep flagged as a single-killer.

    Distinct from the engine-sourced refusal above: that one proves the shell honours what the
    induction actually said, this one proves the gate reads the *decision* rather than recognising a
    particular state — a caller constructing a continue verdict by hand is refused identically, which
    is what "there is no shape for the lie to take" has to mean.
    """
    fabricated = ExerciseDecision(exercise_value=1.0, continuation_value=2.0)
    assert not fabricated.exercise
    with pytest.raises(ValueError, match="continuation"):
        exercise(_book(), OPTION, ENTERED, fabricated)

    # and the boundary is `>=`, so a dead heat EXERCISES -- the induction's own `max` convention, not
    # a second rule invented at the shell
    tie = ExerciseDecision(exercise_value=2.0, continuation_value=2.0)
    assert tie.exercise
    assert exercise(_book(), OPTION, ENTERED, tie).request.position.trades


def test_the_NAMED_trade_is_exercised_even_when_it_is_NOT_the_FIRST_holding():
    """The **second killer** for "exercise the trade that was named", which the sweep flagged as a
    single-killer.

    The fixture above holds the option first, so a shell exercising the *first* holding happens to be
    right — the "a one makes a factor invisible" shape wearing a position's clothes. Here the option
    sits **second**, so position-in-the-tuple and identity-of-the-trade disagree and only one of them
    gives the right answer.
    """
    reordered = LifecycleBook(
        request=PricingRequest(
            position=Position(
                trades=(
                    Trade(product=OTHER, units=2.0, direction=LONG),
                    Trade(product=OPTION, units=1.0, direction=LONG),
                ),
                currency=USD,
            ),
            assignment=_book().request.assignment,
            as_of=EXERCISE_DATE,
        ),
        valuation_date=EXERCISE_DATE,
        realized=OPENING_CASH,
        observed=OPENING_FIXINGS,
    )
    after = exercise(reordered, OPTION, ENTERED, _decision(EXERCISING_STATE))
    held = [trade.product for trade in after.request.position.trades]
    assert held == [OTHER, ENTERED], held
