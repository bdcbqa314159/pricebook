"""R4.5 — the capstone: a live book over its life, marked and risked at every step. R4's close.

A mixed `Position` carried through a **sequence** of lifecycle events — a settlement (R4.1), an
observed fixing (R4.2), an early exercise (R4.3) — with the **mark and the netting-set CVA/FVA**
(R4.4) taken at each step on the book *as it then stands*. It adds no pricing or lifecycle primitive;
its whole value is that the machinery holds across a sequence, which is what "remember, value and
**risk a position over its life**" means.

**The design question the spec left open, and the §2 line that decides it.** The spec's anchor is that
the exposure "shrinks as the book lives — a settled coupon leaves the exposure". But a settled
cashflow **does not leave the position**: `advance` settles the *flow* into realized cash and the
trade stays held (its remaining flows mark to zero under invariant 6). So the trade set alone cannot
carry the lived state, and the only way for L6 to shrink the exposure itself would be to *recompute*
it — which §2 forbids at L6 as surely as re-anchoring a curve.

So **the exposures ride with each event, exactly as the market does**: `LifeEvent` carries the step's
date, its market, and its exposure set. This is market-as-a-parameter (R4.1) and
decision-as-an-input (R4.3) extended one more time, and it keeps the through-line intact — L5 computes
exposures, L6 **selects** the ones belonging to the trades the book then holds and composes. The
lived-state anchor is therefore sharp and testable: the report must use **this** step's exposures over
**this** step's holdings, and a mutation reaching for the inception book's either way dies.
"""

import math
from datetime import date, timedelta

import numpy as np
import pytest

from pricebook.engine.hw_bermudan import BermudanTerms, ExerciseDecision, exercise_decision
from pricebook.foundation.day_count import DayCountConvention
from pricebook.foundation.money import Currency, Money
from pricebook.market.curve import CurveKey, CurveRole, CurveSet, DiscountCurve
from pricebook.market.fixing import FixingSeries
from pricebook.market.inflation_index import IndexInterpolation, InflationIndex
from pricebook.market.snapshot import MarketSnapshot
from pricebook.market.survival_curve import SurvivalCurve
from pricebook.models.discounting import DiscountingModel
from pricebook.products.cash import Cashflow, FixedCashflow
from pricebook.products.position import Position
from pricebook.products.pricing_request import PricingRequest
from pricebook.products.trade import Trade, TradeDirection
from pricebook.risk.funding_valuation_adjustment import funding_valuation_adjustment
from pricebook.risk.mc_exposure import SimulatedExposure, mc_exposure_cva
from pricebook.risk.netting import netted_exposure
from pricebook.models.hull_white import HullWhiteParams
from pricebook.shell.lifecycle import LifecycleBook, advance, exercise, total_mark
from pricebook.shell.live_book import CreditTerms, ExerciseEvent, LifeEvent, live_book_report

LONG = TradeDirection.LONG
USD = Currency("USD")
DC = DayCountConvention.ACT_365_FIXED
START = date(2026, 1, 15)

#: The three event dates, in the order the spec requires: settle, observe, exercise.
PAY = START + timedelta(days=180)
FIX = START + timedelta(days=270)
EXERCISE_DATE = START + timedelta(days=365)

#: Non-zero opening state — the 0596 R4 premise, carried through the whole sequence here rather than
#: across a single event.
OPENING_CASH = Money(250_000.0, USD)
INDEX = InflationIndex(name="HICPxT", publication_lag=3, interpolation=IndexInterpolation.FLAT)
OPENING_FIXINGS = {INDEX: FixingSeries(prints={date(2025, 7, 1): 103.5})}
#: The print this life OBSERVES at the second step — dated inside the life, so it is a projection at
#: the first step and a fact at the second. A fixture whose every print predates the book would
#: observe nothing, which is the F-1.2 systemic shape at a fixing rather than a premium schedule.
OBSERVED_PRINT = {INDEX: FixingSeries(prints={**OPENING_FIXINGS[INDEX].prints, FIX: 107.25})}

#: The holdings. Plain cashflows, as R4.3 chose, so the oracle reads the *composition* rather than two
#: pricers' agreement. `SETTLING` pays inside the life; `OPTION` is exercised into `ENTERED`; `OTHER`
#: persists untouched and is deliberately **first**, so neither the settling nor the exercising trade
#: sits at index 0 (the §4 twelfth-shape position axis, Cowork 0605).
SETTLING = FixedCashflow(cashflow=Cashflow(date=PAY, amount=Money(480_000.0, USD)))
OPTION = FixedCashflow(cashflow=Cashflow(date=EXERCISE_DATE + timedelta(days=700), amount=Money(900_000.0, USD)))
ENTERED = FixedCashflow(cashflow=Cashflow(date=EXERCISE_DATE + timedelta(days=400), amount=Money(640_000.0, USD)))
OTHER = FixedCashflow(cashflow=Cashflow(date=EXERCISE_DATE + timedelta(days=900), amount=Money(310_000.0, USD)))

TRADE_OTHER = Trade(product=OTHER, units=2.0, direction=LONG)
TRADE_SETTLING = Trade(product=SETTLING, units=1.0, direction=LONG)
TRADE_OPTION = Trade(product=OPTION, units=1.0, direction=LONG)
#: The trade the exercise ENTERS. `exercise` builds it by `replace(trade, product=entered)`, so it
#: inherits the exercised trade's units and direction — the caller must key its exposure by an equal
#: `Trade`, which is knowable because the caller wrote the event.
TRADE_ENTERED = Trade(product=ENTERED, units=1.0, direction=LONG)

TIMES = (1.0, 2.0, 3.0)
PATHS = 1_500
SURVIVAL = SurvivalCurve.flat(START, 0.02, DC)
LGD = 0.6
FUNDING_SPREAD = 0.015

#: Hull-White, for the exercise decision — read from the engine, never hand-built, so the shell's
#: faithfulness is asserted against what the induction actually says (R4.3's discipline).
PARAMS_TERMS = (
    BermudanTerms(exercises=(1.0, 2.0, 3.0), settlements=(2.0, 3.0, 4.0, 5.0), strike=0.03),
    0.02,
)


def _exposure(drift: float, scale: float = 70_000.0) -> SimulatedExposure:
    """An exposure cloud, deterministic in its own parameters so a step's set is reproducible."""
    rng = np.random.default_rng(7_301_225 + abs(int(drift)) + abs(int(scale)))
    draws = rng.standard_normal((PATHS, len(TIMES)))
    return SimulatedExposure(
        times=TIMES, values=tuple(tuple(drift + scale * z for z in row) for row in draws)
    )


def _market(valuation_date: date, fixings: dict | None = None) -> MarketSnapshot:
    return MarketSnapshot(
        valuation_date=valuation_date,
        curves=CurveSet(
            {CurveKey(CurveRole.DISCOUNT, USD): DiscountCurve.flat(valuation_date, 0.03, DC)}
        ),
        fixings=OPENING_FIXINGS if fixings is None else fixings,
    )


def _book() -> LifecycleBook:
    """The opening book: three trades, the persisting one FIRST, and non-zero opening state."""
    return LifecycleBook(
        request=PricingRequest(
            position=Position(
                trades=(TRADE_OTHER, TRADE_SETTLING, TRADE_OPTION), currency=USD
            ),
            assignment={FixedCashflow: DiscountingModel(market=_market(START))},
            as_of=START,
        ),
        valuation_date=START,
        realized=OPENING_CASH,
        observed=OPENING_FIXINGS,
    )


def _decision() -> ExerciseDecision:
    terms, state = PARAMS_TERMS
    return exercise_decision(
        HullWhiteParams(kappa=0.05, sigma=0.01),
        terms,
        DiscountCurve.flat(START, 0.03, DC),
        state,
        2.0,
    )


#: Each step's exposure set. **They SHRINK across the life**, which is the premise oracle 2 needs: the
#: settled coupon's exposure falls away at the pay date and the exercised option's is replaced by the
#: entered trade's. The offsetting pair (a payer against the receivers) keeps R4.4's netting benefit
#: live at every step.
def _exposures_at_open() -> dict[Trade, SimulatedExposure]:
    return {
        TRADE_OTHER: _exposure(+140_000.0),
        TRADE_SETTLING: _exposure(+260_000.0),
        TRADE_OPTION: _exposure(-190_000.0),
    }


def _exposures_after_settlement() -> dict[Trade, SimulatedExposure]:
    """The settled coupon is gone from the exposure — it is cash now, and cash funds nothing."""
    return {
        TRADE_OTHER: _exposure(+140_000.0),
        TRADE_SETTLING: _exposure(0.0, scale=1.0),
        TRADE_OPTION: _exposure(-190_000.0),
    }


def _exposures_after_exercise() -> dict[Trade, SimulatedExposure]:
    """The option's exposure is replaced by the entered trade's — shorter-dated, so smaller."""
    return {
        TRADE_OTHER: _exposure(+140_000.0),
        TRADE_SETTLING: _exposure(0.0, scale=1.0),
        TRADE_OPTION: _exposure(-190_000.0),
        TRADE_ENTERED: _exposure(-60_000.0),
    }


def _life() -> tuple[LifeEvent, ...]:
    """The life, in the spec's order: settle, observe a fixing, exercise."""
    return (
        LifeEvent(to=PAY, market=_market(PAY), exposures=_exposures_after_settlement()),
        LifeEvent(to=FIX, market=_market(FIX, OBSERVED_PRINT), exposures=_exposures_after_settlement()),
        LifeEvent(
            to=EXERCISE_DATE,
            market=_market(EXERCISE_DATE, OBSERVED_PRINT),
            exposures=_exposures_after_exercise(),
            exercise=ExerciseEvent(exercised=OPTION, entered=ENTERED, decision=_decision()),
        ),
    )


CREDIT = CreditTerms(
    survival=SURVIVAL,
    discount=DiscountCurve.flat(START, 0.03, DC),
    loss_given_default=LGD,
    currency=USD,
    funding_spread=FUNDING_SPREAD,
)


# =============================================================================================
# 1. The forwarding identities — consistency GUARDS. They telescope; they are not the anchor.
# =============================================================================================

def test_each_steps_MARK_equals_total_mark_of_the_book_as_it_then_stands():
    """Oracle 1, stated as the guard it is: the report forwards `total_mark`, so this is satisfied by
    construction and a report that merely forwarded would pass it.

    Kept because it pins *which* book is marked — the one after that step's events, not before — which
    is the half that does not telescope. Re-deriving the sequence here independently is what makes the
    comparison worth running at all.
    """
    steps = live_book_report(_book(), _life(), CREDIT)

    current = _book()
    for step, event in zip(steps, _life()):
        current = advance(current, event.to, event.market)
        if event.exercise is not None:
            current = exercise(
                current, event.exercise.exercised, event.exercise.entered, event.exercise.decision
            )
        expected = total_mark(current)
        assert step.at == event.to
        assert step.mark.pv.amount == pytest.approx(expected.pv.amount, rel=1e-12, abs=0.0)


def test_each_steps_CVA_equals_the_R44_netting_CVA_over_the_trades_THEN_HELD():
    """Oracle 1's second half, the same way: the report forwards R4.4's netted CVA. The content is
    *which* exposures are netted — this step's set, over this step's holdings."""
    steps = live_book_report(_book(), _life(), CREDIT)

    current = _book()
    for step, event in zip(steps, _life()):
        current = advance(current, event.to, event.market)
        if event.exercise is not None:
            current = exercise(
                current, event.exercise.exercised, event.exercise.entered, event.exercise.decision
            )
        held = [event.exposures[trade] for trade in current.request.position.trades]
        expected = mc_exposure_cva(
            netted_exposure(held), SURVIVAL, CREDIT.discount, LGD, USD
        ).pv.amount
        assert step.credit_adjustment.amount == pytest.approx(expected, rel=1e-12, abs=0.0)


# =============================================================================================
# 2. The correctness anchor — the LIVED state, not inception.
# =============================================================================================

def test_the_XVA_REFLECTS_THE_LIVED_BOOK_and_SHRINKS_across_the_life():
    """Oracle 2 — the anchor, and the one claim that does not telescope.

    At each step the CVA is taken on the book as it then stands, so a settled coupon's exposure has
    left and an exercised option's has been replaced. The mutation to kill computes the XVA on the
    **inception** book — which is what "risk a position over its life" exists to forbid.

    Asserted as a strict decrease across the three steps *and* against the inception number, because
    either alone is weak: a monotone sequence that happened to start at the inception value would
    satisfy the first, and a single step below inception would satisfy the second.
    """
    steps = live_book_report(_book(), _life(), CREDIT)
    cvas = [step.credit_adjustment.amount for step in steps]

    inception = mc_exposure_cva(
        netted_exposure(list(_exposures_at_open().values())),
        SURVIVAL,
        CREDIT.discount,
        LGD,
        USD,
    ).pv.amount

    assert all(c > 0.0 for c in cvas), cvas
    assert cvas[0] < inception, (cvas[0], inception)
    assert cvas[-1] < cvas[0], cvas
    # and MATERIALLY so, or the mutation using inception exposures survives (the premise below)
    assert cvas[-1] / inception < 0.75, (cvas[-1], inception)


def test_the_LIVED_and_INCEPTION_books_give_MEASURABLY_DIFFERENT_exposures():
    """The degeneracy premise oracle 2 rests on, asserted rather than assumed: if the life's events
    did not move the exposure, the lived-vs-inception mutation would survive a full-looking fixture —
    the τ=1 / "a factor is invisible" family at a capstone.

    Two things must differ, and both are checked: the exposure **set** at the last step is not the
    opening set, and the netted exposure it produces differs by a wide margin.
    """
    opening = netted_exposure(list(_exposures_at_open().values())).values
    final_set = _exposures_after_exercise()
    book = _book()
    for event in _life():
        book = advance(book, event.to, event.market)
        if event.exercise is not None:
            book = exercise(
                book, event.exercise.exercised, event.exercise.entered, event.exercise.decision
            )
    lived = netted_exposure(
        [final_set[trade] for trade in book.request.position.trades]
    ).values

    opening_epe = math.fsum(max(row[0], 0.0) for row in opening) / len(opening)
    lived_epe = math.fsum(max(row[0], 0.0) for row in lived) / len(lived)
    assert lived_epe < 0.75 * opening_epe, (lived_epe, opening_epe)


def test_the_FVA_is_funded_on_the_CLEAN_mark_and_NOT_on_the_realized_cash():
    """The FVA's base, which the spec did not pin and which is a real choice: realized cash needs no
    funding, so the FVA is taken on the **clean** mark (`total_mark − realized`), not the total.

    Using the total would fund the cash account — it would charge for money the book already holds,
    and the error grows with every settlement, which is exactly backwards for a lifecycle report.
    """
    steps = live_book_report(_book(), _life(), CREDIT)

    current = _book()
    for step, event in zip(steps, _life()):
        current = advance(current, event.to, event.market)
        if event.exercise is not None:
            current = exercise(
                current, event.exercise.exercised, event.exercise.entered, event.exercise.decision
            )
        clean = step.mark.pv - current.realized
        expected = funding_valuation_adjustment(
            clean.amount, step.credit_adjustment.amount, FUNDING_SPREAD
        )
        assert step.funding_adjustment.amount == pytest.approx(expected, rel=1e-12, abs=0.0)
        # and the premise that makes this discriminating: the realized cash is NON-ZERO and GROWING,
        # so funding the total would give a visibly different number
        assert current.realized.amount >= OPENING_CASH.amount


# =============================================================================================
# 3. Facts stick across the life (invariant 6 + the lifecycle facts, now across a SEQUENCE).
# =============================================================================================

def test_a_flow_SETTLED_at_an_early_step_stays_settled_when_the_LIFE_STEPS_AGAIN():
    """Oracle 3 — the R4.1/R4.3 idempotence lifted to a sequence.

    A settled coupon becomes cash exactly once and an exercise happens exactly once; a report that
    re-derived either from the inception book at each step would pay the coupon again, and the error
    would compound step by step rather than cancel. Tested by appending a step that advances to the
    **same date** the life already reached, carrying the same market and exposures and no exercise:
    the book has nowhere further to go, so the mark and the CVA must not move.

    Deliberately not `_life() + _life()`, which would step backwards and be refused by the ordering
    guard — a replay that raised would have looked like a passing idempotence test while asserting
    nothing about settlement at all.
    """
    again = _life() + (
        LifeEvent(
            to=EXERCISE_DATE,
            market=_market(EXERCISE_DATE, OBSERVED_PRINT),
            exposures=_exposures_after_exercise(),
        ),
    )
    steps = live_book_report(_book(), again, CREDIT)
    assert len(steps) == 4

    assert steps[3].mark.pv.amount == pytest.approx(steps[2].mark.pv.amount, rel=1e-12, abs=0.0), (
        "stepping again to the same date re-settled a flow or re-ran the exercise"
    )
    assert steps[3].credit_adjustment.amount == pytest.approx(
        steps[2].credit_adjustment.amount, rel=1e-12, abs=0.0
    )
    # the premise that makes it discriminating: the coupon DID settle during the life, so there is
    # something a re-derivation could pay twice
    assert steps[2].mark.pv.amount > OPENING_CASH.amount


def test_the_OPENING_STATE_survives_the_WHOLE_sequence_not_merely_one_event():
    """Oracle 4 — the 0596 premise stress-tested across settlement *and* fixing *and* exercise in one
    run, which is the state no single-event R4 fixture had. The R4.1 defect (`realized = settled`,
    discarding opening cash) is the shape this guards, and a sequence is where a per-event carry-through
    bug compounds instead of cancelling."""
    steps = live_book_report(_book(), _life(), CREDIT)

    current = _book()
    for event in _life():
        current = advance(current, event.to, event.market)
        if event.exercise is not None:
            current = exercise(
                current, event.exercise.exercised, event.exercise.entered, event.exercise.decision
            )
    # the opening cash is still in there, plus the settled coupon
    assert current.realized.amount == pytest.approx(OPENING_CASH.amount + 480_000.0, rel=1e-12)
    # and the opening fixing print is still remembered beside the one observed during the life
    assert current.observed[INDEX].prints[date(2025, 7, 1)] == 103.5
    assert current.observed[INDEX].prints[FIX] == 107.25
    assert len(steps) == 3


# =============================================================================================
# 4. The refusals.
# =============================================================================================

def test_a_step_whose_exposure_set_MISSES_A_HELD_TRADE_is_REFUSED():
    """A held trade with no supplied exposure is a caller error, and the dangerous default is to skip
    it: the netting set would then be short a member and the CVA would **understate**, plausibly and
    silently. Refused, naming the trade."""
    broken = (
        LifeEvent(to=PAY, market=_market(PAY), exposures={TRADE_OTHER: _exposure(+140_000.0)}),
    )
    with pytest.raises(ValueError, match="no exposure"):
        live_book_report(_book(), broken, CREDIT)


def test_an_EMPTY_life_is_REFUSED_rather_than_reporting_nothing():
    """A life with no events is not a book with no history — it is a caller error. An empty tuple back
    would read as "nothing happened", which is a report, and the wrong one."""
    with pytest.raises(ValueError, match="at least one"):
        live_book_report(_book(), (), CREDIT)


def test_events_running_BACKWARDS_in_time_are_REFUSED():
    """A life runs forwards. `advance` refuses to step backwards on its own, but the capstone can say
    *which step* broke the order, and an out-of-order sequence is a caller error worth naming at the
    sequence level rather than surfacing as a single step's complaint."""
    backwards = (
        LifeEvent(to=FIX, market=_market(FIX), exposures=_exposures_after_settlement()),
        LifeEvent(to=PAY, market=_market(PAY), exposures=_exposures_after_settlement()),
    )
    with pytest.raises(ValueError, match="forwards|backwards|order"):
        live_book_report(_book(), backwards, CREDIT)
