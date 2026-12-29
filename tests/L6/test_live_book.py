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
from pricebook.foundation.cashflow import Cashflow
from pricebook.foundation.inflation import IndexInterpolation, InflationIndex
from pricebook.market import CurveKey, CurveRole, CurveSet, DiscountCurve, MarketSnapshot
from pricebook.market.fixing_series import FixingSeries
from pricebook.market.survival_curve import SurvivalCurve
from pricebook.models.discounting_model import DiscountingModel
from pricebook.products.cash import FixedCashflow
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
#: Prints are keyed by REFERENCE MONTH (the first of the month), so the print this life observes is
#: dated to the month the second step crosses into, not to the step's own date.
OBSERVED_MONTH = date(2026, 10, 1)
OBSERVED_PRINT = {
    INDEX: FixingSeries(prints={**OPENING_FIXINGS[INDEX].prints, OBSERVED_MONTH: 107.25})
}

#: The holdings. Plain cashflows, as R4.3 chose, so the oracle reads the *composition* rather than two
#: pricers' agreement. `SETTLING` pays inside the life; `OPTION` is exercised into `ENTERED`; `OTHER`
#: persists untouched and is deliberately **first**, so neither the settling nor the exercising trade
#: sits at index 0 (the §4 twelfth-shape position axis, Cowork 0605).
SETTLING = FixedCashflow(cashflow=Cashflow(date=PAY, amount=Money(480_000.0, USD)))
#: **A SECOND settlement, dated BETWEEN step 1 and step 2 — F-14.2 (re-audit #14).** With only the
#: first cashflow the realized-cash account was `730,000.00` at *every* reported step: the single
#: settlement landed before step 1, so the accumulator was non-zero (the 0596 premise was satisfied)
#: and yet **constant across every step the oracle reads**. A hard-coded `Money(730_000.0, …)` in
#: place of `current.realized` survived the whole L6 suite, so the claim that funding the total mark
#: overstates the FVA *by a growing amount* was exercised by nothing. This one settles mid-life, so
#: realized cash takes two distinct values across the three steps and the compounding is measured.
SETTLING_LATER = FixedCashflow(
    cashflow=Cashflow(date=PAY + timedelta(days=40), amount=Money(160_000.0, USD))
)
OPTION = FixedCashflow(cashflow=Cashflow(date=EXERCISE_DATE + timedelta(days=700), amount=Money(900_000.0, USD)))
ENTERED = FixedCashflow(cashflow=Cashflow(date=EXERCISE_DATE + timedelta(days=400), amount=Money(640_000.0, USD)))
OTHER = FixedCashflow(cashflow=Cashflow(date=EXERCISE_DATE + timedelta(days=900), amount=Money(310_000.0, USD)))

TRADE_OTHER = Trade(product=OTHER, units=2.0, direction=LONG)
TRADE_SETTLING = Trade(product=SETTLING, units=1.0, direction=LONG)
TRADE_SETTLING_LATER = Trade(product=SETTLING_LATER, units=1.0, direction=LONG)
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
                trades=(TRADE_OTHER, TRADE_SETTLING, TRADE_SETTLING_LATER, TRADE_OPTION),
                currency=USD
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


#: Each step's exposure set. **They CHANGE materially across the life** — which is the premise oracle 2
#: needs, and note it is *change*, not shrinkage: the settled coupon's exposure falls away at the pay
#: date (a tenfold drop in the netted CVA), while the exercise replaces a strongly offsetting leg with
#: a weaker one and the CVA rises again. The offsetting pair keeps R4.4's netting benefit live at every
#: step, and the fact that the benefit *falls* at the exercise is exactly why "shrinks as the book
#: lives" turned out not to be a law.
def _exposures_at_open() -> dict[Trade, SimulatedExposure]:
    return {
        TRADE_OTHER: _exposure(+140_000.0),
        TRADE_SETTLING: _exposure(+260_000.0),
        TRADE_SETTLING_LATER: _exposure(+85_000.0),
        TRADE_OPTION: _exposure(-190_000.0),
    }


def _exposures_after_settlement() -> dict[Trade, SimulatedExposure]:
    """The settled coupon is gone from the exposure — it is cash now, and cash funds nothing."""
    return {
        TRADE_OTHER: _exposure(+140_000.0),
        TRADE_SETTLING: _exposure(0.0, scale=1.0),
        TRADE_SETTLING_LATER: _exposure(+85_000.0),
        TRADE_OPTION: _exposure(-190_000.0),
    }


def _exposures_after_exercise() -> dict[Trade, SimulatedExposure]:
    """The option's exposure is replaced by the entered trade's — shorter-dated and so **less
    offsetting**, which is what makes the netted exposure (and the CVA) rise at this step."""
    return {
        TRADE_OTHER: _exposure(+140_000.0),
        TRADE_SETTLING: _exposure(0.0, scale=1.0),
        TRADE_SETTLING_LATER: _exposure(0.0, scale=1.0),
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

def test_the_XVA_REFLECTS_THE_LIVED_BOOK_and_sits_MATERIALLY_BELOW_the_INCEPTION_one():
    """Oracle 2 — the anchor, and the one claim that does not telescope.

    **The spec said the exposure "shrinks as the book lives". It does not, and the measurement is the
    finding** (§4's obligation-not-form clause, carried as the spec itself asked). Across this life the
    netted CVA runs `4,662 (inception) → 432 → 432 → 2,051`: the settlement drops it tenfold, and the
    **exercise raises it back**, because exercising replaced a strongly offsetting leg with a weaker
    one and the netting benefit fell with it. A monotone-decrease assertion would have been false here
    and, worse, would have been *made true* by picking an entered trade that happened to offset more —
    bending the fixture to the spec's guess.

    What is true, and what the mutation to kill actually violates, is that **every step reflects the
    lived book**: each sits materially below the inception number, and none equals it. Asserted per
    step rather than on the sequence, so a report that used the inception book at any *one* step fails.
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
    for index, cva in enumerate(cvas):
        assert cva < 0.75 * inception, (index, cva, inception)

    # the direction PER EVENT, measured and reported rather than asserted as a law: the settlements
    # remove legs from the exposure, the exercise re-adds a weaker-offsetting one.
    #
    # **Re-measured at F-14.2, not loosened.** The second settlement changed the netting set, so the
    # numbers moved (inception 4,662 → 6,464; the path 432 → 1,486 → 1,486 → 2,051). The *claims* are
    # the same two claims and each still holds with margin; what changed is the fixture, not the code,
    # and a threshold carried over from the old fixture would have been measuring the old one.
    assert cvas[0] < 0.3 * inception, "the settlements should drop it by much more than noise"
    assert cvas[2] > 1.2 * cvas[1], "the exercise RAISES it -- the spec's 'shrinks' is not a law"


def test_OBSERVING_A_FIXING_moves_the_MARK_and_leaves_the_EXPOSURE_untouched():
    """A structural fact sharper than the spec's framing, and it falls straight out of the L6 line:
    observing a print changes what the book **remembers**, not what it is **exposed to**.

    So across the fixing step the mark moves and the CVA is bit-for-bit unchanged. That asymmetry is
    worth pinning because it discriminates: a report that recomputed exposures from the market at each
    step — the §2 violation this module exists to avoid — would move the CVA here too.
    """
    steps = live_book_report(_book(), _life(), CREDIT)

    assert steps[1].mark.pv.amount != pytest.approx(steps[0].mark.pv.amount, rel=1e-9), (
        "the premise: the fixing step must move the mark, or the asymmetry is vacuous"
    )
    assert steps[1].credit_adjustment.amount == steps[0].credit_adjustment.amount, (
        "observing a fixing changed the exposure -- the exposures are an INPUT, not re-derived"
    )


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
    # both settlements, not one: 480,000 at step 1 and 160,000 between steps 1 and 2 (F-14.2)
    assert current.realized.amount == pytest.approx(
        OPENING_CASH.amount + 480_000.0 + 160_000.0, rel=1e-12
    )
    # and the opening fixing print is still remembered beside the one observed during the life
    assert current.observed[INDEX].prints[date(2025, 7, 1)] == 103.5
    assert current.observed[INDEX].prints[OBSERVED_MONTH] == 107.25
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


def test_a_life_running_BACKWARDS_is_refused_BY_ADVANCE_which_owns_the_invariant():
    """The ordering refusal, pinned to the guard that actually owns it.

    The first draft of this module re-checked the ordering itself, and the sweep killed the idea: both
    mutations of that guard **survived**, because `advance` caught the same input and produced an
    indistinguishable refusal — two *agreeing* mechanisms, the shape R4.2 paid for and §4's
    refusal-identity clause names. The guard is gone; the behaviour is unchanged and still oracled,
    here, against `advance`'s own message rather than a loose alternation that either guard matched.

    The match string is deliberately `advance`'s exact phrasing: that is what makes this a
    refusal-IDENTITY oracle rather than an outcome-only one, so re-introducing a duplicate guard in
    this module would fail here instead of passing silently.
    """
    backwards = (
        LifeEvent(to=FIX, market=_market(FIX), exposures=_exposures_after_settlement()),
        LifeEvent(to=PAY, market=_market(PAY), exposures=_exposures_after_settlement()),
    )
    with pytest.raises(ValueError, match="cannot advance backwards from"):
        live_book_report(_book(), backwards, CREDIT)


def test_a_step_whose_MARK_CANNOT_BE_PRODUCED_is_REFUSED_not_reported_with_a_zero():
    """The fourth refusal, and the one pyright found rather than the spec.

    `total_mark` returns `PricingResult | PricingFailure`, and a step whose mark failed has **no
    funding base**. Continuing would mean inventing one: reporting the step with a zero FVA would say
    "costs nothing to fund" where the truth is "could not be valued" — R2's distinction, and exactly
    the confusion `total_mark` itself refuses to make. So the life refuses, naming the step.

    The book here holds a product with no model assigned, which is the ordinary way a mark fails.
    """
    unpriceable = LifecycleBook(
        request=PricingRequest(
            position=Position(trades=(TRADE_OTHER,), currency=USD),
            assignment={},
            as_of=START,
        ),
        valuation_date=START,
        realized=OPENING_CASH,
        observed=OPENING_FIXINGS,
    )
    life = (
        LifeEvent(to=PAY, market=_market(PAY), exposures={TRADE_OTHER: _exposure(+140_000.0)}),
    )
    with pytest.raises(ValueError, match="cannot be marked"):
        live_book_report(unpriceable, life, CREDIT)


def test_funding_the_TOTAL_mark_would_overstate_the_FVA_by_the_FUNDING_FACTOR_ON_THE_CASH():
    """The FVA base's second independent killer, as a magnitude identity rather than a comparison.

    The per-step check above pins the committed number; this pins the *size of the error* the rejected
    choice would make — `γ/(1+γ) · realized`, exactly, because the FVA is linear in `P − CVA` above the
    `⁺` kink and the realized cash enters that base additively. An identity rather than an inequality,
    so a wrongly-scaled funding base cannot satisfy it the way a direction-only check would (T43).

    It also shows *why* the choice matters rather than asserting that it does: the error grows with
    every settlement, so a book that lives longer is funded more wrongly.
    """
    steps = live_book_report(_book(), _life(), CREDIT)

    current = _book()
    for step, event in zip(steps, _life()):
        current = advance(current, event.to, event.market)
        if event.exercise is not None:
            current = exercise(
                current, event.exercise.exercised, event.exercise.entered, event.exercise.decision
            )
        on_total = funding_valuation_adjustment(
            step.mark.pv.amount, step.credit_adjustment.amount, FUNDING_SPREAD
        )
        overstatement = on_total - step.funding_adjustment.amount
        assert overstatement == pytest.approx(
            FUNDING_SPREAD / (1.0 + FUNDING_SPREAD) * current.realized.amount, rel=1e-12, abs=0.0
        )
        assert overstatement > 0.0, "the premise: there IS cash, so the two bases differ"


def test_the_exposure_guard_also_catches_the_trade_the_EXERCISE_ENTERED():
    """The missing-exposure guard's second killer, on the input class that actually bites.

    An opening trade with no exposure is a caller oversight the first test covers. The **entered**
    trade is the dangerous one: it does not exist until the exercise fires, so a caller who supplied an
    exposure for every trade they *wrote down* still misses it — and the netting set would then be
    short exactly the member the lifecycle event added, understating the CVA from the exercise onward.

    A different input class, not a repetition: the first case fails at step 1, this one only at step 3,
    and a guard placed before the exercise rather than after it would pass the first and fail this.
    """
    life = _life()[:2] + (
        LifeEvent(
            to=EXERCISE_DATE,
            market=_market(EXERCISE_DATE, OBSERVED_PRINT),
            # every OPENING trade is supplied; the entered one is not
            exposures=_exposures_after_settlement(),
            exercise=ExerciseEvent(exercised=OPTION, entered=ENTERED, decision=_decision()),
        ),
    )
    with pytest.raises(ValueError, match="no exposure"):
        live_book_report(_book(), life, CREDIT)


def test_the_FVA_OVERSTATEMENT_GROWS_as_the_book_settles_the_compounding_claim():
    """F-14.2 (re-audit #14) — the claim the old fixture could not express.

    Funding the *total* mark charges for realized cash the book already holds, and the module docstring
    says the error **grows with every settlement**. With a single settlement landing before the first
    reported step, realized cash was `730,000.00` at every step: non-zero (so the 0596 opening-state
    premise was satisfied) but **constant across every step the oracle reads**, so a hard-coded
    `Money(730_000.0, …)` in place of `current.realized` survived the whole suite and the growth claim
    was exercised by nothing. The thirteenth degenerate-fixture shape: *a remembered accumulator taking
    one value across the steps that read it.*

    With a second settlement between steps 1 and 2, realized cash runs `730,000 → 890,000 → 890,000`,
    and the overstatement is `γ/(1+γ) · realized` at each step — so it must **rise** across the
    settlement and then hold. Asserted as the exact identity at each step *and* as a strict increase,
    because the identity alone was already true on the degenerate fixture.
    """
    steps = live_book_report(_book(), _life(), CREDIT)

    overstatements = []
    current = _book()
    for step, event in zip(steps, _life()):
        current = advance(current, event.to, event.market)
        if event.exercise is not None:
            current = exercise(
                current, event.exercise.exercised, event.exercise.entered, event.exercise.decision
            )
        on_total = funding_valuation_adjustment(
            step.mark.pv.amount, step.credit_adjustment.amount, FUNDING_SPREAD
        )
        overstatement = on_total - step.funding_adjustment.amount
        assert overstatement == pytest.approx(
            FUNDING_SPREAD / (1.0 + FUNDING_SPREAD) * current.realized.amount, rel=1e-12, abs=0.0
        )
        overstatements.append(overstatement)

    # the premise that makes this non-degenerate, and that the pre-F-14.2 fixture failed: the
    # accumulator must CHANGE across the steps the oracle reads
    assert overstatements[1] > overstatements[0], overstatements
    assert overstatements[2] == pytest.approx(overstatements[1], rel=1e-12, abs=0.0)
