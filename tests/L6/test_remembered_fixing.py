"""The remembered fixing — R4.2 (tranche 119): the other half of what a position remembers.

R4.1 gave the shell a realized-cash account for settled flows. This gives it the second thing a
position carries through its life: an **observed fixing**. A reset is a *projection* before its
fixing date and a **fact** after it, and the shell owns the fact the way it owns realized cash.

**Why this is a lifecycle event rather than a market datum, and why R4.1's ruling forces it.** The
market-as-a-parameter ruling says the caller supplies the market at *t* and the shell never computes
market data. A later market is a **projection**: it carries today's view, and pinning a past reset to
a *restatement* of it would be wrong even where the two agree — a fixing is realized at its fixing
date. So the shell observes the print at the step that crosses the fixing date and injects its own
copy into any later mark. **Remembering a fact is not computing; projecting one is, and that stays the
provider's.**

**The anchor is a DISTINCTION, exactly as R4.1's was.** The composition ("inject the remembered print
into the series, then mark") telescopes if construction and mark share the series, so it is the guard.
The teeth are that observed and re-read give **different** marks — which is only true when the
fixture carries a **fixing surprise**: the observed print must differ from what the later market says,
or the two are indistinguishable and a mutation re-reading the later market survives. That is the
τ=1 family specialised to a fixing, and it is this tranche's founding premise.
"""

from datetime import date, timedelta

import pytest

from pricebook.foundation.day_count import DayCountConvention
from pricebook.foundation.inflation import IndexInterpolation, InflationIndex
from pricebook.foundation.money import Currency, Money
from pricebook.foundation.results import PricingFailure, PricingResult
from pricebook.foundation.term import Term
from pricebook.market import CurveKey, CurveRole, CurveSet, DiscountCurve, MarketSnapshot
from pricebook.market.fixing_series import FixingSeries, reference_level
from pricebook.models.discounting_model import DiscountingModel
from pricebook.products.inflation import ZeroCouponInflationSwap
from pricebook.products.position import Position
from pricebook.products.pricing_request import PricingRequest
from pricebook.products.trade import Trade, TradeDirection
from pricebook.shell.lifecycle import LifecycleBook, advance, total_mark

LONG = TradeDirection.LONG
EUR = Currency("EUR")
DC = DayCountConvention.ACT_365_FIXED
INDEX = InflationIndex(name="HICPxT", publication_lag=3, interpolation=IndexInterpolation.FLAT)

START = date(2026, 1, 15)
#: The step that crosses the reset: the shell observes the print here.
RESET = date(2026, 7, 15)
#: A later mark date, where a re-read would pick up the restated print instead of the observed one.
LATER = date(2026, 10, 15)
MATURITY = date(2031, 1, 15)
BASE_INDEX = 100.0
NOTIONAL = 10_000_000.0
RATE = 0.02

#: **The FIXING SURPRISE — this tranche's founding premise (§4, the τ=1 family at a fixing).** The
#: print the shell observes at the reset must differ from what a later market says for the same
#: reference month, or "reads the observed value" and "re-reads the later market" are the same number
#: and the mutation this file exists to kill survives. A restatement is the realistic form: statistical
#: offices revise, and the revision is precisely what a remembered fact must not follow.
OBSERVED_LEVEL = 112.0
RESTATED_LEVEL = 118.0


def _series(level_at_reset: float) -> FixingSeries:
    """A series whose print for the reset's reference month is `level_at_reset`.

    The lag is three months, so a mark on 15 July reads the April print — written out here rather
    than hard-coded, because a fixture that guessed the month would test the guess.
    """
    prints = {
        date(2025, 1, 1): 98.0,
        date(2026, 1, 1): 105.0,
        date(2026, 4, 1): level_at_reset,     # the reset's reference month (July − 3)
        date(2026, 7, 1): level_at_reset + 1.0,
    }
    return FixingSeries(prints=prints)


def _market(valuation_date: date, level_at_reset: float = OBSERVED_LEVEL) -> MarketSnapshot:
    return MarketSnapshot(
        valuation_date=valuation_date,
        curves=CurveSet(
            {
                CurveKey(CurveRole.DISCOUNT, EUR): DiscountCurve.flat(valuation_date, 0.03, DC),
                CurveKey(CurveRole.REAL, EUR): DiscountCurve.flat(valuation_date, 0.01, DC),
            }
        ),
        fixings={INDEX: _series(level_at_reset)},
    )


SWAP = ZeroCouponInflationSwap(
    index=INDEX,
    base_index=BASE_INDEX,
    fixed_rate=RATE,
    term=Term(start=START, maturity=MATURITY, day_count=DC),
    notional=Money(NOTIONAL, EUR),
)


def _request(valuation_date: date, level_at_reset: float = OBSERVED_LEVEL) -> PricingRequest:
    return PricingRequest(
        position=Position(
            trades=(Trade(product=SWAP, units=1.0, direction=LONG),), currency=EUR
        ),
        assignment={
            ZeroCouponInflationSwap: DiscountingModel(
                market=_market(valuation_date, level_at_reset)
            )
        },
        as_of=valuation_date,
    )


def _book(valuation_date: date = START) -> LifecycleBook:
    return LifecycleBook(
        request=_request(valuation_date),
        valuation_date=valuation_date,
        realized=Money(0.0, EUR),
    )


# =============================================================================================
# 1. The anchor — the remembered mark reads the OBSERVED print, not the later market's.
# =============================================================================================

def test_the_LATER_MARK_READS_THE_OBSERVED_print_not_the_RESTATED_one():
    """**The correctness anchor.** The shell observes the print at the step crossing the reset, and a
    mark at a later date under a market that has **restated** it must still read the observed value.

    This is a distinction rather than an identity: a shell that re-read the later market would give a
    different number, and the oracle's whole power rests on the two being different — which is why the
    fixture carries a fixing surprise (112.0 observed against 118.0 restated).
    """
    at_reset = advance(_book(), RESET, _market(RESET, OBSERVED_LEVEL))
    assert at_reset.observed, "the shell must have remembered something at the reset"

    # a later market that RESTATES the print the shell already observed
    later = advance(at_reset, LATER, _market(LATER, RESTATED_LEVEL))
    remembered = total_mark(later)
    assert isinstance(remembered, PricingResult), remembered

    # what a shell that re-read the later market would have produced, computed independently
    reread = total_mark(
        LifecycleBook(
            request=_request(LATER, RESTATED_LEVEL),
            valuation_date=LATER,
            realized=later.realized,
        )
    )
    assert isinstance(reread, PricingResult), reread

    assert remembered.pv.amount != pytest.approx(reread.pv.amount, rel=1e-9), (
        "observed and re-read must differ, or this oracle has no teeth"
    )

    # and the remembered mark is the one the OBSERVED print implies, computed from the fixture
    expected = total_mark(
        LifecycleBook(
            request=_request(LATER, OBSERVED_LEVEL),
            valuation_date=LATER,
            realized=later.realized,
        )
    )
    assert isinstance(expected, PricingResult)
    assert remembered.pv.amount == pytest.approx(expected.pv.amount, rel=1e-12)


def test_the_FIXING_SURPRISE_premise_is_REAL_and_MATERIAL():
    """The premise oracle 1 rests on, asserted rather than assumed (§4, the τ=1 family at a fixing).

    If the observed print equalled what the later market says, "reads the observed value" and
    "re-reads the later market" would be the same number and the mutation this file exists to kill
    would survive. So the surprise is asserted — and asserted **material**, because a one-basis-point
    revision would leave the two marks inside any sane tolerance.
    """
    assert OBSERVED_LEVEL != RESTATED_LEVEL
    gap = abs(RESTATED_LEVEL / OBSERVED_LEVEL - 1.0)
    assert gap > 0.02, gap

    observed_ratio = reference_level(_series(OBSERVED_LEVEL), RESET, INDEX) / BASE_INDEX
    restated_ratio = reference_level(_series(RESTATED_LEVEL), RESET, INDEX) / BASE_INDEX
    assert observed_ratio != pytest.approx(restated_ratio, rel=1e-6)
    # the swap's payout is linear in the index ratio, so a 5% index gap is a 5% leg gap -- far
    # outside any tolerance the marks above are compared at
    assert abs(restated_ratio / observed_ratio - 1.0) > 0.02


# =============================================================================================
# 2. Observe-once (§3 lifted to L6).
# =============================================================================================

def test_a_fixing_observed_at_its_DATE_is_NOT_RE_OBSERVED_by_a_later_advance():
    """The observation is pinned to the crossing step's market, which is market-as-a-parameter applied
    to a remembered fact: the shell observes from the market supplied **then**, and a later advance
    under a restating market does not overwrite it.

    A mutation re-stating a past fixing from the later advance's market dies here — and it is distinct
    from oracle 1, which pins the *mark*: this pins the remembered **state**, so a shell that kept the
    right number by luck while storing the wrong one is caught.
    """
    at_reset = advance(_book(), RESET, _market(RESET, OBSERVED_LEVEL))
    observed_then = dict(at_reset.observed[INDEX].prints)

    later = advance(at_reset, LATER, _market(LATER, RESTATED_LEVEL))
    assert dict(later.observed[INDEX].prints)[date(2026, 4, 1)] == pytest.approx(OBSERVED_LEVEL)
    assert dict(later.observed[INDEX].prints)[date(2026, 4, 1)] == pytest.approx(
        observed_then[date(2026, 4, 1)]
    )


def test_re_advancing_to_the_SAME_date_does_not_change_the_remembered_fixing():
    """R4.1's idempotence, carried to the second remembered thing: advancing twice to one date leaves
    the observed prints identical, so the shell cannot drift by being asked the same question twice."""
    once = advance(_book(), RESET, _market(RESET, OBSERVED_LEVEL))
    twice = advance(once, RESET, _market(RESET, RESTATED_LEVEL))
    assert dict(twice.observed[INDEX].prints) == dict(once.observed[INDEX].prints)


# =============================================================================================
# 3. The guard, stated as telescoping, and the future-reset half.
# =============================================================================================

def test_the_INJECTION_composition_is_a_GUARD_because_it_TELESCOPES():
    """Marking with the remembered prints injected equals marking a request built with those prints.

    Its docstring is the point: **both routes read the same series**, so this holds by construction
    and a shell that remembered the wrong print satisfies it exactly. The guard, not the anchor.
    """
    at_reset = advance(_book(), RESET, _market(RESET, OBSERVED_LEVEL))
    through_shell = total_mark(at_reset)
    directly = total_mark(
        LifecycleBook(
            request=_request(RESET, OBSERVED_LEVEL),
            valuation_date=RESET,
            realized=at_reset.realized,
        )
    )
    assert isinstance(through_shell, PricingResult) and isinstance(directly, PricingResult)
    assert through_shell.pv.amount == pytest.approx(directly.pv.amount, rel=1e-12)


def test_a_FUTURE_print_is_NOT_observed_while_a_PAST_one_is():
    """The other half of the premise: "past → observed" must be distinguishable from "future →
    projected", or the shell is freezing the series rather than remembering a fact.

    **The first version of this test asserted the wrong thing** — that a book advanced before any
    reset remembers *nothing*. It does not, and should not: the series already carries prints from
    2025 and January 2026 that are **facts at the book's start**, and remembering a fact is the
    layer's whole job. What must never be observed is a print whose reference month is still in the
    **future**, because that is a projection the provider owns.
    """
    early_date = START + timedelta(days=5)
    early = advance(_book(), early_date, _market(early_date))
    remembered = dict(early.observed[INDEX].prints)

    # the past prints ARE facts and are remembered
    assert remembered[date(2025, 1, 1)] == pytest.approx(98.0)
    assert remembered[date(2026, 1, 1)] == pytest.approx(105.0)
    # the reset's own month and beyond are still in the future -- projections, not facts
    assert date(2026, 4, 1) not in remembered, remembered
    assert date(2026, 7, 1) not in remembered, remembered

    # and that is what keeps the distinction live: the same book advanced PAST the reset remembers it
    crossed = advance(_book(), RESET, _market(RESET, OBSERVED_LEVEL))
    assert date(2026, 4, 1) in dict(crossed.observed[INDEX].prints)


# =============================================================================================
# 4. Composition with R4.1, and the contract.
# =============================================================================================

def test_the_R41_SETTLEMENT_state_SURVIVES_an_observation():
    """R4.1 and R4.2 are two remembered things, not one: observing a fixing must not disturb realized
    cash, and the shell carries both across the same advance."""
    seeded = LifecycleBook(
        request=_request(START), valuation_date=START, realized=Money(123_456.0, EUR)
    )
    after = advance(seeded, RESET, _market(RESET, OBSERVED_LEVEL))
    assert after.realized.amount == pytest.approx(123_456.0, rel=1e-12)
    assert after.observed, "and the fixing was still observed"


def test_an_UNPRICEABLE_book_is_a_FAILURE_VALUE_even_with_prints_remembered():
    """§3.4 at the shell, unchanged by R4.2: a remembered fixing does not make an unmarkable book
    markable, and the answer is a refusal rather than a partial number."""
    bare = MarketSnapshot(valuation_date=RESET, curves=CurveSet({}), fixings={})
    book = LifecycleBook(
        request=PricingRequest(
            position=_request(RESET).position,
            assignment={ZeroCouponInflationSwap: DiscountingModel(market=bare)},
            as_of=RESET,
        ),
        valuation_date=RESET,
        realized=Money(0.0, EUR),
    )
    assert isinstance(total_mark(book), PricingFailure)


def test_the_FUTURE_PRINT_boundary_holds_for_a_SECOND_index_too():
    """The **second killer** for the fact-versus-projection boundary, which the sweep flagged as a
    single-killer (§9 records those because a later *test* deletion silently reopens the hole).

    Distinct by construction: a second index with a **different publication lag** resolves to a
    different reference month, so a shell that happened to get the boundary right for one lag — by
    comparing against the wrong date, say — fails here. The lag is the thing most likely to be wrong
    in a month comparison, and one index cannot discriminate it.
    """
    other = InflationIndex(name="CPI", publication_lag=1, interpolation=IndexInterpolation.FLAT)
    future_month = date(2027, 1, 1)
    market = MarketSnapshot(
        valuation_date=RESET,
        curves=_market(RESET).curves,
        fixings={
            INDEX: _series(OBSERVED_LEVEL),
            other: FixingSeries(prints={date(2026, 1, 1): 100.0, future_month: 130.0}),
        },
    )
    crossed = advance(_book(), RESET, market)

    assert date(2026, 1, 1) in dict(crossed.observed[other].prints), "the past print is a fact"
    assert future_month not in dict(crossed.observed[other].prints), (
        "a print whose reference month is still in the future is a PROJECTION, not a fact, "
        "whatever the index's lag"
    )


def test_the_REMEMBERED_print_wins_over_the_PROVIDERS_in_the_STATE_as_well_as_the_MARK():
    """The **second killer** for "the remembered print wins", which the sweep flagged as a
    single-killer.

    Distinct from the anchor, which compares *marks*: this reads the series the shell actually hands
    the engine, so a shell that produced the right mark while laying the provider's print over its own
    — right answer, wrong state — is caught. The two fail together today and would not after any
    refactor that changed where the merge happens.
    """
    at_reset = advance(_book(), RESET, _market(RESET, OBSERVED_LEVEL))
    later = advance(at_reset, LATER, _market(LATER, RESTATED_LEVEL))

    handed = later.request.assignment[ZeroCouponInflationSwap].market.fixings[INDEX]
    assert dict(handed.prints)[date(2026, 4, 1)] == pytest.approx(OBSERVED_LEVEL), (
        "the engine must be handed the OBSERVED print, not the provider's restatement"
    )
    # and the provider's own later prints that the shell never observed are still there, untouched --
    # the shell overlays what it owns, it does not replace the market
    assert date(2026, 7, 1) in dict(handed.prints)


def test_a_print_dated_EXACTLY_AT_the_step_IS_observed_the_boundary_case() -> None:
    """F-14.3 (re-audit #14) — the observe-once filter's boundary, which was unoracled.

    The filter keeps prints with `month <= to`. Every fixture in this file dates its prints strictly
    *before* the step, so `<` and `<=` were indistinguishable and flipping the comparison **survived
    the whole suite** — the boundary case of the shell's own historical predicate, untested.

    It is the same boundary invariant 6 draws for a flow (*a flow on or before `valuation_date` is
    historical*), applied to a fixing: a print whose reference month **is** the step date is a fact as
    of that step, not a projection. The site now composes `is_historical`, so the atom's own boundary
    test covers it too — but composing alone would not have made this case *exercised*, which is why
    the fixture is the other half of the fix.

    The step is the first of a month because reference months are month-starts, so "dated exactly at
    the step" is only expressible there.
    """
    at_boundary = date(2026, 8, 1)
    series = FixingSeries(prints={date(2025, 1, 1): 98.0, at_boundary: 121.5})
    market = MarketSnapshot(
        valuation_date=at_boundary,
        curves=CurveSet(
            {
                CurveKey(CurveRole.DISCOUNT, EUR): DiscountCurve.flat(at_boundary, 0.03, DC),
                CurveKey(CurveRole.REAL, EUR): DiscountCurve.flat(at_boundary, 0.01, DC),
            }
        ),
        fixings={INDEX: series},
    )
    book = LifecycleBook(
        request=PricingRequest(
            position=Position(trades=(Trade(product=SWAP, units=1.0, direction=LONG),), currency=EUR),
            assignment={ZeroCouponInflationSwap: DiscountingModel(market=_market(START))},
            as_of=START,
        ),
        valuation_date=START,
        realized=Money(0.0, EUR),
    )

    advanced = advance(book, at_boundary, market)
    assert at_boundary in advanced.observed[INDEX].prints, (
        "a print dated exactly at the step is a FACT as of that step -- the `<=` boundary, which a "
        "strict `<` would drop"
    )
    assert advanced.observed[INDEX].prints[at_boundary] == 121.5
