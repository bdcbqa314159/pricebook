"""T92 — R2.4: book-level and bucketed greeks. Risk on the R1 `Position`.

R2.1–R2.3 risked a single priceable. This lifts it to the **book**: one bump of the shared market,
every trade repriced, summed — and the **key-rate** decomposition a desk reads, one bucket per curve
pillar.

**Why the band cannot be quadrature, and this is the tranche's measured finding.** For a book of
Monte-Carlo trades on a shared seed the trades' errors are path-aligned, so the band must come from
the **summed per-path differences**. Quadrature of the trade standard errors is not merely loose — it
is wrong in **both directions**, measured here:

| book | path-aligned SE | quadrature | quad / aligned |
|---|---|---|---|
| long 100 / short 105 (offsetting) | 1.54e-03 | 7.08e-03 | **4.6× too wide** |
| long 100 / short 100.5 (near-exact offset) | 3.38e-04 | 7.05e-03 | **20.9× too wide** |
| long 100 / long 105 (aligned) | 9.89e-03 | 7.08e-03 | **0.7× — too NARROW** |

The last row is the one that matters. When a book's trades move together, quadrature **understates**
the band: it claims more precision than the paths support, which is the dangerous direction for a risk
number, and T83 ruled the book *value*'s SE linear for exactly this reason. The linear sum is safe but
loose — it matches the aligned case to 1.0× and overstates the offsetting one by 6.5×. Only the
path-aligned sum is right in both, which makes the per-path interface a **correctness** requirement
rather than a precision nicety, and that is what earns it §6's second-consumer status.

**The common seed is automatic, not imposed** (ruled 0494, on architecture this tree already has):
`PricingRequest.assignment` is keyed by product *type*, so same-type trades resolve to one model, one
config, one seed — and T91 established that one config yields bit-identical draws whatever the inputs.
Asserted by object identity here rather than inferred from two equal seeds.

**What is NOT here: vega per vol point.** The spec asked for it and no engine for this product can
consume it — `EquityBlackModel` carries a **scalar** volatility, and the only engine reading
`market.equity_skews` is the variance-replication one, for a different product. A per-vol-point bucket
needs a surface-reading model in scope, so it is raised rather than faked: a decomposition over a
factor the price does not read would be a vector of zeros wearing a greek's name.
"""

from __future__ import annotations

import math
from dataclasses import replace
from datetime import date, timedelta

import pytest

from pricebook.engine import price
from pricebook.foundation.day_count import DayCountConvention
from pricebook.foundation.mc_estimator import MonteCarloEstimate, estimate
from pricebook.foundation.money import Currency, Money
from pricebook.foundation.results import PricingFailure
from pricebook.foundation.schedule import CouponSchedule
from pricebook.foundation.tenor import Tenor
from pricebook.foundation.time_measure import TimeMeasure
from pricebook.market import CurveKey, CurveRole, CurveSet, DiscountCurve, MarketSnapshot
from pricebook.market.bump import CurveNotBumpable, bumped_pillar, bumped_zero_rates
from pricebook.market.curve_set import ProjectionKey
from pricebook.market.equity import EquityAsset, EquityUnderlying
from pricebook.models.black_mc import MonteCarloConfig
from pricebook.models.discounting_model import DiscountingModel
from pricebook.models.equity_black import EquityBlackModel
from pricebook.models.equity_black_mc import EquityBlackMonteCarloModel
from pricebook.products.equity_option import EquityOptionKind, EuropeanEquityOption
from pricebook.products.interest_rate_swap import InterestRateSwap, SwapDirection
from pricebook.products.position import Position
from pricebook.products.pricing_request import PricingRequest
from pricebook.products.trade import Trade, TradeDirection
from pricebook.risk.analytic_greeks import equity_option_delta
from pricebook.risk.book_greeks import (
    _pillars,
    book_greek,
    bucketed_curve_greek,
    paired_book_mc_greek,
)
from pricebook.risk.bumps import curve_bump, equity_spot_bump

VAL = date(2026, 1, 15)
DC = DayCountConvention.ACT_365_FIXED
TM = TimeMeasure(VAL, DC)
USD = Currency("USD")
ACME = EquityAsset("ACME")
SIX_MONTH = Tenor(months=6)
DISCOUNT = CurveKey(CurveRole.DISCOUNT, USD)
#: Sloped and with DISTINCT pillar levels, so a key-rate bucket can be told from its neighbours.
PILLARS = (0.0, 1.0, 2.0, 3.0, 5.0)
RATES = (0.020, 0.026, 0.030, 0.033, 0.037)
SPOT, STRIKE, VOL, REPO = 100.0, 100.0, 0.25, 0.01
EXPIRY = VAL + timedelta(days=730)
#: Semi-annual over three years, so the swap's flows straddle several pillars — which is what makes a
#: key-rate decomposition non-trivial. An equity option has ONE cashflow and so a near-degenerate
#: bucket profile; it is in the book for additivity, not for bucketing.
SWAP_SCHEDULE = CouponSchedule(tuple(VAL + timedelta(days=182 * i) for i in range(7)), DC)
PATHS, SEED = 20_000, 7
BUMP = 0.5
BP = 1e-4

SWAP = InterestRateSwap(
    schedule=SWAP_SCHEDULE,
    fixed_rate=0.030,
    notional=Money(10_000_000.0, USD),
    tenor=SIX_MONTH,
    direction=SwapDirection.PAYER,
)


def _market() -> MarketSnapshot:
    curve = DiscountCurve(TM, PILLARS, RATES)
    return MarketSnapshot(
        valuation_date=VAL,
        curves=CurveSet({DISCOUNT: curve}, projections={ProjectionKey(USD, SIX_MONTH): curve}),
        equities={ACME: EquityUnderlying(spot=SPOT, repo_rate=REPO)},
    )


def _option(strike: float = STRIKE, notional: float = 1.0) -> EuropeanEquityOption:
    return EuropeanEquityOption(
        asset=ACME, strike=strike, expiry=EXPIRY,
        notional=Money(notional, USD), kind=EquityOptionKind.CALL,
    )


def _request(*trades: Trade) -> PricingRequest:
    market = _market()
    return PricingRequest(
        position=Position(currency=USD, trades=trades),
        assignment={
            InterestRateSwap: DiscountingModel(market),
            EuropeanEquityOption: EquityBlackModel(market=market, volatility=VOL),
        },
        as_of=VAL,
    )


def _mc_request(*trades: Trade, seed: int = SEED, paths: int = PATHS) -> PricingRequest:
    market = _market()
    return PricingRequest(
        position=Position(currency=USD, trades=trades),
        assignment={
            EuropeanEquityOption: EquityBlackMonteCarloModel(
                market=market, volatility=VOL, config=MonteCarloConfig(paths=paths, seed=seed)
            )
        },
        as_of=VAL,
    )


def _long(product: object, units: float = 1.0) -> Trade:
    return Trade(product=product, units=units, direction=TradeDirection.LONG)


def _short(product: object, units: float = 1.0) -> Trade:
    return Trade(product=product, units=units, direction=TradeDirection.SHORT)


def _bumped(model: object, size: float) -> object:
    return equity_spot_bump(ACME)(model, size)


# ============================================================================================
# 0. The fixture's premises — several live at once here.
# ============================================================================================


def test_the_books_two_legs_respond_to_the_curve_on_DIFFERENT_SCALES():
    """A single-trade book makes the aggregation invisible; an all-identical one hides a double count.

    The swap and the equity option differ by orders of magnitude in curve sensitivity, so a dropped or
    doubled term moves the sum unmistakably rather than within a tolerance.
    """
    swap_only = book_greek(_request(_long(SWAP)), curve_bump, BP)
    option_only = book_greek(_request(_long(_option(notional=1_000.0))), curve_bump, BP)
    assert isinstance(swap_only, float) and isinstance(option_only, float)
    assert abs(swap_only) > 100.0 * abs(option_only), (swap_only, option_only)


def test_the_curve_has_DISTINCT_pillars_and_the_swap_straddles_SEVERAL_of_them():
    curve = _market().curves.discount(USD)
    assert curve.times == PILLARS
    assert len(set(RATES)) == len(RATES)
    last = curve.time_measure.year_fraction(SWAP_SCHEDULE.dates[-1])
    assert PILLARS[2] < last < PILLARS[4]


# ============================================================================================
# 1. ADDITIVITY — the requirement the finance forces.
# ============================================================================================


def test_the_BOOK_greek_is_the_SUM_of_the_trade_greeks():
    """Greeks are linear, so this is a requirement oracle and not a numerical coincidence.

    Different code each side: the book bumps the shared market once and reprices every trade; the
    reference bumps and reprices each trade alone and adds. A mutation dropping, duplicating or
    mis-scaling a trade dies here.
    """
    trades = (_long(SWAP), _short(_option(notional=5_000.0), units=2.0))
    book = book_greek(_request(*trades), curve_bump, BP)
    assert isinstance(book, float), book

    per_trade = 0.0
    for trade in trades:
        single = book_greek(_request(trade), curve_bump, BP)
        assert isinstance(single, float), single
        per_trade += single
    assert book == pytest.approx(per_trade, rel=1e-12, abs=0.0)


def test_the_BOOK_greek_respects_UNITS_and_DIRECTION():
    """A short of two is `−2×` a long of one — T82's scaling, now inside an aggregate."""
    one = book_greek(_request(_long(_option(notional=1_000.0))), equity_spot_bump(ACME), BUMP)
    two_short = book_greek(
        _request(_short(_option(notional=1_000.0), units=2.0)), equity_spot_bump(ACME), BUMP
    )
    assert isinstance(one, float) and isinstance(two_short, float)
    assert two_short == pytest.approx(-2.0 * one, rel=1e-12, abs=0.0)


def test_the_BOOK_delta_reconciles_with_the_ANALYTIC_deltas_of_its_trades():
    """Against the exact targets (R2.2) — the verified catalogue as the oracle, not self-consistency."""
    notional = 1_000.0
    request = _request(
        _long(_option(notional=notional)), _long(_option(strike=110.0, notional=notional))
    )
    book = book_greek(request, equity_spot_bump(ACME), BUMP)
    assert isinstance(book, float), book

    model = EquityBlackModel(market=_market(), volatility=VOL)
    analytic = math.fsum(
        equity_option_delta(_option(strike=k, notional=notional), model) for k in (STRIKE, 110.0)
    )
    assert book == pytest.approx(analytic, rel=1e-4, abs=0.0)


def test_an_EMPTY_book_has_ZERO_greek_and_not_a_failure():
    assert book_greek(_request(), curve_bump, BP) == 0.0


def test_a_SETTLED_trade_contributes_ZERO_to_a_book_greek():
    """Invariant 6 at book level, with the fixture IN THE MONEY so the guard is not masked (T88)."""
    settled = EuropeanEquityOption(
        asset=ACME, strike=0.5 * SPOT, expiry=VAL,
        notional=Money(1_000.0, USD), kind=EquityOptionKind.CALL,
    )
    live = _long(_option(notional=1_000.0))
    with_settled = book_greek(_request(live, _long(settled)), equity_spot_bump(ACME), BUMP)
    live_only = book_greek(_request(live), equity_spot_bump(ACME), BUMP)
    assert isinstance(with_settled, float) and isinstance(live_only, float)
    assert with_settled == pytest.approx(live_only, rel=1e-12, abs=0.0)


def test_one_UNPRICEABLE_trade_fails_the_WHOLE_book_greek():
    """A risk number silently omitting a position would be worse than no number (§3.4 one layer up)."""
    request = PricingRequest(
        position=Position(currency=USD, trades=(_long(_option()),)), assignment={}, as_of=VAL
    )
    outcome = book_greek(request, equity_spot_bump(ACME), BUMP)
    assert isinstance(outcome, PricingFailure)
    assert "assigns no model" in outcome.reason, outcome.reason


# ============================================================================================
# 2. KEY-RATE BUCKETS — and the reconciliation that ties them to the verified aggregate.
# ============================================================================================


def test_the_BUCKETS_SUM_to_the_PARALLEL_rho_the_cross_product_oracle():
    """**The strongest oracle here.** The decomposition must add up to the aggregate T90 verified,
    and the two sides share no code: one bumps every pillar at once, the other bumps each alone.

    A bucketing that misattributed or dropped a pillar breaks this sum while every individual bucket
    still looks plausible — which is the failure a per-bucket eyeball cannot see.
    """
    request = _request(_long(SWAP))
    buckets = bucketed_curve_greek(request, BP)
    assert isinstance(buckets, dict), buckets
    assert set(buckets) == set(PILLARS)

    parallel = book_greek(request, curve_bump, BP)
    assert isinstance(parallel, float), parallel
    assert math.fsum(buckets.values()) == pytest.approx(parallel, rel=1e-9, abs=0.0)
    # the premise: the buckets are not all zero, so summing to the total is not trivial
    assert max(abs(v) for v in buckets.values()) > 1.0


def test_a_BUCKET_is_ZERO_beyond_the_books_LAST_CASHFLOW():
    """Localisation: the 5y pillar cannot move a swap that has paid out by year three.

    The isolation oracle on the decomposition — a single-pillar bump leaking into its neighbours, or
    a bucketing spreading one pillar's effect across all of them, dies here.
    """
    buckets = bucketed_curve_greek(_request(_long(SWAP)), BP)
    assert isinstance(buckets, dict), buckets
    last = _market().curves.discount(USD).time_measure.year_fraction(SWAP_SCHEDULE.dates[-1])
    assert last < 5.0  # the premise
    assert buckets[5.0] == pytest.approx(0.0, abs=1e-6)
    assert abs(buckets[2.0]) > 1.0  # and the pillars the flows DO touch carry real exposure


def test_the_SINGLE_PILLAR_bump_moves_exactly_ONE_pillar_and_its_neighbourhood():
    """The bump's own isolation oracle — the T90 shape, for one pillar rather than all of them."""
    base = _market().curves.discount(USD)
    bumped = bumped_pillar(_market(), 2.0, 0.001).curves.discount(USD)
    assert bumped.times == base.times
    assert [b - a for a, b in zip(base.zero_rates, bumped.zero_rates)] == pytest.approx(
        [0.0, 0.0, 0.001, 0.0, 0.0], abs=1e-18
    )
    # away from the two adjacent intervals the curve is bit-identical
    assert bumped.zero_rate(0.5) == base.zero_rate(0.5)
    assert bumped.zero_rate(4.0) == base.zero_rate(4.0)
    # and inside them it moves, because the interpolation reaches
    assert bumped.zero_rate(1.5) > base.zero_rate(1.5)


def test_a_handle_with_no_PILLARS_is_refused_by_the_PILLAR_bump_too_F_11_2():
    """F-11.2: of the three curve-handle narrowings, this one had **no** fixture (killers 1/1/0).

    T92 gave the parallel shift and the date roll a stub-handle fixture and missed the key-rate one —
    so a mutation removing this narrowing survived. The refusal is also asserted to name **which**
    guard fired: the parallel and pillar messages both contain *"pillars to shift"*, so an oracle
    matching that phrase alone could not tell them apart (§4's refusal-oracle clause, latent here
    because no fixture reached both until now).
    """

    class _StubHandle:
        def __init__(self) -> None:
            self.time_measure = TimeMeasure(VAL, DC)

        def df(self, d: date) -> float:
            return 1.0

        def df_at(self, t: float) -> float:
            return 1.0

    market = MarketSnapshot(
        valuation_date=VAL,
        curves=CurveSet({DISCOUNT: _StubHandle()}),
        equities={ACME: EquityUnderlying(spot=SPOT, repo_rate=REPO)},
    )
    with pytest.raises(TypeError, match="key-rate bucket") as caught:
        bumped_pillar(market, 2.0, 0.001)
    refusal = str(caught.value)

    # The premise of the refusal oracle, asserted rather than assumed: the phrase a looser oracle
    # would have matched is SHARED with the parallel-shift narrowing (which continues "shift in
    # parallel"), so matching it would not have told the two refusals apart. "key-rate bucket" is
    # the phrase only this guard carries.
    assert "no zero-rate pillars to " in refusal
    with pytest.raises(TypeError, match="no zero-rate pillars to ") as parallel:
        bumped_zero_rates(market, 0.001)
    assert "key-rate bucket" not in str(parallel.value)

    # and the function's OTHER guard — an absent pillar — is a different exception entirely, so the
    # two guards inside this one function were already separable
    assert not isinstance(parallel.value, KeyError)


def test_a_SETTLED_trade_contributes_ZERO_to_the_BOOK_S_paired_greek_T94():
    """The book path's own settled handling — **not** `paired_mc_spot_greek`'s (measured, T94).

    Written as F-11.3's second killer and it is not one: `paired_book_mc_greek` calls
    `per_path_payoffs` directly and never routes through the single-trade entry point, so a mutation
    of that entry point's guard survives this test. The sweep said so — one killer still — which is
    the §9 argument for counting rather than reasoning about coverage.

    It is kept because it covers something real that nothing else did: the **book-level**
    consequence, which is that a settled trade must change neither the book's greek nor its band,
    since it contributes no paths' worth of noise. The guard it exercises is T92's.
    """
    live = _option(strike=0.5 * SPOT, notional=1_000.0)
    settled = replace(live, expiry=VAL)

    alone = paired_book_mc_greek(_mc_request(_long(live)), ACME, 0.5)
    with_settled = paired_book_mc_greek(_mc_request(_long(live), _long(settled)), ACME, 0.5)
    assert isinstance(alone, MonteCarloEstimate), alone
    assert isinstance(with_settled, MonteCarloEstimate), with_settled

    # bit-identical, not merely close: the settled trade adds exactly 0.0 to every path's difference
    assert with_settled.mean == alone.mean
    assert with_settled.standard_error == alone.standard_error

    # the premise, so the equality above is not two zeroes agreeing
    assert alone.mean > 900.0, alone.mean


def test_the_narrowing_is_reached_from_the_PUBLIC_surface_by_a_MIXED_market_F_11_2():
    """F-11.2's second killer through the public entry point, which is the one a caller can trigger.

    Measured rather than assumed, and the measurement corrected the ruling's stated reason: the
    narrowing is **not** unreachable pending F-11.6: it needs a *mixed* market. `_pillars` only has to
    find **one** `DiscountCurve` to produce pillars, so a real discount curve plus a stub **projection**
    gives `bucketed_curve_greek` pillars to bump and a handle it cannot shift. An all-stub market is a
    different case entirely — there `_pillars` short-circuits, which is F-11.6, and the narrowing is
    never reached either before or after that fix.

    So the two findings are independent, and both are worth having: F-11.6 stops `{}` from reading as
    "flat", and this reaches the narrowing the way a caller would.
    """

    class _StubHandle:
        def __init__(self) -> None:
            self.time_measure = TimeMeasure(VAL, DC)

        def df(self, d: date) -> float:
            return 1.0

        def df_at(self, t: float) -> float:
            return 1.0

    curve = DiscountCurve(TM, PILLARS, RATES)
    market = MarketSnapshot(
        valuation_date=VAL,
        curves=CurveSet(
            {DISCOUNT: curve}, projections={ProjectionKey(USD, SIX_MONTH): _StubHandle()}
        ),
        equities={ACME: EquityUnderlying(spot=SPOT, repo_rate=REPO)},
    )
    request = PricingRequest(
        position=Position(currency=USD, trades=(_long(_option(notional=1_000_000.0)),)),
        assignment={EuropeanEquityOption: EquityBlackModel(market=market, volatility=VOL)},
        as_of=VAL,
    )
    # the premise: there ARE pillars to bump, so the refusal is the narrowing's and not F-11.6's
    assert _pillars(request) == PILLARS

    with pytest.raises(TypeError, match="key-rate bucket") as caught:
        bucketed_curve_greek(request, 0.0001)
    assert "ProjectionKey" in str(caught.value), str(caught.value)


def test_a_book_it_CANNOT_BUCKET_is_REFUSED_not_answered_with_an_empty_dict_F_11_6():
    """F-11.6: `{}` means "flat, no exposure anywhere", which is a number where a refusal belongs.

    On a book whose discount handle carries no zero-rate pillars, the parallel `book_greek(curve_bump)`
    **refuses** — so a key-rate decomposition answering `{}` on the *same* book is not a quieter
    version of the same answer, it is a different and wrong one. The docstring invariant *"the buckets
    must sum to the parallel rho"* cannot even be evaluated there: one side has no number.

    The distinction the fix must preserve is asserted in the companion below: *cannot bucket* refuses,
    while *bucketed and found nothing* still answers.
    """

    class _StubHandle:
        def __init__(self) -> None:
            self.time_measure = TimeMeasure(VAL, DC)

        def df(self, d: date) -> float:
            return 1.0

        def df_at(self, t: float) -> float:
            return 1.0

    market = MarketSnapshot(
        valuation_date=VAL,
        curves=CurveSet({DISCOUNT: _StubHandle()}),
        equities={ACME: EquityUnderlying(spot=SPOT, repo_rate=REPO)},
    )
    request = PricingRequest(
        position=Position(currency=USD, trades=(_long(_option(notional=1_000_000.0)),)),
        assignment={EuropeanEquityOption: EquityBlackModel(market=market, volatility=VOL)},
        as_of=VAL,
    )

    # the premise: the PARALLEL path on this very book refuses, so `{}` cannot be the right answer
    with pytest.raises(TypeError, match="pillars to shift in parallel"):
        book_greek(request, curve_bump, 0.0001)

    bucketed = bucketed_curve_greek(request, 0.0001)
    assert isinstance(bucketed, PricingFailure), bucketed
    assert "cannot" in bucketed.reason.lower(), bucketed.reason
    # and it is NOT the shape that reads as "no exposure"
    assert bucketed != {}


def test_an_EMPTY_book_has_NOTHING_to_bucket_which_is_not_CANNOT_bucket_F_11_6():
    """The third case, which F-11.6's ruling did not cover and execution surfaced.

    The ruling split *cannot bucket* (refuse) from *bucketed and flat* (answer). An **empty** book is
    neither: it has no trades, so there is nothing to read pillars from — and the right answer is
    plainly zero risk, not a refusal. The first fix refused it and `test_an_EMPTY_book_reports_ZERO_
    everywhere_and_not_a_failure` in the capstone caught that immediately, which is a pre-existing
    oracle doing exactly its job on a new change.

    Pinned here as well as there, because the capstone asserts it of `book_risk` while the defect was
    in `_pillars`: this is the same claim at the level it is decided.
    """
    empty = PricingRequest(
        position=Position(currency=USD, trades=()),
        assignment={EuropeanEquityOption: EquityBlackModel(market=_market(), volatility=VOL)},
        as_of=VAL,
    )
    assert _pillars(empty) == ()
    buckets = bucketed_curve_greek(empty, 0.0001)
    assert buckets == {}, buckets  # an empty decomposition, and NOT a refusal


def test_a_book_that_IS_bucketed_and_flat_still_ANSWERS_which_F_11_6_must_not_break():
    """The other side of F-11.6's distinction, which a blunter fix would lose.

    *Cannot bucket* (no `DiscountCurve` to read pillars from) is a refusal; *bucketed the curve and
    found no sensitivity there* is a number — and zero is the correct number. A fix that refused
    whenever the result looked empty would conflate the two, so this pins the second case: a real
    curve, a real decomposition, and a pillar beyond the book's last flow reading zero.
    """
    buckets = bucketed_curve_greek(_request(_long(_option())), 0.0001)
    assert isinstance(buckets, dict), buckets
    assert set(buckets) == set(PILLARS)  # every pillar bucketed, not an empty answer
    assert buckets[5.0] == pytest.approx(0.0, abs=1e-6)  # and beyond the flows it is ZERO, not absent


def test_a_stub_in_the_PROJECTION_slot_is_refused_by_the_same_narrowing_T94():
    """The narrowing's **second call site**, which is F-11.2's second independent killer.

    `bumped_pillar` applies `_shifted_pillar` to the discount curves *and* to the projection curves;
    a fixture covering only the first leaves the second's identical call uncovered. The sweep read
    one killer for this guard (§9's single-point-of-failure flag), and a projection stub is a real
    second route rather than a restatement of the first.
    """

    class _StubHandle:
        def __init__(self) -> None:
            self.time_measure = TimeMeasure(VAL, DC)

        def df(self, d: date) -> float:
            return 1.0

        def df_at(self, t: float) -> float:
            return 1.0

    curve = DiscountCurve(TM, PILLARS, RATES)
    market = MarketSnapshot(
        valuation_date=VAL,
        # the DISCOUNT slot is a real curve, so the refusal can only come from the projection
        curves=CurveSet(
            {DISCOUNT: curve}, projections={ProjectionKey(USD, SIX_MONTH): _StubHandle()}
        ),
        equities={ACME: EquityUnderlying(spot=SPOT, repo_rate=REPO)},
    )
    with pytest.raises(TypeError, match="key-rate bucket") as caught:
        bumped_pillar(market, 2.0, 0.001)
    # the premise: it is the PROJECTION key that is named, not the discount one
    assert "ProjectionKey" in str(caught.value), str(caught.value)


def test_the_single_pillar_bump_REFUSES_a_pillar_the_curve_does_not_carry():
    """A silent no-op would report a zero bucket, which is a number and the wrong one."""
    with pytest.raises(KeyError, match="no pillar at"):
        bumped_pillar(_market(), 4.25, 0.001)


def test_the_BUCKETS_of_a_two_trade_book_are_the_SUM_of_each_trades_buckets():
    """Additivity per bucket, so a bucketing that mixed the trades up dies bucket by bucket."""
    swap_trade, option_trade = _long(SWAP), _long(_option(notional=5_000.0))
    both = bucketed_curve_greek(_request(swap_trade, option_trade), BP)
    swap_only = bucketed_curve_greek(_request(swap_trade), BP)
    option_only = bucketed_curve_greek(_request(option_trade), BP)
    for pillar in PILLARS:
        assert both[pillar] == pytest.approx(
            swap_only[pillar] + option_only[pillar], rel=1e-9, abs=1e-9
        ), pillar


# ============================================================================================
# 3. The BOOK MC band — path-aligned, and the measurement that makes it a correctness matter.
# ============================================================================================


def test_the_two_MC_trades_in_one_book_SHARE_their_draw_stream_AUTOMATICALLY():
    """The common seed is architecture, not machinery (ruled 0494) — asserted, not assumed.

    `assignment` is keyed by product *type*, so both equity trades resolve to the **same model
    object**, carrying one config and therefore one stream. Asserted by identity, which is stronger
    than comparing two seeds that happen to be equal.
    """
    request = _mc_request(_long(_option()), _long(_option(strike=105.0)))
    resolved = [request.assignment[type(t.product)] for t in request.position.trades]
    assert len(resolved) == 2
    # identity, not equality and not a set: a model carries a snapshot of mappings and so is
    # unhashable, and `is` is the stronger claim anyway — one object, therefore one draw stream
    assert all(model is resolved[0] for model in resolved)
    assert resolved[0].config.seed == SEED
    assert resolved[0].config.paths == PATHS


def test_the_BOOK_MC_greek_converges_to_the_ANALYTIC_book_delta_within_its_own_band():
    request = _mc_request(
        _long(_option(notional=1_000.0)), _long(_option(strike=105.0, notional=1_000.0))
    )
    greek = paired_book_mc_greek(request, ACME, BUMP)
    assert isinstance(greek, MonteCarloEstimate), greek

    model = EquityBlackModel(market=_market(), volatility=VOL)
    analytic = math.fsum(
        equity_option_delta(_option(strike=k, notional=1_000.0), model) for k in (STRIKE, 105.0)
    )
    assert abs(greek.mean - analytic) < 4.0 * greek.standard_error, (greek, analytic)


def test_an_OFFSETTING_books_band_is_FAR_SMALLER_than_quadrature_of_its_trade_bands():
    """**Oracle 5: the per-path interface earns its place, demonstrated rather than argued.**

    A long and a short at nearby strikes offset **path by path**, so the book's band collapses while
    the individual trade bands do not. Measured at 4.6× for 100/105 and **20.9×** for 100/100.5 —
    had it come back near 1, the protocol would have been illusory and quadrature would have done.
    """
    offsetting = _mc_request(
        _long(_option(strike=100.0, notional=1_000.0)),
        _short(_option(strike=100.5, notional=1_000.0)),
    )
    book = paired_book_mc_greek(offsetting, ACME, BUMP)
    assert isinstance(book, MonteCarloEstimate), book

    bands = []
    for trade in offsetting.position.trades:
        single = paired_book_mc_greek(_mc_request(trade), ACME, BUMP)
        assert isinstance(single, MonteCarloEstimate), single
        bands.append(single.standard_error)
    assert math.hypot(*bands) > 10.0 * book.standard_error, (bands, book.standard_error)


def test_QUADRATURE_UNDERSTATES_an_ALIGNED_book_which_is_the_DANGEROUS_direction():
    """**The finding that makes this correctness and not precision.**

    When a book's trades move together, quadrature claims *more* precision than the paths support —
    0.7× the true band on this fixture. Overstating a risk band is conservative; understating it is
    not, and T83 ruled the book *value*'s SE linear for exactly this reason. Only the path-aligned
    sum is right in both directions, which is why a book cannot be banded from its trade SEs at all.
    """
    aligned = _mc_request(
        _long(_option(strike=100.0, notional=1_000.0)),
        _long(_option(strike=105.0, notional=1_000.0)),
    )
    book = paired_book_mc_greek(aligned, ACME, BUMP)
    assert isinstance(book, MonteCarloEstimate), book

    bands = []
    for trade in aligned.position.trades:
        single = paired_book_mc_greek(_mc_request(trade), ACME, BUMP)
        assert isinstance(single, MonteCarloEstimate), single
        bands.append(single.standard_error)

    assert math.hypot(*bands) < book.standard_error, (bands, book.standard_error)
    assert book.standard_error == pytest.approx(math.fsum(bands), rel=0.05)


def test_the_BOOK_band_is_the_SE_of_the_SUMMED_per_path_series():
    """Asserted against a reference built here from the per-path payoffs, so the claim is checkable."""
    from pricebook.engine.equity_vanilla_mc import per_path_payoffs

    request = _mc_request(
        _long(_option(strike=100.0, notional=1_000.0)),
        _short(_option(strike=100.5, notional=1_000.0)),
    )
    book = paired_book_mc_greek(request, ACME, BUMP)
    assert isinstance(book, MonteCarloEstimate), book

    model = request.assignment[EuropeanEquityOption]
    discount = model.market.curves.discount(USD)
    series = []
    for trade in request.position.trades:
        up = per_path_payoffs(trade.product, _bumped(model, BUMP))
        down = per_path_payoffs(trade.product, _bumped(model, -BUMP))
        scale = (
            trade.direction.sign
            * trade.units
            * discount.df(trade.product.expiry)
            * trade.product.notional.amount
        )
        series.append([scale * (u - d) / (2.0 * BUMP) for u, d in zip(up, down)])
    expected = estimate([math.fsum(vals) for vals in zip(*series)])
    assert book.mean == pytest.approx(expected.mean, rel=1e-9, abs=0.0)
    assert book.standard_error == pytest.approx(expected.standard_error, rel=1e-9, abs=0.0)


def test_the_PER_PATH_protocol_honours_INVARIANT_6_with_an_IN_THE_MONEY_settled_option():
    """The survivor the sweep found: nothing exercised the protocol's own settled branch.

    A settled option has no paths — it has a determined, already-paid value — so the protocol returns
    a zero series rather than simulating a negative horizon. **In the money**, because an at-the-money
    expired option's payoff is zero anyway and would mask the guard (T88's lesson, now on the protocol
    rather than the analytic greek). The series is asserted to be the right *length* too, so a
    bypassed guard cannot pass by returning an empty list.
    """
    from pricebook.engine.equity_vanilla_mc import per_path_payoffs

    model = EquityBlackMonteCarloModel(
        market=_market(), volatility=VOL, config=MonteCarloConfig(paths=PATHS, seed=SEED)
    )
    settled = EuropeanEquityOption(
        asset=ACME, strike=0.5 * SPOT, expiry=VAL,
        notional=Money(1_000.0, USD), kind=EquityOptionKind.CALL,
    )
    samples = per_path_payoffs(settled, model)
    assert len(samples) == PATHS
    assert set(samples) == {0.0}

    # The premise: a LIVE option on the same deep-in-the-money strike pays on the overwhelming
    # majority of paths, so an all-zero series is a statement about the guard and not about the
    # strike. Asserted on the MASS rather than the minimum — at two years and 25% vol a few paths
    # still finish below even a half-spot strike, so `min > 0` would have been a false premise.
    live = per_path_payoffs(_option(strike=0.5 * SPOT, notional=1_000.0), model)
    assert estimate(live).mean > 10.0, estimate(live).mean
    assert sum(1 for payoff in live if payoff > 0.0) > 0.9 * PATHS


def test_a_SETTLED_trade_contributes_nothing_to_the_BOOK_MC_band_either():
    """A second killer for the same guard, through the book rather than the protocol directly."""
    settled = EuropeanEquityOption(
        asset=ACME, strike=0.5 * SPOT, expiry=VAL,
        notional=Money(1_000.0, USD), kind=EquityOptionKind.CALL,
    )
    live = _long(_option(notional=1_000.0))
    both = paired_book_mc_greek(_mc_request(live, _long(settled)), ACME, BUMP)
    alone = paired_book_mc_greek(_mc_request(live), ACME, BUMP)
    assert isinstance(both, MonteCarloEstimate) and isinstance(alone, MonteCarloEstimate)
    assert both.mean == pytest.approx(alone.mean, rel=1e-12, abs=0.0)
    assert both.standard_error == pytest.approx(alone.standard_error, rel=1e-12, abs=0.0)


def test_the_BOOK_greek_of_a_ONE_TRADE_book_equals_the_SINGLE_PRICEABLE_framework():
    """A second killer for the differencing itself, cross-checking two independent code paths.

    `book_greek` resolves models and sums over trades; `finite_difference_greek` differences one
    priceable. On a one-trade book they must agree exactly — which a mis-scaled denominator breaks on
    one side only, where the additivity and ratio oracles scale both sides together and cannot see it.
    """
    from pricebook.risk.finite_difference import finite_difference_greek

    option = _option(notional=1_000.0)
    request = _request(_long(option))
    book = book_greek(request, equity_spot_bump(ACME), BUMP)
    single = finite_difference_greek(
        option, request.assignment[EuropeanEquityOption], equity_spot_bump(ACME), BUMP
    )
    assert isinstance(book, float) and isinstance(single, float)
    assert book == pytest.approx(single, rel=1e-13, abs=0.0)


def test_the_single_pillar_bump_refuses_a_pillar_BEYOND_the_curve_as_well_as_between():
    """A second killer for that refusal, from the other side of the pillar set.

    Between two pillars and past the last one are different mistakes — an interpolated point someone
    mistook for a knot, and a tenor the curve does not reach — so both are asserted rather than
    trusting one to stand for the other.
    """
    for absent in (4.25, 7.0, 0.5):
        with pytest.raises(KeyError, match="no pillar at"):
            bumped_pillar(_market(), absent, 0.001)


def test_the_PER_PATH_payoffs_agree_with_the_engines_OWN_price():
    """The protocol's purity: the engine's price is the projection of exactly these samples."""
    from pricebook.engine.equity_vanilla_mc import per_path_payoffs

    model = EquityBlackMonteCarloModel(
        market=_market(), volatility=VOL, config=MonteCarloConfig(paths=PATHS, seed=SEED)
    )
    option = _option(notional=1_000.0)
    samples = per_path_payoffs(option, model)
    assert len(samples) == PATHS

    discount = model.market.curves.discount(USD)
    scale = discount.df(option.expiry) * option.notional.amount
    priced = price(option, model)
    assert not isinstance(priced, PricingFailure), priced
    assert priced.pv.amount == pytest.approx(scale * estimate(samples).mean, rel=1e-12, abs=0.0)


def test_the_book_MC_greek_REFUSES_a_product_with_NO_per_path_protocol():
    """The protocol is implemented by engines that simulate, and only the equity vanilla does so far.

    Reachable because `assignment` is keyed by type: a swap can be *assigned* the MC model even though
    no engine prices that pair. The refusal names the missing protocol rather than the missing pricer,
    so the two failures are distinguishable (§4's refusal-oracle clause).
    """
    market = _market()
    request = PricingRequest(
        position=Position(currency=USD, trades=(_long(SWAP),)),
        assignment={
            InterestRateSwap: EquityBlackMonteCarloModel(
                market=market, volatility=VOL, config=MonteCarloConfig(paths=PATHS, seed=SEED)
            )
        },
        as_of=VAL,
    )
    outcome = paired_book_mc_greek(request, ACME, BUMP)
    assert isinstance(outcome, PricingFailure)
    assert "no per-path protocol" in outcome.reason, outcome.reason
    assert "not priced by Monte-Carlo" not in outcome.reason, outcome.reason


def test_the_book_MC_greek_REFUSES_a_book_whose_trades_are_NOT_ALL_MC_priced():
    """A band built from part of a book is not that book's band, so it refuses rather than banding a
    subset — the same move as the generic framework refusing an estimate it cannot band (T91)."""
    market = _market()
    request = PricingRequest(
        position=Position(currency=USD, trades=(_long(_option()), _long(SWAP))),
        assignment={
            EuropeanEquityOption: EquityBlackMonteCarloModel(
                market=market, volatility=VOL, config=MonteCarloConfig(paths=PATHS, seed=SEED)
            ),
            InterestRateSwap: DiscountingModel(market),
        },
        as_of=VAL,
    )
    outcome = paired_book_mc_greek(request, ACME, BUMP)
    assert isinstance(outcome, PricingFailure)
    assert "not priced by Monte-Carlo" in outcome.reason, outcome.reason


def test_book_greek_reports_ZERO_for_an_asset_the_market_DOES_NOT_CARRY_T104():
    """A live gap the F-12.1 *cleanup* uncovered — not a duplication, a defect (T104).

    Re-audit #12's F-12.1 asked only that `Scenario.applied_to`'s private copy of
    `where_applicable`'s tolerance be single-homed. Routing it through revealed the two were not the
    same: this function caught **one** absence (`FactorNotApplicable`) and the copy caught **two**
    (T103 had added `AssetNotInMarket`). So `book_greek` **raised** on a book whose market lacks the
    shocked asset, where the scenario layer had just learned to report zero.

    Both absences mean the same thing to a book — *this trade has no exposure to that factor* — so the
    contribution is zero and the central difference of an unbumped model gives exactly that. What is
    still **not** tolerated is `CurveNotBumpable`, where nothing is computable at all and a zero would
    be a number where a refusal belongs.
    """
    widget = EquityAsset("WIDGET")
    market = MarketSnapshot(
        valuation_date=VAL,
        curves=CurveSet({DISCOUNT: DiscountCurve(TM, PILLARS, RATES)},
                        projections={ProjectionKey(USD, SIX_MONTH): DiscountCurve(TM, PILLARS, RATES)}),
        equities={widget: EquityUnderlying(spot=SPOT, repo_rate=REPO)},
    )
    option = EuropeanEquityOption(
        asset=widget, strike=STRIKE, expiry=EXPIRY,
        notional=Money(1_000_000.0, USD), kind=EquityOptionKind.CALL,
    )
    request = PricingRequest(
        position=Position(currency=USD, trades=(_long(option),)),
        assignment={EuropeanEquityOption: EquityBlackModel(market=market, volatility=VOL)},
        as_of=VAL,
    )

    # the absent asset: zero exposure, reported as zero rather than raised
    absent = book_greek(request, equity_spot_bump(ACME), 0.5)
    assert absent == 0.0, absent

    # the premise, so the zero is the tolerance speaking and not a dead book: the asset it DOES
    # carry gives a real delta through the same call
    present = book_greek(request, equity_spot_bump(widget), 0.5)
    assert present > 1_000.0, present

    # and a curve that cannot be bumped at all is still REFUSED, not zeroed — the distinction the
    # three sibling absence types exist to preserve
    class _StubHandle:
        def __init__(self) -> None:
            self.time_measure = TimeMeasure(VAL, DC)

        def df(self, d: date) -> float:
            return 1.0

        def df_at(self, t: float) -> float:
            return 1.0

    unbumpable = PricingRequest(
        position=Position(currency=USD, trades=(_long(option),)),
        assignment={
            EuropeanEquityOption: EquityBlackModel(
                market=MarketSnapshot(
                    valuation_date=VAL,
                    curves=CurveSet({DISCOUNT: _StubHandle()}),
                    equities={widget: EquityUnderlying(spot=SPOT, repo_rate=REPO)},
                ),
                volatility=VOL,
            )
        },
        as_of=VAL,
    )
    with pytest.raises(CurveNotBumpable, match="pillars to shift in parallel"):
        book_greek(unbumpable, curve_bump, 1e-4)
