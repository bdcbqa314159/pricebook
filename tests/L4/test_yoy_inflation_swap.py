"""The year-on-year inflation swap under Jarrow-Yildirim. BERHAN-2012 eq 2.5.13 (and 1.2.18).

    YYIIS(0,T,Psi,N) = N*psi_1*[Pr(0,T1) - Pn(0,T1)]
                     + N*sum_{i=2..M} psi_i*[ Pn(0,Ti-1)*Pr(0,Ti)/Pr(0,Ti-1)*e^C - Pn(0,Ti) ]

The **first** cash flow is priced by the zero-coupon inflation leg formula (1.2.13) because its
previous fixing is already known -- the thesis says so explicitly -- which makes the
cross-product reconciliation against tranche 2 a statement of the formula's own structure rather
than an invented check.

Pricing is at **t = 0** (eq 2.5.13). The seasoned case (eq 2.5.12, `iota(t) > 1`) needs a
*historical* index fixing, i.e. an index **series** in the snapshot, which is a new market-data
shape and is deferred with the indexation-lag resolution.
"""

import math
from datetime import date, timedelta

import pytest

from pricebook.engine import price
from pricebook.engine.inflation import inflation_leg_value
from pricebook.foundation import (
    CouponSchedule,
    Currency,
    DayCountConvention,
    IndexInterpolation,
    InflationIndex,
    Money,
    PricingFailure,
    PricingResult,
    Term,
    YoYLeg,
)
from pricebook.foundation.time_measure import is_historical
from pricebook.market import FixingSeries, CurveKey, CurveRole, CurveSet, DiscountCurve, MarketSnapshot
from pricebook.models import (
    HullWhiteParams,
    JarrowYildirim,
    JYCorrelations,
    JYParams,
    yoy_convexity,
)
from pricebook.products import YearOnYearInflationSwap, ZeroCouponInflationSwap

VAL = date(2026, 1, 15)
EUR = Currency("EUR")
DC = DayCountConvention.ACT_365_FIXED
HICP = InflationIndex("HICPxt", publication_lag=3, interpolation=IndexInterpolation.LINEAR)
N, FIXED = 1_000_000.0, 0.021
DATES = tuple(VAL + timedelta(days=365 * k) for k in range(6))   # start + 5 annual periods
SCHEDULE = CouponSchedule(DATES, DC)
NOMINAL_KEY = CurveKey(CurveRole.DISCOUNT, EUR)
REAL_KEY = CurveKey(CurveRole.REAL, EUR)

NOM_P = HullWhiteParams(0.05, 0.010)
REAL_P = HullWhiteParams(0.04, 0.008)
SI = 0.012
CORR = JYCorrelations(nominal_real=0.30, real_index=-0.20, nominal_index=0.15)



def _level_series(level: float) -> FixingSeries:
    """A series that resolves to `level` at ANY date, because every print is equal — so neither the
    publication lag nor the interpolation weight can change the answer.

    Deliberately flat *here*: these are the tranche 2–6 oracles, where the index LEVEL is what is
    under test and resolution is not. The conventions get a sloped, mid-month fixture in
    `tests/L1/test_fixing_series.py`, which is where a flat series would have no power."""
    return FixingSeries(
        {date(y, m, 1): level for y in range(2024, 2032) for m in range(1, 13)}
    )

def _snapshot(nominal: float = 0.03, real: float = 0.01) -> MarketSnapshot:
    return MarketSnapshot(
        valuation_date=VAL,
        curves=CurveSet(
            {
                NOMINAL_KEY: DiscountCurve.flat(VAL, nominal, DC),
                REAL_KEY: DiscountCurve.flat(VAL, real, DC),
            }
        ),
        fixings={HICP: _level_series(100.0)},
    )


def _model(nominal: float = 0.03, real: float = 0.01, real_vol: float = 0.008) -> JarrowYildirim:
    return JarrowYildirim(
        _snapshot(nominal, real),
        JYParams(NOM_P, HullWhiteParams(REAL_P.kappa, real_vol), SI, CORR),
    )


def _swap(fixed: float = FIXED) -> YearOnYearInflationSwap:
    return YearOnYearInflationSwap(HICP, YoYLeg(SCHEDULE, fixed), Money(N, EUR))


def _pv(swap: YearOnYearInflationSwap, model: JarrowYildirim) -> float:
    out = price(swap, model)
    assert isinstance(out, PricingResult), out
    return out.pv.amount


def _t(d: date) -> float:
    return (d - VAL).days / 365.0


def _reference_leg(nominal: float, real: float, real_vol: float) -> float:
    """Eq 2.5.13's inflation leg, computed here from the curves and 2.5.11."""
    def pn(d: date) -> float:
        return math.exp(-nominal * _t(d))

    def pr(d: date) -> float:
        return math.exp(-real * _t(d))

    periods = SCHEDULE.periods()
    _, first_pay, psi1 = periods[0]
    total = psi1 * (pr(first_pay) - pn(first_pay))
    for start, pay, psi in periods[1:]:
        c = yoy_convexity(
            0.0, _t(start), _t(pay),
            JYParams(NOM_P, HullWhiteParams(REAL_P.kappa, real_vol), SI, CORR),
        )
        total += psi * (pn(start) * pr(pay) / pr(start) * math.exp(c) - pn(pay))
    return N * total


# ── oracle 1: eq 2.5.13 against an independent transcription ────────────────────────────────
def test_the_inflation_leg_matches_eq_2_5_13() -> None:
    from pricebook.engine.yoy import yoy_inflation_leg_value

    for nominal, real in ((0.03, 0.01), (0.05, 0.045), (0.02, 0.035)):
        model = _model(nominal, real)
        got = yoy_inflation_leg_value(_swap(), model)
        assert got == pytest.approx(_reference_leg(nominal, real, 0.008), abs=1e-7, rel=1e-12)


# ── oracle 2: THE ANCHOR — sigma_r = 0 gives the deterministic-real-rate limit ───────────────
def test_at_zero_real_vol_the_leg_IS_the_deterministic_limit() -> None:
    """`C = 0` exactly when `sigma_r = 0`, so every period collapses to
    `Pn(0,Ti-1)*Pr(0,Ti)/Pr(0,Ti-1) - Pn(0,Ti)` -- the no-convexity baseline the extraction doc
    names. Exact by construction: `sigma_r` is 2.5.11's overall factor."""
    from pricebook.engine.yoy import yoy_inflation_leg_value

    nominal, real = 0.03, 0.01
    def pn(d: date) -> float:
        return math.exp(-nominal * _t(d))

    def pr(d: date) -> float:
        return math.exp(-real * _t(d))

    periods = SCHEDULE.periods()
    _, first_pay, psi1 = periods[0]
    want = psi1 * (pr(first_pay) - pn(first_pay))
    for start, pay, psi in periods[1:]:
        want += psi * (pn(start) * pr(pay) / pr(start) - pn(pay))   # no e^C factor at all
    got = yoy_inflation_leg_value(_swap(), _model(nominal, real, real_vol=0.0))
    assert got == pytest.approx(N * want, abs=1e-7, rel=1e-12)


def test_the_convexity_MOVES_the_leg_so_the_anchor_is_not_vacuous() -> None:
    """Without this, oracle 2 could pass on an implementation that ignored `C` entirely."""
    from pricebook.engine.yoy import yoy_inflation_leg_value

    flat = yoy_inflation_leg_value(_swap(), _model(real_vol=0.0))
    stochastic = yoy_inflation_leg_value(_swap(), _model(real_vol=0.02))
    assert abs(stochastic - flat) > 1e-3 * abs(flat)


# ── oracle 3: the FIRST period IS tranche 2's ZCIIS leg ─────────────────────────────────────
def test_the_first_period_IS_the_T2_zero_coupon_inflation_leg() -> None:
    """The thesis prices the first cash flow by 1.2.13 because its previous fixing is known, so
    this reconciliation is the formula's own structure -- and it routes through tranche 2's
    independently-verified `inflation_leg_value`, which is different code from this pricer."""
    from pricebook.engine.yoy import yoy_inflation_leg_value

    model = _model()
    one_period = YearOnYearInflationSwap(
        HICP, YoYLeg(CouponSchedule(DATES[:2], DC), FIXED), Money(N, EUR)
    )
    _, first_pay, psi1 = CouponSchedule(DATES[:2], DC).periods()[0]
    zciis = ZeroCouponInflationSwap(HICP, 100.0, 0.0, Term(VAL, first_pay, DC), Money(N, EUR))
    assert yoy_inflation_leg_value(one_period, model) == pytest.approx(
        psi1 * inflation_leg_value(zciis, model.market), abs=1e-7, rel=1e-12
    )


# ── oracle 4: the net swap, and its par rate ────────────────────────────────────────────────
def test_the_net_swap_is_the_leg_minus_the_fixed_leg() -> None:
    from pricebook.engine.yoy import yoy_inflation_leg_value

    model = _model()
    nominal_curve = model.market.curves.discount(EUR)
    fixed = N * sum(FIXED * psi * nominal_curve.df(pay) for _, pay, psi in SCHEDULE.periods())
    assert _pv(_swap(), model) == pytest.approx(
        yoy_inflation_leg_value(_swap(), model) - fixed, abs=1e-7
    )


def test_a_swap_struck_at_its_PAR_rate_prices_to_zero() -> None:
    """Solved from the leg, so it checks that the two legs share one annuity and one set of
    discount factors -- a consistency guard, telescoping by nature, kept for that reason only."""
    from pricebook.engine.yoy import yoy_inflation_leg_value, yoy_par_rate

    model = _model()
    par = yoy_par_rate(_swap(), model)
    assert 0.0 < par < 0.10
    assert _pv(_swap(fixed=par), model) == pytest.approx(0.0, abs=1e-6)
    assert yoy_inflation_leg_value(_swap(fixed=par), model) > 0.0   # not vacuously zero


# ── oracle 5: the valuation-date partition and failures ─────────────────────────────────────
def _seasoned_model(valuation):
    """`_model()`'s snapshot re-anchored to `valuation` — the only difference is the date."""
    return JarrowYildirim(
        MarketSnapshot(
            valuation_date=valuation,
            curves=CurveSet(
                {
                    NOMINAL_KEY: DiscountCurve.flat(valuation, 0.03, DC),
                    REAL_KEY: DiscountCurve.flat(valuation, 0.01, DC),
                }
            ),
            fixings={HICP: _level_series(100.0)},
        ),
        JYParams(NOM_P, REAL_P, SI, CORR),
    )


def test_the_FIXED_LEG_alone_excludes_settled_periods_a_SECOND_killer() -> None:
    """**The second independent killer for F-4.4** (re-audit #8, F-8.3).

    `test_a_SEASONED_swap_EXCLUDES_its_settled_periods` was the only killer of **both** YoY
    comprehension guards — so deleting that one test reopened **two** previously-shipped holes at
    once, which is the single-killer hazard at its sharpest. §9 wants a second for a shipped hole;
    this covers `yoy_fixed_leg_value`'s filter alone and its twin below covers the par-rate
    annuity's, so the two sites no longer share a single point of failure.

    Independent of the original by construction, not by parameter: a **different straddling date**
    (two periods in rather than just past the second payment) and the identity asserted the other
    way round — the straddling leg must equal the leg of a swap whose schedule has been **truncated**
    to the live periods, rather than a hand-summed reference. A dropped filter makes the straddling
    side larger, since a settled payment discounts at a negative `t` to a factor above 1.
    """
    from pricebook.engine.yoy import yoy_fixed_leg_value

    inside = DATES[2] + timedelta(days=40)
    settled = [pay for _, pay, _ in SCHEDULE.periods() if pay <= inside]
    live = [pay for _, pay, _ in SCHEDULE.periods() if pay > inside]
    assert len(settled) >= 2 and len(live) >= 2, (settled, live)

    seasoned = _seasoned_model(inside)
    nominal = seasoned.market.curves.discount(EUR)
    assert nominal.df(settled[-1]) > 1.0, "the premise: a settled payment discounts above 1"

    truncated = YearOnYearInflationSwap(
        HICP, YoYLeg(CouponSchedule((DATES[2],) + tuple(live), DC), FIXED), Money(N, EUR)
    )
    assert yoy_fixed_leg_value(_swap(), seasoned) == pytest.approx(
        yoy_fixed_leg_value(truncated, seasoned), rel=1e-14, abs=0.0
    )


def test_the_PAR_RATE_annuity_alone_excludes_settled_periods_a_SECOND_killer() -> None:
    """**The second independent killer for F-4.5** — the par-rate annuity's own filter.

    The annuity is the par rate's denominator, so a settled period left in (its `df` above 1)
    *inflates* the denominator and **depresses** the par rate. Asserted as the same truncation
    identity as the fixed leg's twin above, which keeps the two tests independent of each other:
    neither reads the other's reference, and each exercises one of the two comprehensions.
    """
    from pricebook.engine.yoy import yoy_par_rate

    inside = DATES[2] + timedelta(days=40)
    live = [pay for _, pay, _ in SCHEDULE.periods() if pay > inside]
    assert len(live) >= 2

    seasoned = _seasoned_model(inside)
    truncated = YearOnYearInflationSwap(
        HICP, YoYLeg(CouponSchedule((DATES[2],) + tuple(live), DC), FIXED), Money(N, EUR)
    )
    straddling = yoy_par_rate(_swap(), seasoned)
    assert straddling == pytest.approx(
        yoy_par_rate(truncated, seasoned), rel=1e-14, abs=0.0
    )
    # and the premise that the guard is doing something: the par rate is not degenerate
    assert straddling > 0.0


def test_a_SEASONED_swap_EXCLUDES_its_settled_periods() -> None:
    """Re-audit #4, F-4.4/F-4.5 — the two comprehension guards were invisible.

    `test_a_matured_swap_is_PV_ZERO…` below values the swap *after its last payment*, so **every**
    period is settled and both comprehensions — the fixed leg's value and the par-rate annuity —
    are empty with or without their `is_historical` filter. Dropping either survived the whole
    suite. What discriminates is a valuation date **inside** the schedule: some periods settled,
    some live, so the filter has something to filter and a settled period left in would be
    discounted at a negative `t`, i.e. a factor **above 1** (T40's defect class).

    The matured test is kept — it asserts the whole-swap invariant-6 guard, a different line — and
    this one covers the two comprehensions it cannot reach.
    """
    from pricebook.engine.yoy import (
        yoy_fixed_leg_value,
        yoy_inflation_leg_value,
        yoy_par_rate,
    )

    inside = DATES[2] + timedelta(days=1)
    settled = [pay for _, pay, _ in SCHEDULE.periods() if pay <= inside]
    live = [pay for _, pay, _ in SCHEDULE.periods() if pay > inside]
    assert len(settled) >= 2 and len(live) >= 2, (settled, live)

    # the full snapshot (both curves and the fixings), re-anchored to a valuation date INSIDE the
    # schedule — the only change from `_model()` is the date, which is the whole point
    seasoned = JarrowYildirim(
        MarketSnapshot(
            valuation_date=inside,
            curves=CurveSet(
                {
                    NOMINAL_KEY: DiscountCurve.flat(inside, 0.03, DC),
                    REAL_KEY: DiscountCurve.flat(inside, 0.01, DC),
                }
            ),
            fixings={HICP: _level_series(100.0)},
        ),
        JYParams(NOM_P, REAL_P, SI, CORR),
    )
    nominal = seasoned.market.curves.discount(EUR)

    # the fixed leg must sum ONLY the live periods
    want = N * sum(
        FIXED * psi * nominal.df(pay)
        for _, pay, psi in SCHEDULE.periods() if pay > inside)
    assert yoy_fixed_leg_value(_swap(), seasoned) == pytest.approx(want, rel=1e-14)

    # and the settled periods are material: including them would be a double-digit overstatement,
    # with their discount factors above 1 (a negative `t`)
    whole = N * sum(
        FIXED * psi * nominal.df(pay) for _, pay, psi in SCHEDULE.periods())
    assert whole / want - 1.0 > 0.5, (whole, want)
    assert max(nominal.df(pay) for pay in settled) > 1.0, "a settled flow discounts at t < 0"

    # the par-rate annuity is the same comprehension and must agree
    par = yoy_par_rate(_swap(), seasoned)
    assert par > 0.0
    assert yoy_fixed_leg_value(_swap(fixed=par), seasoned) == pytest.approx(
        yoy_inflation_leg_value(_swap(), seasoned), rel=1e-12)



def test_a_matured_swap_is_PV_ZERO_and_a_missing_curve_is_a_failure() -> None:
    after = DATES[-1] + timedelta(days=1)
    matured = JarrowYildirim(
        MarketSnapshot(
            valuation_date=after,
            curves=CurveSet({NOMINAL_KEY: DiscountCurve.flat(after, 0.03, DC)}),
        ),
        JYParams(NOM_P, REAL_P, SI, CORR),
    )
    out = price(_swap(), matured)
    assert isinstance(out, PricingResult) and out.pv.amount == pytest.approx(0.0, abs=1e-12)

    no_real = JarrowYildirim(
        MarketSnapshot(
            valuation_date=VAL,
            curves=CurveSet({NOMINAL_KEY: DiscountCurve.flat(VAL, 0.03, DC)}),
        ),
        JYParams(NOM_P, REAL_P, SI, CORR),
    )
    assert isinstance(price(_swap(), no_real), PricingFailure)


def test_the_yoy_swap_needs_NO_index_fixing_at_inception() -> None:
    """Eq 2.5.13 contains no index level -- the first term is `Pr - Pn` and the rest are forward
    ratios. So a YoY swap at inception prices off curves alone, which is worth asserting because
    requiring a fixing would be a plausible-looking error."""
    no_fixing = JarrowYildirim(
        MarketSnapshot(
            valuation_date=VAL,
            curves=CurveSet(
                {NOMINAL_KEY: DiscountCurve.flat(VAL, 0.03, DC),
                 REAL_KEY: DiscountCurve.flat(VAL, 0.01, DC)}
            ),
        ),
        JYParams(NOM_P, REAL_P, SI, CORR),
    )
    assert isinstance(price(_swap(), no_fixing), PricingResult)


def test_the_swap_round_trips_and_refuses_an_unknown_version() -> None:
    swap = _swap()
    assert YearOnYearInflationSwap.from_dict(swap.to_dict()) == swap
    bad = swap.to_dict()
    bad["schema_version"] = 99
    with pytest.raises(ValueError, match="reads up to"):
        YearOnYearInflationSwap.from_dict(bad)


# ============================================================================================
# RE-AUDIT #6, F-6.2 -- the `tau=1` degeneracy, in the oldest corner of the tree.
#
# Every fixture above is `VAL + 365*k` on ACT/365F, so **every psi is exactly 1.0**. The
# transcription at the top of this file *does* write `psi1` and the loop `psi` -- and multiplies
# by 1.0 on both sides, so it cannot see either. Measured by the re-audit:
#
#   | mutation                                      | killers |
#   | `yoy_inflation_leg_value`, the first `psi`    | 1, and in ANOTHER PRODUCT'S file |
#   | `yoy_inflation_leg_value`, the loop `psi`     | 1, the same test                 |
#   | `yoy_fixed_leg_value`, `psi`                  | **0 -- a surviving mutant**      |
#
# The single killer of the two inflation-leg sites is T13's cross-product oracle in
# `tests/L3/test_market_model_ii.py` -- exactly what CLAUDE.md §4 credits a cross-product oracle
# with, doing all the work here. The fixed leg had no cover at all; dropping its `psi` overstates
# the leg by +100.5% semi-annual, +301% quarterly, +1117% monthly.
#
# ONE non-unit-psi fixture closes all three sites. That is the premise §4 already demands: the
# fixture must make the dropped-`psi` branch produce a different number.
# ============================================================================================

#: Semi-annual, so `psi ~ 0.4986` -- and deliberately NOT uniform: 182/183-day periods alternate,
#: so a mutation reading the wrong period's accrual is caught too (§4's "a varying fixture can
#: still be degenerate if it is invariant under the transformation the code performs").
SEMI_DATES = (
    VAL,
    VAL + timedelta(days=182),
    VAL + timedelta(days=365),
    VAL + timedelta(days=547),
    VAL + timedelta(days=730),
    VAL + timedelta(days=913),
)
SEMI_SCHEDULE = CouponSchedule(SEMI_DATES, DC)


def _semi_swap(fixed: float = FIXED) -> YearOnYearInflationSwap:
    return YearOnYearInflationSwap(HICP, YoYLeg(SEMI_SCHEDULE, fixed), Money(N, EUR))


def test_the_SEMI_ANNUAL_fixtures_accruals_are_NON_DEGENERATE() -> None:
    """The premise, asserted rather than believed -- which is the whole lesson of F-6.2 and of the
    third bite of the tenth shape: a premise that is only *believed* written is not written.

    Two things must hold. The accruals must differ from `1.0` (or a dropped `psi` is invisible),
    and they must differ from **each other** (or a mutation reading a neighbouring period's accrual
    survives)."""
    accruals = [psi for _, _, psi in SEMI_SCHEDULE.periods()]
    assert all(abs(psi - 1.0) > 0.4 for psi in accruals), accruals
    assert len(set(accruals)) > 1, f"the accruals must not be uniform either: {accruals}"


def test_the_FIXED_leg_is_ACCRUAL_WEIGHTED_on_a_NON_UNIT_schedule() -> None:
    """**The site that had ZERO killers.** `N * sum(psi_i * C_fix * Pn(0,T_i))` -- eq 1.2.18
    discounted, transcribed here from the formula against curves this test owns."""
    from pricebook.engine.yoy import yoy_fixed_leg_value

    nominal_rate = 0.03
    model = _model(nominal_rate)
    expected = N * sum(
        FIXED * psi * math.exp(-nominal_rate * (pay - VAL).days / 365.0)
        for _, pay, psi in SEMI_SCHEDULE.periods()
    )
    assert yoy_fixed_leg_value(_semi_swap(), model) == pytest.approx(expected, rel=1e-12)


def test_the_FIXED_leg_WITHOUT_its_accrual_would_differ_MEASURABLY() -> None:
    """The companion that gives the test above its teeth, and the measurement that makes F-6.2 a
    hole rather than a tidiness note: on this schedule the un-weighted form is **~100% high**."""
    from pricebook.engine.yoy import yoy_fixed_leg_value

    nominal_rate = 0.03
    df = [math.exp(-nominal_rate * (pay - VAL).days / 365.0) for _, pay, _ in SEMI_SCHEDULE.periods()]
    weighted = N * sum(FIXED * psi * d for (_, _, psi), d in zip(SEMI_SCHEDULE.periods(), df))
    unweighted = N * sum(FIXED * d for d in df)
    assert unweighted / weighted - 1.0 > 0.9, (weighted, unweighted)
    assert yoy_fixed_leg_value(_semi_swap(), _model(nominal_rate)) != pytest.approx(
        unweighted, rel=1e-6
    )


def test_the_INFLATION_leg_is_ACCRUAL_WEIGHTED_at_BOTH_psi_sites() -> None:
    """The two sites whose only killer lived in another product's test file: the first period's
    `psi_1 * [Pr(0,T1) - Pn(0,T1)]` and the loop's `psi_i * Pn(0,T_i) * (m_i - 1)`.

    Transcribed here from eq 2.5.13 against this test's own curves, on the non-unit schedule, so
    each `psi` multiplies something that is no longer `1.0`."""
    from pricebook.engine.yoy import yoy_inflation_leg_value

    nominal_rate, real_rate, real_vol = 0.03, 0.01, 0.008
    model = _model(nominal_rate, real_rate, real_vol)

    def pn(d: date) -> float:
        return math.exp(-nominal_rate * (d - VAL).days / 365.0)

    def pr(d: date) -> float:
        return math.exp(-real_rate * (d - VAL).days / 365.0)

    periods = SEMI_SCHEDULE.periods()
    _, first_pay, psi1 = periods[0]
    expected = psi1 * (pr(first_pay) - pn(first_pay))
    for start, pay, psi in periods[1:]:
        c = yoy_convexity(
            0.0,
            (start - VAL).days / 365.0,
            (pay - VAL).days / 365.0,
            JYParams(NOM_P, HullWhiteParams(REAL_P.kappa, real_vol), SI, CORR),
        )
        expected += psi * (pn(start) * pr(pay) / pr(start) * math.exp(c) - pn(pay))
    assert yoy_inflation_leg_value(_semi_swap(), model) == pytest.approx(N * expected, rel=1e-12)


def test_EACH_inflation_leg_psi_site_is_SEPARATELY_pinned() -> None:
    """Per-site, for the reason MM-I taught this re-audit: a companion that drops **both** `psi`
    sites at once leaves a one-site drop landing on a third value, which slips through. So each is
    asserted against the leg with only *that* site un-weighted."""
    from pricebook.engine.yoy import yoy_inflation_leg_value

    nominal_rate, real_rate, real_vol = 0.03, 0.01, 0.008
    model = _model(nominal_rate, real_rate, real_vol)
    actual = yoy_inflation_leg_value(_semi_swap(), model)

    def pn(d: date) -> float:
        return math.exp(-nominal_rate * (d - VAL).days / 365.0)

    def pr(d: date) -> float:
        return math.exp(-real_rate * (d - VAL).days / 365.0)

    periods = SEMI_SCHEDULE.periods()
    _, first_pay, psi1 = periods[0]
    first_term = psi1 * (pr(first_pay) - pn(first_pay))
    later = 0.0
    for start, pay, psi in periods[1:]:
        c = yoy_convexity(
            0.0,
            (start - VAL).days / 365.0,
            (pay - VAL).days / 365.0,
            JYParams(NOM_P, HullWhiteParams(REAL_P.kappa, real_vol), SI, CORR),
        )
        later += psi * (pn(start) * pr(pay) / pr(start) * math.exp(c) - pn(pay))

    # `psi_1` dropped alone, and the loop's `psi` dropped alone — each a DIFFERENT number from
    # both the correct leg and from each other, which is what per-site pinning means.
    no_first = N * (first_term / psi1 + later)
    no_later = N * (
        first_term
        + sum(
            (pn(start) * pr(pay) / pr(start) * math.exp(
                yoy_convexity(
                    0.0,
                    (start - VAL).days / 365.0,
                    (pay - VAL).days / 365.0,
                    JYParams(NOM_P, HullWhiteParams(REAL_P.kappa, real_vol), SI, CORR),
                )
            ) - pn(pay))
            for start, pay, _ in periods[1:]
        )
    )
    assert actual != pytest.approx(no_first, rel=1e-6), "psi_1 alone must be visible"
    assert actual != pytest.approx(no_later, rel=1e-6), "the loop psi alone must be visible"
    assert no_first != pytest.approx(no_later, rel=1e-6), "and the two sites must differ"


class TestTheParRateAnnuityCarriesItsACCRUALS:
    """F-14.5 (re-audit #14) — the FOURTH `ψ` site, and F-1.2's original cause still live at it.

    Re-audits #1, #4 and #13 each swept F-1.2's linker-accrual `ψ` and each recorded **three** sites.
    There are **four**: the annuity inside `yoy_par_rate`. Dropping `ψ` there survived the whole suite,
    and the reason was the one F-1.2 is named for — every fixture reaching the par rate has

        accruals (psi) = [1.0, 1.0, 1.0, 1.0, 1.0]

    because `DATES` steps by exactly 365 days under ACT/365F, so `ψ` and `1.0` are the same number.
    **τ = 1 exactly**, sixteen tranches after the shape was first named.

    And the oracles around it could not have helped, by their own design: the par-reprice is
    *explicitly* telescoping (its docstring says so — it composes the same leg and annuity the pricer
    composes), the straddling-vs-truncated check compares **two par rates computed the same way**, and
    the only absolute assertion is the band `0.0 < par < 0.10`, inside which a few-percent annuity error
    sits comfortably. At τ = 1 the error is not a few percent but exactly zero.

    So this class supplies the two halves the site never had: a **semi-annual** schedule where `ψ ≉ 1`
    *and varies period to period* (a uniform non-unit `ψ` would still be degenerate under the T17
    constant-across-a-slice shape), and an **absolute, non-telescoping** annuity reference transcribed
    as `Σ ψ_i · P_n(pay_i)` from the curve directly rather than read back through the leg.
    """

    #: Semi-annual, deliberately alternating 182/183 days so the accruals **differ from each other**
    #: as well as from 1 — the fixture must separate "psi is present" from "psi is 1".
    SEMI_DATES = (
        VAL,
        VAL + timedelta(days=182),
        VAL + timedelta(days=365),
        VAL + timedelta(days=547),
        VAL + timedelta(days=730),
    )

    def _semi_swap(self, fixed: float = FIXED) -> YearOnYearInflationSwap:
        return YearOnYearInflationSwap(
            HICP, YoYLeg(CouponSchedule(self.SEMI_DATES, DC), fixed), Money(N, EUR)
        )

    def test_the_fixture_is_NON_DEGENERATE_the_accruals_differ_from_ONE_and_from_EACH_OTHER(self) -> None:
        """The premise, asserted rather than assumed — and asserted in **both** respects.

        `ψ ≠ 1` is what makes the dropped factor visible at all; `ψ_i ≠ ψ_j` is what stops a mutation
        replacing the accruals with a *constant* from surviving (the T17 "a varying fixture can still be
        degenerate if it is uniform across the slice a mutation reads" shape).
        """
        accruals = [psi for _, _, psi in CouponSchedule(self.SEMI_DATES, DC).periods()]
        assert all(abs(psi - 1.0) > 0.4 for psi in accruals), accruals
        assert len(set(accruals)) > 1, accruals
        # and the annual fixture the rest of this file uses really is the degenerate one
        assert all(psi == 1.0 for _, _, psi in SCHEDULE.periods())

    def test_the_PAR_RATE_annuity_matches_an_INDEPENDENTLY_TRANSCRIBED_sum(self) -> None:
        """The absolute, non-telescoping anchor: `annuity = Σ ψ_i · P_n(pay_i)`, each factor read from
        the curve here rather than back through the leg.

        `par = leg / annuity`, so pinning the leg (already oracled elsewhere) and the par rate pins the
        annuity absolutely — which a par-reprice cannot, since it divides by the same annuity it
        multiplies back. Dropping `ψ` changes this reference and nothing else, so the assertion fails
        by construction rather than by tolerance.
        """
        from pricebook.engine.yoy import yoy_inflation_leg_value, yoy_par_rate

        model = _model()
        swap = self._semi_swap()
        market = model.market
        nominal = market.curves.discount(swap.notional.currency)

        reference = math.fsum(
            psi * nominal.df(pay)
            for _, pay, psi in swap.leg.schedule.periods()
            if not is_historical(pay, market.valuation_date)
        )
        assert reference > 0.0

        par = yoy_par_rate(swap, model)
        leg = yoy_inflation_leg_value(swap, model)
        assert par * swap.notional.amount * reference == pytest.approx(leg, rel=1e-12, abs=0.0)

        # the discriminating half: the UNWEIGHTED annuity is a materially different number, so a
        # dropped `psi` cannot pass by coincidence the way it does on the annual schedule
        unweighted = math.fsum(
            nominal.df(pay)
            for _, pay, psi in swap.leg.schedule.periods()
            if not is_historical(pay, market.valuation_date)
        )
        assert unweighted / reference > 1.9, (unweighted, reference)

    def test_the_UNWEIGHTED_annuity_gives_a_MATERIALLY_DIFFERENT_par_rate(self) -> None:
        """The second independent killer for the fourth `ψ` site, by a different mechanism.

        The transcription test above pins the annuity's *value*; this pins what the **mutant** would
        produce, which is §4's pattern from T15 (assert that the wrong variant really is wrong, so the
        companion is proven necessary rather than assumed). Dropping `ψ` replaces the annuity with the
        unweighted sum of discount factors, and on a semi-annual schedule that is roughly **double** —
        so the par rate it yields is roughly **half**.

        Two killers matter here because a single one is a single point of failure (§9): this site went
        unswept through three re-audits, and an oracle guarding a hole that was invisible that long
        should not rest on one assertion.
        """
        from pricebook.engine.yoy import yoy_inflation_leg_value, yoy_par_rate

        model = _model()
        swap = self._semi_swap()
        market = model.market
        nominal = market.curves.discount(swap.notional.currency)
        live = [
            (pay, psi)
            for _, pay, psi in swap.leg.schedule.periods()
            if not is_historical(pay, market.valuation_date)
        ]

        leg = yoy_inflation_leg_value(swap, model)
        weighted = math.fsum(psi * nominal.df(pay) for pay, psi in live)
        unweighted = math.fsum(nominal.df(pay) for pay, _ in live)

        par = yoy_par_rate(swap, model)
        mutant_par = leg / (swap.notional.amount * unweighted)

        assert par == pytest.approx(leg / (swap.notional.amount * weighted), rel=1e-12, abs=0.0)
        assert mutant_par < 0.55 * par, (mutant_par, par)
        # and both sit inside the only band the file had before, which is why that band could not see it
        assert 0.0 < par < 0.10 and 0.0 < mutant_par < 0.10
