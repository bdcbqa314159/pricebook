"""T91 — R2.3: greeks of a Monte-Carlo estimate. The FD framework over an MC-priced engine.

R2.1/R2.2 built the framework and the analytic set on engines returning an **exact** price. Here the
price is itself an estimate, so the greek is `value ± SE` — and the whole tranche turns on *which* SE,
because there are two candidates that differ by a factor of **78** on this fixture.

**What the aggregate interface can and cannot give.** `PricingResult` carries a price and its standard
error, not the paths behind them. Differencing two such results gives the greek's **mean exactly** —
the difference of means is the mean of differences, and that is an identity, not an approximation. But
its **band** cannot be recovered: under common random numbers the two legs are almost perfectly
correlated, so the true `SE(up − down)` is far below `SE(up) + SE(down)`, and the sum is the only
bound an aggregate-only interface can justify. Measured here: the conservative bound is **77.9×** the
true paired standard error, which would report a delta of 0.59 as `± 0.37`.

So this tranche builds both, and says which is which: the generic framework reports the exact mean
with the **conservative** band, labelled as an upper bound; and the paired, path-aware greek reports
the real one. That the two disagree by 78× is asserted, not described — it is the T17 point
(a band must come from the paths the number came from) made measurable.

**CRN turned out to be automatic, and that is asserted directly rather than inferred.** The stream
comes from `UniformSource(seed=config.seed)` and nothing else, so the draws cannot depend on the
bumped inputs. A variance-ratio test would pass even on a partly-broken pairing, so the requirement
oracle is that the two legs' draws are **bit-identical**, with the independent-seed blow-up (55×) as
the companion proving the control is load-bearing rather than decorative.
"""

from __future__ import annotations

import math
from dataclasses import replace
from datetime import date, timedelta

import pytest
from scipy.stats import norm

from pricebook.engine import price
from pricebook.foundation.day_count import DayCountConvention
from pricebook.foundation.mc_estimator import MonteCarloEstimate, estimate
from pricebook.foundation.money import Currency, Money
from pricebook.foundation.results import PricingFailure
from pricebook.foundation.rng import UniformSource
from pricebook.market import CurveKey, CurveRole, CurveSet, DiscountCurve, MarketSnapshot
from pricebook.market.equity import EquityAsset, EquityUnderlying, dividend_forward
from pricebook.models.black_mc import MonteCarloConfig, black_mc_payoffs, black_mc_price
from pricebook.models.equity_black import EquityBlackModel
from pricebook.models.equity_black_mc import EquityBlackMonteCarloModel
from pricebook.products.equity_option import EquityOptionKind, EuropeanEquityOption
from pricebook.risk.analytic_greeks import equity_option_delta
from pricebook.risk.bumps import equity_spot_bump
from pricebook.risk.finite_difference import finite_difference_greek
from pricebook.risk.mc_greeks import paired_mc_spot_greek

VAL = date(2026, 1, 15)
DC = DayCountConvention.ACT_365_FIXED
USD = Currency("USD")
ACME = EquityAsset("ACME")
SPOT, STRIKE, VOL, RATE, REPO = 100.0, 100.0, 0.25, 0.03, 0.01
EXPIRY = VAL + timedelta(days=730)
YEARS = 2.0
PATHS, SEED = 20_000, 7
#: In the measured sound regime for the spot bump (T88: `h` ≈ 5e-3 to 1 for the *analytic* function).
#: A Monte-Carlo difference wants the LARGE end of that: the truncation error is deterministic and
#: tiny there, while shrinking `h` inflates the statistical error as `1/h`. Measured below.
BUMP = 0.5
_SPOT_BUMP = equity_spot_bump(ACME)


def _market() -> MarketSnapshot:
    return MarketSnapshot(
        valuation_date=VAL,
        curves=CurveSet({CurveKey(CurveRole.DISCOUNT, USD): DiscountCurve.flat(VAL, RATE, DC)}),
        equities={ACME: EquityUnderlying(spot=SPOT, repo_rate=REPO)},
    )


def _mc_model(paths: int = PATHS, seed: int = SEED) -> EquityBlackMonteCarloModel:
    return EquityBlackMonteCarloModel(
        market=_market(), volatility=VOL, config=MonteCarloConfig(paths=paths, seed=seed)
    )


def _exact_model() -> EquityBlackModel:
    return EquityBlackModel(market=_market(), volatility=VOL)


def _option(notional: float = 1.0) -> EuropeanEquityOption:
    return EuropeanEquityOption(
        asset=ACME, strike=STRIKE, expiry=EXPIRY,
        notional=Money(notional, USD), kind=EquityOptionKind.CALL,
    )


# ============================================================================================
# 0. The MC engine itself — an estimate projected into a PricingResult (§3.7).
# ============================================================================================


def test_the_MC_engine_PRICE_agrees_with_the_closed_form_within_its_own_band():
    """The engine is sound before any greek is taken off it — the band read, not invented."""
    mc = price(_option(), _mc_model())
    exact = price(_option(), _exact_model())
    assert not isinstance(mc, PricingFailure) and not isinstance(exact, PricingFailure)
    assert mc.standard_error is not None and mc.standard_error > 0.0
    assert abs(mc.pv.amount - exact.pv.amount) < 4.0 * mc.standard_error


def test_the_MC_engine_carries_a_STANDARD_ERROR_and_the_exact_one_does_not():
    """§3.7: the SE is part of an estimate's identity, and `None` for an exact pricer."""
    assert price(_option(), _mc_model()).standard_error is not None
    assert price(_option(), _exact_model()).standard_error is None


def test_the_MC_engine_is_DETERMINISTIC_so_the_greek_below_is_reproducible():
    """§3.1: identical inputs, identical output — which is also what makes CRN possible at all."""
    first, second = price(_option(), _mc_model()), price(_option(), _mc_model())
    assert first.pv.amount == second.pv.amount
    assert first.standard_error == second.standard_error


def test_the_engine_SCALES_the_estimate_and_its_band_by_the_notional():
    one, many = price(_option(), _mc_model()), price(_option(notional=250.0), _mc_model())
    assert many.pv.amount == pytest.approx(250.0 * one.pv.amount, rel=1e-13, abs=0.0)
    assert many.standard_error == pytest.approx(250.0 * one.standard_error, rel=1e-13, abs=0.0)


def test_the_RELATIVE_band_is_notional_invariant_which_a_scaled_SE_forces():
    """A second killer for the band's scaling, from the ratio rather than the absolute size.

    Scaling an estimate scales its band, so `SE/PV` must be **identical** across notionals. An engine
    that projected the mean but forgot the error would leave the relative band shrinking with size —
    reporting a huge position as more precisely known than a small one, which is the wrong direction
    for a risk number to be wrong in.
    """
    one, many = price(_option(), _mc_model()), price(_option(notional=250.0), _mc_model())
    assert one.standard_error is not None and many.standard_error is not None
    assert many.standard_error / many.pv.amount == pytest.approx(
        one.standard_error / one.pv.amount, rel=1e-12, abs=0.0
    )
    # and the premise: the two notionals really do differ, so invariance is not triviality
    assert many.pv.amount == pytest.approx(250.0 * one.pv.amount, rel=1e-13, abs=0.0)


def test_an_EXPIRED_option_reports_NO_BAND_because_nothing_was_simulated():
    """A second killer for invariant 6 in the MC engine, on a different observable than the amount.

    The settled branch returns before any simulation, so its `PricingResult` carries **no** standard
    error at all — `None`, not a small number. Were the guard bypassed, the engine would simulate an
    expired option and come back with a band, which this sees even though the PV might round to
    something near zero on its own.
    """
    settled = EuropeanEquityOption(
        asset=ACME, strike=0.5 * SPOT, expiry=VAL,
        notional=Money(1.0, USD), kind=EquityOptionKind.CALL,
    )
    priced = price(settled, _mc_model())
    assert not isinstance(priced, PricingFailure), priced
    assert priced.standard_error is None, priced
    # the premise: a LIVE option on the same strike does carry a band, so `None` is not the default
    live = price(
        EuropeanEquityOption(
            asset=ACME, strike=0.5 * SPOT, expiry=EXPIRY,
            notional=Money(1.0, USD), kind=EquityOptionKind.CALL,
        ),
        _mc_model(),
    )
    assert live.standard_error is not None and live.standard_error > 0.0


def test_the_framework_refuses_an_MC_model_on_the_VOL_bump_too_not_just_the_spot_one():
    """A second killer for the framework's refusal, through a different bump.

    The guard is about the *prices* carrying standard errors, not about which factor moved — so it
    must fire on any bump, and a refusal wired into the spot path alone would pass the other test.
    """
    from pricebook.risk.bumps import volatility_bump

    outcome = finite_difference_greek(_option(), _mc_model(), volatility_bump, 0.01)
    assert isinstance(outcome, PricingFailure)
    assert "prices by simulation" in outcome.reason, outcome.reason


def test_the_paired_greek_refuses_a_SECOND_non_MC_model_type():
    """A second killer for that refusal, through a different model class.

    `HestonModel` is also registered for this product and also prices without a sampling band, so a
    guard keyed on `EquityBlackModel` specifically rather than on "is it the MC model" would pass the
    other test and fail here.
    """
    from pricebook.models.heston import HestonModel, HestonParams

    heston = HestonModel(
        market=_market(),
        params=HestonParams(v0=0.0625, kappa=2.0, theta=0.0625, sigma_v=0.2, rho=-0.5),
    )
    outcome = paired_mc_spot_greek(_option(), heston, BUMP)
    assert isinstance(outcome, PricingFailure)
    assert "Monte-Carlo" in outcome.reason, outcome.reason
    assert "HestonModel" in outcome.reason, outcome.reason


# ============================================================================================
# 1. CRN — asserted DIRECTLY, because a variance ratio cannot see a partly-broken pairing.
# ============================================================================================


def test_the_DRAWS_are_BIT_IDENTICAL_across_the_two_bump_legs():
    """**The requirement oracle for CRN**, and it is an equality rather than a statistic.

    The stream comes from `UniformSource(seed=config.seed)` and nothing else, so it cannot depend on
    the bumped inputs — but "cannot" is the thing to assert, not to trust. A variance-ratio test
    would pass even if an engine seeded from something that *moved* with the bump: the pairing would
    still reduce variance somewhat, so the ratio looks fine while the band silently inflates.
    """
    model = _mc_model()
    up, down = _SPOT_BUMP(model, BUMP), _SPOT_BUMP(model, -BUMP)
    draws_up = UniformSource(seed=up.config.seed).uniforms(64)
    draws_down = UniformSource(seed=down.config.seed).uniforms(64)
    assert draws_up == draws_down
    assert up.config.seed == down.config.seed == SEED
    # and the bump really did change the market, so this is not two identical models
    assert up.market.equities[ACME].spot != down.market.equities[ACME].spot


def test_the_two_legs_PAYOFF_SEQUENCES_differ_while_their_DRAWS_do_not():
    """The other half of the premise: shared draws, different payoffs — which is what CRN *is*."""
    model = _mc_model()
    up = black_mc_payoffs(_forward(BUMP), STRIKE, VOL * VOL * YEARS, EquityOptionKind.CALL,
                          model.config)
    down = black_mc_payoffs(_forward(-BUMP), STRIKE, VOL * VOL * YEARS, EquityOptionKind.CALL,
                            model.config)
    assert len(up) == len(down) == PATHS
    assert up != down
    # paired, not merely equal-length: every path moves in the same direction as the bump
    assert all(u >= d for u, d in zip(up, down))
    assert sum(1 for u, d in zip(up, down) if u > d) > PATHS // 3


def _forward(shift: float) -> float:
    """The forward at a shifted spot, through the owning function (not a restatement)."""
    market = _market()
    discount = market.curves.discount(USD)
    bumped = EquityUnderlying(spot=SPOT + shift, repo_rate=REPO)
    return dividend_forward(bumped, EXPIRY, discount)


# ============================================================================================
# 2. The paired, path-aware greek — the band that actually describes this greek.
# ============================================================================================


def _reference_analytic_delta() -> float:
    forward = SPOT * math.exp((RATE - REPO) * YEARS)
    root = VOL * math.sqrt(YEARS)
    d_plus = (math.log(forward / STRIKE) + 0.5 * root * root) / root
    return math.exp(-REPO * YEARS) * float(norm.cdf(d_plus))


def test_the_PAIRED_MC_delta_converges_to_the_ANALYTIC_delta_inside_its_own_band():
    """The convergence anchor: the analytic greek (R2.2) is the exact target.

    The band is the **paired** standard error — computed from the per-path differences the greek
    actually consumed, not from a re-simulation, which would be the SE of different paths (T17).
    """
    greek = paired_mc_spot_greek(_option(), _mc_model(), BUMP)
    assert isinstance(greek, MonteCarloEstimate), greek
    target = _reference_analytic_delta()
    assert greek.standard_error > 0.0
    assert abs(greek.mean - target) < 4.0 * greek.standard_error, (greek, target)
    assert greek.n_samples == PATHS


def test_the_PAIRED_SE_DISAGREES_with_the_naive_combined_SE_by_a_measured_FACTOR():
    """**The T17 distinction, demonstrated rather than asserted.**

    Combining the two legs' reported SEs is the only bound an aggregate-only interface can justify,
    and under CRN it is wildly conservative: measured at **77.9×** the paired SE here. A greek
    reported with it would read `0.59 ± 0.37` — a 63% band on a number known to 0.8%.
    """
    model = _mc_model()
    paired = paired_mc_spot_greek(_option(), model, BUMP)
    assert isinstance(paired, MonteCarloEstimate), paired

    up, down = price(_option(), _SPOT_BUMP(model, BUMP)), price(_option(), _SPOT_BUMP(model, -BUMP))
    naive = (up.standard_error + down.standard_error) / (2.0 * BUMP)
    assert naive > 50.0 * paired.standard_error, (naive, paired.standard_error)
    assert naive / paired.standard_error == pytest.approx(78.0, rel=0.15)


def test_the_MEAN_is_recoverable_from_the_AGGREGATES_because_that_is_an_IDENTITY():
    """Only the band is lost to the aggregate interface — the mean is exact either way.

    The difference of the means **is** the mean of the differences, so the paired greek's number is
    not a refinement of what two `PricingResult`s give: it is the same number. Asserting that is what
    makes "only the band is the problem" a fact rather than a framing, and it is why the generic
    framework's refusal below is about the band and not about correctness of the value.
    """
    model = _mc_model()
    paired = paired_mc_spot_greek(_option(), model, BUMP)
    assert isinstance(paired, MonteCarloEstimate), paired
    up = price(_option(), _SPOT_BUMP(model, BUMP))
    down = price(_option(), _SPOT_BUMP(model, -BUMP))
    from_aggregates = (up.pv.amount - down.pv.amount) / (2.0 * BUMP)
    assert from_aggregates == pytest.approx(paired.mean, rel=1e-12, abs=0.0)


def test_the_GENERIC_framework_REFUSES_an_MC_model_rather_than_under_banding_it():
    """§3.7 enforced rather than documented: it cannot supply a band, so it does not supply a number.

    The alternative designs were both worse. Returning the bare mean gives a noisy number with no
    error bar, which §3.7 forbids for an estimate. Returning the conservative `SE(up) + SE(down)`
    band would be 78× too wide **and** could not even be packaged as a `MonteCarloEstimate`, because
    `PricingResult` does not carry the sample count either.
    """
    outcome = finite_difference_greek(_option(), _mc_model(), _SPOT_BUMP, BUMP)
    assert isinstance(outcome, PricingFailure)
    assert "prices by simulation" in outcome.reason, outcome.reason
    assert "mc_greeks" in outcome.reason, outcome.reason

    # and it still works on the EXACT model, so the refusal is targeted and not a regression
    exact = finite_difference_greek(_option(), _exact_model(), _SPOT_BUMP, BUMP)
    assert isinstance(exact, float)
    # 1.34e-05 relative at this bump and maturity — the O(h²) truncation measured, not a guessed
    # tolerance. `BUMP` is chosen large for the MC fixture's sake, where it costs nothing (the CRN
    # band is flat in h); on the exact engine that same h is near the loose end of T88's regime.
    assert exact == pytest.approx(_reference_analytic_delta(), rel=5e-5, abs=0.0)


def test_CRN_is_LOAD_BEARING_independent_seeds_blow_the_band_up():
    """The companion that proves the control does work (T15's "assert the wrong variant fails").

    Breaking only the seed sharing leaves the greek **unbiased** — the mean still converges — while
    the band inflates by ~55×. So this failure is invisible to any oracle that checks the mean, which
    is exactly why the direct draws-identical assertion above is the primary.
    """
    paired = paired_mc_spot_greek(_option(), _mc_model(), BUMP)
    broken = paired_mc_spot_greek(_option(), _mc_model(), BUMP, down_seed=SEED + 92)
    assert isinstance(paired, MonteCarloEstimate) and isinstance(broken, MonteCarloEstimate)
    assert broken.standard_error > 20.0 * paired.standard_error
    # unbiased all the same: the mean is still within its (much wider) band of the analytic target
    assert abs(broken.mean - _reference_analytic_delta()) < 4.0 * broken.standard_error


# ============================================================================================
# 3. The CLT rate — a greek converging at the wrong rate is invisible to a single path count.
# ============================================================================================


def test_the_SE_shrinks_at_the_ROOT_N_rate_so_the_estimator_is_the_one_PAGES_describes():
    """Quadruple the paths, the SE halves — asserted as a **rate** over a range, not at one `N`.

    `PAGES-2018`'s asymptotic normality is what licenses reading the band as a confidence interval at
    all; the rate is the observable consequence, and the T25 rate-detector applied on the statistical
    axis rather than a discretisation one.
    """
    errors = []
    for paths in (5_000, 20_000, 80_000):
        greek = paired_mc_spot_greek(_option(), _mc_model(paths=paths), BUMP)
        assert isinstance(greek, MonteCarloEstimate), greek
        errors.append(greek.standard_error)
    for coarse, fine in zip(errors, errors[1:]):
        assert coarse / fine == pytest.approx(2.0, rel=0.1), errors


def test_the_CRN_band_is_FLAT_in_the_bump_size_while_the_INDEPENDENT_one_grows_as_ONE_OVER_H():
    """**The measurement that corrected a prediction, and it is the real reason CRN matters.**

    I expected the statistical error to grow as `1/h` — the paired difference shrinking while path
    noise does not. It does not, and the measurement says why: with shared draws the per-path
    difference converges to the **pathwise derivative** as `h → 0`, which for this Lipschitz payoff is
    a bounded quantity with finite variance. That is JÄCKEL §11.5's result, observed rather than
    cited:

    | `h` | CRN SE | independent SE | ratio |
    |---|---|---|---|
    | 2.0 | 4.662e-03 | 6.463e-02 | 13.9 |
    | 0.5 | 4.690e-03 | 2.582e-01 | 55.1 |
    | 0.05 | 4.698e-03 | 2.582e+00 | 549.6 |
    | 0.002 | 4.699e-03 | 6.455e+01 | 13737.7 |

    So the `1/h` blow-up is what happens **without** CRN, and it is exact: a thousandfold smaller `h`
    gives a thousandfold larger band. With CRN the band moves by 0.8% across that same thousandfold
    range. CRN is therefore not "variance reduction" in the decorative sense — it is what makes the
    small-`h` limit usable at all, and it is why this greek needs no sound-`h` regime where every
    other factor in the arc did.
    """
    model = _mc_model()
    crn = {h: paired_mc_spot_greek(_option(), model, h) for h in (2.0, 0.002)}
    indep = {
        h: paired_mc_spot_greek(_option(), model, h, down_seed=SEED + 92) for h in (2.0, 0.002)
    }
    for got in (*crn.values(), *indep.values()):
        assert isinstance(got, MonteCarloEstimate), got

    # CRN: flat across a thousandfold range in h
    assert crn[0.002].standard_error / crn[2.0].standard_error == pytest.approx(1.0, rel=0.02)
    # independent: exactly 1/h, so a 1000x smaller bump is a 1000x wider band
    assert indep[0.002].standard_error / indep[2.0].standard_error == pytest.approx(
        1000.0, rel=0.05
    )


# ============================================================================================
# 4. The independent second method — JÄCKEL ch 11's pathwise estimator, already in the tree.
# ============================================================================================


def test_the_PAIRED_MC_delta_agrees_with_the_EXISTING_PATHWISE_estimator():
    """Two methods, different code, one quantity — the oracle that catches a shared reading error.

    `risk.sensitivities.black_mc_delta(..., PATHWISE)` differentiates the payoff along the path
    instead of differencing two runs, and was built at tranche 22 against JÄCKEL ch 11. It reports
    the **forward**-delta undiscounted, so the comparison converts through the same chain rule the
    analytic greek uses: `∂PV/∂S = df · N · (∂Black/∂F) · g`.
    """
    from pricebook.risk.sensitivities import BlackState, GreekMethod, black_mc_delta

    market = _market()
    discount = market.curves.discount(USD)
    forward = dividend_forward(market.equities[ACME], EXPIRY, discount)
    state = BlackState(
        forward=forward, strike=STRIKE, total_variance=VOL * VOL * YEARS, years=YEARS
    )
    pathwise = black_mc_delta(state, GreekMethod.PATHWISE, MonteCarloConfig(PATHS, SEED))

    slope = math.exp(-REPO * YEARS) / discount.df(EXPIRY)
    converted = discount.df(EXPIRY) * pathwise.mean * slope
    converted_se = discount.df(EXPIRY) * pathwise.standard_error * slope

    paired = paired_mc_spot_greek(_option(), _mc_model(), BUMP)
    assert isinstance(paired, MonteCarloEstimate), paired
    combined = math.hypot(paired.standard_error, converted_se)
    assert abs(paired.mean - converted) < 4.0 * combined, (paired.mean, converted, combined)


# ============================================================================================
# 5. The config ruling — a model field, not a dispatch knob (0488), observable as the band.
# ============================================================================================


def test_the_PATH_COUNT_reaches_the_engine_through_the_MODEL_and_buys_a_narrower_band():
    """The config ruling, given a test: two models differing **only** in `paths`.

    There is no dispatch knob and no ambient setting — a test asks for few paths and production for
    many by constructing the model they want, exactly as they choose a market by `model.market`. The
    observable is the band it buys, and the `√(N₁/N₂)` ratio is what makes "it reached the engine"
    a measurement rather than a claim.
    """
    few, many = _mc_model(paths=5_000), _mc_model(paths=80_000)
    assert few.market == many.market and few.volatility == many.volatility
    assert few.config.paths != many.config.paths and few.config.seed == many.config.seed

    se_few = price(_option(), few).standard_error
    se_many = price(_option(), many).standard_error
    assert se_few / se_many == pytest.approx(4.0, rel=0.1)


def test_the_SEED_is_part_of_the_model_so_two_seeds_are_two_models_not_one_flaky_one():
    """Determinism is per-model: a different seed is a different model, never a re-run of this one."""
    a, b = _mc_model(seed=1), _mc_model(seed=2)
    pa, pb = price(_option(), a), price(_option(), b)
    assert pa.pv.amount != pb.pv.amount
    assert abs(pa.pv.amount - pb.pv.amount) < 4.0 * math.hypot(pa.standard_error, pb.standard_error)


# ============================================================================================
# 6. The failures and the guards.
# ============================================================================================


def test_an_EXPIRED_IN_THE_MONEY_option_prices_to_PV_ZERO_under_the_MC_engine_too():
    """Invariant 6 reaches the MC engine unchanged, with the fixture in the money (T88's lesson)."""
    settled = EuropeanEquityOption(
        asset=ACME, strike=0.5 * SPOT, expiry=VAL,
        notional=Money(1.0, USD), kind=EquityOptionKind.CALL,
    )
    priced = price(settled, _mc_model())
    assert not isinstance(priced, PricingFailure), priced
    assert priced.pv.amount == 0.0


def test_a_SETTLED_IN_THE_MONEY_option_has_a_ZERO_paired_greek_F_11_3():
    """F-11.3: this entry point's invariant-6 branch was reached by **no** fixture.

    The second consecutive R-track miss of the shape — T92's sweep found the same thing one tranche
    earlier in `per_path_payoffs`. **In the money**, per T88's premise: an at-the-money expired option
    would give zero whether the guard fired or not, so the fixture has to make the fall-through
    distinguishable from the guard's answer.

    The band is asserted to be exactly `0.0` rather than merely small: a settled trade has no
    sampling error, and a near-zero band would claim a measurement where there is none.
    """
    settled = EuropeanEquityOption(
        asset=ACME, strike=0.5 * SPOT, expiry=VAL,
        notional=Money(1_000.0, USD), kind=EquityOptionKind.CALL,
    )
    greek = paired_mc_spot_greek(settled, _mc_model(), BUMP)
    assert isinstance(greek, MonteCarloEstimate), greek
    assert greek.mean == 0.0
    assert greek.standard_error == 0.0
    assert greek.n_samples == PATHS

    # the premise: a LIVE option at that deep strike has a large delta, so zero is the guard speaking
    live = replace(settled, expiry=EXPIRY)
    live = paired_mc_spot_greek(live, _mc_model(), BUMP)
    assert isinstance(live, MonteCarloEstimate), live
    assert live.mean > 900.0, live.mean


def test_an_option_that_expired_LAST_YEAR_is_also_ZERO_which_is_the_BOUNDARY_s_other_side_T94():
    """The settled branch's second killer, and it pins the boundary rather than repeating it.

    The test above expires **on** the valuation date — invariant 6's "on or before" boundary. This
    one expired a year earlier, which is the interior of the same condition, so the two together
    separate `>` from `>=`: a mutation narrowing the guard to a strict comparison would still settle
    this trade while letting the boundary one fall through to intrinsic. T24 found exactly that
    flipped boundary to be a real 41% mispricing elsewhere, so the pair is the cheap guard against it.

    Needed because the obvious second killer is not one: `paired_book_mc_greek` reaches
    `per_path_payoffs` directly, so a book-level settled fixture never exercises this entry point.
    """
    long_settled = EuropeanEquityOption(
        asset=ACME, strike=0.5 * SPOT, expiry=VAL - timedelta(days=365),
        notional=Money(1_000.0, USD), kind=EquityOptionKind.CALL,
    )
    greek = paired_mc_spot_greek(long_settled, _mc_model(), BUMP)
    assert isinstance(greek, MonteCarloEstimate), greek
    assert greek.mean == 0.0
    assert greek.standard_error == 0.0

    # in the money by a wide margin, so zero is the guard and not the moneyness (T88's premise)
    assert long_settled.strike < SPOT


def test_a_missing_underlying_is_a_FAILURE_from_the_MC_engine_and_from_the_paired_greek():
    model = EquityBlackMonteCarloModel(
        market=MarketSnapshot(
            valuation_date=VAL,
            curves=CurveSet({CurveKey(CurveRole.DISCOUNT, USD): DiscountCurve.flat(VAL, RATE, DC)}),
        ),
        volatility=VOL,
        config=MonteCarloConfig(paths=PATHS, seed=SEED),
    )
    assert isinstance(price(_option(), model), PricingFailure)
    assert isinstance(paired_mc_spot_greek(_option(), model, BUMP), PricingFailure)


def test_the_paired_greek_REFUSES_an_exact_model_rather_than_inventing_a_band():
    """An exact pricer has no paths to pair, and a zero SE would claim a measured certainty.

    The refusal names which guard fired (§4's refusal-oracle clause), since the module's other
    failure mode — a missing underlying — also returns a `PricingFailure`.
    """
    outcome = paired_mc_spot_greek(_option(), _exact_model(), BUMP)
    assert isinstance(outcome, PricingFailure)
    assert "Monte-Carlo" in outcome.reason, outcome.reason
    assert "no equity data" not in outcome.reason, outcome.reason


def test_a_ZERO_or_NON_FINITE_bump_is_refused_by_the_paired_greek():
    for size in (0.0, math.nan, math.inf):
        with pytest.raises(ValueError):
            paired_mc_spot_greek(_option(), _mc_model(), size)


def test_black_mc_payoffs_and_black_mc_price_agree_BY_CONSTRUCTION():
    """The extraction is pure: the price is the estimate of the payoffs, bit for bit.

    `black_mc_payoffs` was extracted so a greek could reach the per-path samples (§4's reachability
    move — the band that matters cannot be computed from an aggregate). Asserting bit-identity is the
    purity proof, in-process: the op order is unchanged, so this is the exact-identity case and not
    the reordered one that earns a tolerance.
    """
    config = MonteCarloConfig(paths=PATHS, seed=SEED)
    variance = VOL * VOL * YEARS
    samples = black_mc_payoffs(120.0, STRIKE, variance, EquityOptionKind.CALL, config)
    direct = black_mc_price(120.0, STRIKE, variance, EquityOptionKind.CALL, config)
    assert estimate(samples) == direct
