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


def test_the_MEAN_is_the_SAME_whichever_way_it_is_computed_because_that_is_an_IDENTITY():
    """Only the band is lost to the aggregate interface; the mean is exact through either path.

    The difference of the means **is** the mean of the differences, so the generic framework's number
    is not an approximation of the paired one — it is the same number, to the last bit available
    after the two summations. Asserting this is what makes "only the band is the problem" a fact.
    """
    model = _mc_model()
    paired = paired_mc_spot_greek(_option(), model, BUMP)
    generic = finite_difference_greek(_option(), model, _SPOT_BUMP, BUMP)
    assert isinstance(paired, MonteCarloEstimate) and isinstance(generic, MonteCarloEstimate)
    assert generic.mean == pytest.approx(paired.mean, rel=1e-12, abs=0.0)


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


def test_the_BUMP_SIZE_trades_statistical_against_truncation_error_the_OPPOSITE_way_round():
    """And this is why an MC greek does not inherit the analytic function's sound-`h` regime.

    For the *analytic* price the error falls as `h` shrinks until cancellation bites (T88: sound
    below `h ≈ 1`). For a *differenced MC* greek the statistical error grows as `1/h`, because the
    paired difference shrinks while the path noise does not — so the sound end is the **large** one,
    the reverse of every other factor measured in this arc.
    """
    model = _mc_model()
    small = paired_mc_spot_greek(_option(), model, 0.05)
    large = paired_mc_spot_greek(_option(), model, 1.0)
    assert isinstance(small, MonteCarloEstimate) and isinstance(large, MonteCarloEstimate)
    assert small.standard_error > 5.0 * large.standard_error, (small, large)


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
