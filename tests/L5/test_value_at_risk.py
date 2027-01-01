"""R5.1 — the P&L distribution and parametric VaR / ES (tranche 128). R5's closed-form floor.

The first tranche of the last structural column, and **it needs none of the statistical-oracle tier §4
gained at T127** — parametric VaR/ES is a closed form and the simulated pair reduces to it, so R5.1 is
anchored the ordinary way. That is the cheapest possible evidence that opening the tier was an extension
rather than a loosening: the arc's first number does not reach for it.

**Conventions, fixed here because sign errors are the whole risk in this subject.** `X` is the horizon
**P&L** (positive is a gain), `L = −X` the **loss**. `VaR_α` is the α-quantile *of the loss*, and `ES_α`
the mean loss beyond it: `E[L | L ≥ VaR_α]`. For `X ~ N(μ, σ²)` that gives

    VaR_α = −μ + σ·Φ⁻¹(α)
    ES_α  = −μ + σ·φ(Φ⁻¹(α)) / (1 − α)

Both follow in two lines from the definitions, which is why the `σ → 0 ⇒ −μ` requirement below is the
right degenerate anchor and a good check on the convention: a deterministic P&L has no tail, so both
measures collapse to the loss itself.

**The ES is a TAIL MEAN, not a positive part** — a correction Cowork made to its own arc plan at spec
time. `E[(m + sZ)⁺]` (the CVA's `normal_positive_part`) truncates at **zero**; `E[L | L ≥ VaR_α]`
conditions on exceeding a **quantile**. Different partial expectations, so the CVA functional is not a
reuse anchor here however similar it looks.
"""

import math

import numpy as np
import pytest

from pricebook.foundation.distributions import inverse_norm_cdf, norm_pdf
from pricebook.risk.value_at_risk import (
    parametric_expected_shortfall,
    parametric_value_at_risk,
    simulated_expected_shortfall,
    simulated_value_at_risk,
)

ALPHAS = (0.90, 0.95, 0.975, 0.99)


# =============================================================================================
# 1. The closed forms against their own DEFINING INTEGRAL — the anchor a derivation earns.
# =============================================================================================

def _tail_mean_by_quadrature(mean: float, stdev: float, alpha: float) -> float:
    """`E[L | L ≥ VaR_α]` for `L ~ N(−mean, stdev²)`, by numerical quadrature of the definition.

    **This is the independent reference, and it is independent in the way §4 requires**: it computes the
    conditional tail mean from its *definition* — integrate `ℓ·f(ℓ)` over the tail and divide by the tail
    probability — rather than restating the closed form the code under test uses. A transcription of the
    same printed line would share any error in it; this shares nothing but the definition.

    Substituting `ℓ = −mean + stdev·z` turns it into `∫ z·φ(z) dz / (1−α)` over `[Φ⁻¹(α), ∞)`, which is
    why the closed form comes out as `φ(Φ⁻¹(α))/(1−α)` — but the quadrature is performed on the integral,
    not on that identity, so the identity is what gets tested.
    """
    z_alpha = inverse_norm_cdf(alpha)
    upper = z_alpha + 40.0          # 40 sigma: the remaining mass is far below any tolerance here
    nodes = np.linspace(z_alpha, upper, 400_001)
    density = np.array([norm_pdf(float(z)) for z in nodes])
    numerator = float(np.trapezoid(nodes * density, nodes))
    mass = float(np.trapezoid(density, nodes))
    # E[L | tail] = −mean + stdev · E[Z | Z ≥ z_alpha]
    return -mean + stdev * (numerator / mass)


class TestTheClosedFormsMatchTheirDefiningIntegral:
    """The parametric pair, pinned **pointwise** against quadrature of the definition.

    R5.1's closed forms are **derived** rather than transcribed — the held source is not reachable from
    this session, so §4's dual-rendering is unavailable and faking it from recall would be the §5
    "our own docs are not an authority" failure with memory substituted for the source. A derivation is
    anchored instead by checking it against the integral it claims to evaluate, which is a stronger
    independence than two renderings of one printed line: the reference shares only the definition.

    *(Raised to Cowork at 0630 — whether this counts as a foundation-level derivation under §4/§5 is its
    ruling, and only the provenance line changes if it rules otherwise. No oracle here depends on it.)*
    """

    @pytest.mark.parametrize("alpha", ALPHAS)
    def test_the_ES_closed_form_equals_the_QUADRATURE_of_its_definition(self, alpha: float) -> None:
        reference = _tail_mean_by_quadrature(mean=0.004, stdev=0.02, alpha=alpha)
        assert parametric_expected_shortfall(0.004, 0.02, alpha) == pytest.approx(
            reference, rel=1e-7, abs=0.0
        )

    @pytest.mark.parametrize("alpha", ALPHAS)
    def test_the_VAR_closed_form_equals_the_QUANTILE_it_claims_to_be(self, alpha: float) -> None:
        """VaR's own definition, checked the same way: the loss exceeds it with probability exactly
        `1−α`. Asserted through `norm_cdf` rather than by restating `−μ + σΦ⁻¹(α)`."""
        from pricebook.foundation.distributions import norm_cdf

        mean, stdev = 0.004, 0.02
        var = parametric_value_at_risk(mean, stdev, alpha)
        # P(L ≥ VaR) = P(−mean + stdev·Z ≥ VaR) = 1 − Φ((VaR + mean)/stdev)
        exceedance = 1.0 - norm_cdf((var + mean) / stdev)
        assert exceedance == pytest.approx(1.0 - alpha, rel=1e-9, abs=0.0)


# =============================================================================================
# 2. The requirement oracles — derived from the finance, so they survive a transcription error.
# =============================================================================================

class TestTheRequirementsAnyLossDistributionMustSatisfy:
    """Properties that follow from the definitions, not from any particular formula — so they hold
    whatever the source says and catch an error a source-value oracle would share."""

    @pytest.mark.parametrize("alpha", ALPHAS)
    def test_ES_is_NEVER_BELOW_VaR(self, alpha: float) -> None:
        """The coherence requirement, and the definitional one: a mean *beyond* a quantile cannot sit
        below it. Checked strictly, because equality would mean the tail has no spread."""
        var = parametric_value_at_risk(0.004, 0.02, alpha)
        es = parametric_expected_shortfall(0.004, 0.02, alpha)
        assert es > var, (alpha, es, var)

    def test_BOTH_rise_with_alpha(self) -> None:
        """Monotone in the confidence level — a further-out quantile is a larger loss, and so is the
        mean beyond it."""
        vars_ = [parametric_value_at_risk(0.004, 0.02, a) for a in ALPHAS]
        ess = [parametric_expected_shortfall(0.004, 0.02, a) for a in ALPHAS]
        assert vars_ == sorted(vars_), vars_
        assert ess == sorted(ess), ess

    def test_a_DETERMINISTIC_pnl_has_no_tail_so_both_collapse_to_MINUS_MU(self) -> None:
        """The exact degenerate anchor: `σ → 0` leaves the loss equal to `−μ` with certainty, so both
        measures are `−μ` at every `α`. Exact by construction — which is also why it is **vacuous
        alone**, and why the heavy-tailed companion below is mandatory (§4's reduction+companion rule:
        a no-op implementation satisfies this too)."""
        for alpha in ALPHAS:
            assert parametric_value_at_risk(0.004, 0.0, alpha) == pytest.approx(-0.004, abs=1e-15)
            assert parametric_expected_shortfall(0.004, 0.0, alpha) == pytest.approx(
                -0.004, abs=1e-15
            )

    def test_the_SCALE_is_pinned_and_not_only_the_shape(self) -> None:
        """**The T43 trap, and it is mandatory here rather than optional.** VaR and ES are *positively
        homogeneous* (`ρ(λL) = λρ(L)`), and so are every other oracle above — ES ≥ VaR, α-monotonicity,
        the σ→0 reduction are all scale-invariant, which means a **uniform rescaling of the P&L survives
        them together**: a set that pins the shape and says nothing about the level.

        So one oracle asserts an absolute magnitude, transcribed independently at a named `(μ, σ, α)`.
        """
        mean, stdev, alpha = 0.004, 0.02, 0.99
        expected_var = -mean + stdev * inverse_norm_cdf(alpha)
        expected_es = -mean + stdev * norm_pdf(inverse_norm_cdf(alpha)) / (1.0 - alpha)
        assert parametric_value_at_risk(mean, stdev, alpha) == pytest.approx(
            expected_var, rel=1e-12, abs=0.0
        )
        assert parametric_expected_shortfall(mean, stdev, alpha) == pytest.approx(
            expected_es, rel=1e-12, abs=0.0
        )
        # and the premise that makes this an ABSOLUTE check: the values are far from zero and from
        # each other, so a rescaling cannot pass by coincidence
        assert expected_var > 0.04 and expected_es > expected_var * 1.1

    def test_homogeneity_holds_which_is_WHY_the_absolute_oracle_above_is_needed(self) -> None:
        """Asserting the invariance itself, so the reason for the absolute oracle is in the suite rather
        than only in a comment: doubling the P&L's scale doubles both measures exactly."""
        for alpha in ALPHAS:
            base = parametric_value_at_risk(0.004, 0.02, alpha)
            scaled = parametric_value_at_risk(0.008, 0.04, alpha)
            assert scaled == pytest.approx(2.0 * base, rel=1e-12, abs=0.0)


# =============================================================================================
# 3. The reduction — the SPINE, asserted as a RATE rather than a band.
# =============================================================================================

def _normal_pnl(mean: float, stdev: float, n: int, seed: int) -> tuple[float, ...]:
    """`n` draws of a normal P&L — the sample the simulated measures read."""
    rng = np.random.default_rng(seed)
    return tuple(float(x) for x in rng.normal(mean, stdev, n))


def _student_t_pnl(mean: float, scale: float, dof: float, n: int, seed: int) -> tuple[float, ...]:
    """A **heavy-tailed** P&L at matched variance — the companion's sample.

    The scale is chosen so the *variance* matches the Gaussian comparison (`t_ν` has variance
    `ν/(ν−2)`), because the companion must differ in the **tail** and not merely in the spread: if the
    heavy-tailed draw were simply wider, a larger VaR would prove nothing about tail shape.
    """
    rng = np.random.default_rng(seed)
    raw = rng.standard_t(dof, n)
    normalised = raw / math.sqrt(dof / (dof - 2.0))
    return tuple(float(mean + scale * x) for x in normalised)


class TestTheSimulatedMeasuresREDUCEToTheParametricOnes:
    """Oracle 1 — the spine, and the one claim that does not telescope.

    Drawn from the very normal the parametric form assumes, the simulated VaR and ES must converge to
    the closed form. Asserted as a **rate** (the T25 detector) rather than a fixed band: a band wide
    enough for small `N` absorbs a real defect, which is the §4 banded-resolution trap.

    The rate is the tree's **existing** Monte-Carlo standard error — `O(1/√N)` — and deliberately not a
    new result from an unheld source. Cowork corrected its own arc plan on exactly this point at spec
    time: citing `PAGES-2018` here would be reference-by-inference (§7), since nothing from it is
    transcribed.
    """

    #: Path counts a decade apart, so a rate is measurable rather than inferred from two adjacent points.
    COUNTS = (2_000, 20_000, 200_000)

    #: **Sixteen seeds per count, because a single seed's error IS the noise.** The first draft of this
    #: oracle asserted a monotone decrease across one seed per count and failed on the real numbers
    #: (1.13e-03 → 6.89e-05 → **1.42e-04** — down then up): at 20,000 that seed happened to land
    #: unusually close, and the assertion was reading luck. T21's rule, which this tranche re-learned
    #: rather than inherited — *"a NULL needs averaging as much as an effect does"*, and a rate is a null
    #: about the exponent. Sixteen seeds cost 0.83s for both measures, so there is nothing to economise.
    SEEDS = 16

    def _rms_error(self, n: int, target: float, measure, base_seed: int) -> float:
        """Root-mean-square error of `measure` at `n` paths, over `SEEDS` independent draws."""
        squares = []
        for s in range(self.SEEDS):
            sample = _normal_pnl(0.004, 0.02, n, seed=base_seed + s)
            squares.append((measure(sample, 0.95).mean - target) ** 2)
        return math.sqrt(math.fsum(squares) / self.SEEDS)

    def test_the_simulated_VAR_converges_to_the_parametric_one_AT_THE_MC_RATE(self) -> None:
        """The spine. `O(1/√N)` predicts **10×** accuracy for 100× the paths; measured **9.89×**.

        Asserted over the whole path range rather than per decade, because the per-decade ratios are
        themselves noisy (4.75× then 2.08× on this fixture) while the range ratio is stable — the same
        form T21 settled on, an RMS over the range with the exponent claimed only where the construction
        is deterministic. The band is wide enough to absorb seed noise and nowhere near 1, which is what
        an implementation that did not converge would give.
        """
        target = parametric_value_at_risk(0.004, 0.02, 0.95)
        errors = [
            self._rms_error(n, target, simulated_value_at_risk, 9_000 + n)
            for n in self.COUNTS
        ]

        assert errors == sorted(errors, reverse=True), errors
        ratio = errors[0] / errors[-1]
        assert 5.0 < ratio < 20.0, (ratio, errors)

    def test_the_simulated_ES_converges_to_the_parametric_one_AT_THE_MC_RATE(self) -> None:
        """The same for the tail mean — asserted separately rather than inferred from VaR's, because it
        averages only the observations *beyond* the quantile and so converges on `1/√(tail count)`.
        Measured **11.51×** over the same 100× range."""
        target = parametric_expected_shortfall(0.004, 0.02, 0.95)
        errors = [
            self._rms_error(n, target, simulated_expected_shortfall, 11_000 + n)
            for n in self.COUNTS
        ]

        assert errors == sorted(errors, reverse=True), errors
        ratio = errors[0] / errors[-1]
        assert 5.0 < ratio < 20.0, (ratio, errors)

    def test_the_simulated_estimate_CARRIES_ITS_ERROR_and_the_error_SHRINKS(self) -> None:
        """§3.7 at a quantile: an estimate is `100 ± 0.3`, not `100`. The reduction's rate is read
        against this, not against a guessed band — so the SE must be present, positive, and falling."""
        mean, stdev, alpha = 0.004, 0.02, 0.95
        ses = []
        for i, n in enumerate(self.COUNTS):
            estimate = simulated_value_at_risk(_normal_pnl(mean, stdev, n, seed=5_300 + i), alpha)
            assert estimate.n_samples == n
            assert estimate.standard_error > 0.0
            ses.append(estimate.standard_error)
        assert ses == sorted(ses, reverse=True), ses
        # and the target sits inside a few SE of the estimate at the largest count -- the SE is a real
        # band, not a decorative field
        big = simulated_value_at_risk(_normal_pnl(mean, stdev, 200_000, seed=5_400), alpha)
        target = parametric_value_at_risk(mean, stdev, alpha)
        assert abs(big.mean - target) < 4.0 * big.standard_error


class TestTheHeavyTailedCompanion:
    """Oracle 2 — **mandatory**, because the reduction above is exact in precisely the respect that
    matters and therefore blind to it.

    The Gaussian limit kills the **tail fatness**, so a companion must be non-degenerate in exactly
    that (§4's T39 rule: ask what the reduction zeroes, and make the companion exercise it). Without
    this, an implementation that ignored the tail entirely — or simply returned the parametric value —
    would satisfy every assertion above.

    The sample is Student-t at **matched variance**, so the difference it detects is tail *shape* and
    not spread. The direction is stated as the obligation; the magnitude is measured and reported.
    """

    def test_a_FAT_TAIL_pushes_VaR_and_ES_ABOVE_the_Gaussian_form_at_matched_variance(self) -> None:
        mean, stdev, alpha, dof = 0.004, 0.02, 0.99, 3.0
        sample = _student_t_pnl(mean, stdev, dof, 400_000, seed=5_500)

        gaussian_var = parametric_value_at_risk(mean, stdev, alpha)
        gaussian_es = parametric_expected_shortfall(mean, stdev, alpha)
        heavy_var = simulated_value_at_risk(sample, alpha).mean
        heavy_es = simulated_expected_shortfall(sample, alpha).mean

        assert heavy_var > gaussian_var, (heavy_var, gaussian_var)
        assert heavy_es > gaussian_es, (heavy_es, gaussian_es)

    def test_the_ES_to_VaR_GAP_widens_under_a_fat_tail_which_is_the_sharper_signal(self) -> None:
        """The gap, not the level, is what tail fatness actually changes — and it discriminates where
        a level comparison is weaker, because a fat-tailed sample can be made to match any single
        quantile while the mass *beyond* it still differs. The premise is matched variance, asserted
        below so the comparison is about shape."""
        mean, stdev, alpha, dof = 0.004, 0.02, 0.99, 3.0
        sample = _student_t_pnl(mean, stdev, dof, 400_000, seed=5_600)

        gaussian_gap = (
            parametric_expected_shortfall(mean, stdev, alpha)
            - parametric_value_at_risk(mean, stdev, alpha)
        )
        heavy_gap = (
            simulated_expected_shortfall(sample, alpha).mean
            - simulated_value_at_risk(sample, alpha).mean
        )
        assert heavy_gap > 1.5 * gaussian_gap, (heavy_gap, gaussian_gap)

        # the premise: the sample's VARIANCE matches, so the difference is the tail's shape
        realised = float(np.std(np.array(sample), ddof=1))
        assert realised == pytest.approx(stdev, rel=0.05), realised


class TestTheQUANTILEINDEXIsExactOnASmallKnownSample:
    """The off-by-one the statistical oracles **cannot** resolve — found by the sweep, closed here.

    Shifting the index by one (`⌈αn⌉ − 1` → `⌈αn⌉`) **survived** every oracle above, and for a sound
    reason rather than a thin one: at 2,000 draws it moves the answer between *adjacent order
    statistics*, a difference of order `1/n` that sits far below the RMS band the rate oracles work in.
    A band cannot resolve it at any path count worth running — which is §4's answer to exactly this
    situation: *when a band cannot resolve a defect, the first question is whether that quantity needs a
    band at all.* The empirical quantile of a **given** sample is not an estimate at all; it is a
    selection, and a selection is checkable pointwise and exactly.

    So the sample here is hand-built and tiny, the expected index is arithmetic, and the assertion is
    equality against a named element. No paths, no band, no tolerance.
    """

    #: Twenty losses, strictly increasing and far apart, so **every index selects a different number**
    #: — the premise that makes a one-place shift visible. (Equal spacing would still work; unequal
    #: spacing additionally stops a shift being absorbed by a small gap.)
    PNL = tuple(-float(k * k) for k in range(1, 21))     # losses 1, 4, 9, … 400

    def test_the_VaR_is_the_EXACT_order_statistic_the_definition_names(self) -> None:
        """`⌈αn⌉ − 1` on the ascending losses, asserted as an element, not a neighbourhood.

        At `n = 20, α = 0.95`: `⌈19⌉ − 1 = 18`, the 19th smallest loss = `19² = 361`. A shift up picks
        400 and a shift down picks 324 — both plainly wrong against a sample whose elements are 39 apart
        there, where the same shift at 2,000 draws is invisible.
        """
        losses = sorted(-x for x in self.PNL)
        assert losses[18] == 361.0 and losses[17] == 324.0 and losses[19] == 400.0

        estimate = simulated_value_at_risk(self.PNL, 0.95)
        assert estimate.mean == 361.0, estimate.mean
        assert estimate.n_samples == 20

    def test_the_index_tracks_ALPHA_across_several_levels(self) -> None:
        """Several levels at once, so the relationship is pinned rather than one point of it — a single
        `α` can be satisfied by an index formula that is wrong everywhere else."""
        losses = sorted(-x for x in self.PNL)
        for alpha, expected_index in ((0.50, 9), (0.75, 14), (0.90, 17), (0.95, 18)):
            got = simulated_value_at_risk(self.PNL, alpha).mean
            assert got == losses[expected_index], (alpha, got, losses[expected_index])

    def test_the_TAIL_MEAN_averages_exactly_the_observations_beyond_it(self) -> None:
        """The companion selection: which elements the tail mean covers, checked by arithmetic on the
        same sample. At `α = 0.75`, `(1−α)·20 = 5` observations: `400, 361, 324, 289, 256`."""
        expected = (400.0 + 361.0 + 324.0 + 289.0 + 256.0) / 5.0
        assert simulated_expected_shortfall(self.PNL, 0.75).mean == pytest.approx(
            expected, rel=1e-15, abs=0.0
        )

    def test_a_sample_with_too_FEW_tail_observations_is_REFUSED(self) -> None:
        """A tail mean of one point would report a zero error and so read as certain. Refused, naming
        the counts, because "could not be estimated" and "estimated precisely" must not look alike."""
        with pytest.raises(ValueError, match="at least two"):
            simulated_expected_shortfall(self.PNL, 0.99)

    def test_an_EMPTY_sample_is_REFUSED_rather_than_reporting_no_risk(self) -> None:
        with pytest.raises(ValueError, match="at least one"):
            simulated_value_at_risk((), 0.95)

    @pytest.mark.parametrize("alpha", (0.0, 1.0, -0.1, 1.5))
    def test_a_confidence_level_OUTSIDE_the_open_interval_is_REFUSED(self, alpha: float) -> None:
        """`α = 1` asks for the worst loss of an unbounded distribution; `α = 0` asks for no tail at
        all. Both are caller errors and both would otherwise return a plausible number."""
        with pytest.raises(ValueError, match="strictly inside"):
            parametric_value_at_risk(0.004, 0.02, alpha)
        with pytest.raises(ValueError, match="strictly inside"):
            parametric_expected_shortfall(0.004, 0.02, alpha)


def test_the_quantile_SE_scales_as_ONE_OVER_ROOT_N_measured_not_assumed() -> None:
    """The order-statistic error's `1/√n`, given a second independent killer.

    Dropping the `1/√n` from `simulated_value_at_risk`'s standard error died to exactly **one** test
    (the SE-shrinks assertion), and a single killer is a single point of failure: delete that one test
    and the hole reopens with the suite green (§9). This kills it a second way and by a different
    mechanism — not *that* the SE falls, but the **rate** at which it does.

    A hundredfold in paths must buy tenfold in precision. Averaged over seeds for the reason the
    reduction oracles are: one seed's SE is itself a draw, and this tranche has already been caught
    once asserting a single seed's luck.
    """
    alpha = 0.95
    seeds = 8
    ses = {}
    for n in (2_000, 200_000):
        total = math.fsum(
            simulated_value_at_risk(_normal_pnl(0.004, 0.02, n, seed=13_000 + s + n), alpha).standard_error
            for s in range(seeds)
        )
        ses[n] = total / seeds

    ratio = ses[2_000] / ses[200_000]
    assert 6.0 < ratio < 16.0, (ratio, ses)
    # the premise: these are real, positive errors on different scales, not two near-zero numbers
    assert ses[200_000] > 0.0 and ses[2_000] > 5.0 * ses[200_000]
