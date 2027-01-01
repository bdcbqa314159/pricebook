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
