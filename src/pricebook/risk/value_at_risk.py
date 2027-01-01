"""Value at Risk and Expected Shortfall — the P&L distribution's risk measures (L5). R5.1, tranche 128.

The first unit of R5, the last structural column, and the one dimension R1-R4 cannot express: a
**distribution** over repricings rather than a single mark, a greek, or one stressed scenario. R1 made a
position representable, R2 riskable at an instant, R3 stressable, R4 livable over its life; R5 asks what
the *spread* of its value looks like over a horizon, which is the question a risk limit is written against.

**It needs none of the statistical-oracle tier §4 gained at T127**, and that is the point of starting here:
the parametric pair is a closed form and the simulated pair reduces to it, so R5.1 is anchored by the
ordinary gate. The tier is an extension held in reserve for where closed forms run out, and the arc's
first number does not reach for it.

**Conventions, fixed here because a sign error is the whole risk in this subject.** `X` is the horizon
**P&L** (positive is a gain) and `L = −X` the **loss**. `VaR_α` is the α-quantile *of the loss*; `ES_α` is
the mean loss beyond it, `E[L | L ≥ VaR_α]`. A deterministic P&L therefore has both equal to `−μ`, which
is the degenerate anchor and the cheapest check that the convention is the one written down.

**The ES is a TAIL MEAN, not a positive part.** `E[(m + sZ)⁺]` — the CVA's `normal_positive_part` —
truncates at **zero**; `E[L | L ≥ VaR_α]` conditions on exceeding a **quantile**. They are different
partial expectations, so that functional is not reusable here however similar it looks. (Cowork corrected
its own arc plan on this at spec time, before a wrong reuse was built.)

**On the anchoring of the closed forms — an open question, flagged not hidden.** The held source is not
reachable from the session that built this, so §4's dual-rendering transcription could not be performed,
and writing the formulas from recall and calling that a transcription would be the §5 failure with memory
substituted for the source. They are therefore **derived** from the definitions — two lines each — and
anchored against **numerical quadrature of the defining integral**, which shares only the definition with
the code rather than a printed line. Whether that counts as a foundation-level derivation under §4/§5 is
Cowork's ruling (raised at 0630); if it rules "transcribe", only this paragraph changes, because no oracle
depends on the answer.

**On what is NOT cited, and why that sentence is not in the `source:` field.** The convergence rate
asserted by this module's oracle is the tree's **existing** Monte-Carlo standard error, not a result
transcribed from the numerical-probability text the R5 arc plan named — so citing that key here would be
reference-by-inference, which §7 forbids, and Cowork corrected its own arc plan on the point at spec time.
Saying so *inside* `source:` does not work: `verify.py references` reads that field as a **citation list**
and counts any key appearing in it as cited, so a sentence explaining that a key is *not* used trips the
gate (measured — it failed exactly that way while this module was being written). The field is machine-read
and says what is used; the reasoning belongs here, in prose.

Provenance:
  stock:  none
  source: none transcribed - the parametric closed forms are DERIVED from the definitions of the
          quantile and the conditional tail mean (see "On the anchoring" above; the held risk-measure
          text was not reachable, and a recalled formula is not a transcription). No reference key is
          cited here on purpose - see "On what is NOT cited" above, kept out of this field deliberately
  oracle: tests/L5/test_value_at_risk.py - the closed forms against QUADRATURE of the integrals they claim
          to evaluate (the ES tail mean; VaR against its own exceedance probability); the requirement set
          (ES > VaR strictly, monotone in alpha, the exact `sigma -> 0` collapse to `-mu`); an ABSOLUTE-level
          oracle beside them because VaR/ES are positively homogeneous and every other assertion here is
          scale-invariant (T43 - the set would pin shape and not level); the simulated pair REDUCING to
          the parametric one at the MC rate over a 100x path range (T25, a rate not a band); and a
          matched-variance heavy-tailed companion, non-degenerate in exactly the tail fatness the
          Gaussian reduction zeroes (T39)
  crosscheck: none - the closed forms are checked against their own defining integrals, which is a
          stronger independence than a library comparison would be here
  slice:  tranche 128 - R5.1: the P&L distribution and parametric VaR/ES
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from pricebook.foundation.distributions import inverse_norm_cdf, norm_pdf
from pricebook.foundation.mc_estimator import MonteCarloEstimate


def _checked_alpha(alpha: float) -> float:
    """`α` must be a confidence level strictly inside `(0, 1)`.

    Refused rather than clamped: `α = 1` asks for the worst loss in an unbounded distribution (there is
    none) and `α = 0` asks for a quantile that is not a tail at all. Both are caller errors, and either
    would otherwise return a plausible number — `inverse_norm_cdf` would refuse or the division by
    `1 − α` would be a zero-divide one line later, in neither case saying what was wrong.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError(
            f"a confidence level lies strictly inside (0, 1), got {alpha}: at 1 the measure asks for "
            "the worst loss of an unbounded distribution and at 0 it asks for no tail at all"
        )
    return alpha


def parametric_value_at_risk(mean: float, stdev: float, alpha: float) -> float:
    """`VaR_α = −μ + σ·Φ⁻¹(α)` — the α-quantile of the loss, for a normal P&L.

    Derived rather than transcribed (module note): `L = −X` is `N(−μ, σ²)`, so its α-quantile is
    `−μ + σ·Φ⁻¹(α)`. The oracle checks it the way the definition reads — the loss exceeds the answer with
    probability exactly `1 − α` — rather than by restating this expression.

    `σ = 0` is admitted deliberately: a deterministic P&L is a legitimate book (every position settled,
    say), its loss is `−μ` with certainty, and that exact collapse is the degenerate anchor.
    """
    if stdev < 0.0:
        raise ValueError(f"a standard deviation is non-negative, got {stdev}")
    return -mean + stdev * inverse_norm_cdf(_checked_alpha(alpha))


def parametric_expected_shortfall(mean: float, stdev: float, alpha: float) -> float:
    """`ES_α = −μ + σ·φ(Φ⁻¹(α))/(1−α)` — the mean loss beyond `VaR_α`, for a normal P&L.

    The **tail mean**, not a positive part. Derived from `E[Z | Z ≥ z] = φ(z)/(1−Φ(z))`, which is itself
    the integral `∫_z^∞ u·φ(u) du = φ(z)` divided by the tail mass — and that integral is what the oracle
    evaluates numerically, so the identity is tested rather than assumed.

    It is strictly above `VaR_α` whenever `σ > 0`, because `φ(z)/(1−Φ(z)) > z` for all `z`: the mean of a
    tail exceeds the point it begins at. That is asserted as a requirement rather than relied upon.
    """
    if stdev < 0.0:
        raise ValueError(f"a standard deviation is non-negative, got {stdev}")
    checked = _checked_alpha(alpha)
    return -mean + stdev * norm_pdf(inverse_norm_cdf(checked)) / (1.0 - checked)


def _checked_sample(pnl: Sequence[float], alpha: float) -> tuple[list[float], int]:
    """The loss sample, sorted ascending, with the count of tail observations beyond `VaR_α`."""
    if not pnl:
        raise ValueError(
            "a simulated risk measure needs at least one P&L observation: an empty sample has no "
            "quantile, and returning zero would read as 'no risk' -- a number, and the wrong one"
        )
    losses = sorted(-x for x in pnl)
    tail = int(round(len(losses) * (1.0 - _checked_alpha(alpha))))
    return losses, tail


def simulated_value_at_risk(pnl: Sequence[float], alpha: float) -> MonteCarloEstimate:
    """The empirical α-quantile of the loss, **carrying its simulation error** (§3.7).

    A quantile estimated from a sample is an estimate, so it is `100 ± 0.3` and not `100`. Its standard
    error is not a mean's: for the order statistic at level `α` it is
    `√(α(1−α)/n) / f(VaR)` — the spacing between neighbouring order statistics, which widens where the
    density thins. The density is taken from the sample itself (a difference of neighbouring order
    statistics) rather than assumed normal, since assuming normality here would make the SE agree with the
    parametric form by construction and the reduction's rate would then be read against a band derived
    from its own answer.

    The index is `⌈α·n⌉ − 1` on the ascending losses: the smallest observation that at least `1 − α` of
    the sample equals or exceeds.
    """
    losses, _ = _checked_sample(pnl, alpha)
    n = len(losses)
    index = min(n - 1, max(0, math.ceil(alpha * n) - 1))
    var = losses[index]

    # The order-statistic spread, estimated from the sample's own spacing near the quantile. A window
    # rather than one neighbour: a single spacing is itself an exponential draw and far too noisy to
    # divide by.
    window = max(1, int(round(0.02 * n)))
    low = max(0, index - window)
    high = min(n - 1, index + window)
    spread = losses[high] - losses[low]
    if spread <= 0.0 or n < 2:
        # A degenerate sample (every draw identical, or a single draw) has no spacing to measure. The
        # estimate is still the quantile; its error is zero, which is true rather than a fallback.
        return MonteCarloEstimate(mean=var, standard_error=0.0, n_samples=n)
    density = (high - low) / (n * spread)
    standard_error = math.sqrt(alpha * (1.0 - alpha) / n) / density
    return MonteCarloEstimate(mean=var, standard_error=standard_error, n_samples=n)


def simulated_expected_shortfall(pnl: Sequence[float], alpha: float) -> MonteCarloEstimate:
    """The mean of the losses beyond the empirical `VaR_α`, carrying its error.

    The tail mean's error **is** an ordinary standard error — but of the tail observations only, so it
    falls as `1/√(tail count)` rather than `1/√n`, which is why the ES converges visibly more slowly than
    the VaR and why the oracle asserts that separately instead of inferring it.

    Refuses a sample too small to have a tail at the requested level: with fewer than two observations
    beyond the quantile there is nothing to average and no spread to report, and an answer computed from
    one point would carry a zero error that reads as certainty.
    """
    losses, tail = _checked_sample(pnl, alpha)
    if tail < 2:
        raise ValueError(
            f"{len(losses)} observations leave {tail} beyond the {alpha:.4g} quantile: a tail mean "
            "needs at least two, or its error would read as zero and the estimate as certain"
        )
    beyond = losses[-tail:]
    mean = math.fsum(beyond) / tail
    variance = math.fsum((x - mean) ** 2 for x in beyond) / (tail - 1)
    return MonteCarloEstimate(
        mean=mean, standard_error=math.sqrt(variance / tail), n_samples=len(losses)
    )
