"""Greeks of a Monte-Carlo estimate (L5), banded by the paths they came from. R2.3.

A greek of an estimate is `value ± SE`, and the whole content of this module is **which** SE — because
there are two candidates and they differ by a factor of 78.

**What the aggregate interface gives, and what it cannot.** `PricingResult` carries a price and its
standard error, not the paths behind them. Differencing two of them gives the greek's **mean exactly**:
the difference of the means is the mean of the differences, an identity rather than an approximation.
Its **band** is another matter. Under common random numbers the two bump legs are almost perfectly
correlated, so

    SE(up − down)  ≪  SE(up) + SE(down)

and the sum is the only bound an aggregate-only interface can justify. Measured on tranche 91's
fixture, that bound is **77.9×** the true paired standard error: it reports a delta of 0.59 as
`± 0.37`, a 63% band on a number known to 0.8%. So the generic framework reports the exact mean with
the conservative band *labelled as an upper bound*, and this module reports the real one — computed
from the per-path differences the greek actually consumed. That distinction is T17's point exactly:
a band must come from the paths the number came from.

**On the source this tranche was expected to cite.** The spec pre-authorised flipping the shelved
Monte-Carlo reference to `worked-from` here. It is **not** cited, because it was not read: nothing in
this module is built from it, the asymptotic-normality claim behind reading a standard error as a
confidence interval is textbook CLT, and the tree's own `foundation.mc_estimator` already owns it.
§7's `worked-from` means held **and** built against, so citing it would launder an unread source into
the register — the §5 error one level up (our own specs are not an authority either). The references
gate caught the attempt, which is the §7 argument for gating a discipline rather than restating it.

**The cost is genericity, and that is the open design question** (raised at build rather than
settled): reaching the per-path samples means reaching past `dispatch` into the model's own payoff
generator, so this function knows it is pricing a Black vanilla by simulation. The generic framework
risks any priceable and cannot band an MC one usefully; this bands one engine properly. Whether a
path-aware engine interface is worth building — a second consumer would justify it under §6 — is a
ruling, not an implementation detail.

**Common random numbers are automatic here, which is worth stating because it is load-bearing.** The
stream comes from `UniformSource(seed=config.seed)` and nothing else, so two calls with one config
consume bit-identical draws whatever the forward is. The oracle asserts that equality directly: a
variance-ratio test would pass even on a partly-broken pairing, since an engine seeding from something
that *moved* with the bump would still reduce variance somewhat while the band silently inflated.

**And CRN is not variance reduction in the decorative sense — it is what makes a small bump usable at
all.** Measured across a thousandfold range of `h`: with shared draws the band moves by **0.8%**,
because the per-path difference converges to the *pathwise derivative*, a bounded quantity for this
Lipschitz payoff (JÄCKEL §11.5, observed rather than cited). With independent draws the band grows
**exactly as `1/h`** — a thousandfold smaller bump, a thousandfold wider band. That is why this greek
needs no sound-`h` regime, where every other factor in the arc did: there is no small-`h` penalty to
trade against truncation.

Provenance:
  stock:  none — architecture-first
  source: CLAUDE.md §3.7 (an estimate carries its error) and §4's T17 clause (a band from the same
          paths as the number); `JAECKEL-2002` ch 11 — §11.3 for the common-random-numbers argument
          and §11.5 for why a Lipschitz payoff's paired difference has bounded variance as the bump
          shrinks, which is the behaviour measured here
  oracle: tests/L5/test_mc_estimate_greeks.py — convergence to the ANALYTIC greek inside 4·SE, the
          paired-versus-naive band factor measured, the draws asserted bit-identical with the
          independent-seed blow-up as its companion, the root-N rate, and agreement with the
          pre-existing pathwise estimator
  crosscheck: none — `risk.sensitivities`' pathwise delta is the independent second method, in-tree
  slice:  tranche 91 — R2.3, greeks of a Monte-Carlo estimate
"""

from __future__ import annotations

import math
from dataclasses import replace

from pricebook.foundation.mc_estimator import MonteCarloEstimate, estimate
from pricebook.foundation.results import PricingFailure
from pricebook.foundation.time_measure import is_historical
from pricebook.market.bump import bumped_equity_spot
from pricebook.market.equity import dividend_forward
from pricebook.models.black_mc import MonteCarloConfig, black_mc_payoffs
from pricebook.models.equity_black_mc import EquityBlackMonteCarloModel
from pricebook.products.equity_option import EuropeanEquityOption


def paired_mc_spot_greek(
    product: EuropeanEquityOption,
    model: object,
    size: float,
    down_seed: int | None = None,
) -> MonteCarloEstimate | PricingFailure:
    """`∂PV/∂S` by a central difference on **paired** paths, with the band of those differences.

    `down_seed` exists only so the oracle can **break** the pairing deliberately and show that the
    control is load-bearing: with independent seeds the greek stays unbiased while its band inflates
    ~55×, a failure no mean-checking oracle could see (the T15 "assert the wrong variant fails"
    shape). Production never passes it, and defaulting it to `None` keeps the paired behaviour the
    only one a caller gets by accident.
    """
    if not math.isfinite(size) or size == 0.0:
        raise ValueError(f"a bump size must be finite and non-zero, not {size}")
    if not isinstance(model, EquityBlackMonteCarloModel):
        return PricingFailure(
            f"{type(model).__name__} does not price by Monte-Carlo, so there are no paths to pair — "
            "an exact pricer's greek has no sampling error, and reporting a zero band for it would "
            "claim a measured certainty rather than an exact one"
        )

    market = model.market
    if is_historical(product.expiry, market.valuation_date):
        return MonteCarloEstimate(mean=0.0, standard_error=0.0, n_samples=model.config.paths)

    underlying = market.equities.get(product.asset)
    if underlying is None:
        return PricingFailure(
            f"no equity data for {product.asset.ticker} in the snapshot, so its greeks are unknown "
            "rather than zero"
        )
    try:
        discount = market.curves.discount(product.notional.currency)
    except KeyError as exc:
        return PricingFailure(f"cannot differentiate the simulated equity option: {exc}")

    years = discount.time_measure.year_fraction(product.expiry)
    variance = model.volatility * model.volatility * years
    scale = discount.df(product.expiry) * product.notional.amount

    # The bump goes through the L1 primitive and the forward through its owning function, so the two
    # legs differ in exactly what a spot bump changes and nothing else.
    up_market = bumped_equity_spot(market, product.asset, size)
    down_market = bumped_equity_spot(market, product.asset, -size)
    up_forward = dividend_forward(up_market.equities[product.asset], product.expiry, discount)
    down_forward = dividend_forward(down_market.equities[product.asset], product.expiry, discount)

    config = model.config
    down_config = config if down_seed is None else _reseeded(config, down_seed)
    up = black_mc_payoffs(up_forward, product.strike, variance, product.kind, config)
    down = black_mc_payoffs(down_forward, product.strike, variance, product.kind, down_config)

    denominator = 2.0 * size
    return estimate([scale * (u - d) / denominator for u, d in zip(up, down)])


def _reseeded(config: MonteCarloConfig, seed: int) -> MonteCarloConfig:
    """The same config under a different seed — for the oracle that breaks the pairing on purpose."""
    return replace(config, seed=seed)
