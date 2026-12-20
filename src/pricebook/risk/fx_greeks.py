"""The FX vanilla's analytic greeks (L5). FX4, tranche 114 — the coverage-map filler.

Greeks were **equity-only** in `docs/STATUS.md`, so 1.0's "risk a position for the asset classes a
desk trades" was unmet on the greek axis however general the framework was. This closes that gap, and
the structural claim is the one that matters: **R2's greek framework carries to a two-rate instrument
untouched.** Every greek here is oracled against `risk/finite_difference.py:finite_difference_greek`
**reused with no modification at all** — same function, same `Bump` protocol, an FX product and a GK
model passed straight in. That it differences a two-rate instrument correctly is the proof R2 is not
equity-shaped.

**The dual rho is the structure FX adds, and it has no equity analogue.** `r_d` reaches the price by
**discounting**; `r_f` reaches it by entering the **forward** through covered-interest parity. Two
channels, two numbers — opposite in sign for a call — which a single-rate instrument cannot exhibit
and no equity oracle can test. It is also why `risk/bumps.py` gained `currency_curve_bump`: the
existing `curve_bump` moves every curve together, which would make both rhos measure one parallel
shift.

**Source: `WYSTUP-2006-FX` ch 1, and that is a correction to the tranche spec.** The spec named
`CLARK-2011-FX` ch 2 for the greek closed forms; **Clark ch 2 does not contain them** — §§2.1-2.12 are
the model, the derivation, the valuation of Europeans, the law of one price, the term structure,
Breeden-Litzenberger and digitals, and the book's only greeks material is ch 10.7 ("A Note on
Multicurrency Greeks"). Wystup §1.2.3 carries every greek needed in exactly the `(r_d, r_f, tau, phi)`
dual-rate form — which `docs/references.md` already recorded of it ("Ch 1 (FX Options) covers the
greeks"), so the register's own second FX source was the right one all along. Citing it here is its
first build, flipping it to `worked-from`.

The transcribed forms, per unit of **base** notional (`x` spot, `K` strike, `tau` years, `phi = ±1`):

    (1.10)  spot delta      dv/dx     =  phi * DF_f * N(phi d+)
    (1.13)  gamma           d2v/dx2   =  DF_f * n(d+) / (x sigma sqrt(tau))
    (1.18)  vega            dv/dsigma =  x * DF_f * sqrt(tau) * n(d+)
    (1.21)  rho domestic    dv/dr_d   =  phi * K * tau * DF_d * N(phi d-)
    (1.22)  rho foreign     dv/dr_f   = -phi * x * tau * DF_f * N(phi d+)

Reconciled across both renderings (§4): `-layout` mangles the `d±` definition into a garbled
fraction while `-raw` gives it cleanly as `d± = [ln(f/K) ± sigma^2 tau / 2] / (sigma sqrt(tau))` —
the same moneyness `black_price` has used since T5. The greeks themselves agreed verbatim between
renderings, (1.21) and (1.22) included.

**Why these are transcribed rather than composed from `black_delta`/`black_gamma`/`black_vega`.**
Those are verified since T5, so composing them would make the oracle restate the code under test; the
tranche's actual content is the **two-rate adjustment** — that a spot delta carries `DF_f` and gamma
carries it over `x sigma sqrt(tau)` — and that is what the pointwise oracle must examine (§4's
independence rule, applied to a reuse rather than a reference).

**Invariant 6 is a PV-0 regime here too.** A settled option has no sensitivity to anything, and the
guard runs before any market lookup, so a settled trade needs no FX data at all.

Provenance:
  stock:  none
  source: WYSTUP-2006-FX (docs/references.md) ch 1 §1.2.3 (the greeks) and §1.2.4 (the identities,
          of which (1.29) `x DF_f n(d+) = K DF_d n(d-)` is the FX form of the identity that makes
          vega equal for a call and a put); CLARK-2011-FX ch 2 for the GK price the greeks
          differentiate (FX1's, verified there)
  oracle: tests/L5/test_fx_greeks.py - each greek pointwise against an independent transcription;
          R2.1's `finite_difference_greek` REUSED UNCHANGED as the companion, converging at the
          measured second-order rate (the T25/R2 detector) with gamma honouring T100's
          expansion-order regime; the DUAL RHO distinct in sign and magnitude from two independent
          single-currency curve bumps, with the premise that one currency's bump leaves the other
          curve alone; the spot delta agreeing with FX2's pips-spot `fx_delta` (two books, two code
          paths, one quantity); put-call parity differentiated on every greek; Wystup's identity
          (1.29); and invariant 6 on a straddling, in-the-money fixture
  crosscheck: quantlib AnalyticEuropeanEngine's greeks on a GarmanKohlagenProcess (delta/gamma/vega
          and the two rhos) - deferred to the optional QuantLib tier
  slice:  tranche 114 - FX4: the first non-equity analytic greek set
"""

from __future__ import annotations

import math

from pricebook.foundation.distributions import norm_cdf, norm_pdf
from pricebook.foundation.results import PricingFailure
from pricebook.foundation.time_measure import is_historical
from pricebook.market.fx import FXForwardTerms, fx_forward_terms
from pricebook.models.garman_kohlhagen import GarmanKohlhagenModel
from pricebook.products.fx_vanilla import FXVanillaOption


def _state(
    product: FXVanillaOption, model: GarmanKohlhagenModel
) -> tuple[FXForwardTerms, float, float, float] | None:
    """`(terms, d+, d-, years)` — the quantities every greek below shares.

    Returns `None` for a **settled** option, which is invariant 6: the caller turns that into a zero
    rather than a failure, because a settled trade is not an unpriceable one (§3.6). Computed before
    any market lookup, so an expired trade needs no FX data at all.
    """
    market = model.market
    if is_historical(product.expiry, market.valuation_date):
        return None
    terms = fx_forward_terms(market, product.pair, product.expiry)
    years = market.curves.discount(product.pair.quote).time_measure.year_fraction(product.expiry)
    root = model.volatility * math.sqrt(years)
    d_plus = (math.log(terms.rate / product.strike) + 0.5 * root * root) / root
    return terms, d_plus, d_plus - root, years


def _greek(product: FXVanillaOption, model: GarmanKohlhagenModel, formula) -> float | PricingFailure:
    """Shared shape: refuse as a value, zero for a settled option, else the formula, scaled.

    Factored because five greeks share it exactly — the §6 rule-of-two met five times over — and
    because the alternative is five copies of an invariant-6 guard, which is the duplicated-guard
    coverage gap T30 recorded (count the copies of a guard, not just the values).
    """

    try:
        state = _state(product, model)
    except KeyError as exc:
        # The FX1 convention, not a widened catch: `market/fx.py` raises on a missing spot or curve
        # because "an FX forward with an assumed spot is a wrong number that looks like a right one",
        # and the CONSUMER turns that into a value (§3.4). `engine/fx_vanilla.py` does exactly this.
        #
        # Deliberately NOT `bumps.refusal_as_value`: that helper catches `CurveNotBumpable` and
        # nothing else, and its own docstring records that widening it survived the whole suite -- a
        # narrowness with an oracle behind it. These greeks are closed forms that bump nothing, so no
        # bump refusal can arise here and reaching for that helper would only blur what it guards.
        return PricingFailure(f"cannot risk the {product.pair.name} option: {exc}")
    if state is None:
        return 0.0
    terms, d_plus, d_minus, years = state
    return product.notional.amount * formula(terms, d_plus, d_minus, years)


def fx_vanilla_delta(
    product: FXVanillaOption, model: GarmanKohlhagenModel
) -> float | PricingFailure:
    """`dPV/dx` — Wystup (1.10), the **spot** delta, which carries the FOREIGN discount factor.

    `DF_f * N(phi d+)`, not a bare `N(phi d+)`: the chain rule brings `dF/dx = DF_f / DF_d` and the
    price's own `DF_d` cancels it to `DF_f`. This is exactly FX2's pips-spot `fx_delta`, reached from
    a different book by different code — oracle 4 asserts the two agree.
    """
    return _greek(
        product,
        model,
        lambda terms, d_plus, _d_minus, _years: (
            product.kind.omega * terms.df_foreign * norm_cdf(product.kind.omega * d_plus)
        ),
    )


def fx_vanilla_gamma(
    product: FXVanillaOption, model: GarmanKohlhagenModel
) -> float | PricingFailure:
    """`d2PV/dx2` — Wystup (1.13). Direction-free: a call and a put share it (parity is linear in
    spot), which oracle 5 asserts rather than assumes."""
    return _greek(
        product,
        model,
        lambda terms, d_plus, _d_minus, years: (
            terms.df_foreign
            * norm_pdf(d_plus)
            / (terms.spot * model.volatility * math.sqrt(years))
        ),
    )


def fx_vanilla_vega(product: FXVanillaOption, model: GarmanKohlhagenModel) -> float | PricingFailure:
    """`dPV/dsigma` — Wystup (1.18), per unit of volatility (not per vol point).

    Also direction-free, and the reason is Wystup's identity (1.29) `x DF_f n(d+) = K DF_d n(d-)` —
    the FX form of the identity T34's hybrid finding turned on. Oracle 5 asserts the equality and the
    identity test pins the reason.
    """
    return _greek(
        product,
        model,
        lambda terms, d_plus, _d_minus, years: (
            terms.spot * terms.df_foreign * math.sqrt(years) * norm_pdf(d_plus)
        ),
    )


def fx_vanilla_rho_domestic(
    product: FXVanillaOption, model: GarmanKohlhagenModel
) -> float | PricingFailure:
    """`dPV/dr_d` — Wystup (1.21). The **discounting** channel.

    `phi K tau DF_d N(phi d-)`. Positive for a call: a higher domestic rate lifts the covered-interest
    forward faster than it discounts the payoff away.
    """
    return _greek(
        product,
        model,
        lambda terms, _d_plus, d_minus, years: (
            product.kind.omega
            * product.strike
            * years
            * terms.df_domestic
            * norm_cdf(product.kind.omega * d_minus)
        ),
    )


def fx_vanilla_rho_foreign(
    product: FXVanillaOption, model: GarmanKohlhagenModel
) -> float | PricingFailure:
    """`dPV/dr_f` — Wystup (1.22). The **forward** channel, and the greek with no equity analogue.

    `-phi x tau DF_f N(phi d+)`. Negative for a call, opposite in sign to the domestic rho, because
    a higher foreign rate *lowers* the forward: the two rates enter the price through genuinely
    different routes, which is the whole content of the dual rho.
    """
    return _greek(
        product,
        model,
        lambda terms, d_plus, _d_minus, years: (
            -product.kind.omega
            * terms.spot
            * years
            * terms.df_foreign
            * norm_cdf(product.kind.omega * d_plus)
        ),
    )
