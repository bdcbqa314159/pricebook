"""The FX delta conventions and the delta<->strike map (L3). FX2, tranche 111.

**"Delta" alone names nothing in FX**, which is the whole content of this module. An equity option
has one numeraire, so it has one delta; an FX option has two numeraires and two possible premium
currencies, so the market quotes five deltas and a quote is meaningless until you know which. The
§3.2.6 duality is why it is exactly five and not an arbitrary list: a *percentage* delta under one
numeraire **is** a *pips* delta under the other, so the pips/percentage pair and the spot/forward
pair generate four, and the simple delta is the moneyness measure that sits between the two forward
deltas.

    (3.2)  pips spot            D_S;pips = w * DF_f * N(w d1)
    (3.3)  percentage spot      D_S;%    = D_S;pips - V/S0        [premium-adjusted]
                                         = w * (K/S0) * DF_d * N(w d2)      (§3.2.6)
    (3.4)  pips forward         D_F;pips = w * N(w d1)            = D_S;pips / DF_f
    (3.5)  percentage forward   D_F;%    = w * (K/F) * N(w d2)
    (3.6)  simple               D_simple = w * N(w d),  d = (d1 + d2) / 2

**Why L3 and not L1.** These are model-free *conversions* - no engine inversion, no reprice - which
puts them with the other model-free parameter machinery (§2). L1 is not available even in
principle: they need `N(.)` on Black's moneyness, and `black_delta` is L3, which L1 may not import.

**Why the percentage deltas use §3.2.6's closed form and not (3.3)'s difference.** The two are the
same quantity, and the difference form needs the option's *price*, which would make this module a
consumer of a pricer for a conversion that has a closed form. The test asserts both forms agree -
that is the §4 "an earlier derivation step is an independent check on the final one" oracle, and it
is available here precisely because the source gives the quantity twice.

**No `atmf_strike` function, deliberately (§6).** The ATMF strike *is* the forward, so `terms.rate`
already says it, and a one-line alias would be vocabulary with no second consumer. The ATMF identity
that is worth asserting - that ATMF is the delta-neutral strike for the *simple* delta - is a test,
not a function. If FX3's smile wants an ATM-convention selector, it arrives there, at a real
consumer.

Provenance:
  stock:  none
  source: CLARK-2011-FX (docs/references.md) ch 3 - §3.2 the law of many deltas, §3.2.6 the
          pips/percentage duality, §3.5 the ATM conventions (ATMF and the delta-neutral straddle)
  oracle: tests/L3/test_fx_delta.py - each convention transcribed pointwise from both renderings;
          the premium-adjustment identity (3.3) with its MAGNITUDE asserted; the two independent
          source expressions for the percentage spot delta cross-checked; the spot/forward relation
          as a requirement; the DNS strikes pinned by their DEFINING identity (3.8) rather than
          their closed forms, and against Clark's own worked numbers in BOTH exponent branches;
          the delta->strike round trip through an independent root-find; and the three convention
          degeneracies (premium-adjusted vs unadjusted, DNS vs ATMF, spot vs forward) each asserted
          separated AND demonstrated collapsing where the premise fails
  crosscheck: quantlib - QuantLib carries FX delta conventions and the ATM-strike calculators
          (`DeltaVolQuote`'s Spot/Fwd/PaSpot/PaFwd and `BlackDeltaCalculator`) - deferred to the
          optional QuantLib tier
  slice:  tranche 111 - FX2: the delta conventions and the delta<->strike map
"""

from __future__ import annotations

import math
from enum import Enum

from pricebook.foundation.distributions import norm_cdf, norm_pdf
from pricebook.foundation.solvers import bracketed_root
from pricebook.market.fx import FXForwardTerms
from pricebook.models.black import OptionDirection


class FXDeltaConvention(Enum):
    """Which delta a quote means. There is no default, and that is the point.

    Each member is a *market* convention, not an implementation choice: Clark's Table 3.1 lists
    which pairs quote in which, so the convention travels with the quote. An enum rather than a
    frozen value object because a convention carries no data of its own yet - what it carries is a
    rule, and the rule lives in the functions below. §6 decides at the second consumer (FX3's
    smile, where a quote arrives as `(tenor, delta, convention)`) whether it needs to become a
    bundle.
    """

    PIPS_SPOT = "pips_spot"
    PCT_SPOT = "pct_spot"
    PIPS_FORWARD = "pips_forward"
    PCT_FORWARD = "pct_forward"
    SIMPLE = "simple"

    @property
    def is_premium_adjusted(self) -> bool:
        """The percentage conventions are the premium-adjusted ones (§3.2.7).

        Named rather than left as a set-membership test at the call sites: *why* the percentage
        deltas differ is the premium adjustment, and a reader asking that question should find the
        answer attached to the thing, not reconstructed from a tuple.
        """
        return self in (FXDeltaConvention.PCT_SPOT, FXDeltaConvention.PCT_FORWARD)


def _moneyness(forward: float, strike: float, total_variance: float) -> tuple[float, float]:
    """`(d1, d2)` - Clark (2.68), the same pair `black_price` has used since tranche 5."""
    root = math.sqrt(total_variance)
    d1 = (math.log(forward / strike) + 0.5 * total_variance) / root
    return d1, d1 - root


def fx_delta(
    convention: FXDeltaConvention,
    terms: FXForwardTerms,
    strike: float,
    total_variance: float,
    kind: OptionDirection,
) -> float:
    """The option's delta in `convention`, per unit of base notional.

    `total_variance` is `V2 = sigma^2 T`, matching `black_price` - not `(sigma, T)`, for the reason
    that function gives: a total variance is not always a product.
    """
    if total_variance <= 0.0:
        raise ValueError(
            "a delta convention needs a positive total variance: at zero the moneyness is a step "
            f"and no delta-neutral strike exists, got {total_variance}"
        )
    omega = kind.omega
    forward, df_d, df_f = terms.rate, terms.df_domestic, terms.df_foreign
    d1, d2 = _moneyness(forward, strike, total_variance)

    if convention is FXDeltaConvention.PIPS_SPOT:
        return omega * df_f * norm_cdf(omega * d1)
    if convention is FXDeltaConvention.PIPS_FORWARD:
        return omega * norm_cdf(omega * d1)
    if convention is FXDeltaConvention.PCT_SPOT:
        return omega * (strike / terms.spot) * df_d * norm_cdf(omega * d2)
    if convention is FXDeltaConvention.PCT_FORWARD:
        return omega * (strike / forward) * norm_cdf(omega * d2)
    # the simple delta: `d` is the arithmetic mean of `d1` and `d2`, which is Clark's own note on
    # (3.6) and places it between the two forward deltas
    return omega * norm_cdf(omega * 0.5 * (d1 + d2))


def dns_strike(
    convention: FXDeltaConvention, terms: FXForwardTerms, total_variance: float
) -> float:
    """The delta-neutral straddle strike for `convention` - Clark §3.5.2, exact.

    `K_DNS` is defined by `delta(call, K) + delta(put, K) = 0` (3.8), and the source solves it
    analytically in each case. **Three distinct answers, not five**, because the discount factor in
    a spot delta is a constant factor in (3.8) and cancels - so a quote style's spot and forward
    branches share a strike:

        pips       N(d1) = N(-d1)  =>  K = F * exp(+V2/2)
        percentage N(d2) = N(-d2)  =>  K = F * exp(-V2/2)
        simple     N(d)  = N(-d)   =>  K = F          [= K_ATMF, §3.5.3]

    The sign of the exponent is the thing to get right and the two branches differ *only* in it,
    which is why the oracle pins both against Clark's worked numbers rather than one.
    """
    if total_variance <= 0.0:
        raise ValueError(
            "the delta-neutral strike needs a positive total variance: at zero every strike is "
            f"delta-neutral or none is, got {total_variance}"
        )
    if convention is FXDeltaConvention.SIMPLE:
        return terms.rate
    sign = -1.0 if convention.is_premium_adjusted else 1.0
    return terms.rate * math.exp(sign * 0.5 * total_variance)


#: How far out the strike bracket reaches, as a multiple of the forward. `1e-6` to `1e6` covers
#: every delta a market quotes with room to spare; the bound exists so an unreachable target is
#: refused in FX vocabulary below rather than failing inside the solver.
_STRIKE_BRACKET = 1.0e6


def premium_adjusted_peak_strike(terms: FXForwardTerms, total_variance: float) -> float:
    """The strike at which a **call's** premium-adjusted delta is greatest - the branch boundary.

    **Named surface because the delta->strike map is not single-valued without it** (§4's
    reachability rule: extract a buried step so a test can reach it). A premium-adjusted *call*
    delta is `(K/F) N(d2)`, which is `0` at both ends of the strike axis - `K/F -> 0` at one and
    `N(d2) -> 0` faster than `K/F` grows at the other - so it **rises to a maximum and falls back**.
    Every target below the maximum therefore has **two** strikes and every target above it has
    **none**, and an inverse that searched the whole axis would find whichever root its bracket
    happened to straddle.

    The market's quotes live on the **falling** branch, above this strike: a 25-delta call is out of
    the money, and on this tranche's fixture that is `K ~ 100` against a peak at `K ~ 70.6`. So the
    inverse brackets `[peak, far]` and the branch choice is a stated fact rather than an accident.

    **No closed form, and that is not a shortcut.** Differentiating `e^x N(d2)` in `x = ln(K/F)`
    gives the stationary condition `N(d2) sqrt(V2) = n(d2)`, which is transcendental in `d2`; it is
    monotone in `d2` though, so one bracketed root-find solves it exactly and the strike follows
    from `d2`'s definition. The *put* side needs none of this: its premium-adjusted delta is
    monotone in the strike (and **unbounded** - `-(K/F) N(-d2) -> -infinity`, so a `|delta| <= 1`
    assumption would be wrong there too).
    """
    root = math.sqrt(total_variance)

    def stationary(d2: float) -> float:
        return norm_cdf(d2) * root - norm_pdf(d2)

    # **The lower bound is DERIVED, not generous, and a generous one is wrong here.** `stationary`
    # is increasing in `d2`, so any bracket with a sign change would do in exact arithmetic - but
    # `N` and `n` both underflow to `0.0` below `d2 ~ -40`, where `stationary` is then **exactly
    # zero** and a root-finder legitimately reports a root. A first draft bracketed `[-40, 40]` and
    # returned that spurious root: a peak of `52196` against the true `70.62`, which pushed the
    # inverse's bracket off the branch entirely and refused every real target. (Caught by this
    # tranche's own round-trip oracle, which is what it is for.)
    #
    # The honest bound comes from the Gaussian tail: `N(d)/n(d) -> 1/|d|` as `d -> -infinity`, and
    # `stationary < 0` exactly when `N/n < 1/sqrt(V2)`, so any `|d2| > sqrt(V2)` is already on the
    # negative side. `-max(10, 2 sqrt(V2))` therefore straddles for every variance while staying
    # where the two densities are still representable.
    d2_peak = bracketed_root(stationary, -max(10.0, 2.0 * root), 40.0)
    return terms.rate * math.exp(-d2_peak * root - 0.5 * total_variance)


def _monotone_bracket(
    convention: FXDeltaConvention,
    terms: FXForwardTerms,
    total_variance: float,
    kind: OptionDirection,
) -> tuple[float, float]:
    """The strike interval on which `fx_delta` is monotone, so a root in it is THE root.

    Only one case is not already monotone over the whole axis: a premium-adjusted **call**, whose
    peak `premium_adjusted_peak_strike` locates. Everything else is monotone in the strike across
    the bracket - the pips and simple deltas because `N(.)` is, the premium-adjusted put because its
    `K/F` factor and its `N(-d2)` both move the same way.
    """
    lo, hi = terms.rate / _STRIKE_BRACKET, terms.rate * _STRIKE_BRACKET
    if convention.is_premium_adjusted and kind.omega > 0.0:
        lo = premium_adjusted_peak_strike(terms, total_variance)
    return lo, hi


def strike_from_delta(
    convention: FXDeltaConvention,
    terms: FXForwardTerms,
    delta: float,
    total_variance: float,
    kind: OptionDirection,
) -> float:
    """The strike whose `convention` delta is `delta` - the inverse of `fx_delta`.

    **A root-find, not an algebraic rearrangement, and that is deliberate.** Three of the five
    conventions invert in closed form, but the percentage ones carry `K` both inside `N(w d2)` and
    as a factor, so they have no elementary inverse at all. One root-find for all five keeps a
    single code path - and it makes the round-trip oracle **non-telescoping** (§4): an algebraic
    inverse would share its reading of the convention with the forward map, so the round trip could
    not catch an error they held in common.

    Refuses an unreachable target in **FX vocabulary** before the solver sees it, naming which bound
    was hit: a magnitude beyond the convention's range and a sign contradicting the option's
    direction are different mistakes, and a caller told only "no root" cannot tell them apart.
    """
    omega = kind.omega
    if delta == 0.0 or math.copysign(1.0, delta) != math.copysign(1.0, omega):
        # The direction is named from `omega`, not from `kind.name`: `OptionDirection` is a Protocol
        # declaring `omega` and nothing else (§6 - it depends on the shared SHAPE, not on any one
        # product's enum), so reading an enum member's name here would be reaching for something the
        # contract does not promise. pyright said so; the fix is the message, not a suppression (§7).
        direction = "call" if omega > 0.0 else "put"
        raise ValueError(
            f"a {direction}'s {convention.value} delta has the sign of omega={omega:+.0f}, "
            f"so {delta} cannot be one of its deltas - check the sign convention of the quote"
        )

    # The branch a quote lives on, not the whole strike axis -- see `_monotone_bracket`, and
    # `premium_adjusted_peak_strike` for the one convention/direction pair that needs it.
    lo, hi = _monotone_bracket(convention, terms, total_variance, kind)

    def excess(strike: float) -> float:
        return fx_delta(convention, terms, strike, total_variance, kind) - delta

    if excess(lo) * excess(hi) > 0.0:
        # The reachable magnitude is read off the bracket, which is why the bracket has to be the
        # monotone one: on the full axis a premium-adjusted call's delta is ~0 at BOTH ends, so
        # this bound would report zero and refuse every target.
        reachable = max(
            abs(fx_delta(convention, terms, lo, total_variance, kind)),
            abs(fx_delta(convention, terms, hi, total_variance, kind)),
        )
        raise ValueError(
            f"a {convention.value} delta of {delta} exceeds what this market can produce "
            f"(at most {reachable:.6f} in magnitude at a forward of {terms.rate}): no strike has "
            "it, so there is nothing to solve for"
        )
    return bracketed_root(excess, lo, hi)
