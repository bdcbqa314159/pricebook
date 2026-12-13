"""The FX market smile: market strangle, risk reversal, and the recovery (L3). FX3, tranche 112.

The market does not quote a volatility per strike. It quotes **three numbers per tenor** - the ATM
volatility, a 25-delta **risk reversal** (the skew) and a 25-delta **market strangle** (the
convexity) - and this module recovers a smile from them, so any struck FX option can be priced off
what the market actually said. FX2 built the delta<->strike map; this is what that map exists for.

**Market strangle vs smile strangle - the distinction the module turns on (Clark §3.6 vs §3.7).**
The **market strangle** is a *price* convention: one quoted vol `sigma_MS` fixes two strikes (the
25-delta strikes at `sigma_ATM + sigma_MS`) and a strangle **price** at that single vol. The **smile
strangle** `sigma_SS` is the vol the recovered smile must carry so that, evaluated at the smile's
**own** 25-delta strikes, it reprices that price. They are different objects - 0.950% against
0.9471% on Clark's EURUSD 1Y - and coincide only when the risk reversal is zero (§3.7). Returning
one for the other is the classic FX error, and it is what the oracle set is built to kill.

**A source defect this module had to rule, and §4 is why it was catchable.** Clark's (3.22) prints

    delta(x) = N(x / (sigma_0 sqrt(T)))              [as printed, in BOTH renderings]

and both `-raw` and `-layout` carry it identically, so transcription-independence is powerless -
precisely the misprint-in-the-source case §4 names. But the printed form is **incomplete**:
condition (3.17) requires `sigma_X(K_ATM) = sigma_ATM`, and the same paragraph sets
`sigma_0 = exp(c_0)`, so that identity holds **only if `delta` vanishes at the ATM strike**. The
reading is therefore

    delta(x) = N(x / (sigma_0 sqrt(T))) - N(x_ATM / (sigma_0 sqrt(T)))

- the simple delta measured **from its ATM value**. The requirement ruled it, not taste, and the
proof is Clark's own printed `c_0 = -1.701005`, which **is** `ln(0.1825) = ln(sigma_ATM)` to six
decimals - true only under the centred reading. Under the form as printed, the same coefficients
return 22.19% at the ATM strike against a printed 18.25%, and no coefficient triple reproduces
Table 3.5 at all.

**The recovery is simpler than §3.7.1's nested optimiser, and faithfully so.** Clark describes an
inner least-squares fit inside an outer loop on `sigma_SS`. But given `sigma_SS`, conditions (3.17),
(3.19) and (3.20) **determine the three smile volatilities outright**

    sigma_25C = sigma_ATM + sigma_SS + RR/2 ,   sigma_25P = sigma_ATM + sigma_SS - RR/2

and (3.14) then gives each smile strike directly from FX2's `strike_from_delta`. Three (strike, vol)
points and three coefficients is an **exact** interpolation, not a least-squares problem - so the
inner optimiser collapses to a 2x2 solve and only the outer root-find on `sigma_SS` remains. The
conditions are satisfied by construction rather than minimised, which is strictly stronger.

**Why L3.** A model-free calibration: market quotes in, smile parameters out, repricing the strangle
through `black_price` **directly**. Had it inverted the GK *engine* it would be L4 by §2's
engine-inversion rule (the JY-to-a-floor-strip precedent); it does not, so it sits with FX2.

Provenance:
  stock:  none
  source: CLARK-2011-FX (docs/references.md) ch 3.6-3.9 - the market strangle (§3.6), the smile
          strangle and risk reversal (§3.7), the recovery algorithm (§3.7.1), and the
          polynomial-in-delta interpolation (§3.9); the EURUSD 1Y worked example and Tables 3.5/3.6
  oracle: tests/L3/test_fx_smile.py - Clark's worked example as the non-telescoping anchor (the
          smile strikes, the five Table 3.5 volatilities, the coefficients, and Table 3.6's strangle
          prices); the risk-reversal and smile-strangle identities asserted as VALUES with their
          magnitudes (T43); market strangle != smile strangle measured, with Clark's own RR = 0
          collapse as the companion (T17); the zero-quote reduction to FX1's flat-vol GK with a
          non-flat companion; and the recovery's uniqueness proved from the MONOTONICITY of the
          reprice mismatch, with each refusal naming which bound it hit
  crosscheck: quantlib - QuantLib's FX smile section (`BlackVolSurface` / the delta-space smile
          sections of its FX documentation) - deferred to the optional QuantLib tier
  slice:  tranche 112 - FX3: the market smile and the smile-strangle recovery
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from pricebook.foundation.distributions import norm_cdf
from pricebook.foundation.solvers import bracketed_root
from pricebook.market.fx import FXForwardTerms
from pricebook.models.black import OptionDirection, black_price
from pricebook.models.fx_delta import FXDeltaConvention, dns_strike, fx_delta, strike_from_delta
from pricebook.products.fx_vanilla import FXOptionKind

#: The delta the smile is quoted at. 25 is the market's standard wing; 10-delta quotes exist and
#: Clark notes (§3.7) that conditions (3.13)/(3.15) apply "in the exact same way" to them - so the
#: generalisation is a parameter when a second quote point pulls it, not now (§6).
_WING_DELTA = 0.25

#: The band the smile strangle is searched over. `sigma_SS` is a volatility *premium* over the ATM
#: vol, so a realistic one is tens of basis points; 50 percentage points is far past anything a
#: market quotes and exists only so an unrepriceable quote is refused in domain vocabulary rather
#: than failing inside the solver.
_SMILE_STRANGLE_CEILING = 0.50

#: The floor keeps both 25-delta wing volatilities at **at least this fraction of the ATM vol**, and
#: it is a *measured* bound, not a tidy one. Two things force it. A floor clamped at `sigma_SS >= 0`
#: excludes the exact root of the degenerate quote (`RR = 0`, `sigma_MS = 0` recovers
#: `sigma_SS = 0` exactly), so the floor must admit **negative** smile strangles - a concave smile is
#: a real thing. But as a wing volatility approaches zero its strike collapses onto the ATM strike,
#: the two delta coordinates coincide, and the quadratic through three points stops being
#: determined. A tenth of the ATM vol is comfortably below any quoted smile strangle and comfortably
#: above that collapse.
#:
#: **Half, measured.** The reprice mismatch is monotone - which is what makes the root unique - only
#: while the wings are a material fraction of the ATM vol. Swept on Clark's EURUSD quote it rises
#: monotonically from about `sigma_SS = -12%` upward and then *turns*, reading `+2.39` at `-16%`
#: against `-7.9e-03` at zero, because as the wing vols collapse the quadratic through the three
#: points becomes wildly convex and extrapolates enormous volatilities at the market-strangle
#: strikes (which sit outside the smile's own 25-delta strikes). At `-12%` the wings are ~34% of the
#: ATM vol, so a half-ATM floor sits comfortably inside the monotone region while still admitting
#: `sigma_SS = 0` (the degenerate quote's exact root) and every quote a market produces.
_MIN_WING_FRACTION = 0.5


@dataclass(frozen=True)
class FXSmileQuotes:
    """What the market quotes for one tenor: the ATM vol, the risk reversal, and the market strangle.

    Three fields, which is the whole of a tenor's smile in FX - and the reason this is a bundle
    rather than three arguments is §7: the recovery needs all three plus the forward terms, the year
    fraction and the convention, which is six before anything is computed.

    `risk_reversal` is `sigma_25C - sigma_25P` (Clark's `phi_RR = +1`). The opposite sign convention
    exists per pair (3.15), and a pair that quotes the other way negates the quote **before** it
    reaches here: a convention flag on the data would let a wrong-signed quote through silently,
    while one definition cannot.
    """

    atm_volatility: float
    risk_reversal: float
    market_strangle: float

    def __post_init__(self) -> None:
        if not self.atm_volatility > 0.0:
            raise ValueError(
                "the ATM volatility must be positive - the smile's level is `exp(c0)` built from "
                f"it, so a non-positive one has no smile to parameterise, got {self.atm_volatility}"
            )
        if not math.isfinite(self.risk_reversal) or not math.isfinite(self.market_strangle):
            raise ValueError(
                f"the risk reversal and market strangle must be finite, got "
                f"{self.risk_reversal} and {self.market_strangle}"
            )


@dataclass(frozen=True)
class FXSmile:
    """A recovered smile: `sigma_X(K) = exp(c0 + c1 d(K) + c2 d(K)^2)` with `d` the ATM-centred
    simple delta (Clark (3.21)-(3.22), as ruled in this module's docstring).

    Five fields, at §7's limit. The coefficients are one tuple rather than three because they are
    one object - a polynomial. **The forward terms and the convention are both constitutive, which a
    first draft got wrong**: it carried a bare `forward` on the reasoning that "a volatility curve
    does not discount", and that is true of `volatility()` but false of `strike_at_delta()` - Clark
    (3.14) asks for the strike whose delta is 25 *in the quoted convention*, and a pips **spot**
    delta carries the foreign discount factor. Dropping it silently answered the forward-delta
    question instead and returned 1.5498 where Clark prints 1.5410. A smile that cannot say which
    delta its wings are quoted at is not a smile anyone can requote.
    """

    coefficients: tuple[float, float, float]
    terms: FXForwardTerms
    years: float
    atm_strike: float
    convention: FXDeltaConvention

    @property
    def atm_volatility(self) -> float:
        """`exp(c0)`, which the centring makes exactly `sigma_X(K_ATM)` - condition (3.17)."""
        return math.exp(self.coefficients[0])

    @property
    def smile_strangle(self) -> float:
        """`(sigma_25C + sigma_25P)/2 - sigma_ATM` - Clark (3.16)/(3.20), recomputed from the curve.

        Derived rather than stored: a stored copy could disagree with the polynomial it came from,
        and the identity (3.20) is exactly what a test should be able to interrogate.
        """
        call = self.volatility(self.strike_at_delta(_WING_DELTA, FXOptionKind.CALL))
        put = self.volatility(self.strike_at_delta(_WING_DELTA, FXOptionKind.PUT))
        return 0.5 * (call + put) - self.atm_volatility

    def _delta_coordinate(self, strike: float) -> float:
        """`d(K)` - the simple delta at `sigma_0`, measured from its value at the ATM strike."""
        scale = self.atm_volatility * math.sqrt(self.years)
        here = norm_cdf(math.log(self.terms.rate / strike) / scale)
        at_atm = norm_cdf(math.log(self.terms.rate / self.atm_strike) / scale)
        return here - at_atm

    def volatility(self, strike: float) -> float:
        """`sigma_X(K)` - the interpolated volatility at `strike`."""
        if not strike > 0.0:
            raise ValueError(f"a strike must be positive, got {strike}")
        c0, c1, c2 = self.coefficients
        d = self._delta_coordinate(strike)
        return math.exp(c0 + c1 * d + c2 * d * d)

    def strike_at_delta(self, delta: float, kind: OptionDirection) -> float:
        """The strike whose delta is `delta` **under this smile** - Clark (3.14).

        Implicit, and that is the subtlety Clark flags: the delta at a strike depends on the
        volatility there, which depends on the strike. So this is a root-find over the composition,
        not a call into FX2's `strike_from_delta` at a fixed vol - which would answer a different
        question and is exactly the conflation (3.14) warns about.
        """
        omega = kind.omega

        def excess(strike: float) -> float:
            variance = self.volatility(strike) ** 2 * self.years
            return fx_delta(self.convention, self.terms, strike, variance, kind) - (
                omega * abs(delta)
            )

        lo, hi = self.terms.rate / 100.0, self.terms.rate * 100.0
        if excess(lo) * excess(hi) > 0.0:
            raise ValueError(
                f"no strike on this smile has a {delta} delta: the smile's own delta range does not "
                "contain it, so there is nothing to solve for"
            )
        return bracketed_root(excess, lo, hi)


def market_strangle_strikes(
    quotes: FXSmileQuotes,
    terms: FXForwardTerms,
    years: float,
    convention: FXDeltaConvention,
) -> tuple[float, float]:
    """`(K_25P_MS, K_25C_MS)` - Clark (3.9)/(3.11), the strikes at `sigma_ATM + sigma_MS`.

    **Fully determined by the quotes and independent of any smile**, which is the property §3.7
    leans on: these strikes do not move as the smile is refitted, which is what makes the outer
    root-find on `sigma_SS` well posed at all.
    """
    variance = (quotes.atm_volatility + quotes.market_strangle) ** 2 * years
    return (
        strike_from_delta(convention, terms, -_WING_DELTA, variance, FXOptionKind.PUT),
        strike_from_delta(convention, terms, +_WING_DELTA, variance, FXOptionKind.CALL),
    )


def market_strangle_price(
    quotes: FXSmileQuotes,
    terms: FXForwardTerms,
    years: float,
    convention: FXDeltaConvention,
) -> float:
    """`V_target` - Clark (3.10): the strangle priced at the **single** market-strangle volatility.

    This is the price the recovered smile must reproduce at those same two strikes, and the whole
    content of the market-strangle convention: one vol, two strikes, one price.
    """
    put_strike, call_strike = market_strangle_strikes(quotes, terms, years, convention)
    variance = (quotes.atm_volatility + quotes.market_strangle) ** 2 * years
    return terms.df_domestic * (
        black_price(terms.rate, put_strike, variance, FXOptionKind.PUT)
        + black_price(terms.rate, call_strike, variance, FXOptionKind.CALL)
    )


def _smile_at(
    smile_strangle: float,
    quotes: FXSmileQuotes,
    terms: FXForwardTerms,
    years: float,
    convention: FXDeltaConvention,
) -> FXSmile:
    """The smile implied by a *candidate* `sigma_SS` - steps 1, 2 and 6 of Clark's §3.7.1 algorithm.

    Conditions (3.17), (3.19) and (3.20) determine the three volatilities outright, and (3.14) gives
    their strikes, so the three coefficients follow from an exact 2x2 solve: `c0 = ln(sigma_ATM)` by
    the centring, and the two wing conditions fix `c1` and `c2`.
    """
    half_skew = 0.5 * quotes.risk_reversal
    vol_call = quotes.atm_volatility + smile_strangle + half_skew
    vol_put = quotes.atm_volatility + smile_strangle - half_skew
    if min(vol_call, vol_put) <= 0.0:
        raise ValueError(
            f"a risk reversal of {quotes.risk_reversal} against an ATM volatility of "
            f"{quotes.atm_volatility} makes a 25-delta wing volatility non-positive "
            f"({min(vol_call, vol_put)}): no smile of this family exists, so there is nothing to "
            "recover"
        )

    atm_strike = dns_strike(convention, terms, quotes.atm_volatility**2 * years)
    call_strike = strike_from_delta(
        convention, terms, +_WING_DELTA, vol_call * vol_call * years, FXOptionKind.CALL
    )
    put_strike = strike_from_delta(
        convention, terms, -_WING_DELTA, vol_put * vol_put * years, FXOptionKind.PUT
    )

    # `c0` is fixed by the centring: `d(K_ATM) = 0`, so `sigma_X(K_ATM) = exp(c0)` and (3.17) holds
    # exactly rather than being fitted. The wings then give a 2x2 linear system in `(c1, c2)`.
    c0 = math.log(quotes.atm_volatility)
    scale = quotes.atm_volatility * math.sqrt(years)
    at_atm = norm_cdf(math.log(terms.rate / atm_strike) / scale)
    d_call = norm_cdf(math.log(terms.rate / call_strike) / scale) - at_atm
    d_put = norm_cdf(math.log(terms.rate / put_strike) / scale) - at_atm

    determinant = d_call * d_put * (d_put - d_call)
    if abs(determinant) < 1.0e-12:
        raise ValueError(
            "the two 25-delta strikes collapse onto the same point in delta space, so the quadratic "
            "is not determined - the quote is degenerate and no smile can be recovered from it"
        )
    rhs_call = math.log(vol_call) - c0
    rhs_put = math.log(vol_put) - c0
    # Cramer on [[d_c, d_c^2], [d_p, d_p^2]] . (c1, c2) = (rhs_c, rhs_p)
    c1 = (rhs_call * d_put * d_put - rhs_put * d_call * d_call) / determinant
    c2 = (rhs_put * d_call - rhs_call * d_put) / determinant
    return FXSmile(
        coefficients=(c0, c1, c2),
        terms=terms,
        years=years,
        atm_strike=atm_strike,
        convention=convention,
    )


def strangle_reprice_mismatch(
    smile_strangle: float,
    quotes: FXSmileQuotes,
    terms: FXForwardTerms,
    years: float,
    convention: FXDeltaConvention,
) -> float:
    """`V_trial - V_target` - steps 7 and 8 of §3.7.1, as **named, reachable surface**.

    Extracted rather than buried in a closure for the §4 reachability reason: the recovery's
    well-definedness is a property of *this function* - it is monotone increasing in
    `smile_strangle`, which is what makes the root unique and licenses a plain bracketed solve - and
    a claim about monotonicity that no test can evaluate is not an oracle. (The FX2 precedent is
    `premium_adjusted_peak_strike`, extracted for exactly the same reason.)
    """
    smile = _smile_at(smile_strangle, quotes, terms, years, convention)
    put_strike, call_strike = market_strangle_strikes(quotes, terms, years, convention)
    trial = terms.df_domestic * (
        black_price(
            terms.rate, put_strike, smile.volatility(put_strike) ** 2 * years, FXOptionKind.PUT
        )
        + black_price(
            terms.rate, call_strike, smile.volatility(call_strike) ** 2 * years, FXOptionKind.CALL
        )
    )
    return trial - market_strangle_price(quotes, terms, years, convention)


def recover_smile(
    quotes: FXSmileQuotes,
    terms: FXForwardTerms,
    years: float,
    convention: FXDeltaConvention,
) -> FXSmile:
    """Recover the smile from the market's three quotes - Clark §3.7.1, steps 1 through 8.

    Solves for the `sigma_SS` whose smile reprices the market strangle. **Unique where it exists**,
    because `strangle_reprice_mismatch` is monotone increasing in `sigma_SS` (asserted by oracle 6),
    which is why a bracketed root-find is sufficient and no global search is needed.

    Refuses in domain vocabulary, **naming which bound**: a risk reversal that would make a wing
    volatility non-positive is a different failure from a market strangle this family cannot
    reprice, and a caller needs to tell them apart.
    """
    if years <= 0.0:
        raise ValueError(f"a smile needs a positive year fraction, got {years}")

    # The lowest smile strangle whose wings are still workable -- see `_MIN_WING_FRACTION`.
    floor = 0.5 * abs(quotes.risk_reversal) - (1.0 - _MIN_WING_FRACTION) * quotes.atm_volatility
    if floor >= _SMILE_STRANGLE_CEILING:
        raise ValueError(
            f"a risk reversal of {quotes.risk_reversal} against an ATM volatility of "
            f"{quotes.atm_volatility} leaves no admissible smile: every smile strangle up to "
            f"{_SMILE_STRANGLE_CEILING} drives a 25-delta wing volatility non-positive, so no smile "
            "of this family exists to recover"
        )

    def mismatch(smile_strangle: float) -> float:
        return strangle_reprice_mismatch(smile_strangle, quotes, terms, years, convention)

    low, high = mismatch(floor), mismatch(_SMILE_STRANGLE_CEILING)
    if low * high > 0.0:
        raise ValueError(
            f"a market strangle of {quotes.market_strangle} cannot be repriced by any smile in this "
            f"family: over smile strangles from {floor:.6f} to {_SMILE_STRANGLE_CEILING} the price "
            f"mismatch keeps the same sign ({low:+.3e} to {high:+.3e}), so no root exists and the "
            "quote is outside the recovery's domain"
        )
    return _smile_at(
        bracketed_root(mismatch, floor, _SMILE_STRANGLE_CEILING), quotes, terms, years, convention
    )
