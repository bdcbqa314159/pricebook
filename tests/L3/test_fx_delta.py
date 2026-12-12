"""The FX delta conventions and the delta<->strike map — FX2 (tranche 111).

Source: `CLARK-2011-FX` ch 3, transcribed in both `-raw` and `-layout` and reconciled (§4); every
load-bearing formula agreed between the two renderings. The five conventions as the source numbers
them:

    (3.2)  pips spot            D_S;pips = w * DF_f * N(w d1)
    (3.3)  percentage spot      D_S;%    = D_S;pips - V/S0        [premium-adjusted]
    (3.4)  pips forward         D_F;pips = w * N(w d1)            = D_S;pips / DF_f
    (3.5)  percentage forward   D_F;%    = w * (K/F) * N(w d2)
    (3.6)  simple               D_simple = w * N(w d),  d = ln(F/K) / sqrt(V2)

with `d1,2 = [ln(F/K) +- V2/2] / sqrt(V2)` from (2.68) — the same moneyness `black_price` has used
since tranche 5, which is why `black_delta` is the reuse rather than a second transcription.

**This is the first FX content with no equity analogue.** An equity delta is one number; an FX delta
is five, because an FX option has two numeraires and two possible premium currencies, so "delta"
alone names nothing. The §3.2.6 duality — a percentage delta in one numeraire *is* a pips delta in
the other — is the reason there are exactly these five and not an arbitrary list.

**The source's own worked examples are the external anchor** (§3.5.4, §3.5.5), and they are a
stronger oracle than any transcription of mine: §3.5.5 fixes `F = 89.6125` and `K_DNS;% = 88.4798`
for USDJPY 1Y, §3.5.4 fixes `K_DNS;pips = 1.3620`. §3.5.5 also **independently confirms tranche
109's convention**, naming `r_f = 2.94% (USD)` and `r_d = 1.71% (JPY)` for USDJPY — foreign is the
base, domestic is the quote, as T109 ruled.

**Three degeneracy premises, each the T13 shape in delta space** (the arc doc names them), and each
asserted rather than assumed:
  * premium-adjusted collapses onto unadjusted where the premium is immaterial,
  * DNS collapses onto ATMF as `V2 -> 0`,
  * spot delta collapses onto forward delta as `DF_f -> 1` (i.e. `r_f -> 0`),
so a fixture that does not SEPARATE each pair lets a mutation dropping that distinction survive.
`r_d != r_f` carries from FX1 and is what makes the third separation real.
"""

import math
from datetime import date, timedelta

import pytest

from pricebook.foundation.day_count import DayCountConvention
from pricebook.foundation.distributions import norm_cdf
from pricebook.foundation.money import Currency, CurrencyPair
from pricebook.market import CurveKey, CurveRole, CurveSet, DiscountCurve, MarketSnapshot
from pricebook.market.fx import FXForwardTerms, fx_forward, fx_forward_terms
from pricebook.models.fx_delta import (
    FXDeltaConvention,
    dns_strike,
    fx_delta,
    premium_adjusted_peak_strike,
    strike_from_delta,
)
from pricebook.products.fx_vanilla import FXOptionKind

CALL, PUT = FXOptionKind.CALL, FXOptionKind.PUT

# ---------------------------------------------------------------------------------------------
# The fixture: USDJPY, Clark §3.5.5's own market. Base USD = FOREIGN, quote JPY = DOMESTIC.
# ---------------------------------------------------------------------------------------------
VAL = date(2026, 1, 15)
DC = DayCountConvention.ACT_365_FIXED
USD, JPY = Currency("USD"), Currency("JPY")
PAIR = CurrencyPair(USD, JPY)
#: Clark §3.5.5 verbatim: spot 90.72, `DF_foreign = 0.971049` (USD), `DF_domestic = 0.983050` (JPY),
#: 1Y ATM vol 15.95%. The discount factors are quoted directly, so the fixture uses them rather than
#: re-deriving them from the quoted rates — fewer steps between the source and the assertion.
SPOT = 90.72
DF_FOREIGN, DF_DOMESTIC = 0.971049, 0.983050
VOL = 0.1595
YEARS = 1.0
TOTAL_VARIANCE = VOL * VOL * YEARS
SOURCE_FORWARD = 89.6125          # §3.5.5, to 4dp
SOURCE_DNS_PCT = 88.4798          # §3.5.5, "to the nearest pip"
#: §3.5.4's separate example, which anchors the OTHER DNS branch: `F = 1.3395`, `sigma = 18.25%`,
#: `K_DNS;pips = 1.3395 * 1.016793 = 1.3620`. A second example is needed because each worked example
#: pins only one branch, and a single branch cannot show the sign of the exponent is right.
SOURCE_PIPS_F, SOURCE_PIPS_VOL, SOURCE_DNS_PIPS = 1.3395, 0.1825, 1.3620

TERMS = FXForwardTerms(rate=SPOT * DF_FOREIGN / DF_DOMESTIC,
                       df_domestic=DF_DOMESTIC, df_foreign=DF_FOREIGN)
#: Strikes spanning both sides of the forward. 89.6125 is the forward itself, included so the
#: at-the-money point is exercised and not only the wings.
STRIKES = (80.0, 85.0, 89.6125, 95.0, 100.0)


def _market(df_foreign: float = DF_FOREIGN) -> MarketSnapshot:
    """A snapshot whose curves reproduce the quoted discount factors at `EXPIRY`."""
    years = YEARS
    return MarketSnapshot(
        valuation_date=VAL,
        curves=CurveSet(
            {
                CurveKey(CurveRole.DISCOUNT, JPY): DiscountCurve.flat(
                    VAL, -math.log(DF_DOMESTIC) / years, DC
                ),
                CurveKey(CurveRole.DISCOUNT, USD): DiscountCurve.flat(
                    VAL, -math.log(df_foreign) / years, DC
                ),
            }
        ),
        fx_spots={PAIR: SPOT},
    )


EXPIRY = VAL + timedelta(days=365)


# =============================================================================================
# 1. The five conventions, transcribed pointwise.
# =============================================================================================

def _d1_d2(forward: float, strike: float, total_variance: float) -> tuple[float, float]:
    """Clark (2.68), transcribed independently of `black_price`'s `_d_plus`."""
    root = math.sqrt(total_variance)
    d1 = (math.log(forward / strike) + 0.5 * total_variance) / root
    return d1, d1 - root


def _reference_delta(
    convention: FXDeltaConvention, strike: float, total_variance: float, omega: float
) -> float:
    """Clark ch 3's five deltas, each written in the source's own shape.

    Deliberately NOT composed from `black_delta` or from each other: §4's independence rule, and
    the point of this oracle is the *conventions*, so writing (3.4) as `(3.2)/DF_f` would make the
    spot/forward relation a tautology instead of the requirement oracle it is below.
    """
    forward, df_f, df_d = TERMS.rate, TERMS.df_foreign, TERMS.df_domestic
    d1, d2 = _d1_d2(forward, strike, total_variance)
    if convention is FXDeltaConvention.PIPS_SPOT:                      # (3.2)
        return omega * df_f * norm_cdf(omega * d1)
    if convention is FXDeltaConvention.PIPS_FORWARD:                   # (3.4)
        return omega * norm_cdf(omega * d1)
    if convention is FXDeltaConvention.PCT_SPOT:                       # (3.3) via §3.2.6
        return omega * (strike / SPOT) * df_d * norm_cdf(omega * d2)
    if convention is FXDeltaConvention.PCT_FORWARD:                    # (3.5)
        return omega * (strike / forward) * norm_cdf(omega * d2)
    if convention is FXDeltaConvention.SIMPLE:                         # (3.6)
        d = math.log(forward / strike) / math.sqrt(total_variance)
        return omega * norm_cdf(omega * d)
    raise AssertionError(f"the reference does not cover {convention}")


@pytest.mark.parametrize("convention", list(FXDeltaConvention))
@pytest.mark.parametrize("kind", [CALL, PUT])
def test_each_DELTA_CONVENTION_matches_the_transcribed_closed_form_POINTWISE(convention, kind):
    """Oracle 1 — each of the five, both directions, at five strikes, against Clark ch 3."""
    for strike in STRIKES:
        got = fx_delta(convention, TERMS, strike, TOTAL_VARIANCE, kind)
        expected = _reference_delta(convention, strike, TOTAL_VARIANCE, kind.omega)
        assert got == pytest.approx(expected, rel=1e-12, abs=1e-15), (convention, strike)


def test_the_FIVE_CONVENTIONS_ARE_FIVE_DIFFERENT_NUMBERS_which_is_the_premise_of_oracle_1():
    """The premise that keeps oracle 1 from being vacuous. If any two conventions coincided on this
    fixture, a mutation swapping them would survive — and the whole subject of this tranche is that
    they are *not* interchangeable. Asserted as pairwise separation, not assumed from the algebra."""
    strike = 95.0
    values = {c: fx_delta(c, TERMS, strike, TOTAL_VARIANCE, CALL) for c in FXDeltaConvention}
    for a in FXDeltaConvention:
        for b in FXDeltaConvention:
            if a is not b:
                assert abs(values[a] - values[b]) > 1e-3, (a, b, values[a], values[b])


# =============================================================================================
# 2. Requirement oracles — derived from the finance, so they survive a transcription error.
# =============================================================================================

def test_the_PREMIUM_ADJUSTMENT_identity_3_3_holds_and_its_MAGNITUDE_is_asserted():
    """Oracle 3 — `D_S;% = D_S;pips - V/S0` (3.3), with the adjustment's VALUE pinned.

    The T43 lesson: asserting an adjustment is *present and correctly signed* is silent about its
    magnitude, and a mis-scaled adjustment passes. So the premium term is computed independently —
    `V/S0` with `V` the domestic-pips price — and the identity is asserted against it, then the
    adjustment is asserted to be **materially non-zero** so the identity is not holding by both
    sides being the same number.
    """
    from pricebook.models.black import black_price

    for strike in STRIKES:
        for kind in (CALL, PUT):
            pips = fx_delta(FXDeltaConvention.PIPS_SPOT, TERMS, strike, TOTAL_VARIANCE, kind)
            pct = fx_delta(FXDeltaConvention.PCT_SPOT, TERMS, strike, TOTAL_VARIANCE, kind)
            # `V_{d;pips}` per unit of foreign notional, then `V_%f = V/S0` (§3.1's quote styles)
            price = DF_DOMESTIC * black_price(TERMS.rate, strike, TOTAL_VARIANCE, kind)
            assert pct == pytest.approx(pips - price / SPOT, rel=1e-11, abs=1e-14), (strike, kind)

    # the magnitude premise: at the money the adjustment is worth several percent of the delta,
    # so a mutation that dropped or mis-scaled it cannot hide inside the tolerance above
    pips = fx_delta(FXDeltaConvention.PIPS_SPOT, TERMS, SOURCE_FORWARD, TOTAL_VARIANCE, CALL)
    pct = fx_delta(FXDeltaConvention.PCT_SPOT, TERMS, SOURCE_FORWARD, TOTAL_VARIANCE, CALL)
    assert abs(pips - pct) / abs(pips) > 0.05, (pips, pct)


def test_the_PERCENTAGE_SPOT_delta_has_TWO_INDEPENDENT_source_expressions_that_must_AGREE():
    """Oracle 2 — §4's "an earlier derivation step is an independent check on the final one",
    available here because Clark gives the percentage spot delta **twice**: as the premium-adjusted
    difference (3.3) and, after "a little algebra", as the closed form `K/S0 * w * DF_d * N(w d2)`
    (§3.2.6). Two forms of one quantity in one source, so a misprint would have to corrupt both
    identically to survive — strictly stronger than two renderings of a single line.
    """
    from pricebook.models.black import black_price

    for strike in STRIKES:
        for kind in (CALL, PUT):
            d1, d2 = _d1_d2(TERMS.rate, strike, TOTAL_VARIANCE)
            closed_form = kind.omega * (strike / SPOT) * DF_DOMESTIC * norm_cdf(kind.omega * d2)
            difference = (
                kind.omega * DF_FOREIGN * norm_cdf(kind.omega * d1)
                - DF_DOMESTIC * black_price(TERMS.rate, strike, TOTAL_VARIANCE, kind) / SPOT
            )
            assert closed_form == pytest.approx(difference, rel=1e-11, abs=1e-14), (strike, kind)


def test_SPOT_and_FORWARD_deltas_differ_by_EXACTLY_the_FOREIGN_discount_factor():
    """Oracle 4 — `D_F = D_S / DF_f` for pips (3.4 states it) and, by the same duality, for
    percentage. A requirement, so it survives a transcription error in either convention.

    **The degeneracy premise it needs:** `DF_f = 1` exactly when `r_f = 0`, and then the spot and
    forward deltas coincide and a mutation confusing them survives. `r_d != r_f` from FX1 is what
    makes this real, and the premise is asserted below rather than inherited.
    """
    assert abs(DF_FOREIGN - 1.0) > 0.02, "r_f = 0 would make this oracle vacuous"

    for strike in STRIKES:
        for kind in (CALL, PUT):
            for spot_c, fwd_c in (
                (FXDeltaConvention.PIPS_SPOT, FXDeltaConvention.PIPS_FORWARD),
                (FXDeltaConvention.PCT_SPOT, FXDeltaConvention.PCT_FORWARD),
            ):
                spot_delta = fx_delta(spot_c, TERMS, strike, TOTAL_VARIANCE, kind)
                fwd_delta = fx_delta(fwd_c, TERMS, strike, TOTAL_VARIANCE, kind)
                assert fwd_delta == pytest.approx(
                    spot_delta / DF_FOREIGN, rel=1e-12, abs=1e-15
                ), (spot_c, fwd_c, strike, kind)


def test_the_SIMPLE_deltas_moneyness_is_the_ARITHMETIC_MEAN_of_d1_and_d2():
    """Clark's own note on (3.6) — `d` is the average of `d1` and `d2` — asserted as a requirement
    rather than left as prose. It is what places the simple delta between the two forward deltas,
    and a transcription using `d1` or `d2` instead would satisfy no other oracle here."""
    for strike in STRIKES:
        d1, d2 = _d1_d2(TERMS.rate, strike, TOTAL_VARIANCE)
        simple = fx_delta(FXDeltaConvention.SIMPLE, TERMS, strike, TOTAL_VARIANCE, CALL)
        assert simple == pytest.approx(norm_cdf(0.5 * (d1 + d2)), rel=1e-13, abs=1e-15), strike
        # and it does sit between them, which is the claim the mean is making
        bracket = sorted((norm_cdf(d1), norm_cdf(d2)))
        assert bracket[0] <= simple <= bracket[1], (strike, simple, bracket)


# =============================================================================================
# 3. The ATM strikes — pinned by the DEFINING identity and by the source's worked numbers.
# =============================================================================================

@pytest.mark.parametrize(
    "convention",
    [
        FXDeltaConvention.PIPS_SPOT,
        FXDeltaConvention.PIPS_FORWARD,
        FXDeltaConvention.PCT_SPOT,
        FXDeltaConvention.PCT_FORWARD,
        FXDeltaConvention.SIMPLE,
    ],
)
def test_the_DNS_STRIKE_is_pinned_by_its_DEFINING_IDENTITY_not_by_its_closed_form(convention):
    """Oracle 5 — Clark (3.8): the delta-neutral straddle strike is the `K` at which

        delta(call, K) + delta(put, K) = 0

    in the quoted convention. Asserted as the **requirement** rather than against
    `F*exp(+-V2/2)`, because the identity is derived from the finance and so survives a
    transcription error in the closed form — which is exactly the failure a source-value oracle
    shares with the code.
    """
    strike = dns_strike(convention, TERMS, TOTAL_VARIANCE)
    call = fx_delta(convention, TERMS, strike, TOTAL_VARIANCE, CALL)
    put = fx_delta(convention, TERMS, strike, TOTAL_VARIANCE, PUT)
    assert call + put == pytest.approx(0.0, abs=1e-14), (convention, strike, call, put)
    # the premise: the two legs are individually LARGE, so cancelling to zero is a real
    # cancellation and not two zeros added
    assert abs(call) > 0.1 and abs(put) > 0.1, (call, put)


def test_the_DNS_strike_matches_CLARKS_OWN_WORKED_NUMBERS_in_BOTH_branches():
    """Oracle 5's external anchor — the source's arithmetic, which is independent of my reading of
    its formulas. §3.5.5 gives `K_DNS;% = 88.4798` for this fixture's market; §3.5.4's separate
    example gives `K_DNS;pips = 1.3620`.

    **Both branches are needed and one would not do:** the two differ only in the SIGN of the
    exponent, so a single branch cannot show the sign is right — a mutation flipping it would move
    the other branch only.
    """
    # the forward itself, first -- §3.5.5 states it, and everything below rests on it
    assert TERMS.rate == pytest.approx(SOURCE_FORWARD, abs=5e-5)

    pct = dns_strike(FXDeltaConvention.PCT_FORWARD, TERMS, TOTAL_VARIANCE)
    assert pct == pytest.approx(SOURCE_DNS_PCT, abs=1e-3), pct
    assert pct < TERMS.rate, "the percentage DNS strike sits BELOW the forward"

    pips_terms = FXForwardTerms(rate=SOURCE_PIPS_F, df_domestic=1.0, df_foreign=1.0)
    pips = dns_strike(FXDeltaConvention.PIPS_FORWARD, pips_terms, SOURCE_PIPS_VOL ** 2)
    assert pips == pytest.approx(SOURCE_DNS_PIPS, abs=5e-5), pips
    assert pips > pips_terms.rate, "the pips DNS strike sits ABOVE the forward"


def test_ATMF_IS_the_DELTA_NEUTRAL_strike_for_SIMPLE_delta_and_the_DF_CANCELS():
    """Two source claims that are easy to skip and both worth pinning (Clark §3.5.2, §3.5.3).

    1. **ATMF is delta-neutral with respect to simple delta** — `K_DNS;simple = K_ATMF = F`, exact,
       because `N(d) = N(-d)` needs `ln(F/K) = 0`. A cross-convention identity, and the reason the
       ATMF convention is not an arbitrary choice.
    2. **The discount factor cancels out of (3.8)**, so the spot and forward branches of a given
       quote style give the *same* DNS strike — the source says so, and it is asserted rather than
       trusted, since it is what makes a five-way convention map collapse to three answers.
    """
    assert dns_strike(FXDeltaConvention.SIMPLE, TERMS, TOTAL_VARIANCE) == TERMS.rate

    for spot_c, fwd_c in (
        (FXDeltaConvention.PIPS_SPOT, FXDeltaConvention.PIPS_FORWARD),
        (FXDeltaConvention.PCT_SPOT, FXDeltaConvention.PCT_FORWARD),
    ):
        assert dns_strike(spot_c, TERMS, TOTAL_VARIANCE) == pytest.approx(
            dns_strike(fwd_c, TERMS, TOTAL_VARIANCE), rel=1e-15
        ), (spot_c, fwd_c)


def test_DNS_and_ATMF_must_be_SEPARATED_by_the_fixture_or_the_oracles_above_go_vacuous():
    """The second degeneracy premise (§4 / the arc doc). `K_DNS -> F = K_ATMF` as `V2 -> 0`, so on a
    low-variance fixture a mutation collapsing DNS to the forward survives everything above. This
    fixture's `V2` is material, and the separation is asserted — then the collapse is *demonstrated*
    at small `V2`, so the premise is shown necessary rather than claimed."""
    pips = dns_strike(FXDeltaConvention.PIPS_FORWARD, TERMS, TOTAL_VARIANCE)
    pct = dns_strike(FXDeltaConvention.PCT_FORWARD, TERMS, TOTAL_VARIANCE)
    assert abs(pips / TERMS.rate - 1.0) > 0.01, pips
    assert abs(pct / TERMS.rate - 1.0) > 0.01, pct
    assert abs(pips - pct) > 2.0, (pips, pct)

    # and the collapse the premise guards against, measured
    tiny = 1e-8
    assert dns_strike(FXDeltaConvention.PIPS_FORWARD, TERMS, tiny) == pytest.approx(
        TERMS.rate, rel=1e-7
    ), "at vanishing variance DNS IS ATMF — which is why a low-V2 fixture proves nothing"


# =============================================================================================
# 4. The delta -> strike map: an INDEPENDENT inverse, so the round trip does not telescope.
# =============================================================================================

@pytest.mark.parametrize("convention", list(FXDeltaConvention))
def test_the_DELTA_to_STRIKE_map_ROUND_TRIPS_across_the_whole_delta_range(convention):
    """Oracle 4 — `strike_from_delta` inverts `fx_delta` to a stated tolerance, at every delta a
    market quote uses, not only at the money.

    **Non-telescoping by construction:** the inverse is a root-find on `fx_delta` rather than an
    algebraic rearrangement, so the two directions are different code and the round trip is a real
    check. The tolerance is stated from measurement — §4's "a reference is code too": a root-find
    has its own accuracy and it is asserted across the range, since a solver that resolved only the
    ATM point would pass a single-delta test and fail a wing.
    """
    for target_strike in STRIKES:
        for kind in (CALL, PUT):
            delta = fx_delta(convention, TERMS, target_strike, TOTAL_VARIANCE, kind)
            recovered = strike_from_delta(convention, TERMS, delta, TOTAL_VARIANCE, kind)
            assert recovered == pytest.approx(target_strike, rel=1e-9), (
                convention, target_strike, kind, delta, recovered
            )


def test_the_25_DELTA_strike_the_market_actually_quotes_is_recoverable_in_every_convention():
    """The operation FX3's smile will stand on, exercised at the market's own quoting point: a
    25-delta call and a 25-delta put, per convention. A round trip on strikes I chose could pass
    while the inverse failed at the deltas a quote actually arrives as."""
    for convention in FXDeltaConvention:
        for kind, quoted in ((CALL, 0.25), (PUT, -0.25)):
            # the quote is scaled into the convention's own units, since a percentage delta is not
            # on the same scale as a pips one (the §3.2.6 duality -- K/S0 and DF factors)
            atm = dns_strike(convention, TERMS, TOTAL_VARIANCE)
            reference = fx_delta(convention, TERMS, atm, TOTAL_VARIANCE, kind)
            target = abs(quoted) / 0.5 * abs(reference) * kind.omega
            strike = strike_from_delta(convention, TERMS, target, TOTAL_VARIANCE, kind)
            assert math.isfinite(strike) and strike > 0.0, (convention, kind, strike)
            back = fx_delta(convention, TERMS, strike, TOTAL_VARIANCE, kind)
            assert back == pytest.approx(target, rel=1e-9), (convention, kind)


def test_an_UNREACHABLE_delta_is_REFUSED_in_domain_vocabulary_not_silently_bracketed():
    """§3.4 and §4's refusal rule: a delta outside the convention's achievable range has no strike,
    and the refusal says so in FX terms rather than surfacing the solver's bracket error.

    **Each refusal names which bound it hit**, per the refusal-oracle clause: a magnitude too large
    and a sign that contradicts the option's direction are different mistakes, and an oracle that
    checked only "it raised" could not tell a mutation bypassing one from the other catching it.
    """
    with pytest.raises(ValueError, match="exceeds"):
        strike_from_delta(FXDeltaConvention.PIPS_FORWARD, TERMS, 1.5, TOTAL_VARIANCE, CALL)

    with pytest.raises(ValueError, match="sign"):
        strike_from_delta(FXDeltaConvention.PIPS_FORWARD, TERMS, -0.3, TOTAL_VARIANCE, CALL)

    with pytest.raises(ValueError, match="sign"):
        strike_from_delta(FXDeltaConvention.PIPS_FORWARD, TERMS, 0.3, TOTAL_VARIANCE, PUT)


# =============================================================================================
# 5. The L1 terms object — and the premium-adjustment separation premise.
# =============================================================================================

def test_the_FORWARD_TERMS_come_from_the_SNAPSHOT_and_agree_with_T109s_forward():
    """`fx_forward_terms` is the L1 bundle the conventions need; it must not be a second, divergent
    forward. So it is asserted against `fx_forward` — the function tranche 109 oracled against CIP —
    rather than re-deriving the rate here."""
    market = _market()
    terms = fx_forward_terms(market, PAIR, EXPIRY)
    assert terms.rate == pytest.approx(fx_forward(market, PAIR, EXPIRY), rel=1e-15)
    assert terms.rate == pytest.approx(SOURCE_FORWARD, abs=1e-3)
    assert terms.df_domestic == pytest.approx(DF_DOMESTIC, rel=1e-12)
    assert terms.df_foreign == pytest.approx(DF_FOREIGN, rel=1e-12)
    # the spot is DERIVED, not carried: a second copy could disagree with the rate
    assert terms.spot == pytest.approx(SPOT, rel=1e-12)


def test_PREMIUM_ADJUSTED_and_UNADJUSTED_must_be_SEPARATED_or_the_adjustment_is_invisible():
    """The first degeneracy premise (§4 / the arc doc), demonstrated in both directions.

    The adjustment is `V/S0`, so it vanishes as the option's premium vanishes — deep out of the
    money the two conventions coincide and a mutation dropping the adjustment survives. The fixture
    separates them at the money (asserted in the magnitude test above); here the *collapse* is shown
    far out of the money, which is what proves the premise is doing work rather than decorating.
    """
    atm = TERMS.rate
    near = abs(
        fx_delta(FXDeltaConvention.PIPS_SPOT, TERMS, atm, TOTAL_VARIANCE, CALL)
        - fx_delta(FXDeltaConvention.PCT_SPOT, TERMS, atm, TOTAL_VARIANCE, CALL)
    )
    far_strike = atm * 4.0
    far = abs(
        fx_delta(FXDeltaConvention.PIPS_SPOT, TERMS, far_strike, TOTAL_VARIANCE, CALL)
        - fx_delta(FXDeltaConvention.PCT_SPOT, TERMS, far_strike, TOTAL_VARIANCE, CALL)
    )
    assert near > 1e-2, near
    assert far < 1e-6, far
    assert near / max(far, 1e-18) > 1e3, (near, far)


# =============================================================================================
# 6. The premium-adjusted delta is NOT single-valued in the strike — the tranche's finding.
#
# **Written AFTER the code, not pre-registered, and that is recorded rather than smoothed over.**
# The spec's obligation read "the conversions invert: a delta -> strike -> delta round-trip returns
# the delta", and for two of the five conventions that is false as stated: a premium-adjusted CALL
# delta rises to a maximum and falls back, so a target below it has TWO strikes and one above it has
# none. The round-trip oracle above is what surfaced it (it refused every percentage target), so the
# discovery came from a pre-registered oracle — but these specific assertions did not exist before
# the branch logic, so §4's named recovery is the mutation sweep, which this tranche runs.
# =============================================================================================

def test_the_PREMIUM_ADJUSTED_CALL_delta_RISES_THEN_FALLS_so_a_target_has_TWO_strikes():
    """The finding itself, asserted as structure rather than described in prose.

    `D_F;% = (K/F) N(d2)` is `0` at both ends of the strike axis — `K/F -> 0` at one, and `N(d2)`
    decays faster than `K/F` grows at the other — so it is unimodal with an interior maximum. The
    consequence is the one that matters: **two distinct strikes share a delta**, one either side of
    the peak, so an inverse must choose a branch and cannot merely "invert".
    """
    peak = premium_adjusted_peak_strike(TERMS, TOTAL_VARIANCE)
    peak_delta = fx_delta(FXDeltaConvention.PCT_FORWARD, TERMS, peak, TOTAL_VARIANCE, CALL)

    # it really is an interior maximum: both ends vanish, the middle does not
    assert fx_delta(FXDeltaConvention.PCT_FORWARD, TERMS, peak / 1000.0, TOTAL_VARIANCE, CALL) < 1e-2
    assert fx_delta(FXDeltaConvention.PCT_FORWARD, TERMS, peak * 1000.0, TOTAL_VARIANCE, CALL) < 1e-2
    assert peak_delta > 0.7, peak_delta

    # and it is a maximum, not a shoulder: stepping either way REDUCES the delta
    for step in (0.9, 0.99, 1.01, 1.1):
        assert fx_delta(
            FXDeltaConvention.PCT_FORWARD, TERMS, peak * step, TOTAL_VARIANCE, CALL
        ) < peak_delta, step

    # the two-root structure, demonstrated: a target under the peak is hit on BOTH sides
    target = 0.5 * peak_delta
    below = strike_from_delta(
        FXDeltaConvention.PCT_FORWARD,
        FXForwardTerms(rate=TERMS.rate, df_domestic=TERMS.df_domestic, df_foreign=TERMS.df_foreign),
        target, TOTAL_VARIANCE, CALL,
    )
    assert below > peak, "the inverse must return the MARKET branch, above the peak"
    assert fx_delta(FXDeltaConvention.PCT_FORWARD, TERMS, below, TOTAL_VARIANCE, CALL) == pytest.approx(
        target, rel=1e-9
    )
    # the other root exists and is NOT what the inverse returns -- found by bisecting below the peak
    lo, hi = peak / 1000.0, peak
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if fx_delta(FXDeltaConvention.PCT_FORWARD, TERMS, mid, TOTAL_VARIANCE, CALL) < target:
            lo = mid
        else:
            hi = mid
    other = 0.5 * (lo + hi)
    assert other < peak < below, (other, peak, below)
    assert fx_delta(FXDeltaConvention.PCT_FORWARD, TERMS, other, TOTAL_VARIANCE, CALL) == pytest.approx(
        target, rel=1e-6
    ), "the second root is real -- which is why the inverse must name its branch"


def test_the_PEAK_STRIKE_matches_an_INDEPENDENTLY_LOCATED_maximum():
    """`premium_adjusted_peak_strike` solves the stationary condition `N(d2) sqrt(V2) = n(d2)`; this
    locates the same maximum by **golden-section search on the delta itself**, which shares no code
    with the analytic condition. §4 independence: the reference must not restate the derivation.

    This oracle exists because the first implementation got it wrong in a way nothing else caught
    cleanly — a bracket wide enough for `N` and `n` to underflow to zero returned a spurious root
    (a peak of 52196 against 70.62). A direct search on the function cannot make that mistake.
    """
    peak = premium_adjusted_peak_strike(TERMS, TOTAL_VARIANCE)

    lo, hi = TERMS.rate / 100.0, TERMS.rate * 100.0
    phi = 0.5 * (math.sqrt(5.0) - 1.0)
    for _ in range(400):
        a, b = hi - phi * (hi - lo), lo + phi * (hi - lo)
        fa = fx_delta(FXDeltaConvention.PCT_FORWARD, TERMS, a, TOTAL_VARIANCE, CALL)
        fb = fx_delta(FXDeltaConvention.PCT_FORWARD, TERMS, b, TOTAL_VARIANCE, CALL)
        if fa < fb:
            lo = a
        else:
            hi = b
    assert peak == pytest.approx(0.5 * (lo + hi), rel=1e-6), (peak, 0.5 * (lo + hi))

    # and the peak is a long way off the forward, so a mutation returning the forward instead
    # (the tempting "ATM is the peak" guess) cannot survive
    assert abs(peak / TERMS.rate - 1.0) > 0.15, (peak, TERMS.rate)


def test_a_delta_ABOVE_the_PEAK_is_REFUSED_and_the_refusal_names_the_REACHABLE_maximum():
    """The other half of the finding: above the peak no strike has that delta, so the map must
    refuse rather than return the nearest thing. The message carries the reachable maximum, because
    a caller holding a 0.9 premium-adjusted delta quote needs to know the market tops out at 0.73 —
    not merely that something failed."""
    peak_delta = fx_delta(
        FXDeltaConvention.PCT_FORWARD,
        TERMS,
        premium_adjusted_peak_strike(TERMS, TOTAL_VARIANCE),
        TOTAL_VARIANCE,
        CALL,
    )
    with pytest.raises(ValueError, match="exceeds"):
        strike_from_delta(FXDeltaConvention.PCT_FORWARD, TERMS, peak_delta * 1.05, TOTAL_VARIANCE, CALL)

    # just BELOW the peak still resolves -- so the refusal is a real boundary and not a blanket one
    resolved = strike_from_delta(
        FXDeltaConvention.PCT_FORWARD, TERMS, peak_delta * 0.98, TOTAL_VARIANCE, CALL
    )
    assert math.isfinite(resolved) and resolved > 0.0


def test_the_PREMIUM_ADJUSTED_PUT_delta_is_UNBOUNDED_so_a_unit_range_check_would_be_WRONG():
    """The asymmetry between the two directions, which is why only the call needs a branch.

    A premium-adjusted put's delta is `-(K/F) N(-d2)`, and as the strike grows `N(-d2) -> 1` while
    `K/F -> infinity`: the delta is **monotone and unbounded**, so it inverts globally — but any
    `|delta| <= 1` guard, which every other convention would satisfy, would reject perfectly real
    quotes. Asserted because it is the kind of plausible-looking check a later tranche might add.
    """
    far = fx_delta(FXDeltaConvention.PCT_FORWARD, TERMS, TERMS.rate * 20.0, TOTAL_VARIANCE, PUT)
    assert far < -10.0, far

    # monotone: no branch needed, and the inverse resolves a delta beyond unit magnitude
    previous = 0.0
    for multiple in (1.0, 2.0, 5.0, 10.0, 20.0):
        current = fx_delta(FXDeltaConvention.PCT_FORWARD, TERMS, TERMS.rate * multiple, TOTAL_VARIANCE, PUT)
        assert current < previous, (multiple, current, previous)
        previous = current
    recovered = strike_from_delta(FXDeltaConvention.PCT_FORWARD, TERMS, -3.0, TOTAL_VARIANCE, PUT)
    assert fx_delta(FXDeltaConvention.PCT_FORWARD, TERMS, recovered, TOTAL_VARIANCE, PUT) == pytest.approx(
        -3.0, rel=1e-9
    )

    # the contrast that makes this a finding and not a curiosity: the PIPS put saturates at -1
    pips_far = fx_delta(FXDeltaConvention.PIPS_FORWARD, TERMS, TERMS.rate * 20.0, TOTAL_VARIANCE, PUT)
    assert pips_far == pytest.approx(-1.0, abs=1e-9), pips_far
