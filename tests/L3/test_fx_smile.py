"""The FX market smile: market strangle, risk reversal, and the recovery — FX3 (tranche 112).

Source: `CLARK-2011-FX` ch 3.6-3.9, transcribed in both `-raw` and `-layout` and reconciled (§4).

**What the tranche is for.** The market does not quote a vol per strike; it quotes three numbers per
tenor — `sigma_ATM`, a 25-delta risk reversal, and a 25-delta *market strangle* — and FX3 recovers a
smile from them so any struck option can be priced. FX2 built the delta<->strike map; this is the
thing that map exists for.

**The distinction the tranche turns on (Clark §3.6 vs §3.7).** The **market strangle** is a *price*
convention: one quoted vol `sigma_MS` fixing two strikes (at `sigma_ATM + sigma_MS`) and a strangle
**price**. The **smile strangle** `sigma_SS` is the vol the recovered smile must carry so that, at the
smile's **own** 25-delta strikes, it reprices that price. They are different objects — measured here
at **0.950% vs 0.9471%** — and conflating them is the classic FX error (oracle 4, the T17 shape).

**A source defect this file had to rule, and §4 is exactly why it was catchable.** Clark's (3.22)
prints `delta(x) = N(x / (sigma_0 sqrt(T)))`, and **both renderings carry it identically** — so
transcription-independence is powerless, as §4 warns about a misprint the source itself contains. But
the printed form is **incomplete**: condition (3.17) requires `sigma_X(K_ATM) = sigma_ATM`, and since
the same paragraph sets `sigma_0 = exp(c_0)`, that holds **only if `delta` vanishes at the ATM
strike**. So `delta` must be measured *from its ATM value*. The requirement ruled the reading, not
taste — and the proof is that Clark's own printed `c_0 = -1.701005` **is** `ln(0.1825) = ln(sigma_ATM)`
to six decimals, which is true only under the centred reading. Under the form as printed, the same
coefficients give 22.19% at the ATM strike against a printed 18.25%.
"""

import math
from datetime import date, timedelta

import pytest

from pricebook.foundation.day_count import DayCountConvention
from pricebook.foundation.money import Currency, CurrencyPair
from pricebook.market import CurveKey, CurveRole, CurveSet, DiscountCurve, MarketSnapshot
from pricebook.market.fx import FXForwardTerms, fx_forward_terms
from pricebook.models.black import black_price
from pricebook.models.fx_delta import FXDeltaConvention, dns_strike, strike_from_delta
from pricebook.models.fx_smile import (
    FXSmile,
    FXSmileQuotes,
    market_strangle_price,
    market_strangle_strikes,
    recover_smile,
)
from pricebook.products.fx_vanilla import FXOptionKind

CALL, PUT = FXOptionKind.CALL, FXOptionKind.PUT

# ---------------------------------------------------------------------------------------------
# Clark's EURUSD 1Y market (§3.6.1, §3.9.1, Tables 3.5 and 3.6). EUR is base = FOREIGN, USD is
# quote = DOMESTIC, and EURUSD at 1Y quotes in **pips spot** delta (§3.3, Table 3.1).
# ---------------------------------------------------------------------------------------------
VAL = date(2026, 1, 15)
DC = DayCountConvention.ACT_365_FIXED
EUR, USD = Currency("EUR"), Currency("USD")
PAIR = CurrencyPair(EUR, USD)
EXPIRY = VAL + timedelta(days=365)
YEARS = 1.0
CONVENTION = FXDeltaConvention.PIPS_SPOT

SPOT = 1.3465                 # Table 3.6's "spot reference"
FORWARD = 1.3395              # §3.5.4
#: Backed out of **every** cell of Table 3.6 independently (all five strikes x four vol scenarios
#: agreed on 0.97104-0.97105), and it is the same USD 1Y factor §3.5.5 quotes for USDJPY — so the
#: source's curves are internally consistent and this is a transcribed number, not a fitted one.
DF_DOMESTIC = 0.971049
DF_FOREIGN = FORWARD * DF_DOMESTIC / SPOT          # CIP, so the spot comes back out at 1.3465

TERMS = FXForwardTerms(rate=FORWARD, df_domestic=DF_DOMESTIC, df_foreign=DF_FOREIGN)

ATM_VOL = 0.1825              # Table 3.3, 1Y EURUSD
MARKET_STRANGLE = 0.0095      # Table 3.3, 25-delta market strangle
RISK_REVERSAL = -0.0060       # §3.9.1: "sigma_25C - sigma_25P = -0.60%, in agreement with the market"
QUOTES = FXSmileQuotes(
    atm_volatility=ATM_VOL, risk_reversal=RISK_REVERSAL, market_strangle=MARKET_STRANGLE
)

#: Clark's printed results. Table 3.5 is the **anchor**; the coefficients are a corroborating check
#: (§3.9.1), and `c_0` doubles as the proof of the (3.22) centring ruling.
CLARK_K_ATM = 1.3620
CLARK_K_25P_MS, CLARK_K_25C_MS = 1.2050, 1.5449
CLARK_K_25P, CLARK_K_25C = 1.2034, 1.5410
CLARK_VOL_25P, CLARK_VOL_25C = 0.1950, 0.1890
CLARK_VOL_AT_25P_MS, CLARK_VOL_AT_25C_MS = 0.1948, 0.1892
CLARK_COEFFICIENTS = (-1.701005, 0.050131, 0.800801)
CLARK_STRANGLE_PRICE = 0.078630        # Table 3.6, single vol 19.20%
CLARK_STRANGLE_AT_SMILE = 0.078637     # Table 3.6, smile vols 19.48% / 18.92%


def _market() -> MarketSnapshot:
    return MarketSnapshot(
        valuation_date=VAL,
        curves=CurveSet(
            {
                CurveKey(CurveRole.DISCOUNT, USD): DiscountCurve.flat(
                    VAL, -math.log(DF_DOMESTIC) / YEARS, DC
                ),
                CurveKey(CurveRole.DISCOUNT, EUR): DiscountCurve.flat(
                    VAL, -math.log(DF_FOREIGN) / YEARS, DC
                ),
            }
        ),
        fx_spots={PAIR: SPOT},
    )


@pytest.fixture(scope="module")
def smile() -> FXSmile:
    """The recovered EURUSD 1Y smile — module-scoped because the recovery is a root-find and every
    oracle below interrogates the SAME recovered object, which is also the honest thing to test."""
    return recover_smile(QUOTES, TERMS, YEARS, CONVENTION)


# =============================================================================================
# 1. Clark's worked example — the non-telescoping anchor (oracle 1).
# =============================================================================================

def test_the_MARKET_STRANGLE_STRIKES_match_CLARKS_printed_values_via_FX2s_map():
    """Clark (3.11): the market-strangle strikes solve `delta_S;pips(+-1, K, T, 19.20%) = +-0.25`.

    **This is also a cross-tranche oracle on FX2**, against a worked example FX2 never saw: its
    `strike_from_delta` and `dns_strike` must reproduce Clark's printed 1.2050 / 1.5449 / 1.3620.
    A different code path each side (FX2 solves a delta; Clark printed a strike), so the agreement
    is evidence about FX2 as much as about FX3.
    """
    put_strike, call_strike = market_strangle_strikes(QUOTES, TERMS, YEARS, CONVENTION)
    assert call_strike == pytest.approx(CLARK_K_25C_MS, abs=5e-5)
    assert put_strike == pytest.approx(CLARK_K_25P_MS, abs=5e-5)
    assert dns_strike(CONVENTION, TERMS, ATM_VOL**2 * YEARS) == pytest.approx(CLARK_K_ATM, abs=5e-5)

    # the premise: these are NOT the smile strikes -- §3.7 says so explicitly, and oracle 4 rests on it
    assert abs(call_strike - CLARK_K_25C) > 1e-3
    assert abs(put_strike - CLARK_K_25P) > 1e-3


def test_the_RECOVERED_SMILE_reproduces_CLARKS_TABLE_3_5_strikes_and_volatilities(smile):
    """Oracle 1 — the anchor. Clark's printed smile, strike by strike.

    Table 3.5 rounds to the pip and to 1bp, so the tolerances are the table's own resolution, not a
    band chosen to pass.
    """
    assert smile.strike_at_delta(0.25, CALL) == pytest.approx(CLARK_K_25C, abs=5e-5)
    assert smile.strike_at_delta(0.25, PUT) == pytest.approx(CLARK_K_25P, abs=5e-5)

    assert smile.volatility(CLARK_K_25C) == pytest.approx(CLARK_VOL_25C, abs=1e-4)
    assert smile.volatility(CLARK_K_25P) == pytest.approx(CLARK_VOL_25P, abs=1e-4)
    # Condition (3.17) is EXACT at the smile's own ATM strike (the centring makes it `exp(c0)`);
    # Clark's printed 1.3620 is rounded to the pip, so the claim there is a table-resolution one.
    assert smile.volatility(smile.atm_strike) == pytest.approx(ATM_VOL, rel=1e-12)
    assert smile.atm_strike == pytest.approx(CLARK_K_ATM, abs=5e-5)
    assert smile.volatility(CLARK_K_ATM) == pytest.approx(ATM_VOL, abs=1e-5)
    # and at the MARKET-strangle strikes, which the smile must also price (Table 3.5's other two rows)
    assert smile.volatility(CLARK_K_25C_MS) == pytest.approx(CLARK_VOL_AT_25C_MS, abs=1e-4)
    assert smile.volatility(CLARK_K_25P_MS) == pytest.approx(CLARK_VOL_AT_25P_MS, abs=1e-4)


def test_the_RECOVERED_COEFFICIENTS_corroborate_CLARKS_and_c0_PROVES_the_centring_ruling(smile):
    """§3.9.1's printed `c_0, c_1, c_2`, as corroboration of the anchor rather than as the anchor.

    **`c_0` is the load-bearing one**: Clark prints `-1.701005`, and `ln(sigma_ATM) = ln(0.1825) =`
    the same number to six decimals. That identity holds **only** if `delta` vanishes at the ATM
    strike — which is the (3.22) reading this file's docstring rules, forced by condition (3.17)
    rather than chosen. So this assertion is the ruling's own oracle, not a coefficient check.
    """
    c0, c1, c2 = smile.coefficients
    assert c0 == pytest.approx(math.log(ATM_VOL), rel=1e-12)
    assert c0 == pytest.approx(CLARK_COEFFICIENTS[0], abs=1e-6)
    assert c1 == pytest.approx(CLARK_COEFFICIENTS[1], abs=1e-4)
    assert c2 == pytest.approx(CLARK_COEFFICIENTS[2], abs=1e-2)

    # the premise that makes `c2` meaningful: the smile is genuinely CURVED, not a line in delta
    assert c2 > 0.5, c2


# =============================================================================================
# 2. The requirement oracles — derived from the finance (oracle 3).
# =============================================================================================

def test_the_RISK_REVERSAL_is_reproduced_as_a_VALUE_not_merely_a_SKEW_DIRECTION(smile):
    """(3.15)/(3.19) — `sigma_25C - sigma_25P = RR`, asserted as the **value**.

    The T43 lesson: a smile that skews the right way but by the wrong amount satisfies every
    sign-and-direction check. So the identity is pinned to 1e-10 and the *magnitude* premise is
    asserted beside it — the skew is 60bp, far outside the 1bp table resolution, so a mutation
    halving or dropping it cannot hide.
    """
    vol_call = smile.volatility(smile.strike_at_delta(0.25, CALL))
    vol_put = smile.volatility(smile.strike_at_delta(0.25, PUT))
    assert vol_call - vol_put == pytest.approx(RISK_REVERSAL, abs=1e-10)

    assert abs(RISK_REVERSAL) > 50e-4, "a 60bp skew -- the premise that makes this non-vacuous"
    assert vol_put > vol_call, "a negative risk reversal favours the put wing"


def test_the_SMILE_STRANGLE_is_the_AVERAGE_WING_PREMIUM_over_the_ATM_vol(smile):
    """(3.16)/(3.20) — `sigma_SS = (sigma_25C + sigma_25P)/2 - sigma_ATM`, the convexity half.

    Asserted as a value against the recovered `sigma_SS`, and with the magnitude premise: the
    convexity is ~95bp, so a mutation that convexifies by the wrong scale dies here even though the
    sign and the presence are both right.
    """
    vol_call = smile.volatility(smile.strike_at_delta(0.25, CALL))
    vol_put = smile.volatility(smile.strike_at_delta(0.25, PUT))
    assert 0.5 * (vol_call + vol_put) - ATM_VOL == pytest.approx(smile.smile_strangle, abs=1e-10)

    assert smile.smile_strangle > 50e-4, smile.smile_strangle
    assert 0.5 * (vol_call + vol_put) > ATM_VOL, "the strangle CONVEXIFIES -- both wings above ATM"


def test_the_MARKET_STRANGLE_and_the_SMILE_STRANGLE_are_DIFFERENT_OBJECTS(smile):
    """Oracle 4 — the T17 "two different objects" check, and the one that kills the classic error.

    A mutation that skipped the recovery and returned `sigma_MS` as the smile strangle would satisfy
    the reprice guard (it is telescoping) and every skew oracle above. So the **gap is asserted as
    measured** — small but non-zero — rather than the two being treated as one quantity.

    Clark (§3.7, after 3.16) states the exact condition under which they coincide: `RR = 0`. So the
    companion asserts the *collapse* at zero risk reversal, which proves the separation here is
    caused by the skew and not by an artefact.
    """
    assert smile.smile_strangle != MARKET_STRANGLE
    gap = abs(smile.smile_strangle - MARKET_STRANGLE)
    assert 1e-6 < gap < 1e-3, (smile.smile_strangle, MARKET_STRANGLE, gap)

    # Clark's stated degenerate case: at RR = 0 the two ARE equal
    flat_rr = recover_smile(
        FXSmileQuotes(atm_volatility=ATM_VOL, risk_reversal=0.0, market_strangle=MARKET_STRANGLE),
        TERMS, YEARS, CONVENTION,
    )
    assert flat_rr.smile_strangle == pytest.approx(MARKET_STRANGLE, abs=1e-6), (
        "Clark §3.7: sigma_MS = sigma_SS exactly when RR = 0 -- so a fixture with RR = 0 would hide "
        "the conflation mutation entirely"
    )


# =============================================================================================
# 3. The reprice round trip — a GUARD, stated as telescoping (oracle 2).
# =============================================================================================

def test_the_recovered_smile_REPRICES_the_market_strangle_which_is_a_GUARD_not_the_anchor(smile):
    """Oracle 2, and the docstring is the point: this holds **by construction** — repricing the
    market strangle is what the recovery's root-find solves, so a no-op "recovery" returning
    `sigma_MS` at both strikes would satisfy it too. It is a consistency guard (§4: a
    self-consistency check that telescopes is a guard, never the correctness anchor); the anchor is
    Clark's table, and oracle 4 is what kills the no-op.

    The absolute price level is pinned against Clark's printed 0.078630/0.078637 as well, which does
    *not* telescope — it is the source's own number.
    """
    put_strike, call_strike = market_strangle_strikes(QUOTES, TERMS, YEARS, CONVENTION)
    target = market_strangle_price(QUOTES, TERMS, YEARS, CONVENTION)
    assert target == pytest.approx(CLARK_STRANGLE_PRICE, abs=1e-5)

    repriced = DF_DOMESTIC * (
        black_price(FORWARD, put_strike, smile.volatility(put_strike) ** 2 * YEARS, PUT)
        + black_price(FORWARD, call_strike, smile.volatility(call_strike) ** 2 * YEARS, CALL)
    )
    assert repriced == pytest.approx(target, rel=1e-9)
    assert repriced == pytest.approx(CLARK_STRANGLE_AT_SMILE, abs=1e-5)


# =============================================================================================
# 4. The reduction, and the companion that keeps it non-vacuous (oracle 5).
# =============================================================================================

def test_a_ZERO_RR_and_ZERO_STRANGLE_quote_recovers_a_FLAT_smile_that_IS_the_GK_vanilla():
    """Oracle 5 — the exact reduction. With no skew and no convexity the smile must be the constant
    `sigma_ATM`, so every strike prices at FX1's flat-vol GK number."""
    flat = recover_smile(
        FXSmileQuotes(atm_volatility=ATM_VOL, risk_reversal=0.0, market_strangle=0.0),
        TERMS, YEARS, CONVENTION,
    )
    for strike in (1.15, 1.25, CLARK_K_ATM, 1.45, 1.60):
        assert flat.volatility(strike) == pytest.approx(ATM_VOL, rel=1e-9), strike
        gk = DF_DOMESTIC * black_price(FORWARD, strike, ATM_VOL**2 * YEARS, CALL)
        smiled = DF_DOMESTIC * black_price(
            FORWARD, strike, flat.volatility(strike) ** 2 * YEARS, CALL
        )
        assert smiled == pytest.approx(gk, rel=1e-9), strike
    assert flat.smile_strangle == pytest.approx(0.0, abs=1e-8)


def test_the_COMPANION_a_real_quote_recovers_a_smile_that_is_provably_NOT_FLAT(smile):
    """The reduction above zeroes both parameters the smile consists of, so it is satisfied by an
    implementation that always returns `sigma_ATM` (§4/T39 — the reduction is blind to exactly what
    it degenerates). The companion exercises both: the skew and the convexity, each measured."""
    wing_call = smile.volatility(smile.strike_at_delta(0.25, CALL))
    wing_put = smile.volatility(smile.strike_at_delta(0.25, PUT))
    assert abs(wing_call - wing_put) > 50e-4, "it SKEWS"
    assert 0.5 * (wing_call + wing_put) - ATM_VOL > 50e-4, "it CONVEXIFIES"
    assert smile.volatility(1.15) > ATM_VOL + 100e-4, "and the far wing is far above the ATM vol"


# =============================================================================================
# 5. Where the recovery is WELL-DEFINED — the obligation (oracle 6).
# =============================================================================================

def test_the_RECOVERY_IS_UNIQUE_because_the_reprice_mismatch_is_MONOTONE_in_the_smile_strangle():
    """Oracle 6, and the answer is **stronger than the spec's worry**: the spec allowed for a market
    strangle repriceable by more than one smile, and it is not — the strangle price the recovery
    solves is **monotone increasing** in `sigma_SS`, so where a root exists it is the only one.

    Measured rather than argued: the mismatch is evaluated across the band and asserted strictly
    increasing. Monotonicity is the uniqueness proof, so this is the oracle that licenses a plain
    bracketed root-find instead of a global search.
    """
    from pricebook.models.fx_smile import strangle_reprice_mismatch

    previous = -math.inf
    for smile_strangle in (0.0, 0.002, 0.005, 0.0095, 0.015, 0.02, 0.04, 0.08):
        current = strangle_reprice_mismatch(smile_strangle, QUOTES, TERMS, YEARS, CONVENTION)
        assert current > previous, (smile_strangle, current, previous)
        previous = current

    # and it genuinely crosses zero inside the band -- the premise that a root exists at all
    low = strangle_reprice_mismatch(0.0, QUOTES, TERMS, YEARS, CONVENTION)
    high = strangle_reprice_mismatch(0.08, QUOTES, TERMS, YEARS, CONVENTION)
    assert low < 0.0 < high, (low, high)


def test_an_UNRECOVERABLE_quote_is_REFUSED_and_the_refusal_names_WHICH_bound():
    """The other half of oracle 6, and §4's refusal clause: each way the recovery can fail is named
    separately, so a mutation bypassing one guard cannot hide behind the other refusing identically.

    Two distinct failures: a risk reversal so large that a 25-delta wing vol would be **non-positive**
    (the smile cannot exist at all), and a market strangle the family cannot reprice **within the
    band** (no root). They are different diagnoses and a caller needs to tell them apart.
    """
    # A risk reversal so large that NO admissible smile strangle keeps both wings positive. The
    # boundary is measured, not guessed: with an 18.25% ATM vol the wings vanish once |RR|/2 exceeds
    # the vol itself, and the refusal fires when that pushes the floor past the search ceiling.
    with pytest.raises(ValueError, match="non-positive"):
        recover_smile(
            FXSmileQuotes(atm_volatility=ATM_VOL, risk_reversal=-1.50, market_strangle=MARKET_STRANGLE),
            TERMS, YEARS, CONVENTION,
        )

    # A market strangle no smile of this family can reprice. The threshold is **measured**, not
    # invented: sweeping the quote, a root still exists at 40 vol points and is gone by 60, because
    # the mismatch stays negative across the whole admissible band. Deliberately not an absurd
    # value - at a few hundred vol points FX2's strike map refuses first, with a *different*
    # diagnosis (see the tranche's findings), which would make this oracle test the wrong guard.
    with pytest.raises(ValueError, match="reprice"):
        recover_smile(
            FXSmileQuotes(atm_volatility=ATM_VOL, risk_reversal=RISK_REVERSAL, market_strangle=0.60),
            TERMS, YEARS, CONVENTION,
        )

    # the boundary is a real one: a LARGE but admissible risk reversal still recovers, so the
    # refusal above is not a blanket rejection of anything unusual
    wide = recover_smile(
        FXSmileQuotes(atm_volatility=ATM_VOL, risk_reversal=-0.06, market_strangle=MARKET_STRANGLE),
        TERMS, YEARS, CONVENTION,
    )
    # Condition (3.17) at the smile's OWN ATM strike, which is the exact claim. Asserting it at
    # Clark's printed 1.3620 instead would be asserting it 6e-6 away from that strike, and this
    # smile's curvature (a 6% risk reversal) moves the vol by ~1e-6 over that gap -- so the rounded
    # strike is the wrong place to make an exactness claim, however well it reads.
    assert wide.volatility(wide.atm_strike) == pytest.approx(ATM_VOL, rel=1e-12)


def test_the_QUOTES_refuse_a_NON_POSITIVE_ATM_vol_at_construction():
    """The quote bundle guards its own invariant: an ATM vol is a volatility, and `exp(c0)` is built
    from it, so a non-positive one has no smile to parameterise."""
    with pytest.raises(ValueError, match="positive"):
        FXSmileQuotes(atm_volatility=0.0, risk_reversal=0.0, market_strangle=0.0)


# =============================================================================================
# 6. The snapshot path, and the degeneracy premises the arc carries.
# =============================================================================================

def test_the_smile_recovers_from_a_SNAPSHOT_and_agrees_with_the_hand_built_terms(smile):
    """`fx_forward_terms` is the production path; this asserts the curves reproduce the transcribed
    discount factors, so the anchor above is not resting on hand-written numbers the tree cannot
    actually produce."""
    terms = fx_forward_terms(_market(), PAIR, EXPIRY)
    assert terms.rate == pytest.approx(FORWARD, rel=1e-9)
    assert terms.df_domestic == pytest.approx(DF_DOMESTIC, rel=1e-9)
    assert terms.spot == pytest.approx(SPOT, rel=1e-9)

    from_snapshot = recover_smile(QUOTES, terms, YEARS, CONVENTION)
    assert from_snapshot.coefficients == pytest.approx(smile.coefficients, rel=1e-7)


def test_the_FIXTURES_degeneracy_premises_hold_so_the_oracles_above_are_not_vacuous():
    """The arc's standing premises, asserted in one place (§4 / §9).

    `r_d != r_f` carries from FX1 (so the forward is off spot and the two curves are distinguishable);
    `RR != 0` and `sigma_MS != 0` keep the skew and convexity oracles alive; and `sigma_MS != sigma_SS`
    must be visible or oracle 4 cannot discriminate.
    """
    assert abs(DF_FOREIGN - DF_DOMESTIC) > 1e-3, "r_d != r_f"
    assert abs(FORWARD / SPOT - 1.0) > 1e-3, "the forward is off spot"
    assert RISK_REVERSAL != 0.0 and MARKET_STRANGLE != 0.0
    assert CONVENTION is FXDeltaConvention.PIPS_SPOT, (
        "EURUSD at 1Y quotes pips spot delta (Clark Table 3.1) -- a premium-adjusted convention "
        "would give different strikes and Clark's numbers would not apply"
    )
