"""The FX vanilla under Garman-Kohlhagen - FX1 (tranche 109), the FX arc's first tranche.

Source: `CLARK-2011-FX` ch 2, which flips `in-hand -> worked-from` at this first citation.

**The convention is the whole risk in this tranche**, in two halves:

1. For a pair `base/quote` the premium is in the **quote** currency, so *domestic = quote* and
   *foreign = base*, and the forward is covered-interest parity `F = S * DF_foreign / DF_domestic`.
   Swap the two and the forward inverts - which still prices to a plausible number, so oracle 3 is
   built specifically to catch that rather than to confirm the algebra.
2. **The notional is in the BASE currency and the PV in the QUOTE** - the first product in the tree
   where those two differ. `max(S_T - K, 0)` is quote-per-base, so a notional of base units gives a
   quote-currency payoff; a notional in the quote currency would be a different contract (a quanto),
   which the product refuses rather than silently converting.

The `r_d != r_f` premise runs through all of them: at equal rates the forward *is* spot, the
two-rate structure collapses to the equity case, and a mutation dropping or swapping the foreign
curve survives. That is FX's member of the tenth degenerate-fixture family.
"""

import math
from datetime import date, timedelta

import pytest

from pricebook.engine import price
from pricebook.foundation.day_count import DayCountConvention
from pricebook.foundation.money import Currency, CurrencyPair, Money
from pricebook.foundation.results import PricingFailure, PricingResult
from pricebook.market import CurveKey, CurveRole, CurveSet, DiscountCurve, MarketSnapshot
from pricebook.market.fx import fx_forward
from pricebook.models.black import black_price
from pricebook.models.garman_kohlhagen import GarmanKohlhagenModel
from pricebook.products.equity_option import EquityOptionKind
from pricebook.products.fx_vanilla import FXOptionKind, FXVanillaOption

VAL = date(2026, 1, 15)
DC = DayCountConvention.ACT_365_FIXED
USD = Currency("USD")
JPY = Currency("JPY")
#: `base/quote` = USD/JPY: one USD costs `SPOT` yen, so the premium is in JPY (**domestic = JPY**)
#: and a notional is a number of **USD**.
PAIR = CurrencyPair(USD, JPY)
SPOT = 150.0
STRIKE = 155.0
VOL = 0.11
EXPIRY = VAL + timedelta(days=365)
YEARS = 1.0
NOTIONAL = 1_000_000.0

#: **`r_d != r_f` is load-bearing.** JPY (domestic) at 0.4% and USD (foreign) at 4.6% is the real
#: shape of this pair and, more to the point, puts the forward ~4.1% off spot - so a dropped or
#: swapped foreign curve cannot hide. At equal rates every oracle in this file goes vacuous.
RATE_DOMESTIC, RATE_FOREIGN = 0.004, 0.046


def _curves(foreign: float = RATE_FOREIGN) -> CurveSet:
    return CurveSet(
        {
            CurveKey(CurveRole.DISCOUNT, JPY): DiscountCurve.flat(VAL, RATE_DOMESTIC, DC),
            CurveKey(CurveRole.DISCOUNT, USD): DiscountCurve.flat(VAL, foreign, DC),
        }
    )


def _market(spot: float = SPOT, foreign: float = RATE_FOREIGN) -> MarketSnapshot:
    return MarketSnapshot(
        valuation_date=VAL, curves=_curves(foreign), fx_spots={PAIR: spot}
    )


def _option(
    strike: float = STRIKE,
    kind: FXOptionKind = FXOptionKind.CALL,
    notional: float = NOTIONAL,
    expiry: date = EXPIRY,
) -> FXVanillaOption:
    return FXVanillaOption(
        pair=PAIR, strike=strike, expiry=expiry, notional=Money(notional, USD), kind=kind
    )


def _model(market: MarketSnapshot | None = None, vol: float = VOL) -> GarmanKohlhagenModel:
    return GarmanKohlhagenModel(market=market if market is not None else _market(), volatility=vol)


# ==========================================================================================
# 1. The closed form, transcribed - and the FORWARD is what is actually being transcribed.
# ==========================================================================================

def _clark_gk(
    spot: float, strike: float, df_d: float, df_f: float, vol: float, years: float, omega: float
) -> float:
    """Clark ch 2's European GK value, per unit of BASE notional, transcribed independently.

    Written in the source's own shape - `omega * DF_d * [F*N(omega d+) - K*N(omega d-)]` with
    `d+- = [ln(F/K) +- V^2/2] / V` - rather than by calling `black_price`, so the transcription
    anchor is **the forward and the `d+-` construction**. `black_price` has been verified since
    tranche 5, and a reference that called it would restate the code under test rather than check
    it (§4 independence).
    """
    def cdf(z: float) -> float:
        """The normal CDF via `math.erfc`, which is the stable form in both tails (§4/T20a)."""
        return 0.5 * math.erfc(-z / math.sqrt(2.0))

    forward = spot * df_f / df_d
    v = vol * math.sqrt(years)
    d_plus = (math.log(forward / strike) + 0.5 * v * v) / v
    d_minus = d_plus - v
    return omega * df_d * (forward * cdf(omega * d_plus) - strike * cdf(omega * d_minus))


def test_the_GK_price_matches_the_transcribed_closed_form_POINTWISE():
    """Oracle 1 - the closed form, both directions, with the forward as the thing being pinned."""
    market = _market()
    df_d = market.curves.discount(JPY).df(EXPIRY)
    df_f = market.curves.discount(USD).df(EXPIRY)

    for strike in (130.0, 150.0, STRIKE, 180.0):
        for kind in FXOptionKind:
            result = price(_option(strike=strike, kind=kind), _model(market))
            assert isinstance(result, PricingResult), result
            expected = NOTIONAL * _clark_gk(
                SPOT, strike, df_d, df_f, VOL, YEARS, kind.omega
            )
            assert result.pv.amount == pytest.approx(expected, rel=1e-12, abs=0.0)
            assert result.pv.currency == JPY, "the premium is in the QUOTE currency"


def test_the_FORWARD_is_COVERED_INTEREST_PARITY_pinned_directly():
    """Oracle 5 - `F = S * DF_foreign / DF_domestic`, against an independent computation.

    Pinned on its own and not only through the price, because the price is monotone in the forward:
    a *wrong* forward still gives a plausible-looking price, and the forward is exactly what a
    swapped-curve mutation corrupts.
    """
    market = _market()
    df_d = market.curves.discount(JPY).df(EXPIRY)
    df_f = market.curves.discount(USD).df(EXPIRY)
    expected = SPOT * df_f / df_d

    assert fx_forward(market, PAIR, EXPIRY) == pytest.approx(expected, rel=1e-14, abs=0.0)

    # The premise that gives every oracle here its power: the forward is MATERIALLY off spot, so
    # swapping the two curves is a visible error and not a rounding one.
    assert abs(expected / SPOT - 1.0) > 0.03, (expected, SPOT)
    # And the direction is the one CIP requires: the higher-rate currency trades at a forward
    # DISCOUNT in the other's terms, so with USD (foreign) above JPY (domestic) the forward is BELOW
    # spot. A swapped pair of curves would put it above, which this would catch on its own.
    assert expected < SPOT, "USD at the higher rate must buy fewer JPY forward than spot"


# ==========================================================================================
# 2. Requirement oracles - true for ALL parameters, so they survive a transcription error.
# ==========================================================================================

def test_FX_PUT_CALL_PARITY_holds_at_every_strike():
    """Oracle 2 - `C - P = N * (DF_foreign*S - DF_domestic*K)`, derived from the finance.

    The FX form carries the **foreign** discount on the spot term, which is the structural
    difference from equity parity (`DF*(F-K)`, one curve) and precisely the half a domestic/foreign
    swap breaks. Model-free, so it survives a transcription error the price oracle would share.
    """
    market = _market()
    df_d = market.curves.discount(JPY).df(EXPIRY)
    df_f = market.curves.discount(USD).df(EXPIRY)

    for strike in (120.0, 150.0, STRIKE, 190.0):
        call = price(_option(strike=strike, kind=FXOptionKind.CALL), _model(market))
        put = price(_option(strike=strike, kind=FXOptionKind.PUT), _model(market))
        assert isinstance(call, PricingResult) and isinstance(put, PricingResult)
        parity = NOTIONAL * (df_f * SPOT - df_d * strike)
        assert call.pv.amount - put.pv.amount == pytest.approx(parity, rel=1e-11, abs=1e-6)


def test_the_DOMESTIC_FOREIGN_MEASURE_SYMMETRY_which_has_no_equity_analogue():
    """Oracle 3 - **the arc's signature requirement oracle** (Clark ch 2, the inverse pair).

    One contract, valued in two currencies' risk-neutral measures. A call on `base/quote` struck
    `K`, on one unit of base, pays `max(S_T - K, 0)` quote. Converting that payoff into base at `T`
    gives `max(1 - K/S_T, 0) = K * max(1/K - X_T, 0)` with `X_T = 1/S_T`, i.e. **`K` puts on the
    inverse pair, struck `1/K`, on one unit of the original quote** - and today's base value of the
    same contract is `V_quote / S_0`. So

        V_quote  =  S_0 * K * V_base

    **Measured and reported, not pre-committed.** The spec stated the obligation (*the two
    valuations must agree under the inversion*) and left the scaling to the build, which is §4's
    obligation-not-form rule; the `S_0 * K` factor is derived above and checked below.

    **This is the oracle that catches domestic/foreign being swapped**, and it has no equity
    counterpart - an equity option has one numeraire, so there is nothing to invert.
    """
    market = _market()
    call = price(_option(strike=STRIKE, kind=FXOptionKind.CALL, notional=1.0), _model(market))
    assert isinstance(call, PricingResult), call
    assert call.pv.currency == JPY

    # The mirrored contract: the inverse pair, reciprocal strike, reciprocal spot, one unit of JPY.
    # The curves need no change at all - they are keyed by `Currency`, and which of the two is
    # "domestic" is a fact about the PAIR, not about the curve set. That is itself the convention
    # under test: only `pair` tells the engine which curve discounts.
    inverse_market = MarketSnapshot(
        valuation_date=VAL, curves=_curves(), fx_spots={PAIR.inverse: 1.0 / SPOT}
    )
    mirrored = FXVanillaOption(
        pair=PAIR.inverse,
        strike=1.0 / STRIKE,
        expiry=EXPIRY,
        notional=Money(1.0, JPY),
        kind=FXOptionKind.PUT,
    )
    put = price(mirrored, GarmanKohlhagenModel(market=inverse_market, volatility=VOL))
    assert isinstance(put, PricingResult), put
    assert put.pv.currency == USD, "the mirrored contract's premium is in the mirrored quote"

    assert call.pv.amount == pytest.approx(SPOT * STRIKE * put.pv.amount, rel=1e-12, abs=0.0)

    # The premise: the two legs are nowhere near equal, so the `S_0 * K` factor is doing real work
    # and the identity is not passing by both sides being the same number.
    assert call.pv.amount / put.pv.amount > 1_000.0


# ==========================================================================================
# 3. The reduction, with the companion that keeps it from being vacuous.
# ==========================================================================================

def test_at_ZERO_FOREIGN_RATE_the_GK_price_reduces_to_EQUITY_BLACK_exactly():
    """Oracle 4 - the exact reduction. `DF_foreign == 1` makes `F = S / DF_domestic`, which *is* the
    dividend-free equity forward, so GK must give Black's number exactly rather than approach it.

    Deliberately checked against `black_price` with an **equity** direction enum: the claim is that
    FX1 adds the forward and nothing else to a core verified since tranche 5.
    """
    market = _market(foreign=0.0)
    df_d = market.curves.discount(JPY).df(EXPIRY)
    result = price(_option(), _model(market))
    assert isinstance(result, PricingResult), result

    equity_forward = SPOT / df_d
    expected = NOTIONAL * df_d * black_price(
        equity_forward, STRIKE, VOL * VOL * YEARS, EquityOptionKind.CALL
    )
    assert result.pv.amount == pytest.approx(expected, rel=1e-13, abs=0.0)


def test_the_COMPANION_a_NONZERO_foreign_rate_moves_the_price_OFF_the_equity_value():
    """The reduction above zeroes the very parameter the FX structure lives in, so it is blind to it
    (§4/T39): an implementation ignoring the foreign curve entirely would satisfy it. The companion
    exercises `r_f != 0`, which is the `r_d != r_f` premise made load-bearing."""
    at_zero = price(_option(), _model(_market(foreign=0.0)))
    at_real = price(_option(), _model(_market(foreign=RATE_FOREIGN)))
    assert isinstance(at_zero, PricingResult) and isinstance(at_real, PricingResult)

    # A 4.6% foreign rate pulls the forward ~4.5% below the equity forward, so this out-of-the-money
    # call loses a large fraction of its value - not a rounding difference.
    assert at_real.pv.amount < at_zero.pv.amount
    assert abs(at_real.pv.amount / at_zero.pv.amount - 1.0) > 0.25, (
        at_real.pv.amount,
        at_zero.pv.amount,
    )


# ==========================================================================================
# 4. The contract: the notional convention, invariant 6, and which refusal fires.
# ==========================================================================================

def test_a_notional_in_the_QUOTE_currency_is_REFUSED_as_a_different_contract():
    """The base/quote notional convention, asserted where it is decided. A notional in the quote
    currency is a quanto, not this contract scaled, so the product refuses rather than convert."""
    with pytest.raises(ValueError, match="quanto"):
        FXVanillaOption(
            pair=PAIR,
            strike=STRIKE,
            expiry=EXPIRY,
            notional=Money(NOTIONAL, JPY),
            kind=FXOptionKind.CALL,
        )


def test_a_SETTLED_FX_option_is_PV_ZERO_in_the_QUOTE_currency_and_is_IN_THE_MONEY():
    """Invariant 6, with the standing premise of the tenth degenerate-fixture family: the fixture
    straddles the valuation date **and** is in the money, so a fall-through to intrinsic would
    differ from PV 0 (an out-of-the-money expired option's intrinsic is 0 too, which is exactly
    what makes the guard invisible)."""
    settled = _option(strike=100.0, expiry=VAL)  # deep ITM at a spot of 150
    result = price(settled, _model())
    assert isinstance(result, PricingResult), result
    assert result.pv.amount == 0.0
    # The zero carries the PAYOUT currency, not the notional's - the settled path must not be the
    # one place the base/quote convention is dropped.
    assert result.pv.currency == JPY

    # The premise: live, the same deep-ITM option is worth ~50 JPY per USD on a 1m USD notional.
    live = price(_option(strike=100.0), _model())
    assert isinstance(live, PricingResult) and live.pv.amount > 4.0e7


def test_a_MISSING_FX_SPOT_and_a_MISSING_CURVE_are_FAILURE_VALUES_naming_WHICH():
    """§3.4 - failure is a returned value - and §4's refusal-oracle clause: each refusal names the
    input that is missing, so a mutation confusing the two guards cannot hide behind the other
    producing an indistinguishable refusal."""
    no_spot = MarketSnapshot(valuation_date=VAL, curves=_curves(), fx_spots={})
    outcome = price(_option(), GarmanKohlhagenModel(market=no_spot, volatility=VOL))
    assert isinstance(outcome, PricingFailure), outcome
    assert "USDJPY" in outcome.reason and "spot" in outcome.reason, outcome.reason

    no_foreign_curve = MarketSnapshot(
        valuation_date=VAL,
        curves=CurveSet(
            {CurveKey(CurveRole.DISCOUNT, JPY): DiscountCurve.flat(VAL, RATE_DOMESTIC, DC)}
        ),
        fx_spots={PAIR: SPOT},
    )
    outcome = price(_option(), GarmanKohlhagenModel(market=no_foreign_curve, volatility=VOL))
    assert isinstance(outcome, PricingFailure), outcome
    assert "spot" not in outcome.reason, (
        f"the missing-curve refusal must not read as a missing-spot one: {outcome.reason!r}"
    )
    assert "USD" in outcome.reason, outcome.reason


# ==========================================================================================
# 5. The representation's currency-generality test - the other half of FX1's pull.
# ==========================================================================================

def test_an_FX_OPTION_SITS_IN_A_BOOK_BESIDE_AN_EQUITY_OPTION_and_the_book_values():
    """The §0 representation contract, exercised across asset classes for the first time.

    R1's `Trade`/`Position`/`price(product, model)` were built and oracled on rates, inflation,
    equity and credit - all of which price in the **notional's own** currency. An FX option is the
    first product whose notional currency and premium currency *differ*, so it is the first real
    test that the representation is currency-general rather than quietly assuming they agree. The
    book holds a USDJPY call (notional in USD, premium in JPY) beside a JPY equity option, reports
    in JPY, and must value to the sum of the two legs.

    This is the structural half of FX1's pull: the arc exists to add FX pricing, and it earns its
    place in the R-track by being the test §1 named ("FX is the literature arc after R3, the test
    the representation is currency-general").
    """
    from pricebook.engine.position import position_value
    from pricebook.market.equity import EquityAsset, EquityUnderlying
    from pricebook.models.equity_black import EquityBlackModel
    from pricebook.products.equity_option import EuropeanEquityOption
    from pricebook.products.position import Position
    from pricebook.products.trade import Trade, TradeDirection

    nikkei = EquityAsset("NKY")
    market = MarketSnapshot(
        valuation_date=VAL,
        curves=_curves(),
        fx_spots={PAIR: SPOT},
        equities={nikkei: EquityUnderlying(spot=28_000.0, repo_rate=0.0)},
    )

    fx_leg = _option(notional=1_000_000.0)
    equity_leg = EuropeanEquityOption(
        asset=nikkei,
        strike=29_000.0,
        expiry=EXPIRY,
        notional=Money(100.0, JPY),
        kind=EquityOptionKind.CALL,
    )
    book = Position(
        trades=(
            Trade(product=fx_leg, units=1.0, direction=TradeDirection.LONG),
            Trade(product=equity_leg, units=1.0, direction=TradeDirection.LONG),
        ),
        currency=JPY,
    )
    gk = GarmanKohlhagenModel(market=market, volatility=VOL)
    eq = EquityBlackModel(market=market, volatility=0.20)

    total = position_value(book, (gk, eq))
    assert isinstance(total, PricingResult), total
    assert total.pv.currency == JPY

    standalone_fx = price(fx_leg, gk)
    standalone_equity = price(equity_leg, eq)
    assert isinstance(standalone_fx, PricingResult) and isinstance(standalone_equity, PricingResult)
    assert total.pv.amount == pytest.approx(
        standalone_fx.pv.amount + standalone_equity.pv.amount, rel=1e-14, abs=0.0
    )

    # The premise: BOTH legs carry real value, so the sum is not passing because one of them is
    # zero - the degenerate shape that would make this a single-product test wearing a book's
    # clothes. And they are the same order of magnitude, so neither hides inside the other's ULPs.
    assert standalone_fx.pv.amount > 1.0e6 and standalone_equity.pv.amount > 1.0e4
    ratio = standalone_fx.pv.amount / standalone_equity.pv.amount
    assert 0.01 < ratio < 100.0, ratio


def test_an_FX_OPTION_IN_THE_WRONG_BOOK_CURRENCY_IS_REFUSED_in_the_QUOTE_currency_terms():
    """The companion to the test above, and the point where FX's two currencies could go wrong
    silently. `Position` refuses a trade pricing outside the book's currency - and for an FX option
    the currency it must be judged on is the **quote**, not the notional's **base**. A book in USD
    holding a USDJPY call must be refused *naming JPY*: judging it by the notional would let a
    USD-reporting book sum yen into dollars, which is the exact failure `Position.currency` exists
    to prevent.
    """
    from pricebook.engine.position import position_value
    from pricebook.products.position import Position
    from pricebook.products.trade import Trade, TradeDirection

    usd_book = Position(
        trades=(Trade(product=_option(), units=1.0, direction=TradeDirection.LONG),),
        currency=USD,
    )
    outcome = position_value(usd_book, (_model(),))
    assert isinstance(outcome, PricingFailure), outcome
    assert "USD" in outcome.reason and "JPY" in outcome.reason, outcome.reason


def test_a_SETTLED_FX_option_needs_NO_MARKET_DATA_AT_ALL_which_pins_WHERE_the_guard_SITS():
    """The invariant-6 guard's **second independent killer**, added because the first sweep found it
    a single-point-of-failure oracle (§9) - and this family has already shipped three defects
    (T40/T42/T44b), so a guard against a previously-shipped hole is exactly the one that wants two.

    Independent of the PV-0 test in the way that matters: that one checks the guard's *answer*, this
    one checks its *position*. An empty snapshot has no spot and no curves, so a settled option can
    only return PV 0 if the guard runs **before** the lookups; a guard moved after them - or
    bypassed - returns a `PricingFailure` here while still giving 0 wherever the data happens to
    exist. A settled trade is not an unpriceable one (§3.6).
    """
    empty = MarketSnapshot(valuation_date=VAL, curves=CurveSet({}), fx_spots={})
    result = price(_option(strike=100.0, expiry=VAL), GarmanKohlhagenModel(market=empty, volatility=VOL))
    assert isinstance(result, PricingResult), result
    assert result.pv == Money(0.0, JPY)

    # The premise: on this same empty snapshot a LIVE option genuinely cannot be priced, so the zero
    # above is the guard firing and not the engine being indifferent to missing data.
    live = price(_option(strike=100.0), GarmanKohlhagenModel(market=empty, volatility=VOL))
    assert isinstance(live, PricingFailure), live
