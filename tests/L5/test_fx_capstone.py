"""The FX capstone: a mixed FX book priced, risked and stressed end to end — FX5 (tranche 115).

The FX arc's close, and the first full **"serve an FX desk"** demonstration: a `Position` across two
currency pairs, priced (FX1's GK engine, one leg struck off FX3's recovered smile), risked (FX4's
greeks reaching through R2's bumps) and stressed (R3's scenario/P&L), aggregated on R1's report shape.

**It composes; it builds nothing.** That is the result, not a shortcut. The spec allowed the capstone
to *pull* an analytic FX vanna if the joint-move explain needed one — and it does not, because
`risk/attribution.py` computes every term by **finite differencing** (`_cross_difference` differences
`book_greek`, which itself bumps and reprices). So the spot×vol cross term is live on an FX book with
**no new pricing code at all**, which is a stronger statement of the arc's thesis than pulling a greek
would have been: R1, R2 and R3 are currency-general *as built*. Vanna and volga stay deferred, which
is what §6 requires of a capability nothing present consumes.

**The reachable-factor question, settled before the oracles (the R3.3 lesson).** The bump surface
reaches the FX spot (`fx_spot_bump`), each currency curve independently (`currency_curve_bump` —
FX4's two-rho bump), the scalar GK vol (`volatility_bump`) and the valuation date. It does **not**
reach a smile-surface shock: there is no smile bump, which is the FX analogue of R3.3's commodity-spot
gap, and it is recorded in `to_go_deeper` rather than claimed here. The struck-off-smile leg is still a
real book member under stress — its forward and its moneyness move with the spot and curve shocks — it
simply is not shocked in its own smile wings.
"""

import math
from datetime import date, timedelta

import pytest

from pricebook.foundation.day_count import DayCountConvention
from pricebook.foundation.money import Currency, CurrencyPair, Money
from pricebook.foundation.results import PricingFailure, PricingResult
from pricebook.engine import price
from pricebook.market import CurveKey, CurveRole, CurveSet, DiscountCurve, MarketSnapshot
from pricebook.market.fx import fx_forward_terms
from pricebook.models.fx_delta import FXDeltaConvention
from pricebook.models.fx_smile import FXSmileQuotes, recover_smile
from pricebook.models.garman_kohlhagen import GarmanKohlhagenModel
from pricebook.products.fx_vanilla import FXOptionKind, FXVanillaOption
from pricebook.products.position import Position
from pricebook.products.pricing_request import PricingRequest
from pricebook.products.trade import Trade, TradeDirection
from pricebook.risk.attribution import Axis, attribute
from pricebook.risk.bumps import currency_curve_bump, fx_spot_bump, volatility_bump
from pricebook.risk.fx_greeks import (
    fx_vanilla_delta,
    fx_vanilla_gamma,
    fx_vanilla_rho_domestic,
    fx_vanilla_rho_foreign,
    fx_vanilla_vega,
)
from pricebook.risk.scenario import scenario_pnl
from pricebook.risk.scenario_report import scenario_report

CALL, PUT = FXOptionKind.CALL, FXOptionKind.PUT
LONG, SHORT = TradeDirection.LONG, TradeDirection.SHORT

VAL = date(2026, 1, 15)
DC = DayCountConvention.ACT_365_FIXED
EUR, USD, GBP = Currency("EUR"), Currency("USD"), Currency("GBP")
#: **Both pairs quote USD, and that is forced rather than chosen — found at build.** An FX option
#: pays in its pair's QUOTE currency (FX1), and `Position` refuses to net unlike currencies (R1's
#: ruling; "dollars and euros added together" is the defect that guard exists to prevent). So a book
#: reporting in USD can hold EURUSD and GBPUSD but **not** USDJPY, which pays yen. The spec asked for
#: ">= 2 currency pairs" and the representation grants that only *within a shared quote currency*; a
#: true cross-payout book needs cross-currency netting, which §0 does not model and FX5 does not add.
EURUSD, GBPUSD = CurrencyPair(EUR, USD), CurrencyPair(GBP, USD)
EXPIRY = VAL + timedelta(days=365)
YEARS = 1.0

EURUSD_SPOT, GBPUSD_SPOT = 1.3465, 1.5600
#: `r_d != r_f` on BOTH pairs, carried from FX1/FX2/FX4 — it is what makes the two-rho scenario
#: (oracle 5) non-degenerate, since at equal rates the two curves are indistinguishable.
RATE_USD, RATE_EUR, RATE_GBP = 0.030, 0.008, 0.045
ATM_VOL = 0.1825


def _market(eurusd: float = EURUSD_SPOT, gbpusd: float = GBPUSD_SPOT) -> MarketSnapshot:
    return MarketSnapshot(
        valuation_date=VAL,
        curves=CurveSet(
            {
                CurveKey(CurveRole.DISCOUNT, USD): DiscountCurve.flat(VAL, RATE_USD, DC),
                CurveKey(CurveRole.DISCOUNT, EUR): DiscountCurve.flat(VAL, RATE_EUR, DC),
                CurveKey(CurveRole.DISCOUNT, GBP): DiscountCurve.flat(VAL, RATE_GBP, DC),
            }
        ),
        fx_spots={EURUSD: eurusd, GBPUSD: gbpusd},
    )


def _smile_volatility(market: MarketSnapshot, strike: float) -> float:
    """FX3's recovered smile, read at `strike` — the struck leg's price-any-strike path.

    This is the capstone's use of FX3: the market quotes an ATM vol, a risk reversal and a market
    strangle, FX3 recovers a smile, and the leg is priced at **that smile's** volatility for its own
    strike rather than at a flat ATM vol. Priced through the same GK engine, so no new pricing.
    """
    smile = recover_smile(
        FXSmileQuotes(atm_volatility=ATM_VOL, risk_reversal=-0.0060, market_strangle=0.0095),
        fx_forward_terms(market, EURUSD, EXPIRY),
        YEARS,
        FXDeltaConvention.PIPS_SPOT,
    )
    return smile.volatility(strike)


#: The book's three legs. **Two pairs, two signs, two strikes, and one settled trade** — the
#: degeneracy premise additivity rests on (§4 / the T92 family): a single-pair, single-sign book
#: cannot tell a dropped leg from a double-counted one, and without a settled trade invariant 6's
#: branch is never reached.
VANILLA = FXVanillaOption(
    pair=EURUSD, strike=1.3620, expiry=EXPIRY, notional=Money(1_000_000.0, EUR), kind=CALL
)
#: Struck away from the money so the smile's volatility differs from the ATM vol materially.
STRUCK = FXVanillaOption(
    pair=EURUSD, strike=1.5410, expiry=EXPIRY, notional=Money(2_500_000.0, EUR), kind=CALL
)
#: A different pair, the opposite sign, and a put — so the book is not one trade wearing three hats.
CROSS_PAIR = FXVanillaOption(
    pair=GBPUSD, strike=1.6000, expiry=EXPIRY, notional=Money(3_000_000.0, GBP), kind=PUT
)
#: Settled AND in the money, the standing R-track premise: an out-of-the-money expired option's
#: intrinsic is zero too, so the guard would be invisible (the F-4.1 shape).
SETTLED = FXVanillaOption(
    pair=EURUSD, strike=1.10, expiry=VAL, notional=Money(4_000_000.0, EUR), kind=CALL
)


def _request(market: MarketSnapshot | None = None) -> PricingRequest:
    """The mixed FX book as a pricing request — R1's shape, unchanged.

    One model per product type is R1's `assignment` granularity, so the struck leg cannot carry its
    own smile-derived vol through a second `GarmanKohlhagenModel` of the same product type. The book
    therefore prices every `FXVanillaOption` under one model, and the smile's contribution is
    asserted separately (`test_the_SMILE_prices_the_struck_leg_away_from_the_ATM_vol`) — a limit of
    the representation, stated rather than worked around, and the honest reading of R1's granularity
    note ("keyed by **product type**, which is the desk-natural granularity").
    """
    snapshot = market if market is not None else _market()
    return PricingRequest(
        position=Position(
            trades=(
                Trade(product=VANILLA, units=1.0, direction=LONG),
                Trade(product=STRUCK, units=1.0, direction=SHORT),
                Trade(product=CROSS_PAIR, units=1.0, direction=LONG),
                Trade(product=SETTLED, units=1.0, direction=LONG),
            ),
            currency=USD,
        ),
        assignment={
            FXVanillaOption: GarmanKohlhagenModel(market=snapshot, volatility=ATM_VOL)
        },
        as_of=VAL,
    )


#: The live cross term is **spot × vol** (vanna), per the reachable-factor analysis above. The steps
#: sit far below the shocks, which is T100's expansion-order regime: a second-order rate oracle needs
#: `shock >> FD-step` or it measures the step's own noise.
def _spot_vol_axes(shock_spot: float = 0.02, shock_vol: float = 0.01) -> tuple[Axis, ...]:
    return (
        Axis(bump=fx_spot_bump(EURUSD), shock=shock_spot, step=1e-4),
        Axis(bump=volatility_bump, shock=shock_vol, step=1e-4),
    )


# =============================================================================================
# 1. The book prices, and the smile is doing real work.
# =============================================================================================

def test_the_MIXED_FX_BOOK_prices_and_every_LEG_is_NON_DEGENERATE():
    """The premise every oracle below rests on, asserted first (§4 / the T92 family).

    A book whose legs are the same sign, the same pair or worth nothing cannot tell a dropped leg
    from a double-counted one, so additivity (oracle 3) would be vacuous. Each live leg is asserted
    materially valued, the signs genuinely opposed, and the two pairs genuinely different.
    """
    market = _market()
    model = GarmanKohlhagenModel(market=market, volatility=ATM_VOL)
    values = {}
    for name, product in (("vanilla", VANILLA), ("struck", STRUCK), ("cross", CROSS_PAIR)):
        result = price(product, model)
        assert isinstance(result, PricingResult), (name, result)
        values[name] = result.pv.amount
        assert abs(result.pv.amount) > 1_000.0, (name, result.pv.amount)

    assert VANILLA.pair != CROSS_PAIR.pair, "two pairs, or it is one pair wearing two hats"
    assert CROSS_PAIR.kind is PUT and VANILLA.kind is CALL
    # Both legs pay USD, which is what lets them share a book at all (see the pair definitions): an
    # FX option pays in its pair's QUOTE currency and `Position` refuses to net unlike currencies.
    assert price(CROSS_PAIR, model).pv.currency == USD
    assert price(VANILLA, model).pv.currency == USD


def test_the_SMILE_prices_the_struck_leg_away_from_the_ATM_vol():
    """FX3's contribution, asserted where the representation lets it be.

    `PricingRequest.assignment` is keyed by **product type**, so one `GarmanKohlhagenModel` serves
    every `FXVanillaOption` in the book and a per-leg smile vol cannot ride inside the request. The
    smile's effect is therefore pinned here directly: at the struck leg's own strike the recovered
    smile gives a volatility materially away from the ATM vol, and pricing at it moves the leg's
    value — so "priced off the smile" is a measured claim rather than a described one.
    """
    market = _market()
    smile_vol = _smile_volatility(market, STRUCK.strike)
    assert abs(smile_vol - ATM_VOL) > 20e-4, (smile_vol, ATM_VOL)

    at_atm = price(STRUCK, GarmanKohlhagenModel(market=market, volatility=ATM_VOL))
    at_smile = price(STRUCK, GarmanKohlhagenModel(market=market, volatility=smile_vol))
    assert isinstance(at_atm, PricingResult) and isinstance(at_smile, PricingResult)
    assert abs(at_smile.pv.amount / at_atm.pv.amount - 1.0) > 0.01, (
        at_atm.pv.amount, at_smile.pv.amount
    )


# =============================================================================================
# 2. The correctness anchor — the residual's convergence RATE on the FX book (oracle 2).
# =============================================================================================

def test_the_EXPLAINS_RESIDUAL_falls_at_the_SECOND_ORDER_RATE_on_the_FX_BOOK():
    """**The capstone's anchor.** A second-order explain of a joint spot×vol move leaves a residual
    that is `O(shock³)`, so halving the shocks must cut it by about eight — and that only holds if
    the **cross term is present and correct**. So the rate proves the whole FX position's risk
    accounts for a joint move, which is the R2↔R3 cross-check carried into FX.

    The consistency identity (terms + residual = the realised reprice) telescopes by construction and
    is the guard, not this; the **rate** is what a wrong cross term breaks.

    T100's regime is honoured: the steps stay at `1e-4` while the shocks fall from 0.04 to 0.01, so
    `shock >> step` throughout and the rate measures truncation rather than FD noise.
    """
    residuals = []
    for scale in (4.0, 2.0, 1.0):
        attribution = attribute(
            _request(), _spot_vol_axes(0.01 * scale, 0.005 * scale), order=2
        )
        assert not isinstance(attribution, PricingFailure), attribution
        residuals.append(abs(attribution.residual))

    ratios = [a / b for a, b in zip(residuals, residuals[1:])]
    for ratio in ratios:
        assert 6.0 < ratio < 11.0, (ratios, residuals)


def test_the_CROSS_TERM_IS_LIVE_and_DROPPING_it_breaks_the_rate():
    """The premise that makes the rate oracle discriminating: the spot×vol cross term is **non-zero**
    on this book, so a missing or wrong vanna is visible in the residual rather than lost in it.

    Measured as a comparison against a first-order explain, which has no cross term at all: its
    residual must be materially larger, which is what "the cross term is doing work" means.
    """
    axes = _spot_vol_axes()
    second = attribute(_request(), axes, order=2)
    first = attribute(_request(), axes, order=1)
    assert not isinstance(second, PricingFailure) and not isinstance(first, PricingFailure)

    assert "cross[0,1]" in second.terms, second.terms
    assert abs(second.terms["cross[0,1]"]) > 1.0, second.terms["cross[0,1]"]
    assert abs(second.residual) < 0.2 * abs(first.residual), (second.residual, first.residual)


def test_the_BOOK_IS_ANALYTIC_so_the_rate_runs_with_NO_SAMPLING_NOISE():
    """Oracle 6, stated rather than assumed. Unlike R3.3's mixed book, every leg here prices through
    a closed form (GK on a CIP forward), so the residual rate carries no Monte-Carlo band and the
    R3.3 obligation to state one does not arise. Asserted by repricing twice and requiring bit
    identity — an MC leg could not do that."""
    first = attribute(_request(), _spot_vol_axes(), order=2)
    second = attribute(_request(), _spot_vol_axes(), order=2)
    assert not isinstance(first, PricingFailure) and not isinstance(second, PricingFailure)
    assert first.residual == second.residual, "a sampled leg would not repeat exactly"
    assert first.terms == second.terms
    assert first.realised == second.realised


# =============================================================================================
# 3. Additivity, and the settled leg (oracles 3 and 4).
# =============================================================================================

def test_the_BOOKS_SCENARIO_PNL_IS_THE_SUM_of_the_trades(
):
    """Oracle 3 — a dropped or double-counted leg dies, *because* the book is non-degenerate (two
    pairs, opposite signs, four different notionals, asserted above).

    Each trade is priced as a one-trade book under the same scenario and the parts must sum to the
    whole. Deliberately not a single-trade comparison: a book of one would make the sum trivial.
    """
    axes = _spot_vol_axes()
    whole = attribute(_request(), axes, order=2)
    assert not isinstance(whole, PricingFailure), whole

    parts = []
    for trade in _request().position.trades:
        single = PricingRequest(
            position=Position(trades=(trade,), currency=USD),
            assignment=_request().assignment,
            as_of=VAL,
        )
        part = attribute(single, axes, order=2)
        assert not isinstance(part, PricingFailure), (trade.product, part)
        parts.append(part)

    assert whole.realised == pytest.approx(sum(p.realised for p in parts), rel=1e-9)
    for key in whole.terms:
        assert whole.terms[key] == pytest.approx(
            sum(p.terms[key] for p in parts), rel=1e-9, abs=1e-9
        ), key


def test_a_SETTLED_trade_contributes_ZERO_to_every_term_and_the_residual():
    """Oracle 4 — invariant 6 at book level. The settled leg is **in the money** (strike 1.10 against
    a spot of 1.3465), so a fall-through to intrinsic would contribute a large number rather than an
    invisible zero; its own explain must be zero in every term."""
    axes = _spot_vol_axes()
    settled_only = PricingRequest(
        position=Position(
            trades=(Trade(product=SETTLED, units=1.0, direction=LONG),), currency=USD
        ),
        assignment=_request().assignment,
        as_of=VAL,
    )
    attribution = attribute(settled_only, axes, order=2)
    assert not isinstance(attribution, PricingFailure), attribution
    assert attribution.realised == 0.0
    assert attribution.residual == 0.0
    assert all(value == 0.0 for value in attribution.terms.values()), attribution.terms

    # **And through the GREEK layer, not only the scenario path** — the sweep showed the capstone's
    # settled oracle reached the *engine's* invariant-6 guard (attribution bumps and reprices) while
    # `risk/fx_greeks.py` has a guard of its own that FX5 never touched, leaving it to a single
    # FX4 test. A capstone claiming a settled trade contributes nothing to the *risk* has to mean
    # both paths, and this family has already shipped three defects (T40/T42/T44b), which is exactly
    # when §9 prefers a second independent killer.
    settled_model = GarmanKohlhagenModel(market=_market(), volatility=ATM_VOL)
    for greek in (fx_vanilla_delta, fx_vanilla_gamma, fx_vanilla_vega,
                  fx_vanilla_rho_domestic, fx_vanilla_rho_foreign):
        assert greek(SETTLED, settled_model) == 0.0, greek.__name__

    # the premise: live, that same deep-ITM leg would dominate the book
    live = price(
        FXVanillaOption(
            pair=EURUSD, strike=1.10, expiry=EXPIRY, notional=SETTLED.notional, kind=CALL
        ),
        GarmanKohlhagenModel(market=_market(), volatility=ATM_VOL),
    )
    assert isinstance(live, PricingResult) and live.pv.amount > 500_000.0


# =============================================================================================
# 4. The two-rho scenario at book level (oracle 5) — the FX structure under stress.
# =============================================================================================

def test_the_TWO_RHO_SCENARIOS_move_the_book_through_DISTINCT_channels():
    """Oracle 5 — FX4's dual rho carried into the scenario layer, where it is the structure a
    single-rate book cannot exhibit: a domestic-curve stress and a foreign-curve stress are two
    different scenarios, and a mutation conflating them dies **at book level** here.
    """
    domestic = (Axis(bump=currency_curve_bump(USD), shock=0.0050, step=1e-6),)
    foreign = (Axis(bump=currency_curve_bump(EUR), shock=0.0050, step=1e-6),)
    report = scenario_report(
        _request(), {"usd-rates-up": domestic, "eur-rates-up": foreign}, order=1
    )
    assert not isinstance(report, PricingFailure), report

    usd, eur = report["usd-rates-up"], report["eur-rates-up"]
    assert usd.realised != eur.realised
    # opposite in sign at book level, inherited from the two rhos' opposing channels
    assert usd.realised * eur.realised < 0.0, (usd.realised, eur.realised)
    assert abs(abs(usd.realised) / abs(eur.realised) - 1.0) > 0.05, (usd.realised, eur.realised)


def test_the_REPORTS_PNL_EQUALS_scenario_pnl_which_TELESCOPES_and_is_the_GUARD():
    """Oracle 1, and its docstring is the point: the report forwards `scenario_pnl`, so this holds by
    construction and is a **consistency guard, not the anchor** (§4 — a self-consistency check that
    telescopes is satisfied by a no-op). The anchor is the residual rate above.
    """
    from pricebook.risk.scenario import Scenario

    axes = _spot_vol_axes()
    report = scenario_report(_request(), {"risk-off": axes}, order=2)
    assert not isinstance(report, PricingFailure), report

    shocked = Scenario(shocks=tuple((axis.bump, axis.shock) for axis in axes))
    direct = scenario_pnl(_request(), shocked)
    assert not isinstance(direct, PricingFailure), direct
    assert report["risk-off"].realised == pytest.approx(direct.amount, rel=1e-12)
