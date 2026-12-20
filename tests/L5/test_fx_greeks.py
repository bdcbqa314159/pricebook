"""The FX vanilla's analytic greeks — FX4 (tranche 114), the coverage-map filler.

**Source: `WYSTUP-2006-FX` ch 1 §1.2.3-§1.2.4, NOT `CLARK-2011-FX` — and that is a spec correction.**
The spec named Clark ch 2 for the greek closed forms; **Clark ch 2 does not contain them.** Its
§§2.1-2.12 are the model, the derivation, the valuation of Europeans, the law of one price, the term
structure, Breeden-Litzenberger and digitals, and the book's only greeks material is ch 10.7, "A Note
on Multicurrency Greeks". Wystup ch 1 §1.2.3 carries every greek this tranche needs, in exactly the
`(r_d, r_f, tau, phi)` dual-rate form — which is what `docs/references.md` already said of it ("Ch 1
(FX Options) covers the greeks"). So the register's own second FX source is the right one, and citing
it here flips `WYSTUP-2006-FX` to `worked-from` for the first time.

Transcribed from both renderings and reconciled (§4). `-layout` mangles the `d±` definition into a
garbled fraction while `-raw` gives it cleanly as `d± = [ln(f/K) ± sigma^2 tau/2] / (sigma sqrt(tau))`
— the same moneyness `black_price` has used since T5. The greeks themselves agreed between renderings
verbatim, (1.21) and (1.22) included.

    (1.10)  spot delta    dv/dx    =  phi * DF_f * N(phi d+)
    (1.13)  gamma         d2v/dx2  =  DF_f * n(d+) / (x sigma sqrt(tau))
    (1.18)  vega          dv/dsig  =  x * DF_f * sqrt(tau) * n(d+)
    (1.21)  rho domestic  dv/dr_d  =  phi * K * tau * DF_d * N(phi d-)
    (1.22)  rho foreign   dv/dr_f  = -phi * x * tau * DF_f * N(phi d+)

per unit of **base** notional, `v` being the domestic-currency value (Wystup 1.7 is FX1's GK price).

**What the tranche is really for.** Greeks were equity-only in `STATUS.md`, so 1.0's "risk a position
for the asset classes a desk trades" was unmet on the greek axis. The structural claim is not that FX
greeks exist but that **R2's framework carries to a two-rate instrument untouched**: every oracle
below differences the GK vanilla through `finite_difference_greek` **reused unchanged**, and its
working on an FX priceable is the proof R2 is not equity-shaped.

**The dual rho has no equity analogue**, which is why it is this tranche's signature oracle: `r_d`
moves the price by discounting, `r_f` by entering the forward through covered-interest parity, so they
are two different numbers from two independent curve bumps. On this fixture they are **opposite in
sign** for a call (+0.643 and -0.747 per unit notional), which a single-rho instrument cannot test.
"""

import math
from datetime import date, timedelta

import pytest

from pricebook.foundation.day_count import DayCountConvention
from pricebook.foundation.distributions import norm_cdf, norm_pdf
from pricebook.foundation.money import Currency, CurrencyPair, Money
from pricebook.foundation.results import PricingFailure, PricingResult
from pricebook.engine import price
from pricebook.market import CurveKey, CurveRole, CurveSet, DiscountCurve, MarketSnapshot
from pricebook.market.fx import fx_forward_terms
from pricebook.models.fx_delta import FXDeltaConvention, fx_delta
from pricebook.models.garman_kohlhagen import GarmanKohlhagenModel
from pricebook.products.fx_vanilla import FXOptionKind, FXVanillaOption
from pricebook.risk.bumps import currency_curve_bump, fx_spot_bump, volatility_bump
from pricebook.risk.finite_difference import finite_difference_greek
from pricebook.risk.fx_greeks import (
    fx_vanilla_delta,
    fx_vanilla_gamma,
    fx_vanilla_rho_domestic,
    fx_vanilla_rho_foreign,
    fx_vanilla_vega,
)

CALL, PUT = FXOptionKind.CALL, FXOptionKind.PUT

VAL = date(2026, 1, 15)
DC = DayCountConvention.ACT_365_FIXED
EUR, USD = Currency("EUR"), Currency("USD")
PAIR = CurrencyPair(EUR, USD)          # base EUR = foreign, quote USD = domestic
EXPIRY = VAL + timedelta(days=365)
YEARS = 1.0

SPOT = 1.3465
STRIKE = 1.3620
VOL = 0.1825
#: **`r_d != r_f` is load-bearing for the two rhos**, and these are 22 rate points apart: at equal
#: rates the two curves are indistinguishable, the forward collapses onto spot, and a mutation
#: conflating or dropping a rho survives everything. The FX member of the τ=1 family, carried from
#: FX1/FX2 and sharpest here, because the dual rho is the whole point of the tranche.
RATE_DOMESTIC, RATE_FOREIGN = 0.030, 0.008
NOTIONAL = 1_000_000.0                  # non-unit on purpose: a unit notional hides a scaling error


def _market(spot: float = SPOT) -> MarketSnapshot:
    return MarketSnapshot(
        valuation_date=VAL,
        curves=CurveSet(
            {
                CurveKey(CurveRole.DISCOUNT, USD): DiscountCurve.flat(VAL, RATE_DOMESTIC, DC),
                CurveKey(CurveRole.DISCOUNT, EUR): DiscountCurve.flat(VAL, RATE_FOREIGN, DC),
            }
        ),
        fx_spots={PAIR: spot},
    )


def _option(kind: FXOptionKind = CALL, strike: float = STRIKE, expiry: date = EXPIRY):
    return FXVanillaOption(
        pair=PAIR, strike=strike, expiry=expiry, notional=Money(NOTIONAL, EUR), kind=kind
    )


def _model(market: MarketSnapshot | None = None) -> GarmanKohlhagenModel:
    return GarmanKohlhagenModel(market=market if market else _market(), volatility=VOL)


def _d_plus_minus(spot: float = SPOT, strike: float = STRIKE) -> tuple[float, float]:
    """Wystup's `d±`, from the `-raw` rendering (the `-layout` one is garbled)."""
    terms = fx_forward_terms(_market(spot), PAIR, EXPIRY)
    root = VOL * math.sqrt(YEARS)
    d_plus = (math.log(terms.rate / strike) + 0.5 * root * root) / root
    return d_plus, d_plus - root


def _df(rate: float) -> float:
    return math.exp(-rate * YEARS)


# =============================================================================================
# 1. Each greek against Wystup's closed form, pointwise (oracle 2).
# =============================================================================================

@pytest.mark.parametrize("kind", [CALL, PUT])
def test_each_GREEK_matches_WYSTUPS_closed_form_POINTWISE(kind):
    """Wystup (1.10), (1.13), (1.18), (1.21), (1.22), transcribed independently and scaled by the
    base notional. Not composed from `black_delta`/`black_gamma`/`black_vega`: those are verified
    since T5, so a reference that called them would restate the code under test rather than check the
    **two-rate adjustment**, which is this tranche's actual content (§4 independence).
    """
    omega = kind.omega
    d_plus, d_minus = _d_plus_minus()
    df_d, df_f = _df(RATE_DOMESTIC), _df(RATE_FOREIGN)
    product, model = _option(kind), _model()

    expected = {
        fx_vanilla_delta: omega * df_f * norm_cdf(omega * d_plus),
        fx_vanilla_gamma: df_f * norm_pdf(d_plus) / (SPOT * VOL * math.sqrt(YEARS)),
        fx_vanilla_vega: SPOT * df_f * math.sqrt(YEARS) * norm_pdf(d_plus),
        fx_vanilla_rho_domestic: omega * STRIKE * YEARS * df_d * norm_cdf(omega * d_minus),
        fx_vanilla_rho_foreign: -omega * SPOT * YEARS * df_f * norm_cdf(omega * d_plus),
    }
    for greek, per_unit in expected.items():
        got = greek(product, model)
        assert got == pytest.approx(NOTIONAL * per_unit, rel=1e-12), (greek.__name__, kind)


def test_the_SPOT_DELTA_is_FX2s_PIPS_SPOT_delta_a_CROSS_TRANCHE_oracle():
    """Oracle 4 — Wystup (1.10) *is* Clark's pips-spot delta, computed by independent code each side.

    FX2 built `fx_delta(PIPS_SPOT, ...)` from Clark ch 3's convention table; this tranche derives
    `∂PV/∂S` from Wystup ch 1's greek list. Two books, two code paths, one quantity — so the
    agreement is evidence about FX2 as much as FX4, and it pins the convention the whole arc rests on
    (a spot delta carries the **foreign** discount factor, not a bare `N(d₊)`).
    """
    terms = fx_forward_terms(_market(), PAIR, EXPIRY)
    for kind in (CALL, PUT):
        analytic = fx_vanilla_delta(_option(kind), _model())
        convention = fx_delta(
            FXDeltaConvention.PIPS_SPOT, terms, STRIKE, VOL * VOL * YEARS, kind
        )
        assert analytic == pytest.approx(NOTIONAL * convention, rel=1e-12), kind

    # the premise: the foreign DF is materially off 1, so "carries DF_f" is a real claim and not a
    # rounding one -- at r_f = 0 this oracle could not tell the two conventions apart
    assert abs(_df(RATE_FOREIGN) - 1.0) > 5e-3


# =============================================================================================
# 2. R2.1's generic FD greek, REUSED UNCHANGED — the structural anchor (oracle 1).
# =============================================================================================

def test_the_R2_FINITE_DIFFERENCE_GREEK_works_on_an_FX_PRICEABLE_UNMODIFIED():
    """**The tranche's structural claim**, and the reason it is a coverage-map filler rather than
    five more formulas: `risk/finite_difference.py:finite_difference_greek` was built at R2.1 for
    equities and is reused here **with no modification at all** — same function, same `Bump`
    protocol, an FX product and a GK model passed straight in. That it differences a two-rate
    instrument correctly is the proof R2's framework is asset-class-general.

    Each analytic greek is the exact target and the FD is the companion (the R2 pattern), at a step
    inside the measured regime.
    """
    product, model = _option(CALL), _model()
    for greek, bump, step, tolerance in (
        (fx_vanilla_delta, fx_spot_bump(PAIR), 1e-5, 1e-7),
        (fx_vanilla_vega, volatility_bump, 1e-5, 1e-7),
        (fx_vanilla_rho_domestic, currency_curve_bump(USD), 1e-6, 1e-6),
        (fx_vanilla_rho_foreign, currency_curve_bump(EUR), 1e-6, 1e-6),
    ):
        differenced = finite_difference_greek(product, model, bump, step)
        assert not isinstance(differenced, PricingFailure), (greek.__name__, differenced)
        assert differenced == pytest.approx(greek(product, model), rel=tolerance), greek.__name__


def test_the_FD_CONVERGES_to_the_analytic_greek_at_the_MEASURED_SECOND_ORDER_RATE():
    """The R2/T25 rate detector: a central difference is `O(h²)`, so halving the step must quarter
    the error. A flat tolerance would pass a greek that is merely *close*; the **rate** is what shows
    the analytic form is the derivative rather than a near miss.

    First order only, deliberately — T100's clause says a *second*-order rate oracle needs
    `shock ≫ FD-step`, and gamma's companion below honours that separately.
    """
    product, model = _option(CALL), _model()
    exact = fx_vanilla_delta(product, model)
    errors = []
    for step in (4e-4, 2e-4, 1e-4):
        differenced = finite_difference_greek(product, model, fx_spot_bump(PAIR), step)
        assert not isinstance(differenced, PricingFailure)
        errors.append(abs(differenced - exact))
    ratios = [a / b for a, b in zip(errors, errors[1:])]
    for ratio in ratios:
        assert 3.0 < ratio < 5.0, (ratios, errors)


def test_GAMMA_against_a_SECOND_difference_in_the_T100_REGIME():
    """Gamma is second order, so T100's expansion-order clause binds: the shock must dominate the
    step, and the step must never be derived from the shock. Here the second difference uses a step
    far above the price's own rounding, and the band is stated from that measurement rather than
    chosen — a second difference loses roughly half the available precision, so `1e-5` relative is
    the honest claim, not `1e-12`.
    """
    product, model = _option(CALL), _model()
    step = 1e-3
    up = price(product, GarmanKohlhagenModel(market=_market(SPOT + step), volatility=VOL))
    mid = price(product, model)
    down = price(product, GarmanKohlhagenModel(market=_market(SPOT - step), volatility=VOL))
    assert all(isinstance(r, PricingResult) for r in (up, mid, down))
    differenced = (up.pv.amount - 2.0 * mid.pv.amount + down.pv.amount) / (step * step)
    assert differenced == pytest.approx(fx_vanilla_gamma(product, model), rel=1e-5)


# =============================================================================================
# 3. The DUAL RHO — the oracle with no equity analogue (oracle 3).
# =============================================================================================

def test_the_TWO_RHOS_ARE_DISTINCT_NUMBERS_from_INDEPENDENT_curve_bumps():
    """**The tranche's signature oracle.** `r_d` reaches the price by discounting; `r_f` reaches it
    by entering the forward through covered-interest parity. Two channels, two numbers — and a
    mutation returning one rho for both, or dropping the foreign one, must die here.

    An equity option has a single rate and therefore a single rho, so no equity oracle can test this:
    it is the structure FX adds, and the reason the coverage map called greeks "equity-only" rather
    than merely "incomplete".
    """
    product, model = _option(CALL), _model()
    rho_d = fx_vanilla_rho_domestic(product, model)
    rho_f = fx_vanilla_rho_foreign(product, model)

    # opposite in sign, which no single-rho instrument can exhibit: a higher domestic rate lifts the
    # forward and the call; a higher foreign rate lowers both
    assert rho_d > 0.0 > rho_f, (rho_d, rho_f)
    # and distinct in MAGNITUDE too, so a mutation returning |rho_d| for both cannot hide
    assert abs(abs(rho_d) / abs(rho_f) - 1.0) > 0.1, (rho_d, rho_f)

    # each against its OWN curve's bump, independently -- the bumps must not touch the other curve
    for rho, currency in ((rho_d, USD), (rho_f, EUR)):
        differenced = finite_difference_greek(product, model, currency_curve_bump(currency), 1e-6)
        assert not isinstance(differenced, PricingFailure), differenced
        assert differenced == pytest.approx(rho, rel=1e-6), currency.code


def test_the_single_currency_bump_also_discriminates_on_PROJECTION_curves():
    """The **input-population** premise (§4 / T33b), and it was a real hole until asserted.

    `bumped_currency_zero_rates` filters by currency in two places — the discount curves and the
    projection curves — and the first sweep of this tranche found the projection branch **surviving**
    a mutation that shifted every currency's projections, because the fixture carried no projection
    curves at all. A guard whose discriminating input never appears in the test population is
    untested however carefully it is written (the T30 count-the-copies shape in its newer, population
    form), so the fixture now supplies one projection curve per currency and the oracle asserts the
    same discrimination the discount curves get.

    Projections are shifted *with* their currency rather than left behind, for the reason
    `bumped_zero_rates` gives: a shift that moved discounting and not forwards is not a shift of
    anything.
    """
    from pricebook.foundation.tenor import Tenor
    from pricebook.market.curve_set import ProjectionKey

    six_month = Tenor(months=6)
    usd_projection = DiscountCurve.flat(VAL, RATE_DOMESTIC + 0.002, DC)
    eur_projection = DiscountCurve.flat(VAL, RATE_FOREIGN + 0.002, DC)
    market = MarketSnapshot(
        valuation_date=VAL,
        curves=CurveSet(
            {
                CurveKey(CurveRole.DISCOUNT, USD): DiscountCurve.flat(VAL, RATE_DOMESTIC, DC),
                CurveKey(CurveRole.DISCOUNT, EUR): DiscountCurve.flat(VAL, RATE_FOREIGN, DC),
            },
            projections={
                ProjectionKey(USD, six_month): usd_projection,
                ProjectionKey(EUR, six_month): eur_projection,
            },
        ),
        fx_spots={PAIR: SPOT},
    )
    model = GarmanKohlhagenModel(market=market, volatility=VOL)
    bumped = currency_curve_bump(USD)(model, 0.01).market.curves

    assert bumped.projection(USD, six_month).df(EXPIRY) != pytest.approx(
        usd_projection.df(EXPIRY), rel=1e-9
    ), "the named currency's PROJECTION curve must move with its discount curve"
    assert bumped.projection(EUR, six_month).df(EXPIRY) == pytest.approx(
        eur_projection.df(EXPIRY), rel=1e-15
    ), "the other currency's projection curve must not"



def test_the_projection_discrimination_holds_in_the_MIRROR_direction_too():
    """The **second independent killer** §9 prefers, and it had to be its own test rather than a
    second assertion: the sweep left the projection hole dying to one *test*, and §9's concern is a
    later test **deletion** — two assertions inside one function die together, so they are one killer.

    Not a restatement of the direction above: a filter comparing against the wrong side, or one that
    happened to work for the domestic currency only, passes the USD case and fails here. And no
    price-level oracle can reach either direction, because the GK engine reads discount curves alone
    — so a leaking projection bump never moves a price, which is exactly why this must be asserted
    structurally rather than through a greek.
    """
    from pricebook.foundation.tenor import Tenor
    from pricebook.market.curve_set import ProjectionKey

    six_month = Tenor(months=6)
    usd_projection = DiscountCurve.flat(VAL, RATE_DOMESTIC + 0.002, DC)
    eur_projection = DiscountCurve.flat(VAL, RATE_FOREIGN + 0.002, DC)
    model = GarmanKohlhagenModel(
        market=MarketSnapshot(
            valuation_date=VAL,
            curves=CurveSet(
                {
                    CurveKey(CurveRole.DISCOUNT, USD): DiscountCurve.flat(VAL, RATE_DOMESTIC, DC),
                    CurveKey(CurveRole.DISCOUNT, EUR): DiscountCurve.flat(VAL, RATE_FOREIGN, DC),
                },
                projections={
                    ProjectionKey(USD, six_month): usd_projection,
                    ProjectionKey(EUR, six_month): eur_projection,
                },
            ),
            fx_spots={PAIR: SPOT},
        ),
        volatility=VOL,
    )
    mirrored = currency_curve_bump(EUR)(model, 0.01).market.curves
    assert mirrored.projection(EUR, six_month).df(EXPIRY) != pytest.approx(
        eur_projection.df(EXPIRY), rel=1e-9
    ), "the named currency's projection must move"
    assert mirrored.projection(USD, six_month).df(EXPIRY) == pytest.approx(
        usd_projection.df(EXPIRY), rel=1e-15
    ), "the other currency's projection must not"


def test_a_SINGLE_CURRENCY_bump_LEAVES_THE_OTHER_CURVE_ALONE():
    """The premise the dual rho rests on, asserted rather than assumed: if `currency_curve_bump`
    shifted every curve — which the **existing** `curve_bump` deliberately does — the two rhos would
    both measure the same parallel shift and the oracle above would be comparing one number with
    itself."""
    model = _model()
    bumped = currency_curve_bump(USD)(model, 0.01)
    assert bumped.market.curves.discount(USD).df(EXPIRY) != pytest.approx(
        model.market.curves.discount(USD).df(EXPIRY), rel=1e-9
    ), "the named currency's curve must move"
    assert bumped.market.curves.discount(EUR).df(EXPIRY) == pytest.approx(
        model.market.curves.discount(EUR).df(EXPIRY), rel=1e-15
    ), "the OTHER currency's curve must not"


# =============================================================================================
# 4. Requirement oracles — true for all parameters (oracle 5), and Wystup's own identities.
# =============================================================================================

def test_PUT_CALL_PARITY_differentiated_holds_on_every_greek():
    """Oracle 5. Parity is `C − P = N·(DF_f·S − DF_d·K)`, so differentiating it gives each greek's
    call-minus-put relation — derived from the finance, so it survives a transcription error that a
    pointwise oracle would share with the code.
    """
    call, put, model = _option(CALL), _option(PUT), _model()
    df_d, df_f = _df(RATE_DOMESTIC), _df(RATE_FOREIGN)

    # d(C-P)/dS = N·DF_f
    assert fx_vanilla_delta(call, model) - fx_vanilla_delta(put, model) == pytest.approx(
        NOTIONAL * df_f, rel=1e-12
    )
    # second and vol derivatives of a LINEAR function of S vanish
    assert fx_vanilla_gamma(call, model) == pytest.approx(fx_vanilla_gamma(put, model), rel=1e-12)
    assert fx_vanilla_vega(call, model) == pytest.approx(fx_vanilla_vega(put, model), rel=1e-12)
    # d(C-P)/dr_d = +N·tau·DF_d·K ;  d(C-P)/dr_f = -N·tau·DF_f·S
    assert fx_vanilla_rho_domestic(call, model) - fx_vanilla_rho_domestic(
        put, model
    ) == pytest.approx(NOTIONAL * YEARS * df_d * STRIKE, rel=1e-12)
    assert fx_vanilla_rho_foreign(call, model) - fx_vanilla_rho_foreign(
        put, model
    ) == pytest.approx(-NOTIONAL * YEARS * df_f * SPOT, rel=1e-12)


def test_WYSTUPS_OWN_IDENTITY_1_29_which_is_BLACKS_identity_in_FX_form():
    """Wystup (1.29): `x·DF_f·n(d₊) = K·DF_d·n(d₋)` — the FX form of the identity that makes vega
    the same for a call and a put, and the reason gamma and vega each have one expression rather than
    two. A requirement, so it survives a misprint in either greek.

    Pinned because the arc has already leaned on its equity cousin: T34's hybrid finding turned on
    `F·n(d₊) = K·n(d₋)` making a correlation shift second-order in the price.
    """
    d_plus, d_minus = _d_plus_minus()
    left = SPOT * _df(RATE_FOREIGN) * norm_pdf(d_plus)
    right = STRIKE * _df(RATE_DOMESTIC) * norm_pdf(d_minus)
    assert left == pytest.approx(right, rel=1e-14)

    # and it is exactly vega per unit notional over sqrt(tau), which is why one formula serves both
    assert left * math.sqrt(YEARS) == pytest.approx(
        fx_vanilla_vega(_option(CALL), _model()) / NOTIONAL, rel=1e-13
    )


# =============================================================================================
# 5. The contract: invariant 6 and the refusals.
# =============================================================================================

def test_a_SETTLED_option_has_ZERO_greeks_and_the_fixture_is_ITM_so_the_guard_is_VISIBLE():
    """Invariant 6 in the greek layer, with the standing R-track premise: the fixture straddles the
    valuation date **and** is in the money, so a guard that fell through to the live formula would
    give a materially non-zero delta rather than an invisible one."""
    settled = _option(CALL, strike=1.10, expiry=VAL)   # deep ITM at a spot of 1.3465
    model = _model()
    for greek in (
        fx_vanilla_delta,
        fx_vanilla_gamma,
        fx_vanilla_vega,
        fx_vanilla_rho_domestic,
        fx_vanilla_rho_foreign,
    ):
        assert greek(settled, model) == 0.0, greek.__name__

    # the premise: live, the same deep-ITM option has a delta near the full notional
    live = fx_vanilla_delta(_option(CALL, strike=1.10), model)
    assert live > 0.9 * NOTIONAL * _df(RATE_FOREIGN), live


def test_a_MISSING_SPOT_is_a_FAILURE_VALUE_not_a_ZERO_greek():
    """§3.4 one layer up, and R2's own reasoning: a zero is a *number*, and "no sensitivity" and
    "could not be valued" are different answers a risk report must not confuse."""
    bare = MarketSnapshot(valuation_date=VAL, curves=_market().curves, fx_spots={})
    model = GarmanKohlhagenModel(market=bare, volatility=VOL)
    outcome = fx_vanilla_delta(_option(CALL), model)
    assert isinstance(outcome, PricingFailure), outcome
    assert "EURUSD" in outcome.reason, outcome.reason
