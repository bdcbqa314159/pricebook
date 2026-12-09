"""The scenario layer's failure-as-value contract — T103 (re-audit #12's F-12.6 + F-12.7).

`scenario_value` and `scenario_pnl` are typed `-> … | PricingFailure`, which under §3.4 is a promise:
a market or configuration the layer cannot shock comes back as a **value**, never as a raise. R3.1 was
built to keep that promise for the non-bumpable curve; the R3.3 capstone then surfaced two input shapes
where it is broken, and re-audit #12's sweep proved the second one is a real uncovered hole rather than
an equivalent mutant.

**Why one parametrised suite rather than three tests.** The obligation is *no raise escapes the
boundary*, which is a claim about the whole malformed-input set — so the set is enumerated in one place
and every member checked, which is also what makes a future input shape cheap to add. But each case
additionally pins **which** failure it gets (§4's refusal-oracle clause): two guards catching one case
indistinguishably is the F-10.1 shape, and here it is live — the empty-assignment book must surface
`value()`'s *"assigns no model"* diagnosis, not the scenario layer's *"nothing carries this factor"*,
and a mutation swapping the two would otherwise be invisible.
"""

from __future__ import annotations

from datetime import date, timedelta

import pytest

from pricebook.foundation.day_count import DayCountConvention
from pricebook.foundation.money import Currency, Money
from pricebook.foundation.results import PricingFailure
from pricebook.foundation.time_measure import TimeMeasure
from pricebook.market import CurveKey, CurveRole, CurveSet, DiscountCurve, MarketSnapshot
from pricebook.market.equity import EquityAsset, EquityUnderlying
from pricebook.models.equity_black import EquityBlackModel
from pricebook.products.equity_option import EquityOptionKind, EuropeanEquityOption
from pricebook.products.position import Position
from pricebook.products.pricing_request import PricingRequest
from pricebook.products.trade import Trade, TradeDirection
from pricebook.risk.bumps import curve_bump, equity_spot_bump, volatility_bump
from pricebook.risk.scenario import Scenario, scenario_pnl, scenario_value

VAL = date(2026, 1, 15)
DC = DayCountConvention.ACT_365_FIXED
TM = TimeMeasure(VAL, DC)
USD = Currency("USD")
ACME, WIDGET = EquityAsset("ACME"), EquityAsset("WIDGET")
DISCOUNT = CurveKey(CurveRole.DISCOUNT, USD)
PILLARS = (0.0, 1.0, 2.0, 3.0, 5.0)
RATES = (0.020, 0.026, 0.030, 0.033, 0.037)
SPOT, STRIKE, VOL, REPO = 100.0, 100.0, 0.25, 0.01
EXPIRY = VAL + timedelta(days=730)


def _curve() -> DiscountCurve:
    return DiscountCurve(TM, PILLARS, RATES)


def _market(*assets: EquityAsset) -> MarketSnapshot:
    return MarketSnapshot(
        valuation_date=VAL,
        curves=CurveSet({DISCOUNT: _curve()}),
        equities={a: EquityUnderlying(spot=SPOT, repo_rate=REPO) for a in assets},
    )


def _option(asset: EquityAsset = ACME) -> EuropeanEquityOption:
    return EuropeanEquityOption(
        asset=asset, strike=STRIKE, expiry=EXPIRY,
        notional=Money(1_000_000.0, USD), kind=EquityOptionKind.CALL,
    )


def _long(product: object) -> Trade:
    return Trade(product=product, units=1.0, direction=TradeDirection.LONG)


def _request(market: MarketSnapshot, *trades: Trade, assign: bool = True) -> PricingRequest:
    assignment: dict[type, object] = (
        {EuropeanEquityOption: EquityBlackModel(market=market, volatility=VOL)} if assign else {}
    )
    return PricingRequest(
        position=Position(currency=USD, trades=trades or (_long(_option()),)),
        assignment=assignment,
        as_of=VAL,
    )


class _StubHandle:
    """A curve handle carrying no zero-rate pillars — the already-handled refusal, for contrast."""

    def __init__(self) -> None:
        self.time_measure = TM

    def df(self, d: date) -> float:
        return 1.0

    def df_at(self, t: float) -> float:
        return 1.0


def _empty_assignment() -> PricingRequest:
    return _request(_market(ACME), assign=False)


def _absent_asset() -> PricingRequest:
    """A book whose model's market has no equities at all — unpriceable at base."""
    return _request(_market())


def _non_bumpable_curve() -> PricingRequest:
    market = MarketSnapshot(
        valuation_date=VAL,
        curves=CurveSet({DISCOUNT: _StubHandle()}),
        equities={ACME: EquityUnderlying(spot=SPOT, repo_rate=REPO)},
    )
    return _request(market)


#: The malformed-input set, each member reaching a DISTINCT guard — which is the premise that lets the
#: refusal oracle below tell them apart (two guards catching one case indistinguishably is F-10.1).
MALFORMED = {
    "empty assignment": (_empty_assignment, equity_spot_bump(ACME), -8.0, "assigns no model"),
    "absent asset": (_absent_asset, equity_spot_bump(ACME), -8.0, "no equity data"),
    "non-bumpable curve": (_non_bumpable_curve, curve_bump, 0.0050, "cannot be"),
}


@pytest.mark.parametrize("case", sorted(MALFORMED))
def test_NO_RAISE_escapes_the_scenario_boundary(case: str):
    """The contract, as one claim over the whole malformed-input set (F-12.6 + F-12.7).

    `scenario_value` and `scenario_pnl` advertise `| PricingFailure`; §3.4 makes that a promise. Any
    exception leaving either one is a broken contract regardless of how informative the exception is —
    a caller holding a union type has no `except` clause to write.
    """
    build, bump, size, _ = MALFORMED[case]
    scenario = Scenario().then(bump, size)

    value = scenario_value(build(), scenario)
    assert isinstance(value, PricingFailure), f"scenario_value returned {value!r}"

    pnl = scenario_pnl(build(), scenario)
    assert isinstance(pnl, PricingFailure), f"scenario_pnl returned {pnl!r}"


@pytest.mark.parametrize("case", sorted(MALFORMED))
def test_the_refusal_NAMES_WHICH_guard_fired(case: str):
    """§4's refusal-oracle clause, and it is live here rather than theoretical.

    F-12.6 is precisely a wrong-guard defect: the scenario layer's per-book refusal fired *vacuously*
    on an empty assignment and pre-empted `value()`'s correct diagnosis, so the book was told "nothing
    carries this factor" when the truth was "no model is assigned". Asserting only *that* it refused
    would have passed throughout.
    """
    build, bump, size, expected = MALFORMED[case]
    failure = scenario_value(build(), Scenario().then(bump, size))
    assert isinstance(failure, PricingFailure)
    assert expected in failure.reason, f"{case}: {failure.reason!r} does not name {expected!r}"


def test_an_EMPTY_ASSIGNMENT_defers_to_the_REAL_diagnosis_and_not_the_scenario_message():
    """F-12.6 sharpened: the per-book refusal must not fire vacuously over ZERO models.

    `all(...)` over an empty collection is vacuously true, so the guard that exists to catch "no model
    in this book carries this factor" also caught "this book has no models", pre-empting the
    configuration error the caller actually needs to see.
    """
    failure = scenario_value(_empty_assignment(), Scenario().then(equity_spot_bump(ACME), -8.0))
    assert isinstance(failure, PricingFailure), failure
    assert "assigns no model" in failure.reason, failure.reason
    assert "carries any factor" not in failure.reason, (
        "the scenario layer's per-book refusal fired vacuously over zero models and hid the real "
        f"configuration diagnosis: {failure.reason!r}"
    )


def test_the_BASE_and_SHOCKED_paths_AGREE_for_an_unpriceable_trade():
    """F-12.7's anchor — and the asymmetry *was* the bug.

    Measured before the fix: the base path *returned* a `PricingFailure` ("no equity data") while the
    shocked path *raised* `KeyError` ("cannot bump ACME"). `scenario_pnl`'s base early-return was the
    only thing keeping callers from that raise, and no test covered it — which is exactly why the
    re-audit's mutation of that early-return survived.
    """
    request = _absent_asset()
    base = scenario_value(request, Scenario())
    shocked = scenario_value(request, Scenario().then(equity_spot_bump(ACME), -8.0))

    assert isinstance(base, PricingFailure), base
    assert isinstance(shocked, PricingFailure), shocked
    assert base.reason == shocked.reason, (
        f"the two paths disagree — base {base.reason!r} vs shocked {shocked.reason!r}; the asymmetry "
        "is F-12.7"
    )


def test_an_ABSENT_ASSET_is_tolerated_PER_TRADE_while_the_shocked_one_still_MOVES():
    """The per-trade/per-book split, with the non-degeneracy the whole tranche rests on.

    A scenario shocking `ACME` must leave a trade whose model carries no `ACME` **unchanged** — its
    exposure to that factor is genuinely zero — while still moving the trade that does carry it. The
    fixture holds **both**, so this is a real zero-against-nonzero rather than a vacuous all-zero
    (the T92/T33b family): a fix that tolerated everything would show no move at all, and one that
    tolerated nothing would raise.
    """
    market = _market(ACME, WIDGET)
    both = _request(market, _long(_option(ACME)), _long(_option(WIDGET)))
    acme_only = _request(market, _long(_option(ACME)))
    widget_only = _request(market, _long(_option(WIDGET)))

    scenario = Scenario().then(equity_spot_bump(ACME), -8.0)
    pnl_both = scenario_pnl(both, scenario)
    pnl_acme = scenario_pnl(acme_only, scenario)
    pnl_widget = scenario_pnl(widget_only, scenario)

    for name, p in (("both", pnl_both), ("acme", pnl_acme), ("widget", pnl_widget)):
        assert not isinstance(p, PricingFailure), f"{name}: {p}"

    # the ACME trade moves; the WIDGET trade is untouched by an ACME shock
    assert pnl_acme.amount < -1_000.0, pnl_acme.amount
    assert pnl_widget.amount == 0.0, pnl_widget.amount
    # and the book is exactly the sum — so the tolerance is per TRADE, not per book
    assert pnl_both.amount == pytest.approx(pnl_acme.amount, rel=1e-12, abs=0.0)


def test_the_SINGLE_TRADE_bump_stays_LOUD_which_the_book_tolerance_must_not_change():
    """R2.1's deliberate loudness, pinned so the T103 fix cannot quietly soften it.

    Asking a *single* bump for an asset the market does not carry is a malformed request, and the L1
    primitive keeps raising. Only the book/scenario boundary tolerates — the same split `book_greek`
    has drawn since R2.4 and `CurveNotBumpable` drew at R3.1.
    """
    from pricebook.market.bump import bumped_equity_spot

    with pytest.raises(Exception, match="cannot bump ACME") as caught:
        bumped_equity_spot(_market(), ACME, -8.0)
    assert not isinstance(caught.value, PricingFailure)


def test_shocked_request_ITSELF_does_not_refuse_an_EMPTY_assignment_T103():
    """F-12.6's fix, tested where it is **observable** — and the sweep is why this test exists.

    Reverting the `assignment and` guard *survived* the whole suite, because the two halves of T103's
    fix are redundant at the public boundary: `scenario_value` catches the per-book refusal and defers
    to `value(request)`, which produces the identical `PricingFailure` either way. The outer behaviour
    is right by two independent routes, so no test through `scenario_value` can distinguish them.

    That makes the guard *unobservable* from outside and the mutation an equivalent mutant **at that
    boundary** — but not inside it. §4 wants equivalence proved, not assumed, and the proof here is
    that the two differ one level down: with the guard, `shocked_request` **returns a request** for an
    empty assignment (there is nothing to shock, so the scenario is a no-op and pricing proceeds to the
    real configuration error); without it, `shocked_request` **raises**. So this asserts the inner
    contract directly.

    Why it matters rather than being pedantry: the deferral is what *masks* it today, and a later
    tranche that narrows or removes the deferral — reasonably, since it is a convenience — would
    silently restore F-12.6 with no test complaining. The guard is load-bearing; only its current
    visibility is not.
    """
    from pricebook.risk.scenario import shocked_request

    request = _empty_assignment()
    scenario = Scenario().then(equity_spot_bump(ACME), -8.0)

    # the inner contract: an empty assignment is not a book that ignores the stress, so there is
    # nothing for the per-book refusal to be about
    shocked = shocked_request(request, scenario)
    assert isinstance(shocked, PricingRequest), shocked
    assert shocked.assignment == {}

    # and the premise that keeps this from being vacuous: with models that DO ignore the stress, the
    # same function still refuses, so the guard narrowed the refusal rather than removing it
    from pricebook.market.commodity import CommodityAsset, CommodityUnderlying
    from pricebook.models.commodity_spread import CommoditySpreadModel
    from pricebook.products.commodity_option import CommodityOptionKind
    from pricebook.products.commodity_spread import CommoditySpreadOption, SpreadLegs
    from pricebook.risk.bumps import FactorNotApplicable

    wti, brent = CommodityAsset("WTI"), CommodityAsset("BRENT")
    market = MarketSnapshot(
        valuation_date=VAL,
        curves=CurveSet({DISCOUNT: _curve()}),
        commodities={wti: CommodityUnderlying(wti, 82.0, 0.012),
                     brent: CommodityUnderlying(brent, 76.5, 0.028)},
    )
    spread = CommoditySpreadOption(
        legs=SpreadLegs(long=wti, short=brent), strike=5.0, expiry=EXPIRY,
        notional=Money(500_000.0, USD), kind=CommodityOptionKind.CALL,
    )
    populated = PricingRequest(
        position=Position(currency=USD, trades=(_long(spread),)),
        assignment={
            CommoditySpreadOption: CommoditySpreadModel(
                market=market, vol_long=0.34, vol_short=0.26, correlation=0.45
            )
        },
        as_of=VAL,
    )
    with pytest.raises(FactorNotApplicable, match="no model in this book carries"):
        shocked_request(populated, Scenario().then(volatility_bump, 0.04))
