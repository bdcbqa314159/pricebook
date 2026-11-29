"""T85 — R1.4: the mark-to-market breakdown report.

`value(request)` (T84) answers *what the book is worth*; the report answers *where that number comes
from*. The totals reconciling with `value()` is the **guard** — the two share the aggregation, so it
telescopes by construction and is satisfied by a no-op. The **test** is the breakdown: each row is its
own trade's value, the rows sum to the total in every column, and each row names the model that
actually priced it.

**The accrued decomposition is oracled against a known-accrued test pricer**, because `accrued` is
populated by **no engine in the tree** (0 of 50 at T85): on every real path `accrued is None` and
`clean` is identically `pv`, so an oracle built on production pricers alone could not tell a correct
accrued aggregation from one that dropped it — the T33b input-population degeneracy, with the one
respect the code discriminates on uniform across the whole input population. Ruled 0459(b).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

from pricebook.engine.mtm import mark_to_market
from pricebook.engine.pricing_request import value
from pricebook.engine.registry import register
from pricebook.engine.trade import trade_value
from pricebook.foundation import Currency, Money, PricingFailure, PricingResult
from pricebook.foundation.day_count import DayCountConvention
from pricebook.market import CurveKey, CurveRole, CurveSet, DiscountCurve, MarketSnapshot
from pricebook.products.position import Position
from pricebook.products.pricing_request import PricingRequest
from pricebook.products.trade import Trade, TradeDirection

TODAY = date(2026, 1, 15)
YESTERDAY = TODAY - timedelta(days=1)
USD = Currency("USD")
EUR = Currency("EUR")
DC = DayCountConvention.ACT_365_FIXED


def _market(valuation: date = TODAY) -> MarketSnapshot:
    return MarketSnapshot(
        valuation_date=valuation,
        curves=CurveSet(
            {CurveKey(CurveRole.DISCOUNT, USD): DiscountCurve.flat(valuation, 0.03, DC)}
        ),
    )


# ============================================================================================
# The fixture population. Four pricers, each present for a reason the oracles below name:
# two estimates (the total SE does real work), one KNOWN-ACCRUED exact pricer (the clean/accrued
# columns are non-degenerate), and one whose accrued is in the WRONG currency (the aggregation's
# refusal is reachable rather than dead code).
# ============================================================================================


@dataclass(frozen=True)
class _EstimateA:
    currency: Currency


@dataclass(frozen=True)
class _EstimateB:
    currency: Currency


@dataclass(frozen=True)
class _Accruing:
    currency: Currency


@dataclass(frozen=True)
class _BadAccrual:
    currency: Currency


@dataclass(frozen=True)
class _ModelA:
    market: MarketSnapshot


@dataclass(frozen=True)
class _ModelB:
    market: MarketSnapshot


@dataclass(frozen=True)
class _ModelAcc:
    market: MarketSnapshot


@dataclass(frozen=True)
class _ModelBad:
    market: MarketSnapshot


PV_A, SE_A = 10.0, 0.30
PV_B, SE_B = 20.0, 0.40
PV_ACC, ACCRUED_ACC = 50.0, 1.50


@register(_EstimateA, _ModelA)
def _price_a(product: _EstimateA, model: _ModelA) -> PricingResult | PricingFailure:
    del model
    return PricingResult(pv=Money(PV_A, product.currency), standard_error=SE_A)


@register(_EstimateB, _ModelB)
def _price_b(product: _EstimateB, model: _ModelB) -> PricingResult | PricingFailure:
    del model
    return PricingResult(pv=Money(PV_B, product.currency), standard_error=SE_B)


@register(_Accruing, _ModelAcc)
def _price_accruing(product: _Accruing, model: _ModelAcc) -> PricingResult | PricingFailure:
    """Exact, and it DECOMPOSES: `clean = 50 − 1.5 = 48.5`. No engine in the tree does this yet."""
    del model
    return PricingResult(
        pv=Money(PV_ACC, product.currency), accrued=Money(ACCRUED_ACC, product.currency)
    )


@register(_BadAccrual, _ModelBad)
def _price_bad_accrual(product: _BadAccrual, model: _ModelBad) -> PricingResult | PricingFailure:
    """A pricer whose `accrued` currency disagrees with its own `pv` — an engine bug, by construction.

    It exists so the aggregation's accrued-currency refusal is **reachable from a test** rather than
    dead defensive code (§4's third survivor kind). `Money` raises on mixing, so without the check
    the aggregation would raise instead of returning a failure value, breaking §3.4.
    """
    del model
    return PricingResult(pv=Money(5.0, product.currency), accrued=Money(0.25, EUR))


@dataclass(frozen=True)
class _DecomposingForeign:
    """A pricer whose `pv` AND `accrued` are both in the product's own currency.

    Exists so the F-10.1 arming case is in the fixture population rather than only in the argument:
    against a USD book both currency guards match this input, which is the condition under which an
    outcome-only oracle cannot tell which refused.
    """

    currency: Currency


@dataclass(frozen=True)
class _ModelForeign:
    market: MarketSnapshot


@register(_DecomposingForeign, _ModelForeign)
def _price_decomposing_foreign(
    product: _DecomposingForeign, model: _ModelForeign
) -> PricingResult | PricingFailure:
    del model
    return PricingResult(
        pv=Money(7.0, product.currency), accrued=Money(0.5, product.currency)
    )


def _request(*trades: Trade, as_of: date = TODAY, currency: Currency = USD) -> PricingRequest:
    market = _market(as_of)
    return PricingRequest(
        position=Position(currency=currency, trades=trades),
        assignment={
            _EstimateA: _ModelA(market),
            _EstimateB: _ModelB(market),
            _Accruing: _ModelAcc(market),
            _BadAccrual: _ModelBad(market),
            _DecomposingForeign: _ModelForeign(market),
        },
        as_of=as_of,
    )


def _long(product: object, units: float = 1.0) -> Trade:
    return Trade(product=product, units=units, direction=TradeDirection.LONG)


# ============================================================================================
# 1. The reconciliation GUARD — the report and the scalar are two views of one computation.
# ============================================================================================


def test_the_report_totals_reconcile_with_value_exactly():
    """The guard, not the test: they share the aggregation, so this telescopes by construction.

    It is still worth asserting — it is what makes "two views of one computation" a fact rather than
    an intention, and it would catch a future fork of the aggregation (the C16/C17 duplication the
    re-audits hunt). The breakdown oracles below are what have real power.
    """
    request = _request(_long(_EstimateA(USD), 2.0), _long(_EstimateB(USD), 3.0))
    report = mark_to_market(request)
    scalar = value(request)
    assert not isinstance(report, PricingFailure)
    assert not isinstance(scalar, PricingFailure)
    assert report.total.pv == scalar.pv
    assert report.total.standard_error == scalar.standard_error
    assert report.total.accrued == scalar.accrued
    assert report.total.clean == scalar.clean


def test_the_report_carries_the_as_of_date_it_was_marked_on():
    """A mark without its date is not a mark — constitutive of the report's identity (§6)."""
    report = mark_to_market(_request(_long(_EstimateA(USD))))
    assert not isinstance(report, PricingFailure)
    assert report.as_of == TODAY


# ============================================================================================
# 2. The breakdown — each row is its own trade's value, and the rows SUM to the total.
# ============================================================================================


def test_each_row_equals_its_own_trade_value_and_the_rows_sum_to_the_total():
    trade_a, trade_b = _long(_EstimateA(USD), 2.0), _long(_EstimateB(USD), 3.0)
    request = _request(trade_a, trade_b)
    report = mark_to_market(request)
    assert not isinstance(report, PricingFailure)

    assert len(report.rows) == 2
    assert [row.trade for row in report.rows] == [trade_a, trade_b]
    for row in report.rows:
        independent = trade_value(row.trade, row.model)
        assert not isinstance(independent, PricingFailure)
        assert row.result.pv == independent.pv
        assert row.result.standard_error == independent.standard_error

    # 2 x 10 + 3 x 20 = 80, exactly.
    assert report.total.pv == Money(80.0, USD)
    assert sum(row.result.pv.amount for row in report.rows) == report.total.pv.amount


def test_a_row_is_present_for_every_trade_including_a_repeated_product():
    """The breakdown is per TRADE, not per product: two trades on one product are two rows.

    A report that keyed its rows by product type would silently net them, which is the one thing a
    breakdown exists not to do — a desk reading two rows of 10 cannot see them as one row of 20.
    """
    request = _request(_long(_EstimateA(USD)), _long(_EstimateA(USD)))
    report = mark_to_market(request)
    assert not isinstance(report, PricingFailure)
    assert len(report.rows) == 2
    assert report.total.pv == Money(2 * PV_A, USD)


def test_the_empty_book_reports_no_rows_and_a_zero_total():
    report = mark_to_market(_request())
    assert not isinstance(report, PricingFailure)
    assert report.rows == ()
    assert report.total.pv == Money(0.0, USD)
    assert report.total.standard_error is None


# ============================================================================================
# 3. The ATTRIBUTION — numbers right and attribution wrong is the "plausible but wrong" hazard.
# ============================================================================================


def test_each_row_names_the_model_that_actually_priced_that_trade():
    """A desk reads the attribution, so a label-swap must die even though every number is right.

    The fixture's two trades are **different product types with different models**, so a mutation
    that paired the rows with the wrong models changes an observable here. With one model for both
    trades the swap would be invisible (the resolution-unexercised shape).
    """
    request = _request(_long(_EstimateA(USD)), _long(_EstimateB(USD)))
    report = mark_to_market(request)
    assert not isinstance(report, PricingFailure)
    assert isinstance(report.rows[0].model, _ModelA)
    assert isinstance(report.rows[1].model, _ModelB)
    assert report.rows[0].model is request.assignment[_EstimateA]
    assert report.rows[1].model is request.assignment[_EstimateB]


def test_the_attribution_is_what_the_assignment_chose_not_the_products_only_option():
    """`_EstimateA` is priced by the model the request assigned; the row says so by identity."""
    request = _request(_long(_EstimateA(USD)))
    report = mark_to_market(request)
    assert not isinstance(report, PricingFailure)
    assert report.rows[0].model is request.assignment[_EstimateA]
    assert report.rows[0].result.pv == Money(PV_A, USD)


# ============================================================================================
# 4. The ACCRUED decomposition — non-degenerate only because of the known-accrued test pricer.
# ============================================================================================


def test_a_known_accrued_pricer_gives_the_row_an_exact_clean_and_accrued():
    """Exact values, so a dropped or mis-scaled accrued cannot hide in a tolerance.

    `units = 2` is deliberately non-unit: `accrued` scales with the trade like `pv` does, which is
    forced rather than chosen — `clean = pv − accrued` must commute with scaling, so
    `scale·pv − scale·accrued = scale·clean`.
    """
    report = mark_to_market(_request(_long(_Accruing(USD), 2.0)))
    assert not isinstance(report, PricingFailure)
    row = report.rows[0]
    assert row.result.pv == Money(100.0, USD)
    assert row.result.accrued == Money(3.0, USD)
    assert row.result.clean == Money(97.0, USD)


def test_a_SHORT_accruing_trade_carries_a_SIGNED_accrued():
    """Accrued is a money amount, not a magnitude: a short owes it, so it flips with the direction.

    The standard error does not flip (a band has no sign, T83); accrued does. Asserting both in one
    fixture is what keeps the two from being conflated.
    """
    trade = Trade(product=_Accruing(USD), units=2.0, direction=TradeDirection.SHORT)
    report = mark_to_market(_request(trade))
    assert not isinstance(report, PricingFailure)
    row = report.rows[0]
    assert row.result.pv == Money(-100.0, USD)
    assert row.result.accrued == Money(-3.0, USD)
    assert row.result.clean == Money(-97.0, USD)


def test_the_book_accrued_sums_the_rows_and_the_book_clean_follows():
    """A MIXED book: one row decomposes, one does not. The sum identity is what fixes the rule.

    `None` contributes **zero** to the accrued total rather than poisoning it, because the row's own
    `clean` is `pv` when `accrued is None` — so book clean = Σ row cleans only if the undecomposed
    rows contribute zero accrued. The aggregation rule is derived from the identity, not chosen.
    """
    request = _request(_long(_Accruing(USD), 2.0), _long(_EstimateB(USD), 3.0))
    report = mark_to_market(request)
    assert not isinstance(report, PricingFailure)

    assert report.rows[1].result.accrued is None
    assert report.total.pv == Money(100.0 + 60.0, USD)
    assert report.total.accrued == Money(3.0, USD)
    assert report.total.clean == Money(157.0, USD)
    assert report.total.clean == sum(
        (row.result.clean for row in report.rows[1:]), report.rows[0].result.clean
    )


def test_a_book_where_NOTHING_decomposes_reports_accrued_as_None_not_zero():
    """`None` is "not decomposed", and a `0.0` would claim a *measured* zero — the 0450(c) rule.

    This is the production case today: no engine populates `accrued`, so every real book lands here.
    """
    report = mark_to_market(_request(_long(_EstimateA(USD)), _long(_EstimateB(USD))))
    assert not isinstance(report, PricingFailure)
    assert report.total.accrued is None
    assert report.total.clean == report.total.pv


def test_TWO_accruing_trades_sum_their_accrued_in_the_total():
    """A second, independent killer for the accrued aggregation — and it needs to be independent.

    Every oracle on this axis rests on a test pricer, because no engine populates `accrued`: there is
    no production path that would notice a dropped decomposition, so a single-killer here has no
    second line of defence anywhere in the tree (§9's single-point-of-failure oracle, in the one place
    the periodic sweep is the *only* backstop). Two accruing trades with **different units** also pin
    the scaling in the aggregate as well as per row: `1.5 x 2 + 1.5 x 3 = 7.5`.
    """
    request = _request(_long(_Accruing(USD), 2.0), _long(_Accruing(USD), 3.0))
    report = mark_to_market(request)
    assert not isinstance(report, PricingFailure)
    assert report.total.pv == Money(250.0, USD)
    assert report.total.accrued == Money(7.5, USD)
    assert report.total.clean == Money(242.5, USD)
    assert report.total.accrued.amount == sum(row.result.accrued.amount for row in report.rows)


def test_an_offsetting_long_and_short_net_their_accrued_to_zero():
    """The signed scaling, asserted a second way: by NETTING rather than by one row's sign.

    A long and a short of the same size net to zero PV *and* zero accrued, because accrued carries the
    direction. Were accrued to borrow the band's `abs(scale)`, both rows would report `+3.0` and the
    total would read `6.0` against a true `0.0` — so this kills the conflation from the opposite side
    of the one-row oracle above. Note the **band does not net**: the uncertainty about a netted zero is
    not zero (T83), and here there is none only because the accruing pricer is exact.
    """
    request = _request(
        _long(_Accruing(USD), 2.0),
        Trade(product=_Accruing(USD), units=2.0, direction=TradeDirection.SHORT),
    )
    report = mark_to_market(request)
    assert not isinstance(report, PricingFailure)
    assert report.total.pv == Money(0.0, USD)
    assert report.total.accrued == Money(0.0, USD)
    assert report.rows[0].result.accrued == Money(3.0, USD)
    assert report.rows[1].result.accrued == Money(-3.0, USD)


# ============================================================================================
# 5. The SE in the breakdown — per row faithfully, and linear in the total (T83).
# ============================================================================================


def test_a_mixed_book_reports_each_rows_SE_faithfully_and_sums_them_linearly():
    """One exact row keeps `None`; it must not become a `0.0` on its way into the report."""
    request = _request(_long(_EstimateA(USD), 2.0), _long(_Accruing(USD)))
    report = mark_to_market(request)
    assert not isinstance(report, PricingFailure)
    assert report.rows[0].result.standard_error == 2.0 * SE_A
    assert report.rows[1].result.standard_error is None
    assert report.total.standard_error == 2.0 * SE_A


def test_two_estimate_rows_add_their_bands_linearly_in_the_total():
    """Two estimates, so the total SE does real work: 2 x 0.30 + 3 x 0.40 = 1.80, not quadrature."""
    request = _request(_long(_EstimateA(USD), 2.0), _long(_EstimateB(USD), 3.0))
    report = mark_to_market(request)
    assert not isinstance(report, PricingFailure)
    assert report.total.standard_error == 2.0 * SE_A + 3.0 * SE_B
    assert report.total.standard_error == sum(
        row.result.standard_error for row in report.rows
    )


# ============================================================================================
# 6. The refusals ride through — and each is pinned to the RIGHT guard (the T84 watch).
# ============================================================================================


def test_an_unassigned_product_type_refuses_the_report_naming_THAT_guard():
    """The T84 watch: two guards can catch this input, so pin which one fired, not merely that one did."""
    position = Position(currency=USD, trades=(_long(_EstimateA(USD)),))
    outcome = mark_to_market(PricingRequest(position=position, assignment={}, as_of=TODAY))
    assert isinstance(outcome, PricingFailure)
    assert "assigns no model" in outcome.reason, outcome.reason
    assert "_EstimateA" in outcome.reason, outcome.reason
    assert "valuation date" not in outcome.reason.lower(), outcome.reason


def test_a_model_as_of_the_wrong_date_refuses_the_report_naming_THAT_guard():
    market = _market(YESTERDAY)
    position = Position(currency=USD, trades=(_long(_EstimateA(USD)),))
    outcome = mark_to_market(
        PricingRequest(position=position, assignment={_EstimateA: _ModelA(market)}, as_of=TODAY)
    )
    assert isinstance(outcome, PricingFailure)
    assert "valuation date" in outcome.reason.lower(), outcome.reason
    assert "assigns no model" not in outcome.reason, outcome.reason


def test_a_trade_pricing_in_the_wrong_currency_refuses_the_whole_report():
    """A report is not a way to smuggle an unpriceable book past the guards.

    **The assertion pins WHICH guard refused** (§4's refusal-oracle clause, graduated at re-audit #10
    on F-10.1). This file's two currency guards — a foreign `pv` and a foreign `accrued` — both say
    *"cannot be summed"*, so asserting that phrase alone cannot distinguish them, and with a
    decomposing foreign pricer a mutation dropping the `pv` guard **survived**: the accrued guard
    caught the same input and produced an indistinguishable refusal. So assert the phrase unique to
    this guard, and assert the other guard's phrase is **absent**.
    """
    outcome = mark_to_market(_request(_long(_EstimateA(EUR))))
    assert isinstance(outcome, PricingFailure)
    assert "cross-currency netting" in outcome.reason, outcome.reason
    assert "accrued" not in outcome.reason.lower(), outcome.reason


def test_a_foreign_pv_is_refused_by_the_PV_guard_even_when_the_accrued_is_foreign_TOO():
    """The arming case, closed before it can arm itself (F-10.1).

    `to_go_deeper` says engines *should* populate `accrued`; the day one does, a trade with a foreign
    `pv` will also have a foreign `accrued`, and **both** guards will match the same input. The `pv`
    guard must be the one that fires — it is the more fundamental refusal, and the more useful
    diagnosis — and dropping it must not be masked by its neighbour.
    """
    outcome = mark_to_market(_request(_long(_DecomposingForeign(EUR))))
    assert isinstance(outcome, PricingFailure)
    assert "cross-currency netting" in outcome.reason, outcome.reason
    assert "accrued" not in outcome.reason.lower(), outcome.reason


def test_the_two_currency_refusals_SHARE_no_distinguishing_phrase():
    """The premise behind the two assertions above, asserted rather than assumed.

    If the guards' messages ever converge on one wording, the oracles above silently lose their power
    to tell the guards apart — which is exactly how F-10.1 came about. This fails the moment that
    happens, instead of a mutation surviving quietly.
    """
    pv_refusal = mark_to_market(_request(_long(_DecomposingForeign(EUR))))
    accrued_refusal = mark_to_market(_request(_long(_BadAccrual(USD))))
    assert isinstance(pv_refusal, PricingFailure)
    assert isinstance(accrued_refusal, PricingFailure)
    assert "cross-currency netting" in pv_refusal.reason
    assert "cross-currency netting" not in accrued_refusal.reason
    assert "accrued" in accrued_refusal.reason.lower()
    assert "accrued" not in pv_refusal.reason.lower()


def test_a_foreign_accrued_is_refused_even_when_it_is_NOT_the_FIRST_trade():
    """The second killer for that guard, and it probes a different thing: the loop keeps checking.

    A guard that examined only the first trade would pass the one-trade oracle below and let a foreign
    accrued through on any book with something in front of it — the duplicated-coverage shape, here as
    position-in-the-loop rather than position-in-the-code.
    """
    outcome = mark_to_market(_request(_long(_EstimateA(USD)), _long(_BadAccrual(USD))))
    assert isinstance(outcome, PricingFailure)
    assert "accrued" in outcome.reason.lower(), outcome.reason
    assert "_BadAccrual" in outcome.reason, outcome.reason


def test_an_accrued_in_a_foreign_currency_is_REFUSED_rather_than_raising():
    """`Money` raises on mixing, so without this guard the aggregation would raise — breaking §3.4.

    The test pricer exists to make the branch reachable; with only real engines (every one of which
    returns `accrued=None`) it would be untestable surface, which §4 says should not exist.
    """
    outcome = mark_to_market(_request(_long(_BadAccrual(USD))))
    assert isinstance(outcome, PricingFailure)
    assert "accrued" in outcome.reason.lower(), outcome.reason
    assert "EUR" in outcome.reason, outcome.reason
