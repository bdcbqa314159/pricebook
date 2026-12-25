"""XVA on a netting set — R4.4 (tranche 121): `EPE(Σ Vᵢ)`, not `Σ EPE(Vᵢ)`.

The XVA half of R4. R2–R3 gave a single trade's CVA; a desk does not hold single trades under single
agreements — it holds a **netting set**, and the whole economic content of one is that exposures
**offset before** the positive part is taken. Because `(Σx)⁺ ≤ Σx⁺`, that is a benefit:

    EPE_netted(t) ≤ Σ EPE_standalone(t)   at every t   ⟹   CVA_netted ≤ Σ CVA_standalone

**The mutation this file exists to kill is the one that sums per-trade EPEs** — and it only dies on a
set whose trades **offset**. A same-sign-only set has `EPE_netted ≈ Σ EPE_standalone`, netting becomes
invisible, and the mutation survives: the R4.4 member of the τ=1 family, and the founding fixture's
whole reason.

**The netting set is an INPUT** (the input-vs-remembered line, third consumer — ruled across R4.1/R4.3):
a netting set is a *legal agreement a desk has*, not a number anyone derives, so the aggregation is
told which trades net and may never choose. That the reason is economic rather than mechanical is what
makes this the cleanest case of the line.

**Ordering is non-degenerate by default** (the position-in-a-collection axis, named at 0601 after two
instances this arc): the trade under test is deliberately **not first** in the set, rather than
discovered in the sweep a third time.
"""

import math
from datetime import date

import numpy as np
import pytest

from pricebook.foundation.day_count import DayCountConvention
from pricebook.foundation.money import Currency
from pricebook.market.curve import DiscountCurve
from pricebook.market.survival_curve import SurvivalCurve
from pricebook.risk.funding_valuation_adjustment import funding_valuation_adjustment
from pricebook.risk.mc_exposure import SimulatedExposure, mc_exposure_cva
from pricebook.risk.netting import netted_exposure

USD = Currency("USD")
DC = DayCountConvention.ACT_365_FIXED
VAL = date(2026, 1, 15)
DISCOUNT = DiscountCurve.flat(VAL, 0.03, DC)
SURVIVAL = SurvivalCurve.flat(VAL, 0.02, DC)
LGD = 0.6
TIMES = (1.0, 2.0, 3.0, 4.0)
PATHS = 2_000
SEED = 20_261_225


def _paths(drift: float, scale: float) -> tuple[tuple[float, ...], ...]:
    """A simple exposure cloud: `drift + scale·z` per path per date, deterministic by seed.

    Analytic enough that the netted EPE can be computed independently, and random enough that the
    positive part is a real truncation rather than a sign nobody tests.
    """
    rng = np.random.default_rng(SEED + abs(int(drift)) + abs(int(scale)))
    draws = rng.standard_normal((PATHS, len(TIMES)))
    return tuple(tuple(drift + scale * z for z in row) for row in draws)


#: **The founding fixture: the two trades OFFSET.** A receiver and a payer, so the netted exposure is
#: materially smaller than the sum of the standalone ones and the benefit is strictly positive. A
#: same-sign set would make netting invisible and the EPE-summing mutation would survive.
RECEIVER = SimulatedExposure(times=TIMES, values=_paths(drift=+120_000.0, scale=90_000.0))
PAYER = SimulatedExposure(times=TIMES, values=_paths(drift=-100_000.0, scale=90_000.0))
#: A third, small, same-sign trade — so the set is not exactly two mirror images (which would make
#: the netted exposure degenerate near zero) and so the trade under test is **not first**.
SMALL = SimulatedExposure(times=TIMES, values=_paths(drift=+15_000.0, scale=20_000.0))

#: Ordering is deliberate: the offsetting pair is **not** at the head of the set.
SET = (SMALL, RECEIVER, PAYER)


def _standalone_epe(exposure: SimulatedExposure) -> tuple[float, ...]:
    """`EPE(t)` for one exposure, read from its own estimator — the quantity netting must beat."""
    return tuple(point.mean for point in exposure.estimate().epe)


def _netted_epe_independently() -> tuple[float, ...]:
    """`EPE(Σ Vᵢ)(t)` computed from the fixture's paths directly, not through the code under test.

    §4 independence: the reference sums the per-path values and truncates, which is the definition —
    so a netting implementation that truncated before summing disagrees with it by construction.
    """
    summed = np.sum([np.asarray(e.values, dtype=float) for e in SET], axis=0)
    positive = np.maximum(summed, 0.0)
    return tuple(float(positive[:, i].mean()) for i in range(len(TIMES)))


# =============================================================================================
# 1. The reduction — exact, and blind to the tranche's own subject.
# =============================================================================================

def test_a_ONE_TRADE_set_REDUCES_EXACTLY_to_that_trades_own_exposure():
    """Oracle 1 — the anchor by construction: a set of one nets with nothing, so the netted exposure
    is that trade's exposure, path for path.

    Asserted bit-exactly rather than within a band: this is not an approximation, and a tolerance here
    would admit an aggregation that perturbed the paths.
    """
    alone = netted_exposure((RECEIVER,))
    assert alone.times == RECEIVER.times
    assert alone.values == RECEIVER.values


def test_the_reduction_is_STRUCTURALLY_BLIND_to_netting_which_is_why_the_companion_is_MANDATORY():
    """Oracle 3, asserted rather than left as prose (§4: a reduction that degenerates the very thing
    it should test is blind to it).

    A one-trade set satisfies oracle 1 under **both** the correct `EPE(Σ V)` and the wrong `Σ EPE(V)`,
    because with one trade they are the same expression. So the reduction cannot see the tranche's
    subject at all, and the offsetting-set companion below is not optional decoration.
    """
    one = netted_exposure((RECEIVER,))
    netted_way = tuple(point.mean for point in one.estimate().epe)
    summed_way = _standalone_epe(RECEIVER)
    for a, b in zip(netted_way, summed_way):
        assert a == pytest.approx(b, rel=1e-12), (
            "with one trade the two formulas AGREE -- which is exactly the blindness this asserts"
        )


# =============================================================================================
# 2. The netting benefit — the companion, and the real teeth.
# =============================================================================================

def test_the_NETTED_EPE_is_BELOW_the_SUM_of_standalone_EPEs_at_every_date():
    """Oracle 2 — the requirement, derived from `(Σx)⁺ ≤ Σx⁺`, so it survives a transcription error.

    This is where the EPE-summing mutation dies, and it dies **because the fixture offsets**: a
    receiver against a payer makes the netted exposure materially smaller than the standalone sum.
    """
    netted = netted_exposure(SET)
    netted_epe = tuple(point.mean for point in netted.estimate().epe)
    standalone_sum = tuple(
        math.fsum(_standalone_epe(e)[i] for e in SET) for i in range(len(TIMES))
    )

    for i, (net, total) in enumerate(zip(netted_epe, standalone_sum)):
        assert net < total, (TIMES[i], net, total)


def test_the_BENEFITS_MAGNITUDE_is_pinned_against_an_INDEPENDENT_computation():
    """Oracle 2's magnitude half — the T43 lesson: a benefit present and correctly signed can still
    be mis-scaled, and a direction-only check cannot see it.

    The reference sums the fixture's per-path values and truncates, which is the definition of
    `EPE(Σ V)` — so an implementation truncating before summing disagrees by construction rather
    than by tolerance.
    """
    netted = netted_exposure(SET)
    netted_epe = tuple(point.mean for point in netted.estimate().epe)
    reference = _netted_epe_independently()

    for i, (got, want) in enumerate(zip(netted_epe, reference)):
        assert got == pytest.approx(want, rel=1e-12), (TIMES[i], got, want)

    # and the benefit is MATERIAL, so a mis-scaled one cannot hide: the fixture's offsetting pair
    # removes a large fraction of the standalone exposure
    standalone_sum = tuple(
        math.fsum(_standalone_epe(e)[i] for e in SET) for i in range(len(TIMES))
    )
    benefit = [1.0 - n / s for n, s in zip(netted_epe, standalone_sum)]
    assert min(benefit) > 0.25, benefit


def test_the_NETTED_CVA_is_BELOW_the_SUM_of_standalone_CVAs():
    """The requirement carried into the adjustment itself, which is what a desk actually books: the
    CVA is monotone in the EPE profile, so a netted exposure gives a netted CVA no larger than the
    sum — and strictly smaller where the trades offset."""
    netted_cva = mc_exposure_cva(netted_exposure(SET), SURVIVAL, DISCOUNT, LGD, USD).pv.amount
    standalone = math.fsum(
        mc_exposure_cva(e, SURVIVAL, DISCOUNT, LGD, USD).pv.amount for e in SET
    )
    assert netted_cva < standalone, (netted_cva, standalone)
    assert netted_cva > 0.0, "the premise: there IS exposure to adjust for"
    assert 1.0 - netted_cva / standalone > 0.25


def test_a_SAME_SIGN_set_makes_netting_NEARLY_INVISIBLE_which_is_the_premise_behind_the_fixture():
    """The degeneracy premise, demonstrated rather than claimed (§4, the τ=1 family at a netting set).

    With every trade the same sign the positive part is taken on a sum that was already positive on
    almost every path, so `EPE_netted ≈ Σ EPE_standalone` and a mutation summing EPEs survives. That
    is why the founding fixture offsets — and asserting the collapse is what proves the premise does
    work rather than decorating the file.
    """
    same_sign = (
        SimulatedExposure(times=TIMES, values=_paths(drift=+400_000.0, scale=20_000.0)),
        SimulatedExposure(times=TIMES, values=_paths(drift=+300_000.0, scale=20_000.0)),
    )
    netted = tuple(point.mean for point in netted_exposure(same_sign).estimate().epe)
    summed = tuple(
        math.fsum(_standalone_epe(e)[i] for e in same_sign) for i in range(len(TIMES))
    )
    for net, total in zip(netted, summed):
        assert net == pytest.approx(total, rel=1e-6), (net, total)


# =============================================================================================
# 3. The set is an INPUT (oracle 5), and the refusals.
# =============================================================================================

def test_the_aggregation_NETS_EXACTLY_WHAT_IT_IS_GIVEN_and_never_chooses():
    """Oracle 5 — the input-vs-remembered line at L5. A netting set is a legal agreement a desk has,
    not a number anyone derives, so an aggregation that *selected* which trades net would be inventing
    the agreement.

    Asserted by netting two different subsets of the same trades and requiring different answers: an
    implementation that filtered (dropping the payer as "not netting", say) would give the same number
    for both.
    """
    pair = netted_exposure((SMALL, RECEIVER))
    whole = netted_exposure(SET)
    pair_epe = tuple(point.mean for point in pair.estimate().epe)
    whole_epe = tuple(point.mean for point in whole.estimate().epe)

    for a, b in zip(pair_epe, whole_epe):
        assert a != pytest.approx(b, rel=1e-6), (
            "a set without the payer must net differently from one with it -- or the aggregation is "
            "choosing its own members"
        )
    # and the whole set nets BELOW the pair, because the payer is what offsets
    assert all(w < p for w, p in zip(whole_epe, pair_epe))


def test_an_EMPTY_netting_set_is_REFUSED_rather_than_netting_to_zero():
    """A netting set with no trades is not an exposure of zero — it is a caller error. Returning zero
    would read downstream as "no counterparty risk", which is a number, and the wrong one."""
    with pytest.raises(ValueError, match="at least one"):
        netted_exposure(())


def test_a_set_whose_exposures_are_on_DIFFERENT_GRIDS_is_REFUSED():
    """Netting is per path per date, so a set must share its simulation: summing values from
    different grids would add exposures at different times and produce a plausible wrong number.

    The refusal names the mismatch, per §4's refusal clause — a caller handed "cannot net" learns
    nothing about which of the two assumptions failed."""
    other_grid = SimulatedExposure(
        times=(1.0, 2.0), values=tuple(row[:2] for row in _paths(drift=0.0, scale=1.0))
    )
    with pytest.raises(ValueError, match="grid"):
        netted_exposure((RECEIVER, other_grid))


def test_a_set_with_DIFFERENT_PATH_COUNTS_is_REFUSED():
    """The other half of "share its simulation": netting path `k` of one trade against path `k` of
    another only means something if they are the same scenario. Different counts prove they are not,
    and a silent truncation to the shorter would net unrelated scenarios."""
    fewer = SimulatedExposure(times=TIMES, values=_paths(drift=0.0, scale=1.0)[: PATHS // 2])
    with pytest.raises(ValueError, match="path"):
        netted_exposure((RECEIVER, fewer))


def test_a_grid_that_matches_in_LENGTH_but_not_in_VALUES_is_still_refused():
    """The grid guard's second independent killer, and the case where it is the *only* thing standing
    between the caller and a plausible wrong number.

    The refusal above uses a grid of a different *length*, which numpy would reject on shape anyway —
    so it does not prove the guard is load-bearing. Here the grids have the same length and the same
    path count: every shape matches, numpy sums happily, and the result is exposures at `4.0` netted
    against exposures at `5.0`. Nothing downstream can detect it. That is the §4 domain question asked
    of my own refusal oracle: the failure lives in the matching-shape case, so the oracle must look
    there.
    """
    shifted = SimulatedExposure(times=(1.0, 2.0, 3.0, 5.0), values=PAYER.values)
    with pytest.raises(ValueError, match="grid"):
        netted_exposure((RECEIVER, shifted))


def test_the_EMPTY_set_refusal_is_the_GUARD_speaking_and_not_the_indexing_below_it():
    """The empty-set refusal's second killer, pinning *which* guard refuses (§4's refusal-identity
    clause, T84/F-10.1).

    With the refusal bypassed, `exposures[0]` raises `IndexError` — a refusal of sorts, and a caller
    who merely caught `Exception` would see no difference. Requiring a `ValueError` whose message
    names the netting set is therefore the pin: an `IndexError` does not match it and propagates, so
    this fails on the bypass rather than passing on the accident.

    Given a list rather than a tuple on purpose — the parameter is a `Sequence`, and a guard written
    against one concrete type would be a second way to pass for the wrong reason.
    """
    with pytest.raises(ValueError, match="netting set needs at least one"):
        netted_exposure([])


# =============================================================================================
# 4. FVA on the netting set (oracle 4) — composed from the netted quantities, both channels pinned.
# =============================================================================================

#: A funding spread in Crépey's `gamma` sense: non-negative, so eq 17's solution is the unique one.
FUNDING_SPREAD = 0.015


def _clean_marks() -> tuple[float, ...]:
    """A clean mark per trade — the mean value at the first date. A stand-in, deliberately signed:
    the payer's mark is **negative**, which is what makes the netting of marks visible at all."""
    return tuple(math.fsum(row[0] for row in e.values) / len(e.values) for e in SET)


def _standalone_cvas() -> tuple[float, ...]:
    return tuple(
        mc_exposure_cva(e, SURVIVAL, DISCOUNT, LGD, USD).pv.amount for e in SET
    )


def test_the_path_count_guard_refuses_IN_EITHER_ORDER_because_the_first_member_is_the_yardstick():
    """The path-count guard's second independent killer, and the ordering axis (0601) applied to a
    refusal rather than to a fixture.

    `netted_exposure` measures every member against `exposures[0]`, so the short exposure being
    *first* is a different code path from it being second — the guard compares in one direction and a
    reader cannot tell from the shape which one. Both must refuse, and asserting only one would leave
    half the comparison untested while reading as covered.
    """
    fewer = SimulatedExposure(times=TIMES, values=_paths(drift=0.0, scale=1.0)[: PATHS // 2])
    with pytest.raises(ValueError, match="path"):
        netted_exposure((fewer, RECEIVER))


def test_the_FVA_on_a_netting_set_COMPOSES_FROM_THE_NETTED_QUANTITIES_and_not_per_trade():
    """Oracle 4. No `fva_on_netting_set` wrapper exists and none should (§6: a one-line composition
    with a single consumer is not an abstraction) — so what is pinned is the **composition rule**:
    the FVA of a netting set is `funding_valuation_adjustment(Σ marks, CVA_netted, γ)`, and it is a
    materially different number from `Σ funding_valuation_adjustment(markᵢ, CVAᵢ, γ)`.

    **The direction was MEASURED, not pre-committed** (§4's obligation-not-form clause). Two channels
    push opposite ways and the spec's "follows the netted CVA" names neither:

    * netting the **marks** pushes the FVA *down*, by the same `(Σx)⁺ ≤ Σx⁺` truncation as the EPE —
      the payer's negative mark offsets the receiver's;
    * netting the **CVA** pushes it *up*, because `P − CVA` rises when the CVA falls.

    On this fixture the mark channel dominates by far (1,908 → 371) and the CVA channel then adds
    back ~10% (371 → 407). **That ordering is a property of the regime, not a theorem** — a set whose
    marks are same-signed would have nothing for the first channel to cancel and the CVA channel would
    be the whole effect. So the regime is stated and the decomposition, which is structural, is what
    is asserted.
    """
    marks = _clean_marks()
    cvas = _standalone_cvas()
    cva_netted = mc_exposure_cva(
        netted_exposure(SET), SURVIVAL, DISCOUNT, LGD, USD
    ).pv.amount

    netted = funding_valuation_adjustment(math.fsum(marks), cva_netted, FUNDING_SPREAD)
    per_trade = math.fsum(
        funding_valuation_adjustment(m, c, FUNDING_SPREAD) for m, c in zip(marks, cvas)
    )

    # the premise: both are live numbers, so neither side is zero by the `^+` binding
    assert netted > 0.0 and per_trade > 0.0, (netted, per_trade)
    assert netted != pytest.approx(per_trade, rel=1e-3), (
        "composing per trade must give a DIFFERENT number -- otherwise the netting is not reaching "
        "the FVA at all"
    )

    # Channel 1, the marks: isolated by holding the CVA at its per-trade sum, so only the mark
    # netting moves. It is the dominant channel on an offsetting set.
    mark_channel = funding_valuation_adjustment(
        math.fsum(marks), math.fsum(cvas), FUNDING_SPREAD
    )
    assert mark_channel < per_trade, (mark_channel, per_trade)
    assert mark_channel / per_trade < 0.5, "the mark channel is MATERIAL, not a rounding effect"

    # Channel 2, the CVA: from the same netted mark, the lower netted CVA raises the net mark and so
    # the FVA. Opposite in sign to channel 1, which is why no single direction could be asserted.
    assert cva_netted < math.fsum(cvas), "the premise: netting DID reduce the CVA"
    assert netted > mark_channel, (netted, mark_channel)

    # and the two channels compose to the whole, exactly -- the FVA is linear in `P - CVA` above the
    # `^+` kink, so the decomposition is an identity here, not an approximation
    assert netted == pytest.approx(
        FUNDING_SPREAD / (1.0 + FUNDING_SPREAD) * (math.fsum(marks) - cva_netted),
        rel=1e-12,
        abs=0.0,
    )


def test_an_FVA_composed_from_a_per_trade_CVA_understates_the_NETTED_one():
    """The mutation this tranche must kill at the FVA, isolated: feeding the *standalone* CVA sum
    into an otherwise-netted composition.

    It is the subtler error of the two, because it keeps the netted mark — so the number looks like a
    netting-set FVA and is wrong only in the adjustment it subtracts. It understates, since the
    standalone CVA sum is the larger one, and a direction-only check on the netted FVA would not see
    it (both are below the per-trade sum).
    """
    marks = _clean_marks()
    cvas = _standalone_cvas()
    cva_netted = mc_exposure_cva(
        netted_exposure(SET), SURVIVAL, DISCOUNT, LGD, USD
    ).pv.amount

    right = funding_valuation_adjustment(math.fsum(marks), cva_netted, FUNDING_SPREAD)
    wrong = funding_valuation_adjustment(math.fsum(marks), math.fsum(cvas), FUNDING_SPREAD)
    assert wrong < right
    # and the gap is exactly the funding factor on the netting benefit itself -- which is what makes
    # this an identity rather than an inequality that a mis-scaled benefit could satisfy
    assert right - wrong == pytest.approx(
        FUNDING_SPREAD / (1.0 + FUNDING_SPREAD) * (math.fsum(cvas) - cva_netted),
        rel=1e-12,
        abs=0.0,
    )
