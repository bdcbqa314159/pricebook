"""The two perturbation validators (tranche 94, F-11.4).

Ten sites wrote one of these predicates by hand before this module existed, and the two predicates
differ in exactly one input: **zero**. So that is what these oracles pin — not "a validator
validates", which both atoms would satisfy while being the same atom, but the asymmetry that makes
them two.

Each atom has its own killer here, because the single home is now load-bearing for all ten callers:
a mutation making `checked_step` tolerate zero, or `checked_shift` refuse it, dies to one test each.
"""

from __future__ import annotations

import math

import pytest

from pricebook.foundation.perturbation import checked_shift, checked_step


def test_a_STEP_refuses_zero_because_it_is_the_DENOMINATOR():
    """The asymmetry, half one: zero is not a small step, it is a division by zero."""
    with pytest.raises(ValueError, match="must be finite and non-zero, not 0.0"):
        checked_step(0.0)
    with pytest.raises(ValueError, match="must be finite and non-zero"):
        checked_step(-0.0)


def test_a_SHIFT_ALLOWS_zero_because_it_is_the_IDENTITY_perturbation():
    """The asymmetry, half two — and the reason a single shared validator would be wrong.

    A zero shift returns the factor unchanged, so a caller differencing two markets at the same
    shift gets exactly `0` with no special case. Refusing it would make the identity perturbation
    unaskable.
    """
    assert checked_shift(0.0) == 0.0
    assert checked_shift(-0.0) == 0.0


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_NEITHER_accepts_a_non_finite_size(bad: float):
    """The half they agree on: a non-finite perturbation is a defect in both roles."""
    with pytest.raises(ValueError, match="must be finite"):
        checked_step(bad)
    with pytest.raises(ValueError, match="must be finite"):
        checked_shift(bad)


def test_both_PASS_THROUGH_the_value_so_a_call_site_can_wrap_its_argument():
    """They return the value rather than `None`, which is what lets a caller use them inline."""
    assert checked_step(0.25) == 0.25
    assert checked_shift(1e-4) == 1e-4
    assert (
        checked_step(-3.0) == -3.0
    )  # a negative step is a legitimate backward difference


def test_the_CALLER_S_WORDING_reaches_the_message_so_ten_sites_stay_distinguishable():
    """Single-homing the predicate must not single-home the *diagnostic*.

    Ten call sites perturb ten different things; a message reading only "a shift must be finite"
    would make the refusals indistinguishable — §4's refusal-oracle clause, which asks an oracle to
    pin *which* guard refused.
    """
    with pytest.raises(
        ValueError, match="a valuation-date bump in days must be finite"
    ):
        checked_shift(math.nan, "a valuation-date bump in days")
    with pytest.raises(ValueError, match="a pillar shift must be finite"):
        checked_shift(math.inf, "a pillar shift")
