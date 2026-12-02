"""The two validators a perturbation size needs — and they are **two**, not one.

stock: none — new at tranche 94
source: none — no external result; the asymmetry below is the whole content
oracle: tests/L0/test_perturbation.py — the asymmetry at zero, which is what makes them two atoms
slice: 94
crosscheck: none — a domain guard on a float, not a finance convention any library implements

A perturbation size arrives in two roles, and the roles disagree about **zero**:

* a **step** is the denominator of a difference quotient, so zero is not a small step — it is a
  division by zero wearing a number's clothes, and it is refused;
* a **shift** is applied to a factor and never divided by, so zero is a legitimate no-op — the
  identity perturbation, which is a useful thing to be able to ask for.

Ten sites wrote one of these two predicates by hand (five each) before this module existed, which is
§6's rule-of-two many times over. The reason they are not collapsed into one validator with a flag is
that the flag *is* the distinction: `checked(size, allow_zero=True)` reads at the call site as a
knob, while `checked_step` / `checked_shift` reads as which role the number is playing — and getting
the role wrong is exactly the defect worth catching. §7's naming rule: the name answers *what is
this*, and these are two different things.

Finance-free by construction (L0): nothing here knows what is being perturbed.
"""

from __future__ import annotations

import math


def checked_step(size: float, what: str = "a bump size") -> float:
    """`size`, if it is a usable difference-quotient step. Finite and **non-zero**.

    Zero is refused rather than clamped: a zero step is not an inaccurate derivative, it is no
    derivative at all, and the caller asking for one has a defect the arithmetic would hide as a
    `ZeroDivisionError` or a `nan` far from its cause.
    """
    if not math.isfinite(size) or size == 0.0:
        raise ValueError(f"{what} must be finite and non-zero, not {size}")
    return size


def checked_shift(shift: float, what: str = "a shift") -> float:
    """`shift`, if it is a usable perturbation. Finite; **zero is allowed**.

    The asymmetry with `checked_step` is the point of having both: a zero shift returns the factor
    unchanged, which is the identity perturbation and a legitimate request — a caller differencing
    two markets at the same shift gets exactly `0`, with no special case anywhere.
    """
    if not math.isfinite(shift):
        raise ValueError(f"{what} must be finite, not {shift}")
    return shift
