"""The `slow` gate's own oracle — the first it has ever had (tranche 125).

The gate that bounds what every other file costs has had **no test**, which is the §4 domain question
turned on the instrument layer again: it is the third instrument-domain finding's neighbour (F-7.3,
F-13.10/F-13.12, F-14.1), and the "a fourth consolidates" trigger Cowork set at 0614 is why this file
exists before a fourth arrives rather than after.

**What is being fixed, and why it is NOT the relative ceiling.** OI-11 recorded the Windows gate
flapping, and the proposed remedy was a *relative* ceiling — each file judged by its share of the run,
so a slow runner would scale every file together. Four full-tier runs **refuted the premise**:

    per-run median of the top-10:   6.80 / 7.15 / 7.75 / 7.10s   → spread 1.14x
    most files, run to run:         1.08x - 1.24x
    hw_bermudan:                    8.1 / 9.4 / 8.3 / **13.8**   → 1.70x its own baseline
    bivariate_normal:               <6.2 ... **11.0** (0.55s locally, 105 tests, no numerical work)

The runner is **not** uniformly slow — the baseline cluster barely moves. What happens is that **one
file stalls, transiently and independently**, so normalising by the median cannot help: the median
holds still while the stalling file's ratio spikes with its absolute time (1.38 / 1.45 / 1.42 / 1.94).
A relative ceiling would have to sit above 1.94x median — looser than today's absolute 10s — to pass the
worst run, at which point it catches nothing.

So the fix matches the measured failure mode: **a file that breaches is timed once more, and the better
reading decides.** A transient stall disappears; a genuinely slow file — the 60-70x regression this gate
was built to catch — breaches both readings. It costs nothing on a green run, because only a breaching
file is re-timed.
"""

from __future__ import annotations

import pytest

from verify import SLOW_TEST_CEILING_S, confirmed_over, readings_for


class TestABreachIsConfirmedByASecondReading:
    """`confirmed_over` is the whole policy, as a pure function — so the decision is testable without
    running the suite, which is what makes it a *named* step rather than a branch inside the loop
    (§4's extract-so-a-test-can-reach-it rule)."""

    def test_a_SINGLE_reading_under_the_ceiling_is_not_over(self) -> None:
        assert confirmed_over([4.0], SLOW_TEST_CEILING_S) is False

    def test_a_TRANSIENT_spike_is_NOT_a_breach_once_the_second_reading_disagrees(self) -> None:
        """The measured failure mode: `hw_bermudan` at 13.8s against a 8.1-9.4s baseline, and
        `bivariate_normal` at 11.0s against 0.55s locally. One stalled reading must not fail the gate."""
        assert confirmed_over([13.8, 8.3], SLOW_TEST_CEILING_S) is False
        assert confirmed_over([11.0, 6.2], SLOW_TEST_CEILING_S) is False

    def test_a_GENUINELY_slow_file_breaches_BOTH_readings_and_still_fails(self) -> None:
        """The half that matters, and the one a 'just retry it' change could quietly lose: the gate
        exists because a per-path Python loop once made a file 60-70x its vectorised cost. That file
        is slow on every reading, so re-timing does not rescue it."""
        assert confirmed_over([42.0, 41.0], SLOW_TEST_CEILING_S) is True
        assert confirmed_over([10.4, 10.1], SLOW_TEST_CEILING_S) is True

    def test_the_BETTER_reading_decides_in_EITHER_order(self) -> None:
        """Order-independence, asserted because the two readings are just samples — which one stalled
        is not knowable, and a policy reading only the second would be a different (and worse) gate.
        The position axis (§4's twelfth shape) applied to a pair of measurements."""
        assert confirmed_over([13.8, 8.3], SLOW_TEST_CEILING_S) is False
        assert confirmed_over([8.3, 13.8], SLOW_TEST_CEILING_S) is False

    def test_an_EMPTY_reading_set_is_REFUSED_rather_than_passing_silently(self) -> None:
        """No reading is not "fast" — it is a caller error. Returning `False` would read as "under the
        ceiling", which is a verdict, and the wrong one; this is the same refusal shape as the empty
        netting set and the empty mutation list."""
        with pytest.raises(ValueError, match="at least one"):
            confirmed_over([], SLOW_TEST_CEILING_S)

    def test_the_BOUNDARY_is_strict_so_a_file_exactly_AT_the_ceiling_passes(self) -> None:
        """The ceiling is a maximum, not a forbidden value — matching the gate's own `>` and the
        `is_historical` convention that a boundary case belongs to the permissive side. Asserted
        because `>` and `>=` are one character apart and the difference is invisible on any fixture
        that does not sit exactly on the line (tranche 24's 41% lesson, one layer down)."""
        assert confirmed_over([SLOW_TEST_CEILING_S], SLOW_TEST_CEILING_S) is False
        assert confirmed_over([SLOW_TEST_CEILING_S + 0.1], SLOW_TEST_CEILING_S) is True


class TestOnlyABreachingFileIsReTimed:
    """The wiring beside the policy — and the two claims the change actually rests on.

    `confirmed_over` above decides a verdict from readings; this decides *how many readings are
    taken*, which is where both the fix and its cost live. Asserting the policy alone would have left
    the wiring untested: a version that never re-timed would satisfy every test in the class above,
    because those feed it the readings directly. That is the §4 domain question asked of my own oracle
    set, one step to the side (F-5.3's satisfied-clause shape).

    The timer is injected, so these are deterministic rather than measurements of the clock.
    """

    class _Timer:
        """A timer that records what it was asked for — a class rather than a function with an
        attribute bolted on, which would need a `type: ignore` and §7 forbids silencing the cause."""

        def __init__(self, *values: float) -> None:
            self.values = values
            self.calls: list[float] = []

        def __call__(self) -> float:
            self.calls.append(self.values[len(self.calls)])
            return self.calls[-1]

    def test_a_file_UNDER_the_ceiling_is_timed_EXACTLY_ONCE(self) -> None:
        """The no-cost-on-a-green-run claim, which is why this is not a tax on every file."""
        timer = self._Timer(4.0, 99.0)
        assert readings_for(timer, SLOW_TEST_CEILING_S) == [4.0]
        assert len(timer.calls) == 1, "a passing file must not pay for a second reading"

    def test_a_file_OVER_the_ceiling_is_timed_TWICE(self) -> None:
        timer = self._Timer(13.8, 8.3)
        assert readings_for(timer, SLOW_TEST_CEILING_S) == [13.8, 8.3]
        assert len(timer.calls) == 2

    def test_a_file_EXACTLY_at_the_ceiling_is_NOT_re_timed(self) -> None:
        """The boundary again, on the retry decision rather than the verdict — the two use the same
        comparison and could drift apart, which is the redundant-enforcement shape (§4) if they were
        written twice. They are not: this is `<=` and the verdict is `>`, one expression each."""
        timer = self._Timer(SLOW_TEST_CEILING_S, 1.0)
        assert readings_for(timer, SLOW_TEST_CEILING_S) == [SLOW_TEST_CEILING_S]
        assert len(timer.calls) == 1

    def test_the_two_halves_COMPOSE_to_the_behaviour_the_gate_needs(self) -> None:
        """The end-to-end claim, stated once: a transient stall passes, a genuine regression fails,
        and a fast file costs one reading."""
        stall = self._Timer(13.8, 8.3)
        assert confirmed_over(readings_for(stall, SLOW_TEST_CEILING_S), SLOW_TEST_CEILING_S) is False

        regression = self._Timer(42.0, 41.5)
        assert confirmed_over(
            readings_for(regression, SLOW_TEST_CEILING_S), SLOW_TEST_CEILING_S
        ) is True

        fast = self._Timer(2.0)
        assert confirmed_over(readings_for(fast, SLOW_TEST_CEILING_S), SLOW_TEST_CEILING_S) is False
