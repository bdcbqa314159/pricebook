"""The sweep instrument's KILLER-COUNTING mode — tranche 65, re-audit #7's F-7.3.

Its own file because it is its own capability, not because of a clock. `sweep()`'s default answers
*did this mutation die?*; this mode answers *to how many tests?* — a separate opt-in flag, a separate
set of pytest arguments, and its own refusal semantics when the question was not asked. The
mechanics of addressing, bytecode invalidation, the verified baseline and the ERRORED verdict live
in `test_mutation_sweep.py`; they are a different subject and share nothing with these fixtures.

**Why the mode exists.** §9 makes the single-killer re-run standing, but until tranche 65
`SweepResult` returned only applied/killed/survived — so every re-audit since #2 hand-rolled a
counting loop *beside* the instrument, inheriting none of its verified baseline or `finally` restore.
Re-audit #7 paid for it: a command timeout killed the counter between mutating a source and
restoring it, and the next run measured against the corrupted baseline. Nothing shipped, but it is
exactly the failure the instrument exists to prevent, arriving through the one obligation it did not
cover. **An obligation that is standing but uninstrumented will be re-implemented until it fails.**

**Why counting is a separate mode, which these tests are the reason for.** The verdict run carries
`-x`, so pytest stops at the first failure and prints one `FAILED` line however many tests would
have failed. Counting from a verdict run would therefore report **every** kill as a single-killer — a
false-positive machine, and the exact mirror of the false clean sheet the instrument was committed to
prevent. The first draft of F-7.3's fix did precisely that, and these known-answer tests caught it
before it merged: the second time they have found a defect in the thing they test.

Known-answer throughout, in the instrument's governing pattern: the engine is verified against a
planted hole whose answer is known in advance, never against its own confident report.

Provenance: tests only — see `tests/tooling/mutation_sweep.py`.
"""

from pathlib import Path

import pytest

from mutation_sweep import Mutation, SweepResult, Verdict, sweep

def _planted_tree(tmp_path: Path) -> tuple[Path, Path]:
    """A two-file tree with a known hole: one module, one test, and a sum the test pins once.

    Deliberately minimal and deliberately *outside* this repo's own tree, so a sweep over it cannot
    be confused by the real suite — the engine is verified against a planted answer, never against
    its own report (this file's governing pattern, T52).
    """
    module = tmp_path / "planted.py"
    module.write_text("def total(a, b):\n    return a + b\n", encoding="utf-8")
    tests = tmp_path / "test_planted.py"
    tests.write_text(
        "from planted import total\n\n\ndef test_the_sum():\n    assert total(2, 3) == 5\n",
        encoding="utf-8",
    )
    return module, tests

def test_the_PARSER_reads_pytests_FAILED_summary_lines() -> None:
    """A known answer: three failures, one of them parametrised twice, plus a line that merely
    *contains* the word. The parametrised pair must count **once** — deleting that one test function
    removes both, which is the honest reading for §9's purpose."""
    from mutation_sweep import _failing_tests

    stdout = "\n".join(
        [
            "tests/L0/test_a.py .F..                                        [ 50%]",
            "FAILED tests/L0/test_a.py::test_one",
            "FAILED tests/L0/test_b.py::test_two[0.5]",
            "FAILED tests/L0/test_b.py::test_two[0.5]",
            "  the message mentions FAILED but is not at the line start",
            "FAILED tests/L0/test_c.py::TestGroup::test_three",
            "3 failed, 1 passed in 0.10s",
        ]
    )
    assert _failing_tests(stdout) == (
        "tests/L0/test_a.py::test_one",
        "tests/L0/test_b.py::test_two[0.5]",
        "tests/L0/test_c.py::TestGroup::test_three",
    )


def test_the_parser_returns_NOTHING_when_no_test_failed() -> None:
    from mutation_sweep import _failing_tests

    assert _failing_tests("12 passed in 0.30s") == ()


@pytest.fixture(scope="module")
def counted_sweep(tmp_path_factory: pytest.TempPathFactory) -> SweepResult:
    """**One** counting sweep over a planted module with two mutations — one caught by the planted
    test file and one not — shared by every assertion below that reads these inputs.

    Module-scoped on purpose, and it is a **lossless** reduction (the T50/T53 pattern). Every
    `sweep()` call verifies the baseline by running the suite *before* mutating anything, so a test
    that sweeps costs **two** subprocess runs rather than one — and on Windows a process spawn is
    expensive enough that one sweep per assertion put this file over the §9 ceiling (13.2s against
    10.0s, measured on CI; the local 3.45s was not the measurement, §9). Nothing is given up: the
    assertions below read the same two mutations they would each have swept for themselves. The
    sweeps whose inputs genuinely differ — a two-test tree, and a verdict-only run — keep their own.
    """
    tmp_path = tmp_path_factory.mktemp("counted")
    module, tests = _planted_tree(tmp_path)
    return sweep(
        [
            Mutation(module, 2, "a + b", "a - b", "caught: the sum became a difference"),
            Mutation(module, 2, "a + b", "b + a", "not caught: addition commutes"),
        ],
        tests=(str(tests),),
        root=tmp_path,
        verdict=Verdict(count_killers=True),
    )


def test_a_SURVIVOR_records_no_killers_and_a_KILL_records_who(
    counted_sweep: SweepResult,
) -> None:
    """The planted-hole pattern: one mutation the test file catches and one it does not, so the
    recorded map must distinguish them. The known answer is which."""
    assert counted_sweep.killed == 1 and counted_sweep.survived == 1
    assert counted_sweep.killers is not None
    assert counted_sweep.killers["caught: the sum became a difference"]
    # A survivor has no killers at all — recording an empty tuple for it would make it look like a
    # mutation that died to zero tests, which is a different (and impossible) thing.
    assert "not caught: addition commutes" not in counted_sweep.killers


def test_SINGLE_KILLERS_names_the_mutations_that_die_to_exactly_one_test(
    counted_sweep: SweepResult,
) -> None:
    """The standing §9 question, answered by the instrument. The planted tree has one test for the
    sum, so the caught mutation is a single-point-of-failure oracle by construction — delete that
    one test and the hole reopens with the suite green. The survivor must **not** appear: it died to
    no tests at all, which is a different thing from dying to one."""
    assert counted_sweep.single_killers() == ("caught: the sum became a difference",)
    assert counted_sweep.killer_counts() == (
        ("caught: the sum became a difference", 1),
    )
    assert "SINGLE-KILLER (1)" in counted_sweep.summary()


def test_the_SUMMARY_still_leads_with_the_three_COUNTS(counted_sweep: SweepResult) -> None:
    """The §9 invariant the new line must not displace: applied/killed/survived come first and
    always, because each alone lies. The single-killer line is an addition, not a replacement."""
    assert counted_sweep.summary().startswith("applied 2/2  killed 1  survived 1")


def test_a_mutation_dying_to_SEVERAL_tests_is_NOT_a_single_killer(tmp_path: Path) -> None:
    """The other side, or `single_killers` would flag everything. A second test on the same value
    takes the count to two, and the hole then survives either test's deletion."""
    module = tmp_path / "planted.py"
    module.write_text("def total(a, b):\n    return a + b\n", encoding="utf-8")
    tests = tmp_path / "test_planted.py"
    tests.write_text(
        "from planted import total\n"
        "def test_one():\n    assert total(2, 3) == 5\n"
        "def test_two():\n    assert total(10, 1) == 11\n",
        encoding="utf-8",
    )
    result = sweep(
        [Mutation(module, 2, "a + b", "a - b", "the sum")],
        tests=(str(tests),),
        root=tmp_path,
        verdict=Verdict(count_killers=True),
    )
    assert result.killer_counts() == (("the sum", 2),)
    assert result.single_killers() == ()
    assert "SINGLE-KILLER" not in result.summary()


def test_a_VERDICT_ONLY_sweep_REFUSES_to_answer_the_single_killer_question(tmp_path: Path) -> None:
    """**The design error this file's own known-answer tests caught, pinned so it cannot return.**

    The verdict run carries `-x`, so pytest stops at the first failure and prints exactly one
    `FAILED` line however many tests would have failed. Counting killers from a verdict run would
    therefore report **every** kill as a single-killer — a false-positive machine, and the mirror of
    the false clean sheet this instrument exists to prevent.

    So counting is a separate mode, and a verdict-only result **refuses** the question instead of
    answering `()`. An empty tuple would read as "no single-killer oracles found" when the truth is
    "nobody looked", which is the can't-fail shape §9 forbids.
    """
    module, tests = _planted_tree(tmp_path)
    result = sweep(
        [Mutation(module, 2, "a + b", "a - b", "the sum")],
        tests=(str(tests),),
        root=tmp_path,
    )
    assert result.killed == 1
    assert result.killers is None
    with pytest.raises(ValueError, match="did not count killers"):
        result.single_killers()
    with pytest.raises(ValueError, match="did not count killers"):
        result.killer_counts()
    # And the summary must not quietly imply an answer either.
    assert "SINGLE-KILLER" not in result.summary()


def test_the_COUNTING_mode_drops_the_early_exit_flag() -> None:
    """The mechanism behind the test above, asserted directly rather than inferred from behaviour:
    `-x` and a killer count are incompatible by construction, so the counting flags must not carry
    it while the verdict flags must."""
    from mutation_sweep import _PYTEST, _PYTEST_COUNTING

    assert "-x" in _PYTEST
    assert "-x" not in _PYTEST_COUNTING


def test_the_single_killer_table_is_LOCATABLE_not_just_a_LABEL(
    counted_sweep: SweepResult,
) -> None:
    """F-13.10 (re-audit #13) — **a label is not a locatable site, and a count that cannot be re-run
    is not a regression.**

    `single_killers()` returns labels, and labels are what the audit log has carried for five
    re-audits: the entry *"T26 Leg B numéraire divisor"*. At #13 that description was read as
    `engine/swaption_mc.py`'s `annuity / numeraire_bond` — a **different** numéraire division — which
    read 8 killers against the 16 recorded at #12, one step from reporting a false weakening of a
    previously-shipped-hole guard. At the **real** site (`risk/mc_exposure.py`'s
    `relatives.append(value / bond_end)`) it dies to exactly 1, which is what re-audits #2, #3, #4
    and #6 all recorded: single **by design**. So #12's figure was measured against a different site
    too — the same mis-targeting, one re-audit earlier and unnoticed.

    The data was never missing: a `Mutation` carries its path, line and fragment. Only the
    *emission* was prose. So the table is **instrument-emitted** — the committed-instrument lesson
    one level up: a standing obligation that stays uninstrumented gets re-implemented until it fails.
    """
    rows = counted_sweep.single_killer_sites()
    assert len(rows) == 1, rows
    row = rows[0]
    assert row.label == "caught: the sum became a difference"
    assert row.path.endswith("planted.py"), row.path
    assert row.line == 2 and row.fragment == "a + b", row
    assert row.killers == 1

    # The whole point: the row carries enough to RE-RUN the identical mutation next re-audit, which
    # is the only way its count is comparable with this one.
    assert Mutation(Path(row.path), row.line, row.fragment, "a - b", row.label)


def test_the_table_EXCLUDES_a_survivor_and_a_well_covered_mutation(
    counted_sweep: SweepResult,
) -> None:
    """Both boundaries, or the table is merely a mutation list. A survivor died to **no** tests
    (a different thing from one) and a multi-killer mutation survives either test's deletion, so
    neither belongs in a table of single points of failure."""
    labels = {row.label for row in counted_sweep.single_killer_sites()}
    assert "not caught: addition commutes" not in labels      # the survivor
    assert labels == set(counted_sweep.single_killers())      # and it agrees with the label view


def test_the_table_REFUSES_a_VERDICT_ONLY_result_rather_than_reporting_an_empty_one(
    tmp_path: Path,
) -> None:
    """§9's two-mode rule applied to the emitter. A verdict run carries `-x` and reports one
    `FAILED` line however many tests would have failed, so every kill reads as a single-killer — a
    false-positive machine. An emitter answering "no single-killers" from such a run would be worse
    than one that refuses, which is the charter's own reasoning for `single_killers()` and must hold
    for the locatable form too."""
    module, tests = _planted_tree(tmp_path)
    verdict_only = sweep(
        [Mutation(module, 2, "a + b", "a - b", "caught")],
        tests=(str(tests),),
        root=tmp_path,
    )
    with pytest.raises(ValueError, match="did not count killers"):
        verdict_only.single_killer_sites()


def test_the_emitted_row_is_REPO_RELATIVE_because_an_absolute_path_is_a_7_LEAK(
    counted_sweep: SweepResult, tmp_path_factory
) -> None:
    """Found on the emitter's **first real use** (R4.1's sweep), before a row reached the log.

    A `Mutation` carries an absolute path, so an emitted row reads
    `/Users/<name>/work/pricebook/src/...`. `verify.py locators` forbids `/Users/` and `/home/` in
    **any** tracked file, and §7 calls a filename-with-path a **provenance leak** — it reveals where a
    copy lives and what sits beside it, which a citation neither carries nor needs. An audit-log row
    is a tracked file, so the emitter that exists to stop the table being retyped must not be the
    thing that leaks a home path into it.
    """
    row = counted_sweep.single_killer_sites()[0]
    absolute = row.as_row()
    # **`Path.is_absolute()`, not a `/` prefix** — the first version of this line asserted
    # `row.path.startswith("/")` and failed on windows-latest, where an absolute path is `C:\...`.
    # A POSIX-only assertion inside the test that guards path handling is its own small lesson: the
    # premise was about *absoluteness*, and only one of the two spellings of that is portable.
    assert Path(row.path).is_absolute(), "the mutation's own path is absolute, which is the hazard"

    relative = row.as_row(root=Path(row.path).parent)
    # The leak is any absolute path, named here by the two literals `verify.py locators` forbids and
    # checked structurally as well, so the assertion does not depend on which OS produced the row.
    assert "/Users/" not in relative and "/home/" not in relative, relative
    assert not Path(row.path).parent.as_posix() in relative, relative
    assert relative != absolute
    assert "planted.py" in relative and f":{row.line}" in relative

    # a root the path does not live under leaves it alone rather than mangling it: a console print is
    # not a tracked file, and silently truncating would hide which tree was swept
    elsewhere = row.as_row(root=tmp_path_factory.mktemp("unrelated"))
    assert elsewhere == absolute


class TestTheKillerParserIsNotBLINDEDByColour:
    """The counting mode read **zero killers for every mutant** under `FORCE_COLOR` (tranche 128).

    `_FAILED_LINE` is anchored at the line start — deliberately, so a test whose *name* contains the
    word cannot be mistaken for a summary line — but a colourised run prints `\\x1b[31mFAILED\\x1b[0m
    tests/…`, so the anchor lands on the escape sequence and nothing matches. pytest normally disables
    colour when its output is captured; `FORCE_COLOR` in the environment overrides that, and this
    session had `FORCE_COLOR=3`.

    **The direction is the dangerous one.** Every mutant reported `killers=0`, which is not merely
    wrong but *impossible* — a killed mutant has at least one failing test — and because
    `single_killer_sites()` looks for sites with exactly one killer, a site with "zero" is not flagged
    at all: the single-killer report goes **silently empty** and reads as *no single-killer sites*. A
    false clean sheet on the discipline §9 keeps this instrument for, in the one place a `0` looks like
    an answer.

    Fixed by taking the cause away — `--color=no` on both runs — rather than by teaching the parser to
    strip escapes, because a parser that tolerates colour still depends on every future flag leaving the
    summary line's shape alone.
    """

    def test_BOTH_pytest_invocations_disable_COLOUR(self) -> None:
        """The structural half: the fix is a flag, so assert the flag on both modes. The verdict run
        does not parse `FAILED` lines today, but it shares the summary format and would be the next
        thing to read them."""
        from mutation_sweep import _PYTEST, _PYTEST_COUNTING

        assert "--color=no" in _PYTEST, _PYTEST
        assert "--color=no" in _PYTEST_COUNTING, _PYTEST_COUNTING

    def test_the_parser_finds_a_FAILED_line_in_PLAIN_output(self) -> None:
        """The known-answer floor, so the fix cannot be 'the flag is present but the parser broke'."""
        from mutation_sweep import _failing_tests

        plain = "FAILED tests/L5/test_x.py::TestA::test_b - AssertionError\n1 failed in 0.1s\n"
        assert _failing_tests(plain) == ("tests/L5/test_x.py::TestA::test_b",)

    def test_a_COLOURISED_line_is_what_the_parser_could_not_see(self) -> None:
        """The defect itself, pinned as a known answer rather than described.

        This documents *why* the flag is the fix: with colour on, the parser genuinely cannot see the
        line, so the flag is load-bearing and not belt-and-braces. If a future change makes the parser
        colour-tolerant, this test is the one that should be updated deliberately — and then the
        expectation flips to finding the id.
        """
        from mutation_sweep import _failing_tests

        colourised = "\x1b[31mFAILED\x1b[0m tests/L5/test_x.py::TestA::test_b - AssertionError\n"
        assert _failing_tests(colourised) == (), (
            "if this now finds the id, the parser was made colour-tolerant -- update this test on "
            "purpose and say so, rather than letting the flag quietly stop being load-bearing"
        )

    def test_a_real_COUNTING_sweep_reports_a_NON_ZERO_killer_count(self, tmp_path: Path) -> None:
        """End to end, and the assertion that would have caught this: **a killed mutant cannot have
        zero killers.** Everything above is structure; this is the behaviour, and it is the one that
        fails under `FORCE_COLOR` without the flag.

        On a planted tree, per this file's governing pattern — the engine is verified against a known
        answer, never against its own report.
        """
        module, _ = _planted_tree(tmp_path)

        result = sweep(
            [Mutation(path=module, line=2, old="a + b", new="a - b", label="planted hole")],
            tests=["test_planted.py"],
            root=tmp_path,
            verdict=Verdict(count_killers=True),
        )
        assert result.killed == 1, result.summary()
        counts = dict(result.killer_counts())
        assert counts["planted hole"] >= 1, (
            f"a killed mutant reported {counts} killers -- zero is impossible, and is what a "
            "colourised FAILED line produces when the parser is anchored at the line start"
        )
