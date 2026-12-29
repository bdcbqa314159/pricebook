"""The committed mutation sweep (tranche 52) — PRE-REGISTERED, and tested against known answers.

**Why this exists.** The sweep is a standing §9 obligation — every arc close and every eleven
tranches — and until now it was an ad-hoc script rewritten from scratch each time: the one part of
the method with no provenance, and the one that re-introduced the same tooling bugs twice.

**A sweep that mis-scores is worse than none, because it launders false confidence.** So the
instrument is checked against a *known answer* rather than trusted: a tiny subject module whose
oracle is deliberately weak in one place, where it is known in advance which mutation must be killed
and which must survive.

The three instrument clauses the charter has already paid for, each a regression test here:

1. **Bytecode invalidation** (§9, T46). A mutation written within one filesystem mtime tick leaves
   the `.pyc`'s `(mtime, size)` unchanged, so CPython declines to recompile and the run tests the
   *original* source while printing a confident verdict for the mutant. That produced a false
   *"killed"* — the dangerous direction, which hides a hole exactly as a false green does — and
   flipped three verdicts at T46. The instrument now carries the proof of the bug it was built to
   prevent.
2. **applied / killed / survived** (§9, re-audit #4). A `0` survivors is meaningless without the
   applied count: a run where every mutation errored reports a clean zero. So the result cannot be
   asked whether it is clean without the applied count being complete.
3. **Positional mutation on identical lines** (re-audit #5, bitten **twice** — `yoy.py:136/:152` and
   `credit_legs.py:140/:250`). Two textually identical load-bearing lines in different functions are
   two real sites; a string-replacement sweep refuses them as non-unique and leaves them uncounted.

**What it is not.** Not a gate, and it does not choose its own mutations. Mutation *selection* is the
re-audit's judgement — where a transcription error would land, which blind spot to probe — and a tool
that chose for itself would sweep where it is easy rather than where the failure lives, which is §9's
can't-fail gate wearing an instrument's clothes.
"""

import time
from pathlib import Path

import pytest

from mutation_sweep import (
    Mutation,
    SweepResult,
    Verdict,
    _apply,
    _refuse_unless_at_main,
    sweep,
)

TOOLING = Path(__file__).resolve().parent
FIXTURES = TOOLING / "fixtures"
SUBJECT = FIXTURES / "subject.py"
#: The subject's oracle, passed explicitly because it is named `check_` to stay out of the real suite.
CHECK = ("fixtures/check_subject.py",)


def _mutation(line: int, old: str, new: str, label: str) -> Mutation:
    return Mutation(path=SUBJECT, line=line, old=old, new=new, label=label)


def _line_of(fragment: str) -> int:
    """The 1-based line carrying `fragment`, so the tests name lines by content, not by count —
    otherwise editing the fixture silently moves every mutation off its target."""
    lines = SUBJECT.read_text(encoding="utf-8").splitlines()
    matches = [i for i, text in enumerate(lines, 1) if fragment in text]
    assert len(matches) == 1, f"{fragment!r} appears {len(matches)} times, not once"
    return matches[0]


#: **One sweep, all four verdict categories.** Each inner `pytest` costs ~0.27s of interpreter and
#: pytest startup whatever it runs, so the instrument's own tests share verdicts rather than
#: re-deriving them — a `SweepResult` is frozen, so sharing is safe. It is also the better shape: a
#: scoring instrument's job is to keep *killed*, *survived*, *not applied* and *errored* apart, and
#: one mixed sweep is where that is visible at a glance.
#:
#: The subject is rewritten immediately before the sweep, so every mutation here is also written
#: within one filesystem mtime tick of a fresh `.pyc` — the T46 defect's exact window, which makes
#: `killed == 1` below a regression test for the bytecode guard rather than a separate run.


@pytest.fixture(scope="module")
def mixed() -> object:
    SUBJECT.write_text(SUBJECT.read_text(encoding="utf-8"), encoding="utf-8")
    return sweep(
        [
            _mutation(_line_of("return 2.0 * x + 1.0"), "2.0", "2.5", "killed: guarded"),
            _mutation(_line_of("return 3.0 * x - 7.0"), "3.0", "3.5", "survived: unguarded"),
            _mutation(_line_of("return 2.0 * x + 1.0"), "ABSENT", "x", "not applied: bad fragment"),
            _mutation(_line_of("return 2.0 * x + 1.0"), "+ 1.0", "+", "errored: malformed"),
        ],
        tests=CHECK,
        root=TOOLING,
    )


class TestTheToolScoresAgainstAKnownAnswer:
    """The floor: four verdicts checked against known answers, not trusted."""

    def test_a_guarded_defect_is_KILLED(self, mixed) -> None:
        assert mixed.killed == 1

    def test_a_PLANTED_HOLE_is_reported_as_SURVIVED(self, mixed) -> None:
        """The half that matters: a tool reporting everything as killed would pass the test above
        and be worthless."""
        assert mixed.survived == 1
        assert mixed.survivors == ("survived: unguarded",)

    def test_a_mutation_that_does_not_apply_is_NOT_counted_as_killed(self, mixed) -> None:
        """§9: a `0` survivors is read only against a full applied count."""
        assert mixed.not_applied == ("not applied: bad fragment",)
        assert mixed.total == 4
        assert mixed.applied == 3, "the unapplied mutation must not inflate the applied count"

    def test_an_ERRORED_run_is_NOT_a_kill(self, mixed) -> None:
        """**The clause the instrument's own known-answer test discovered.** Re-audit #4's false
        clean sheet came from 21 runs that all errored on the command line — and the applied-count
        guard cannot catch that shape, because those mutations *did* reach the source. By return code
        alone an import error, a usage error or a collection failure is indistinguishable from a test
        failure, so every errored run reads as *killed*: the dangerous direction again.

        Here a malformed mutation (`+ 1.0` → `+`) makes the subject unparseable, so pytest exits 2
        rather than 1. The mutation applied and the run returned non-zero, and it must still not be
        scored as a kill — it is a mutation to fix, not a defect caught."""
        assert len(mixed.errored) == 1
        assert "errored: malformed" in mixed.errored[0]
        assert mixed.killed == 1, "the malformed mutant must not be counted among the kills"

    def test_a_sweep_with_a_survivor_or_an_error_is_NOT_clean(self, mixed) -> None:
        assert not mixed.is_clean

    def test_the_subject_is_RESTORED_afterwards(self, mixed) -> None:
        """A sweep that left the tree mutated would be a catastrophe of a different kind — and a
        malformed mutation among the set makes this the sharper check."""
        assert mixed.applied == 3, "the premise: sweeps actually ran"
        text = SUBJECT.read_text(encoding="utf-8")
        assert "return 2.0 * x + 1.0" in text
        assert "2.5" not in text

    def test_no_stale_cache_for_the_subject_outlives_a_sweep(self, mixed) -> None:
        """The T46 guard, stated structurally as well as behaviourally: the mutations above were
        written inside one mtime tick of a fresh `.pyc`, and `killed == 1` is the behavioural half."""
        assert mixed.killed == 1
        cache = FIXTURES / "__pycache__"
        cached = list(cache.glob("subject.*.pyc")) if cache.exists() else []
        assert cached == [], f"a stale cache for the subject survived the sweep: {cached}"

    def test_the_summary_states_every_count_it_has(self, mixed) -> None:
        """So a report cannot headline a survivor count alone — the §9 clause, in the one place a
        human reads."""
        summary = mixed.summary()
        assert "applied 3/4" in summary
        assert "killed 1" in summary
        assert "survived 1" in summary
        assert "ERRORED" in summary
        assert "NOT APPLIED" in summary


class TestIdenticalLinesAreTWOSites:
    """The re-audit #5 defect, bitten twice, now impossible.

    **Tested at the apply step rather than through a whole sweep, and that is the better-sized
    test.** Positional addressing is a property of `_apply`: given a line, does it mutate *that*
    line and only that line. Inferring it from a sweep's applied count routes two subprocess
    `pytest` runs through the verdict machinery to observe something that happens *before* any test
    runs — and on the Windows runner a spawn costs ~1s, which is how this file came to sit on the
    `slow` ceiling and then fail on variance (10.2s against 10.0s, having passed the run before).
    The end-to-end counts are already proved by the mixed sweep above; this proves the addressing.
    """

    def _twin_lines(self) -> list[int]:
        lines = SUBJECT.read_text(encoding="utf-8").splitlines()
        twins = [i for i, text in enumerate(lines, 1) if text.strip() == "scaled = x * 1.5"]
        assert len(twins) == 2, "the premise: the fixture must actually contain identical lines"
        return twins

    def test_mutating_one_twin_leaves_the_OTHER_untouched(self) -> None:
        """`twin_a` and `twin_b` share the line `scaled = x * 1.5`. A string replacement sees two
        occurrences and either refuses them as non-unique or hits the first whichever is named;
        positional addressing makes each a real, separate site."""
        for line in self._twin_lines():
            original = _apply(_mutation(line, "1.5", "1.6", f"twin at {line}"))
            try:
                assert original is not None, f"the mutation at line {line} did not apply"
                mutated = SUBJECT.read_text(encoding="utf-8").splitlines()
                changed = [i for i, text in enumerate(mutated, 1) if "1.6" in text]
                assert changed == [line], (
                    f"naming line {line} changed lines {changed} — a string replacement would have "
                    "hit the first occurrence whichever line was named"
                )
            finally:
                assert original is not None
                SUBJECT.write_text(original, encoding="utf-8")

    def test_both_twins_are_ADDRESSABLE_as_distinct_sites(self) -> None:
        """The counting half, without a verdict: two mutations carrying the *same* fragment and
        different lines are two sites, which is exactly what a replace-based sweep cannot express."""
        first_line, second_line = self._twin_lines()
        first = _mutation(first_line, "1.5", "1.6", "twin one")
        second = _mutation(second_line, "1.5", "1.6", "twin two")
        assert first.old == second.old, "the premise: the same fragment, which is what defeats replace"
        assert first.line != second.line
        assert len({(m.path, m.line) for m in (first, second)}) == 2


class TestTheAppliedCountIsLoadBearing:
    """§9: a `0` survivors is read only against a full applied count. These cases cost no inner test
    run at all — a mutation that cannot be applied is never run."""

    def test_a_mutation_naming_the_WRONG_LINE_does_not_apply(self) -> None:
        """Positional addressing has its own failure mode, and it must be loud: a fragment that
        exists in the file but not on the named line is *not applied*, never silently relocated."""
        elsewhere = _line_of("return 3.0 * x - 7.0")
        result = sweep(
            [_mutation(elsewhere, "2.0", "2.5", "right fragment, wrong line")],
            tests=CHECK,
            root=TOOLING,
        )
        assert result.applied == 0
        assert result.not_applied == ("right fragment, wrong line",)

    def test_a_line_outside_the_file_does_not_apply(self) -> None:
        result = sweep(
            [_mutation(10_000, "2.0", "2.5", "past the end")], tests=CHECK, root=TOOLING
        )
        assert result.applied == 0
        assert result.not_applied == ("past the end",)


class TestTheToolRefusesWhatItCannotScore:
    def test_an_empty_mutation_set_is_refused(self) -> None:
        """A sweep of nothing would report `applied 0/0, survived 0` and be trivially "clean" — the
        can't-fail shape, so it raises instead."""
        with pytest.raises(ValueError, match="at least one mutation"):
            sweep([], tests=CHECK, root=TOOLING)

    def test_a_mutation_that_changes_nothing_is_refused(self) -> None:
        """`old == new` would apply, run, and be scored as a mutant while testing the original — a
        guaranteed false `survived`, which is a hole-shaped lie."""
        with pytest.raises(ValueError, match="changes nothing"):
            Mutation(path=SUBJECT, line=1, old="x", new="x", label="no-op")

    def test_a_RED_baseline_is_refused_rather_than_swept(self) -> None:
        """If the chosen tests do not pass unmutated, every mutant "fails" for a reason that is not
        the mutation and the sweep is a false clean sheet. Seeded by mutating the subject *outside*
        the sweep, so the baseline the sweep checks is genuinely red."""
        original = SUBJECT.read_text(encoding="utf-8")
        try:
            SUBJECT.write_text(
                original.replace("return 2.0 * x + 1.0", "return 9.0 * x + 1.0"), encoding="utf-8"
            )
            with pytest.raises(ValueError, match="UNMUTATED tree"):
                sweep(
                    [_mutation(_line_of("return 3.0 * x - 7.0"), "3.0", "3.5", "never reached")],
                    tests=CHECK,
                    root=TOOLING,
                )
        finally:
            SUBJECT.write_text(original, encoding="utf-8")


def test_a_GENERATED_set_that_UNDER_ENUMERATES_is_REFUSED_before_any_verdict(tmp_path):
    """§9's generated-vs-enumerated clause, as the instrument's own known-answer case (F-12.9).

    The applied-count guard sees only mutants that were **produced**; it is structurally blind to one
    the generator silently failed to produce. At re-audit #12 a trailing-colon filter dropped every
    comprehension guard — 8 of 36 sites, and precisely the premium-schedule guards where the tenth
    degenerate-fixture shape had bitten all three times — so a run reporting "28 applied / 28 killed /
    0 survived" would have been read as a **complete** proactive sweep over 78% of the population.
    Nothing in the instrument could have caught it; only comparing the generator's count against an
    independent enumeration did.

    So a caller that *generates* its set declares what it enumerated, and a mismatch refuses **before
    the baseline runs** — early, because the point is that no verdict should exist to be misread.
    """
    source = tmp_path / "subject.py"
    source.write_text("VALUE = 1\n")

    one = [Mutation(path=source, line=1, old="VALUE = 1", new="VALUE = 2", label="m1")]

    # the generator claims three sites, produced one: refused, and the message says how many are missing
    with pytest.raises(ValueError, match="2 site\\(s\\) were silently skipped"):
        sweep(one, ["tests/L0"], root=tmp_path, verdict=Verdict(enumerated=3))

    # over-enumeration is refused too — a generator that produced MORE than it enumerated is equally
    # out of step with itself, and which direction is wrong is not the instrument's to guess
    with pytest.raises(ValueError, match="enumerated independently"):
        sweep(one, ["tests/L0"], root=tmp_path, verdict=Verdict(enumerated=0))

    # and a HAND-LISTED set omits the declaration: there is no second enumeration to disagree with,
    # so requiring one would be ceremony rather than a guard
    assert Verdict().enumerated is None


class TestAREVIEWSweepMustRunAgainstMAIN:
    """F-13.12 (re-audit #13) — §9's independence pattern defeating itself.

    A **stale** `analysis/` worktree was found sitting at an old commit: gitignored, so invisible to
    every gate and to `git status`, and a future re-audit opening it would have reviewed **an old
    commit while believing it reviewed `main`**. §9 names the directory; what is load-bearing is
    *pointing at current `main`*, and only that half is checkable by looking at the tree.

    **Opt-in by necessity, not oversight.** The same `sweep` runs inside an ordinary tranche where
    `root` is the working repo on a feature branch, so an unconditional assertion would refuse every
    per-tranche sweep. A review therefore *declares itself*, and the declaration is what is checked —
    which is the honest shape: the instrument cannot know why it is being run.
    """

    def test_a_review_sweep_REFUSES_a_tree_that_is_not_at_main(self) -> None:
        """`TOOLING` lives in the working repo, which during a tranche is on a feature branch — so
        this is the real condition the stale worktree hid, not a simulated one."""
        import subprocess

        branch = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=TOOLING, capture_output=True, text=True, check=True,
        ).stdout.strip()
        if branch == "main":
            pytest.skip("this repo is on main; the refusal is exercised on a tranche branch")

        with pytest.raises(ValueError, match="main"):
            sweep(
                [_mutation(_line_of("return 2.0 * x + 1.0"), "2.0", "2.5", "x")],
                tests=CHECK,
                root=TOOLING,
                verdict=Verdict(reviewing=True),
            )

    def test_an_ORDINARY_sweep_on_the_same_tree_is_UNAFFECTED(self, mixed: SweepResult) -> None:
        """The premise that keeps the check from being a blanket one: every per-tranche sweep runs on
        a feature branch and must not be refused. `mixed` swept this very tree without `reviewing`
        and scored four verdicts, which is the assertion."""
        assert mixed.applied == 3 and mixed.killed == 1

    def test_the_refusal_names_WHAT_IT_FOUND_not_merely_that_it_refused(self) -> None:
        """§4's refusal-oracle clause: a reviewer handed "not at main" needs to know *which* commit it
        was looking at, because the whole failure mode is believing a stale tree is a current one."""
        import subprocess

        branch = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=TOOLING, capture_output=True, text=True, check=True,
        ).stdout.strip()
        if branch == "main":
            pytest.skip("this repo is on main; the refusal is exercised on a tranche branch")

        import subprocess as sp

        head = sp.run(
            ["git", "rev-parse", "HEAD"], cwd=TOOLING, capture_output=True, text=True, check=True
        ).stdout.strip()

        with pytest.raises(ValueError) as refusal:
            sweep(
                [_mutation(_line_of("return 2.0 * x + 1.0"), "2.0", "2.5", "x")],
                tests=CHECK,
                root=TOOLING,
                verdict=Verdict(reviewing=True),
            )
        # **What it found is a COMMIT, not a branch (F-14.1).** The obligation is unchanged -- name
        # what you saw -- but the thing seen changed when the guard stopped checking the name, and an
        # assertion still demanding the branch would have forced the fix to keep reporting the wrong
        # quantity.
        #
        # **Two environments, both real, and CI found the second one.** Where a `main` reference
        # exists, "stale" is a *relation* and one SHA cannot express it, so both must appear. On CI
        # there is **no `main` at all** -- the workflow checks out a shallow, single-branch clone of
        # the PR head -- and then the guard cannot verify "at main" by any means and must **fail
        # closed**, saying so. Asserting the two-SHA message unconditionally passed locally and failed
        # on CI, which is §9's "CI is the measurement" rule applied to a guard's own environment.
        message = str(refusal.value)
        target = sp.run(
            ["git", "rev-parse", "origin/main"], cwd=TOOLING, capture_output=True, text=True
        )
        if target.returncode != 0:
            target = sp.run(
                ["git", "rev-parse", "main"], cwd=TOOLING, capture_output=True, text=True
            )

        if target.returncode == 0:
            assert head[:12] in message, message
            assert target.stdout.strip()[:12] in message, message
        else:
            # fail-closed is the whole point: a tree with nothing to compare against is refused, and
            # the refusal names the missing reference rather than implying staleness it cannot know
            assert "no `main` to compare against" in message, message


class TestTheReviewGuardChecksTheCOMMITNotTheBRANCHNAME:
    """F-14.1 (re-audit #14) — the F-13.12 guard holed in both directions.

    The guard asserted `rev-parse --abbrev-ref HEAD == "main"`. The invariant it enforces is *the tree
    is at current `main`* — a statement about a **commit** — so checking the name fails twice over, and
    the dangerous direction was demonstrated at re-audit #14 before being fixed here: a tree **five
    commits stale** whose branch happened to be named `main` **walked straight through**, which is
    F-13.12's own failure mode passing the guard built to stop it.

    The mirror edge cost the re-audit real time: a **detached** tree at `main`'s exact SHA was
    *refused* — and that is the only shape available when the build repo already has `main` checked
    out, because git will not check one branch out in two worktrees. So the guard pushed the reviewer
    off the correct setup toward the looser one.

    Both halves are known-answer tests on **real git repositories** rather than mocks: the whole defect
    was a question about what `git` actually reports, so simulating `git` would reproduce the belief
    under test instead of checking it. The class the old test belonged to asserted the *name* refusal
    and skipped when the repo was on `main` — written to the implementation, and structurally unable
    to see this.
    """

    #: One base repository per class, **built once and copied**, not rebuilt per test.
    #:
    #: `tests/tooling/` is the slowest file on the Windows runner and was already at 105% of the
    #: `slow` ceiling before these tests existed, so three repositories each costing ~9 `git`
    #: subprocesses would have pushed a red gate further red. The reductions are lossless, which is
    #: what §9 requires before an exemption is even considered: **empty commits** (no file write, no
    #: `git add` — the history's shape is what matters, not its content) and **`shutil.copytree`** to
    #: derive each test's repository from the base, which spawns no process at all. The oracle's
    #: domain is untouched; only the cost is.
    @pytest.fixture(scope="class")
    def base_repo(self, tmp_path_factory: pytest.TempPathFactory) -> Path:
        import subprocess

        path = tmp_path_factory.mktemp("base_repo")

        def git(*args: str) -> None:
            subprocess.run(["git", *args], cwd=path, check=True, capture_output=True)

        git("init", "-q", "-b", "main")
        git("config", "user.email", "oracle@example.invalid")
        git("config", "user.name", "Oracle")
        for n in range(3):
            git("commit", "-q", "--allow-empty", "-m", f"c{n}")
        return path

    @staticmethod
    def _copy(base: Path, into: Path) -> Path:
        """A test's own repository, by filesystem copy — no `git` process involved."""
        import shutil

        shutil.copytree(base, into)
        return into

    def test_a_STALE_tree_whose_branch_is_NAMED_main_is_REFUSED(
        self, base_repo: Path, tmp_path: Path
    ) -> None:
        """The dangerous direction, and the one the old guard passed.

        The branch is literally `main`; the commit is two behind. A name check sees nothing wrong,
        which is how a re-audit could review an old commit while reporting on the current one.
        """
        import subprocess

        # A REMOTE is required to reproduce the condition, and getting this wrong first is instructive:
        # `git reset --hard` moves the branch `main` itself, so a lone repo has nothing to be stale
        # *against* and the guard correctly saw no discrepancy. The real shape -- and the one re-audit
        # #14 hit -- is a clone whose local `main` is behind `origin/main` because it was never pulled.
        repo = tmp_path / "stale"
        subprocess.run(
            ["git", "clone", "-q", str(base_repo), str(repo)], check=True, capture_output=True
        )
        subprocess.run(
            ["git", "reset", "--hard", "-q", "HEAD~2"], cwd=repo, check=True, capture_output=True
        )
        branch = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=repo, capture_output=True, text=True, check=True,
        ).stdout.strip()
        assert branch == "main", "the premise: the branch IS named main, so a name check passes"

        with pytest.raises(ValueError, match="stale|behind|SHA|commit"):
            _refuse_unless_at_main(repo)

    def test_a_DETACHED_tree_at_mains_EXACT_SHA_is_ACCEPTED(
        self, base_repo: Path, tmp_path: Path
    ) -> None:
        """The mirror direction: the correct setup must not be refused.

        A detached HEAD at `main`'s own commit *is* a tree at current main — and it is the only shape
        available when the build repo holds `main`, so refusing it drives the reviewer to a worse one.
        """
        import subprocess

        # no remote on purpose: the local `main` is then the only yardstick
        repo = self._copy(base_repo, tmp_path / "detached")
        sha = subprocess.run(
            ["git", "rev-parse", "main"], cwd=repo, capture_output=True, text=True, check=True
        ).stdout.strip()
        subprocess.run(
            ["git", "checkout", "-q", "--detach", sha], cwd=repo, check=True, capture_output=True
        )
        branch = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=repo, capture_output=True, text=True, check=True,
        ).stdout.strip()
        assert branch == "HEAD", "the premise: it IS detached, which the old guard refused by name"

        _refuse_unless_at_main(repo)   # must not raise

    def test_a_tree_on_a_FEATURE_BRANCH_is_still_REFUSED(
        self, base_repo: Path, tmp_path: Path
    ) -> None:
        """The behaviour that must survive the fix — the original point of the guard.

        A feature branch is neither at main's SHA nor named main, so it is refused either way; asserted
        so the fix cannot be a blanket acceptance that happens to pass the two cases above.
        """
        import subprocess

        repo = self._copy(base_repo, tmp_path / "feature")
        subprocess.run(
            ["git", "checkout", "-q", "-b", "tranche/99-x"], cwd=repo, check=True, capture_output=True
        )
        subprocess.run(
            ["git", "commit", "-q", "--allow-empty", "-m", "diverge"],
            cwd=repo, check=True, capture_output=True,
        )

        with pytest.raises(ValueError, match="main"):
            _refuse_unless_at_main(repo)
