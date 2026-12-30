"""The review sweep's `main`-tree guard — F-13.12's rule and F-14.1's fix. Split out at T124.

**Its own file, on the instrument's own responsibility seam** (ruled by Cowork 0619 under OI-11's
lossless-reduction-first order). Every test here is about **git state** — which commit a tree sits at —
and none is about mutation *scoring*, which is what `test_mutation_sweep.py` checks; the instrument's
modules already draw the same seam (`_counting`, `_signals`). §9 permits a split along a real subject
seam as lossless, and distinguishes it from the over-splitting-to-fit-a-clock it warns against.

The half that costs the seconds is here: these fixtures build real git repositories, because the defect
F-14.1 fixed was a question about what `git` actually reports, and simulating `git` would reproduce the
belief under test instead of checking it.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from mutation_sweep import Mutation, Verdict, _refuse_unless_at_main, sweep

#: This repository's `tests/tooling/`, used by the tests that need a *real* working tree rather than a
#: constructed fixture — the condition F-13.12 was actually found in.
TOOLING = Path(__file__).resolve().parent
SUBJECT = TOOLING / "fixtures" / "subject.py"
#: The subject's own check suite, **relative to `root`** — the sweep runs pytest with `cwd=root`, so a
#: repo-relative path would resolve under `tests/tooling/tests/tooling/…` and collect nothing. Copied
#: wrongly when this file was split out at T124 (as `tests/tooling/fixtures/test_subject.py`: wrong base
#: *and* wrong filename), which turned every sweep here into an exit-4 "no tests ran" — see the class
#: below for why that stayed invisible until `main`.
CHECK = ("fixtures/check_subject.py",)



def _tree_is_at_main() -> bool:
    """Is this working tree at `main`'s commit? The premise both refusal tests rest on.

    **One home, deliberately.** Both tests below need *"this tree is not at main"*, and writing the
    check twice is the §4 redundant-enforcement shape — which is not hypothetical here: the first
    version asked it twice, both times by **branch NAME**, and T125 made the name irrelevant when the
    guard moved to comparing commits. Both copies then agreed on the wrong answer and both fell silent
    on `main` at once.

    Asked the way the guard asks it: HEAD's commit against `origin/main`'s, falling back to a local
    `main`. A tree with no `main` reference at all is not at main.
    """
    import subprocess

    def rev(ref: str) -> str | None:
        done = subprocess.run(
            ["git", "rev-parse", ref], cwd=TOOLING, capture_output=True, text=True
        )
        return done.stdout.strip() if done.returncode == 0 else None

    head = rev("HEAD")
    target = rev("origin/main") or rev("main")
    return head is not None and head == target


def _line_of(fragment: str) -> int:
    lines = SUBJECT.read_text(encoding="utf-8").splitlines()
    hits = [i + 1 for i, line in enumerate(lines) if fragment in line]
    assert len(hits) == 1, (fragment, hits)
    return hits[0]


def _mutation(line: int, old: str, new: str, label: str) -> Mutation:
    return Mutation(path=SUBJECT, line=line, old=old, new=new, label=label)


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
        if _tree_is_at_main():
            pytest.skip("this tree IS at main, so the guard accepts it — by design since T125")

        with pytest.raises(ValueError, match="main"):
            sweep(
                [_mutation(_line_of("return 2.0 * x + 1.0"), "2.0", "2.5", "x")],
                tests=CHECK,
                root=TOOLING,
                verdict=Verdict(reviewing=True),
            )

    def test_the_refusal_names_WHAT_IT_FOUND_not_merely_that_it_refused(self) -> None:
        """§4's refusal-oracle clause: a reviewer handed "not at main" needs to know *which* commit it
        was looking at, because the whole failure mode is believing a stale tree is a current one."""
        import subprocess as sp

        # **The premise, asserted through the one shared helper.** This test reads the refusal's
        # *message*, so it needs a tree that is not at main. Asked by branch NAME it was silently wrong
        # from T125 onward — on CI's detached checkout of a `main` push the tree *is* at main, the guard
        # correctly accepts, no refusal is raised, and the body fell through into a real sweep, where
        # T124's wrong `CHECK` produced an exit-4 "no tests ran". That is how `main` went red.
        if _tree_is_at_main():
            pytest.skip("this tree IS at main, so the guard accepts it — by design since T125")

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


class TestTheSweepPathItselfWorksATMain:
    """The gap that let T124's wrong `CHECK` reach `main` — and it is a domain gap, not a typo.

    Both refusal tests above read a refusal's *message*, so both must skip when the tree **is** at
    `main` — the guard accepts there, by design since T125. That left this file with **no test
    exercising a sweep at main**, which is the one place the guard accepts and the sweep actually runs.
    So a `CHECK` pointing at a non-existent path was invisible on every feature branch (the refusal
    fired first) and surfaced only on `main`, where it turned every sweep into an exit-4 "no tests
    ran". §4's "an oracle must contain the failure in its domain", on the file whose own subject is a
    guard.

    Two tests, deliberately: a cheap always-on invariant that would have caught the copy error the
    moment it was written, and the end-to-end one that proves the accepted path really scores.
    """

    def test_the_CHECK_suite_EXISTS_relative_to_THE_SWEEP_ROOT(self) -> None:
        """Always runs, on any branch — the assertion whose absence cost a red `main`.

        `sweep` runs pytest with `cwd=root`, so `CHECK` is resolved against `TOOLING`, not the repo.
        The broken value (`tests/tooling/fixtures/test_subject.py`) was wrong in both respects at once —
        repo-relative base *and* a filename that never existed — and neither was visible from reading
        it, because a path only looks wrong against the thing that resolves it.
        """
        for relative in CHECK:
            assert (TOOLING / relative).is_file(), (
                f"{relative!r} does not resolve under {TOOLING} — a sweep would collect nothing and "
                "report exit 4, which the instrument refuses as 'no verdict' rather than a kill"
            )

    def test_a_review_sweep_AT_MAIN_is_accepted_and_actually_SCORES(self) -> None:
        """The end-to-end half: where the guard accepts, the sweep must produce a real verdict.

        Skipped off `main` for the inverse reason its siblings skip on it — there the guard refuses
        before any scoring happens. Between them the two branches of `_refuse_unless_at_main` are both
        exercised against the real tree, whichever tree it is.
        """
        if not _tree_is_at_main():
            pytest.skip("off main the guard refuses first; the siblings above cover that branch")

        result = sweep(
            [_mutation(_line_of("return 2.0 * x + 1.0"), "2.0", "2.5", "guarded defect")],
            tests=CHECK,
            root=TOOLING,
            verdict=Verdict(reviewing=True),
        )
        assert result.applied == 1, result.summary()
        assert result.killed == 1, result.summary()
        assert result.errored == (), result.summary()
