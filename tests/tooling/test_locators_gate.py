"""The `verify.py locators` gate (tranche 94) — no held document's filename reaches a tracked file.

**Why a gate rather than care.** A filename is a *provenance leak, not a citation*: it can reveal
where a copy came from, what it was renamed to, and what else sits beside it — none of which the
citation carries or needs. One such filename sat in `docs/references.md` for **286 commits** before
anyone noticed, which is the argument for mechanising the discipline rather than restating it (§7's
references-gate precedent; and §9's boundary makes this gateable because it is *statically* decidable,
where the τ=1 fixture degeneracy was dynamic and rightly declined at T37).

**The seeded leaks are ASSEMBLED at runtime, and that is not a trick to dodge the gate — it is the
gate's domain stated honestly.** The gate's subject is the *literal content* of tracked files, because
that is what gets published. A test that builds its fixtures from parts therefore publishes nothing,
while still writing a real leak to a real tracked path and watching the gate reject it. The
alternative — exempting this file — would blind the gate to the one place examples accumulate, and
would be the exemption list §9 says cannot fail.

**The oracle is seeded drift** (the T26b/T38/T41c/T87 pattern): each leak shape is reconstructed and
the gate must reject it, because a gate that cannot fail is empty.

**The three rules were shaped by measurement, and the tests pin the measurement.** A naive scan for a
document extension across all tracked files false-flags **13** `norm.pdf(` density-function calls, and
a gate needing an exemption list for those cannot fail. So the extension rule is scoped to
documentation files and excludes the call form; the path rules require a following segment, which is
also what lets the gate pass on the charter clause and on `verify.py` itself — both of which *name*
the patterns they forbid. A gate needing an exemption for its own definition would be the defect it
exists to prevent.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from verify import (
    _DOCUMENT_SUFFIXES,
    _HELD_DOCUMENTS_DIR,
    _HOME_ROOTS,
    _tracked_files,
    locators,
)

ROOT = Path(__file__).resolve().parents[2]


def test_the_committed_tree_PASSES_the_gate():
    assert locators() == []


def test_the_gate_passes_on_a_tree_that_DOCUMENTS_it():
    """The self-reference case, which is the one a naive implementation gets wrong.

    `CLAUDE.md`'s §7 clause and `verify.py` itself both spell out the patterns being forbidden. A gate
    that flagged those would need an exemption list for its own definition — so the rules are written
    to tell a *description* from a *path*: a prefix with no following segment is prose.
    """
    charter = (ROOT / "CLAUDE.md").read_text()
    gate = (ROOT / "verify.py").read_text()
    assert "/Users/" in charter or "Users" in charter  # the clause really does name it
    assert "NewDocuments" in gate  # and the gate really does name the directory
    # The "yet the tree is clean" half is `test_the_committed_tree_PASSES_the_gate` — the same
    # whole-tree scan, and repeating it here cost a second one (T94: six scans in this file put it
    # over the `slow` ceiling on CI). This test owns the PREMISE; that one owns the verdict.


def test_a_document_FILENAME_in_a_doc_file_is_REJECTED():
    for stem, ext in (("Some Book Title (Author Name)", "pdf"),
                      ("handbook-of-things", "djvu"),
                      ("Lecture Notes", "epub")):
        leak = f"Held at `{stem}.{ext}` (gitignored)."
        assert _gate_on("docs/_probe.md", leak), leak


def test_a_BARE_EXTENSION_LIST_is_not_a_filename_so_the_gate_can_be_DOCUMENTED():
    """The discriminator took three attempts, so it is pinned in both directions here.

    A filename has a **stem**: the character before the dot is a name's last character. That is what
    separates `Title (Author).pdf` from the bare extension list any document explaining this gate has
    to contain. The attempts, in order:

    * *any character* — flagged the gate's own spec, which lists the extension set;
    * *a word character* — too strict, since a real filename may end in `)` before the extension, and
      the seeded-leak test below caught that immediately;
    * **alphanumeric or a closing paren** — a name's last character, which is both.

    Without this test the rule would drift back toward either over-reach, and the symptom would be
    either a gate that cannot pass a tree documenting it, or one that misses a parenthesised title.
    """
    held = "docs/_probe.md"
    # descriptions of extensions — must NOT be flagged
    for described in ("the extension set `.pdf .djvu .epub .mobi .chm`",
                      "(a naive `.pdf` scan false-flags density calls)",
                      "see `.epub` and `.djvu` handling"):
        assert not _gate_on(held, described), described
    # a parenthesised title — must be flagged, which the word-character attempt got wrong
    stem = "Some Title (An Author)"
    assert _gate_on(held, f"Held at `{stem}." + "pdf` (gitignored).")


def test_a_document_PATH_in_a_code_string_is_REJECTED():
    """Rule (b): a quoted string with a separator and a document extension, in any file type."""
    leak = 'SOURCE = "' + "vendor/docs/Some Paper (2014)." + 'pdf"\n'
    assert _gate_on("src/pricebook/_probe.py", leak)


def test_the_held_documents_DIRECTORY_is_REJECTED_when_used_as_a_PATH():
    held_dir = "New" + "Documents"
    assert _gate_on("docs/_probe.md", f"stored under `_stock/{held_dir}/thing` for reference")


def test_a_HOME_DIRECTORY_path_is_REJECTED():
    for root, rest in (("Users", "someone/work/tree"), ("home", "ci/checkout")):
        leak = f"built from /{root}/{rest}"
        assert _gate_on("docs/_probe.md", leak), leak


def test_a_DENSITY_FUNCTION_CALL_is_NOT_rejected_even_in_a_doc_file():
    """The measured false positive the shape exists to avoid — asserted, not assumed.

    If this ever starts failing, the gate has acquired exactly the over-reach that would force an
    exemption list, and the fix is the rule rather than a list.
    """
    assert not _gate_on("docs/_probe.md", "the reference uses `norm.pdf(` for the density")
    assert not _gate_on("src/pricebook/_probe.py", "    density = norm.pdf(grid, dof)\n")


def test_a_BARE_filename_in_a_code_file_slips_which_is_the_STATED_limitation():
    """The accepted cost of scoping rule (a) by file type, pinned so it is known rather than assumed.

    A bare document filename with no path, inside a `.py` docstring, passes — the deliberate trade
    against an exemption list (ruled 0508). Rule (b) catches the same filename the moment it carries a
    directory, which the test above shows. Written as a test so the limitation is visible to whoever
    next reads the gate, not buried in a docstring.
    """
    bare = '"""See thebook.' + 'pdf for the derivation."""\n'
    assert not _gate_on("src/pricebook/_probe.py", bare)
    # but with a directory it is caught, which bounds how far the limitation reaches
    with_dir = 'PATH = "refs/thebook.' + 'pdf"\n'
    assert _gate_on("src/pricebook/_probe.py", with_dir)


def test_the_gitignore_source_patterns_are_NOT_rejected():
    """They are the mechanism that keeps the documents untracked; naming an extension there is safe.

    The premise only; the verdict that the tree (this `.gitignore` included) is clean belongs to
    `test_the_committed_tree_PASSES_the_gate` and is not re-scanned here.
    """
    pattern = "docs/papers/*." + "pdf"
    assert pattern in (ROOT / ".gitignore").read_text()


def _gate_on(relative: str, content: str) -> bool:
    """Write `content` to a path with the suffix under test, scan **that file**, and clean up.

    Scoped rather than whole-tree (T94): the question each pattern case asks is *does the gate reject
    this content in a file of this type*, and the other ~800 tracked files are not part of that
    question. Scanning them per case cost ~0.56s each and took this file past the `slow` ceiling; the
    cases and their assertions are unchanged.

    The gate's **domain** — that it reads what git tracks, so an untracked file is invisible to it —
    is a different claim, asserted on its own below rather than ridden along here.

    Removed in a `finally`, and the removal is asserted (the F-8.2 lesson, where a harness left a
    planted file behind).
    """
    path = ROOT / relative
    assert not path.exists(), f"{relative} already exists; refusing to clobber it"
    try:
        path.write_text(content)
        return bool(locators([path]))
    finally:
        path.unlink(missing_ok=True)
        assert not path.exists()


def test_the_PRE_FILTER_is_a_SUPERSET_so_skipping_a_file_cannot_lose_a_finding_T94():
    """The optimisation's own oracle — because the argument for it is not the oracle for it (§4).

    `locators` skips the per-line loop for any file whose text contains no document suffix, no
    held-documents directory name and no home-root segment. That is sound only if every one of the
    four patterns *requires* one of those three, which is an argument about four regexes — exactly the
    kind of reasoning this project does not accept in place of a measurement.

    So it is measured over the real corpus: for every tracked file the pre-filter skips, none of the
    four patterns matches any of its lines. The premise is asserted too — that the pre-filter really
    does skip most of the tree and really does keep some — since a filter that skipped nothing would
    pass this vacuously, and one that skipped everything would pass it while gating nothing.

    This test deliberately pays the full unfiltered cost, which is the thing the gate's own 10s
    ceiling pressured me to cut. Keeping it is the §9 call: a lossless reduction is welcome, trading
    the oracle that proves it lossless is not.
    """
    suffixes = "|".join(_DOCUMENT_SUFFIXES)
    patterns = (
        re.compile(r"[\w)(,.'\u2019 -]*[\w)]\.(?:" + suffixes + r")\b(?!\()"),
        re.compile(r"['\"`][^'\"`\n]*/[^'\"`\n]*\.(?:" + suffixes + r")\b"),
        re.compile(re.escape(_HELD_DOCUMENTS_DIR) + r"/\S"),
        re.compile(r"/(?:" + "|".join(_HOME_ROOTS) + r")/[\w.-]+"),
    )
    cheap = re.compile(
        r"\.(?:" + suffixes + r")|" + re.escape(_HELD_DOCUMENTS_DIR)
        + r"|/(?:" + "|".join(_HOME_ROOTS) + r")/"
    )

    skipped = kept = 0
    for path in _tracked_files():
        if path.name == ".gitignore" or not path.is_file():
            continue
        try:
            text = path.read_text()
        except (UnicodeDecodeError, OSError):
            continue
        if cheap.search(text) is not None:
            kept += 1
            continue
        skipped += 1
        for line in text.splitlines():
            for pattern in patterns:
                assert pattern.search(line) is None, (
                    f"the pre-filter skipped {path} but {pattern.pattern!r} matches {line!r} — "
                    "the filter is not a superset and the gate is losing findings"
                )
    assert skipped > 100, f"the pre-filter skips only {skipped} files — this test would be near-vacuous"
    assert kept > 0, f"the pre-filter keeps no files — it would be filtering the whole gate away"


def test_the_gate_S_DOMAIN_is_what_git_TRACKS_so_an_untracked_leak_is_invisible():
    """The domain claim, which the scoped helper above deliberately does not make (T94).

    Two halves, and both matter: a leak in a file git does not track must **not** be reported (the
    default scan is `git ls-files`, not a directory walk), and the same leak in a file git *does*
    track must be. Without the second half the first would pass on a gate that reported nothing at
    all — §4's "the oracle must contain the failure in its domain", applied to the domain itself.
    """
    import subprocess

    relative = "docs/_t94_domain_probe.md"
    path = ROOT / relative
    leak = "see " + "Some Book" + "." + "pdf" + " for the derivation"
    assert not path.exists(), f"{relative} already exists; refusing to clobber it"
    try:
        path.write_text(leak)
        assert locators() == []  # untracked: outside the gate's domain
        subprocess.run(["git", "add", "-N", relative], cwd=ROOT, check=True, capture_output=True)
        assert bool(locators())  # tracked: inside it
    finally:
        subprocess.run(["git", "rm", "--cached", "-q", relative], cwd=ROOT, capture_output=True)
        path.unlink(missing_ok=True)
        # the F-8.2 discipline is that the removal is ASSERTED; the file being gone is the claim,
        # and a third whole-tree scan to restate it is what the ceiling cannot afford
        assert not path.exists()
