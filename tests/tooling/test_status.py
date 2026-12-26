"""The status instrument's own tests (T81). The `mutation_sweep.py` committed-instrument pattern.

**Why this file carries a known-answer test at all.** `status.py` exists to put *counts* on a page,
and re-audit #9 is the reason it is a tool rather than a hand-maintained table: five numbers filed
in that audit's own findings were wrong, every one read off a grep rather than derived (F-9.2). A
generator that miscounts is the same defect with a longer reach, because the page looks
authoritative. So the generator is tested against a **fixture tree whose answers are known by
construction**, and the page is **drift-gated** against the real tree, which is the part that makes
it unable to lie.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from pathlib import Path

import pytest
from status import (
    CURATED_END,
    CURATED_START,
    DEFERRED_REPRESENTATION,
    LIFECYCLE_ROSTER,
    REPRESENTATION_ROSTER,
    mechanical_rows,
    render,
    badges,
    survey,
    verification_counts,
)

ROOT = Path(__file__).resolve().parents[2]


# ============================================================================================
# 1. The known-answer test — a fixture tree whose counts are true by construction.
# ============================================================================================

#: The fixture's own maps, passed explicitly. The generator takes them as arguments rather than
#: falling back to a name heuristic for tests: the first draft kept both paths live and on the REAL
#: tree the fixture fallback fired alongside the production map and invented two asset classes that
#: do not exist. A convenience kept only for the tests had corrupted production's answer.
FIXTURE_CLASSES = {"alpha_swap": "alpha", "beta_option": "beta", "shared_helper": "shared"}
FIXTURE_GREEKS = {"beta_mc_": "beta"}
#: The fixture's risk-module map. `beta_risk` covers beta; `orphan_risk` is deliberately absent so
#: the unclassified-risk report is exercised rather than assumed empty.
FIXTURE_RISK = {"sensitivities": "beta", "beta_risk": "beta"}


def _fixture_tree(root: Path) -> None:
    """A miniature `src/pricebook` with answers known by construction.

    **Two asset classes and a greeks/no-greeks pair, deliberately** (the spec's degeneracy premise):
    a one-class tree makes the classifier trivially right, and a tree where everything has greeks
    cannot tell a working detector from one that returns `True`. The τ=1 shape, in a generator.
    """
    (root / "models").mkdir(parents=True)
    (root / "engine").mkdir()
    (root / "products").mkdir()
    (root / "risk").mkdir()
    (root / "market").mkdir()
    (root / "foundation").mkdir()

    for pkg in ("models", "engine", "products", "risk", "market", "foundation"):
        (root / pkg / "__init__.py").write_text("")

    # two models, two products, three engines -- two of them registered
    (root / "models" / "alpha_model.py").write_text("class AlphaParams: ...\n")
    (root / "models" / "beta_model.py").write_text("class BetaParams: ...\n")
    (root / "products" / "alpha_swap.py").write_text("class AlphaSwap: ...\n")
    (root / "products" / "beta_option.py").write_text("class BetaOption: ...\n")
    (root / "engine" / "alpha_swap.py").write_text(
        "@register(AlphaSwap, AlphaModel)\ndef price_alpha_swap(): ...\n"
    )
    (root / "engine" / "beta_option.py").write_text(
        "@register(BetaOption, BetaModel)\ndef price_beta_option(): ...\n"
    )
    (root / "engine" / "shared_helper.py").write_text("def helper(): ...\n")  # no @register
    # greeks for ONE class only, so the detector must discriminate
    (root / "risk" / "sensitivities.py").write_text(
        "def beta_mc_delta(): ...\ndef beta_mc_vega(): ...\n"
    )


def _manifest(root: Path) -> frozenset[str]:
    """Every path under `root`, relative — the tree's identity, for the teardown guard below."""
    return frozenset(str(p.relative_to(root)) for p in root.rglob("*"))


@pytest.fixture(scope="session")
def base_tree(tmp_path_factory) -> Iterator[Path]:
    """The fixture tree, built **once** for every test that only READS it.

    **Why session scope** (tranche 110): `_fixture_tree` is ~20 small file creations, and rebuilding
    it per test made this file a `slow`-gate ceiling case on Windows — 11.7s against a 10s ceiling on
    `main` at T108, passing the next run, which §9 calls the state not to bank ("its headroom is not
    bankable"). The reduction is **lossless** in §9's sense: identical trees, identical assertions,
    nothing traded for the clock. Safe here because `tests/tooling/` runs **serial** (§9) — a shared
    tree under `-n auto` workers would be a different question.

    **The read-only premise is GUARDED, not assumed.** A shared mutable tree is exactly the
    contamination hazard this split creates, and a test that quietly added a module would corrupt
    every later test's known-answer counts while the suite stayed green — this file's own subject
    matter turned on itself. So the manifest is captured at build and re-checked at teardown: a
    mutation of the shared tree fails the session regardless of which test did it or in what order.
    Tests that genuinely add modules take `mutable_tree` instead.
    """
    root = tmp_path_factory.mktemp("status_base") / "pricebook"
    _fixture_tree(root)
    pristine = _manifest(root)
    yield root
    assert _manifest(root) == pristine, (
        "a test mutated the shared read-only fixture tree, so every later known-answer count in "
        "this file was measured against a contaminated tree — use `mutable_tree` for a test that "
        "adds modules"
    )


@pytest.fixture
def mutable_tree(tmp_path: Path) -> Path:
    """A fresh, isolated fixture tree for a test that ADDS modules to it.

    Per-test by necessity, not by oversight: these tests assert a count or a row *changes* when a
    module appears, so each needs a tree it owns. Six of the file's tests are here and five are on
    `base_tree`; the split is what makes the session fixture's read-only premise true.
    """
    root = tmp_path / "pricebook"
    _fixture_tree(root)
    return root


def test_the_generator_counts_a_FIXTURE_tree_correctly(base_tree):
    """Counts derived by the tool, against counts true by construction."""
    inventory = survey(base_tree, FIXTURE_CLASSES, FIXTURE_GREEKS, FIXTURE_RISK)

    assert inventory.models == 2, inventory
    assert inventory.products == 2, inventory
    assert inventory.engines == 3, inventory
    assert inventory.registry_pairs == 2, inventory


def test_the_generator_DISCRIMINATES_between_asset_classes_and_greeks(base_tree):
    """The premise that makes the test above non-vacuous: the classifier does real work.

    A generator that put every engine in one bucket, or reported greeks for everything, would pass
    a single-class fixture. So the fixture has two classes and exactly one of them has greeks.
    """
    inventory = survey(base_tree, FIXTURE_CLASSES, FIXTURE_GREEKS, FIXTURE_RISK)

    assert set(inventory.engines_by_class) == {"alpha", "beta"}, inventory.engines_by_class
    assert inventory.engines_by_class["alpha"] == 1
    assert inventory.engines_by_class["beta"] == 1
    # greeks exist for beta only -- the discriminating assertion
    assert inventory.greeks_by_class == {"beta"}, inventory.greeks_by_class
    # and as a COUNT, because the claim this instrument first falsified was a count: the fixture
    # plants two greek functions, so a detector returning a bare flag would pass and be wrong.
    assert inventory.greek_functions == {"beta": 2}, inventory.greek_functions


def test_book_level_RISK_is_detected_per_class_and_the_unmapped_is_REPORTED(mutable_tree):
    """Greeks and risk coverage are **generated, not curated** — ruled at T81's review (0440).

    The reason is a measurement, not a preference: the hand-curated greeks cell read "Black MC only"
    and was wrong on this instrument's first run against the tree (`digital_mc_delta` exists, so it
    is four functions over two payoffs). A cell that *can* be detected and is instead typed in is
    the folklore §7 draws its line against. So the risk column is derived from an explicit module
    map, and — as with the engine classifier — **an unmapped module is reported, never dropped**,
    because a risk table that silently omits what it cannot place reads as "no risk here".
    """
    (mutable_tree / "risk" / "beta_risk.py").write_text("def beta_cva(): ...\n")
    (mutable_tree / "risk" / "orphan_risk.py").write_text("def orphan(): ...\n")
    inventory = survey(mutable_tree, FIXTURE_CLASSES, FIXTURE_GREEKS, FIXTURE_RISK)

    assert inventory.risk_by_class == {"beta": ("beta_risk", "sensitivities")}, inventory.risk_by_class
    # the discriminating half: alpha has engines but NO risk, so the column is not trivially full
    assert "alpha" not in inventory.risk_by_class, inventory.risk_by_class
    # and the unmapped module surfaces rather than vanishing
    assert inventory.unclassified_risk == ("orphan_risk",), inventory.unclassified_risk


def test_an_UNCLASSIFIED_engine_is_reported_not_silently_dropped(mutable_tree):
    """A generator that drops what it cannot classify reports a smaller, cleaner, wrong tree.

    This is the applied-count discipline (§9) in a counting tool: an engine the classifier does not
    recognise must appear in `unclassified`, because the alternative is a page that looks complete.
    """
    (mutable_tree / "engine" / "zeta_widget.py").write_text(
        "@register(ZetaWidget, ZetaModel)\ndef price_zeta_widget(): ...\n"
    )
    inventory = survey(mutable_tree, FIXTURE_CLASSES, FIXTURE_GREEKS, FIXTURE_RISK)

    assert inventory.engines == 4
    assert "zeta_widget" in inventory.unclassified, inventory.unclassified
    # and the classified counts did NOT absorb it
    assert sum(inventory.engines_by_class.values()) == 2


def test_the_REPRESENTATION_roster_is_detected_and_DISCRIMINATES(mutable_tree):
    """R1's column fills itself — and the detector must be able to say "no".

    Added at T82, when `trade` first appeared and the generator reported it as an **unclassified
    engine** — correct behaviour (reported, not dropped) with the wrong framing: representation is
    cross-asset by design, not an asset class that failed to classify. It gets a roster instead,
    **detected by presence** per the 0440 ruling (if it can be detected, it must be), so R1.2–R1.5
    fill it without a hand edit.

    The discriminating half: the fixture tree declares **none** of the roster, so a detector that
    returned `True` by default would fail here. The real tree has exactly one.
    """
    empty = survey(mutable_tree, FIXTURE_CLASSES, FIXTURE_GREEKS, FIXTURE_RISK)
    assert set(empty.representation.values()) == {False}, empty.representation

    # and it flips on presence, not on the roster merely naming the type
    (mutable_tree / "products" / "trade.py").write_text("class Trade: ...\n")
    with_trade = survey(mutable_tree, FIXTURE_CLASSES, FIXTURE_GREEKS, FIXTURE_RISK)
    assert with_trade.representation["Trade"] is True
    assert with_trade.representation["Position"] is False


def test_a_DEFERRED_row_is_shown_but_NOT_COUNTED_in_the_R1_target(base_tree):
    """The deferred row's two behaviours, both of which went unoracled when T86 added them (F-10.2).

    A deferred type is one that was **considered and declined** — shown on the scoreboard so the
    decision stays visible, but outside the R1 target, so it must not move the count. Re-audit #10
    found that mutating the built-count to include deferred rows **survived the whole suite**: it is
    invisible while the deferred type does not exist, and the behaviours differ only once it does —
    which is the state no fixture had.
    """
    rows = "\n".join(
        mechanical_rows(base_tree, FIXTURE_CLASSES, FIXTURE_GREEKS, FIXTURE_RISK)
    )
    target = len(REPRESENTATION_ROSTER)
    assert f"0 of {target} built" in rows, rows
    for name, _ in DEFERRED_REPRESENTATION:
        assert f"| `{name}` | deferred |" in rows, rows


def test_a_deferred_type_that_IS_built_FLIPS_the_row_and_still_does_not_count(mutable_tree):
    """The docstring's own claim, now asserted — *"if one is ever built the row flips by itself"*.

    That sentence sat in `status.py` unverified, and the mutation hard-coding the mark to `"deferred"`
    survived the suite: a doc asserting a practice nothing checks, which is the project's own named
    defect one tier down from the charter. Both halves are pinned here — the row flips to **yes**, and
    the **count does not move**, because a built-but-deferred type is still outside the R1 target.
    """
    root = mutable_tree
    deferred_name = DEFERRED_REPRESENTATION[0][0]
    (root / "products" / "deferred_piece.py").write_text(f"class {deferred_name}: ...\n")

    inventory = survey(root, FIXTURE_CLASSES, FIXTURE_GREEKS, FIXTURE_RISK)
    assert inventory.representation[deferred_name] is True

    rows = "\n".join(mechanical_rows(root, FIXTURE_CLASSES, FIXTURE_GREEKS, FIXTURE_RISK))
    assert f"| `{deferred_name}` | **yes** |" in rows, rows
    assert f"0 of {len(REPRESENTATION_ROSTER)} built" in rows, rows
    assert f"1 of {len(REPRESENTATION_ROSTER)} built" not in rows, rows


def test_the_deferred_mark_is_DERIVED_from_detection_and_the_count_is_not(base_tree, mutable_tree):
    """The second killer for both F-10.2 mutations, from the paired states rather than one of them.

    §9 prefers a second independent killer for a hole a re-audit has just found, and each of the two
    tests above kills only via the built state. This one compares the **two states directly**: the
    mark must differ between them (so it cannot be hard-coded) while the count must not (so the
    deferred row cannot leak into the R1 target). One assertion per mutation, from the contrast.
    """
    # `unbuilt` is the SHARED tree (read only) and `built` the isolated one that gains a module —
    # the paired states this oracle compares, now one build instead of two.
    unbuilt, built = base_tree, mutable_tree
    name = DEFERRED_REPRESENTATION[0][0]
    (built / "products" / "deferred_piece.py").write_text(f"class {name}: ...\n")

    def row_and_count(root: Path) -> tuple[str, str]:
        rows = "\n".join(mechanical_rows(root, FIXTURE_CLASSES, FIXTURE_GREEKS, FIXTURE_RISK))
        row = next(line for line in rows.splitlines() if line.startswith(f"| `{name}`"))
        count = next(line for line in rows.splitlines() if "built.**" in line)
        return row, count

    unbuilt_row, unbuilt_count = row_and_count(unbuilt)
    built_row, built_count = row_and_count(built)

    assert unbuilt_row != built_row, (unbuilt_row, built_row)   # the mark is derived, not fixed
    assert built_count == unbuilt_count, (unbuilt_count, built_count)   # the count is unmoved


# ============================================================================================
# 2. The drift gate — the anti-folklore guarantee.
# ============================================================================================

def test_the_committed_status_page_MATCHES_a_fresh_generation():
    """**The gate that makes the page unable to lie.** A stale `STATUS.md` fails here.

    The hand-maintained draft this replaces went stale **within hours** of being written (it said
    "T78 in review" after T78 merged), which is why §7's guarded-not-folklore line applies to a
    status page as much as to a convention. The curated rows between the markers are exempt — they
    are judgement, refreshed at each re-audit — and everything else is compared byte for byte.
    """
    page = (ROOT / "docs" / "STATUS.md").read_text()
    # regenerated exactly as `main` does, counts included: at T94 this test called `render` WITHOUT
    # them and so compared the committed page against a generation missing a row it has — which is
    # the drift gate drifting from the generator it guards. It failed loudly, which is why the
    # verification row is an explicit argument rather than one the generator omits when it cannot
    # derive it; a silently-omitted row would have made this comparison pass on a page losing it.
    fresh = render(ROOT / "src" / "pricebook", page, counts=verification_counts(ROOT))
    assert page == fresh, (
        "docs/STATUS.md is stale — regenerate it with `python tests/tooling/status.py --write`"
    )


def test_the_three_VERIFICATION_COUNTS_are_PARSED_from_the_artifacts_that_own_them(tmp_path):
    """The counts' own known-answer test — a parser is code too (§4), not just a convenience.

    Each count has exactly one owner: the floor in `verify.py`, the gate list in `CLAUDE.md` §9, the
    re-audit rows in `docs/audit_log.md`. Planted values prove the function reads *those* places and
    computes the right thing — in particular that `ruff` and `pyright` are excluded from the gate
    count (§9 calls them standalone steps, not `verify.py` subcommands), which a plain count of
    backticked names would get wrong by two.
    """
    (tmp_path / "verify.py").write_text("x = 1\nTEST_FLOOR = 4242\ny = 2\n")
    (tmp_path / "CLAUDE.md").write_text(
        "- **`verify.py`**: `acyclic` · `layers` · `slow` · `tests` (floored) · `ruff` · "
        "`pyright`. CI runs ubuntu + windows.\n"
    )
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "audit_log.md").write_text(
        "| re-audit | at version |\n"
        "| #1 (**complete**) | v0.27.0 |\n"
        "| #2 (**complete**) | v0.35.0 |\n"
        "| #3 (**scope set**) | v0.40.0 |\n"
        "some prose mentioning #4 which is not a row\n"
    )
    tests, gates, audits = verification_counts(tmp_path)
    assert tests == 4242
    assert gates == 4  # acyclic, layers, slow, tests — ruff and pyright excluded
    # **`complete` rows only.** The first version counted every `| #N (` row, so the moment a
    # re-audit's SCOPE was opened ahead of its sweep the public badge claimed one more whole-tree
    # re-audit than had happened. A published count must mean what a reader takes it to mean, so the
    # fixture plants a `scope set` row and it must NOT be counted.
    assert audits == 2  # the two COMPLETE rows — the open one and the prose mention excluded


def test_the_verification_counts_REFUSE_rather_than_guess_when_an_owner_changes_shape(tmp_path):
    """A missing owner is a loud failure, never a zero — a count of 0 would read as a real answer.

    The §9 can't-fail shape: if `TEST_FLOOR` were renamed, returning 0 (or omitting the row) would
    let a page claim "0 tests floored" or quietly drop the claim, and the drift gate would then be
    comparing two pages that agree about nothing.
    """
    (tmp_path / "CLAUDE.md").write_text("- **`verify.py`**: `acyclic`. CI runs ubuntu.\n")
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "audit_log.md").write_text("| #1 (x) | y |\n")

    (tmp_path / "verify.py").write_text("THE_FLOOR_WAS_RENAMED = 10\n")
    with pytest.raises(AssertionError, match="TEST_FLOOR"):
        verification_counts(tmp_path)

    (tmp_path / "verify.py").write_text("TEST_FLOOR = 10\n")
    (tmp_path / "CLAUDE.md").write_text("the gate list was reworded away\n")
    with pytest.raises(AssertionError, match="gate list"):
        verification_counts(tmp_path)


def test_the_COMMITTED_BADGE_PAYLOADS_match_a_fresh_generation_T95():
    """The drift gate, extended to the badges — a README number is still a number.

    The badges exist because a hand-typed count on the README is the same defect as a hand-typed count
    in `STATUS.md`'s curated half, one audience further out: the README hard-coded a version once and
    went stale at "v0.0.0". Generating them is only half the fix; without this comparison the
    generated files could sit stale in the tree and the badges would lie to every visitor while the
    page beside them stayed honest.
    """
    for relative, text in badges(ROOT).items():
        path = ROOT / relative
        assert path.is_file(), f"{relative} is missing — run `python tests/tooling/status.py --write`"
        assert path.read_text() == text, (
            f"{relative} is stale — run `python tests/tooling/status.py --write`"
        )


def test_the_badges_carry_the_NUMBERS_and_not_the_CLAIMS_T95():
    """The split is deliberate: a measurement gets a live feed, a claim does not.

    `version`, `tests` and `re-audits` move, so they are generated. `license`, `python`,
    `mutation-tested` and `oracle-verified` are constants or claims — a live feed for them would be
    ceremony, and the README states them statically. Asserted so a later hand-typed *number* cannot
    quietly join the static group, which is the drift this whole mechanism exists to prevent.
    """
    assert set(badges(ROOT)) == {
        "docs/badges/version.json",
        "docs/badges/tests.json",
        "docs/badges/re-audits.json",
    }
    payloads = {k: json.loads(v) for k, v in badges(ROOT).items()}
    for relative, payload in payloads.items():
        assert payload["schemaVersion"] == 1, relative
        assert payload["message"], relative
    # each generated badge's message is a NUMBER (or a version), never prose — prose means a claim
    # has crept into the generated set, where it would imply a measurement that is not happening
    assert payloads["docs/badges/tests.json"]["message"].isdigit()
    assert payloads["docs/badges/re-audits.json"]["message"].isdigit()
    assert re.fullmatch(r"\d+\.\d+\.\d+", payloads["docs/badges/version.json"]["message"])


def test_the_VERSION_badge_tracks_the_package_and_cannot_be_typed_T95():
    """The specific staleness this replaces: the README said v0.0.0 while the package said otherwise."""
    import pricebook

    assert json.loads((ROOT / "docs" / "badges" / "version.json").read_text())["message"] == (
        pricebook.__version__
    )


def test_the_drift_gate_FAILS_on_a_planted_divergence(mutable_tree):
    """A gate asserted to work rather than assumed — F-9.1's discipline, applied to a new gate.

    §9's rule is that a gate which cannot fail is not a gate. So the divergence is planted and the
    comparison must redden: a committed page whose mechanical rows disagree with the tree is caught.
    """
    page = render(mutable_tree, _seed_template(), FIXTURE_CLASSES, FIXTURE_GREEKS, FIXTURE_RISK)

    # the tree gains a model; the committed page does not know
    (mutable_tree / "models" / "gamma_model.py").write_text("class GammaParams: ...\n")
    assert render(mutable_tree, _seed_template(), FIXTURE_CLASSES, FIXTURE_GREEKS, FIXTURE_RISK) != page

    # and the real page's own comparison would redden the same way
    corrupted = page.replace("models", "moduls", 1)
    assert corrupted != render(mutable_tree, _seed_template(), FIXTURE_CLASSES, FIXTURE_GREEKS, FIXTURE_RISK)


def test_the_CURATED_region_is_preserved_VERBATIM(base_tree):
    """The judgement half survives regeneration untouched — that is the whole split.

    The mechanical rows are the tool's; the asset-class readiness, the bibliography and the 1.0
    scorecard are Cowork's, refreshed by hand at each re-audit. If regeneration rewrote them the
    tool would be destroying the only part it cannot derive.
    """
    curated = "## Hand-written\n\nA judgement the tool cannot derive: **●●● deep**.\n"
    template = f"{CURATED_START}\n{curated}{CURATED_END}\n"
    out = render(base_tree, template, FIXTURE_CLASSES, FIXTURE_GREEKS, FIXTURE_RISK)
    assert curated in out, out


# ============================================================================================
# 3. Idempotence.
# ============================================================================================

def test_generating_TWICE_is_byte_identical(base_tree):
    """No timestamp churn: a page that changed on every run would make the drift gate meaningless."""
    first = render(base_tree, _seed_template(), FIXTURE_CLASSES, FIXTURE_GREEKS, FIXTURE_RISK)
    second = render(base_tree, first, FIXTURE_CLASSES, FIXTURE_GREEKS, FIXTURE_RISK)
    assert first == second


def test_the_real_page_is_also_idempotent():
    page = (ROOT / "docs" / "STATUS.md").read_text()
    once = render(ROOT / "src" / "pricebook", page)
    assert once == render(ROOT / "src" / "pricebook", once)


def _seed_template() -> str:
    return f"# fixture\n\n{CURATED_START}\n## curated\n\nkept.\n{CURATED_END}\n"


# ============================================================================================
# 4. The IP constraint — structure and status only.
# ============================================================================================

def test_the_page_carries_NO_formula_or_source_content():
    """`STATUS.md` is tracked and may later render publicly, so it carries structure only.

    `_stock/` is gitignored because the sources are copyrighted; a status page that leaked a
    transcribed formula or a source line would undo that by the back door. The mechanical rows are
    counts and module names by construction — this asserts it rather than trusting it.
    """
    mechanical = "\n".join(mechanical_rows(ROOT / "src" / "pricebook"))
    for forbidden in ("math.", "def ", "return ", "\\frac", "eq (", "§"):
        assert forbidden not in mechanical, (forbidden, mechanical[:400])


def test_the_LIFECYCLE_roster_is_detected_and_its_FORECAST_row_reads_as_OWED(mutable_tree):
    """R4's column (ruled by Cowork 0605), filled by presence like R1-R3 — and the forecast row is
    the half that matters, because a roster listing only what exists would read "4 of 4 built" and so
    "R4 done" while the capstone is owed.

    The discriminating half, as for R1: the fixture tree declares **none** of the roster, so a
    detector returning `True` by default fails here. Then one name is planted and exactly one row
    flips, which is what proves detection is per-name rather than per-roster.
    """
    empty = survey(mutable_tree, FIXTURE_CLASSES, FIXTURE_GREEKS, FIXTURE_RISK)
    assert set(empty.lifecycle.values()) == {False}, empty.lifecycle

    (mutable_tree / "shell").mkdir(exist_ok=True)
    (mutable_tree / "shell" / "lifecycle.py").write_text("def advance(book, to, market): ...\n")
    one = survey(mutable_tree, FIXTURE_CLASSES, FIXTURE_GREEKS, FIXTURE_RISK)
    assert one.lifecycle["advance"] is True
    assert one.lifecycle["exercise"] is False
    assert one.lifecycle["live_book_report"] is False, (
        "R4.5 is the FORECAST row -- it must read owed until the capstone lands, or the scoreboard "
        "announces R4 complete one tranche early"
    )


def test_the_R4_column_counts_the_FORECAST_row_in_its_TARGET_and_not_in_its_BUILT(base_tree):
    """The forecast row's arithmetic, which is where a scoreboard lies if it lies: the owed capstone
    belongs in the denominator (so the column shows work remaining) and never in the numerator.

    Asserted on the rendered rows rather than the survey, because the rendering is what a reader sees
    and the two could disagree — the F-10.2 shape, where a deferred row's count behaviour went
    unoracled because no fixture had the state that separates them.
    """
    rows = "\n".join(
        mechanical_rows(base_tree, FIXTURE_CLASSES, FIXTURE_GREEKS, FIXTURE_RISK)
    )
    assert f"0 of {len(LIFECYCLE_ROSTER)} built" in rows, rows
    assert "| `live_book_report` | — |" in rows, rows


def test_NETTING_is_classified_CREDIT_against_the_REAL_tree_not_only_the_committed_page():
    """`netting`'s classification, given a killer independent of the drift gate.

    Dropping it from `RISK_MODULES` silently returns it to the unclassified list, and until now only
    the committed-page comparison noticed — a single-killer, so deleting that one test would reopen
    the hole with the suite green (§9). This reads the **real tree** through the renderer instead, so
    the two killers fail for different reasons: one if the page drifts from the generator, this one if
    the generator stops classifying.
    """
    rows = "\n".join(mechanical_rows(ROOT / "src" / "pricebook"))
    credit = next(line for line in rows.splitlines() if line.startswith("| credit |"))
    assert "`netting`" in credit, credit
    unclassified = next(
        line for line in rows.splitlines() if line.startswith("**Unclassified risk modules")
    )
    assert "`netting`" not in unclassified, unclassified
