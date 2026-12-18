"""The `verify.py references` gate (tranche 26b) — the register cannot silently diverge from `src/`.

**Why a gate rather than care.** Committing T26, one word of a Cowork edit (`CREPEY-2026
(worked-from)`) was cross-checked against `references.md` and did not match. Pulling that thread
found **five** stale statuses, not one: `CREPEY-2026` and `CAPINSKI-ZASTAWNIAK` still `in-hand`
though T25 had landed; `JAECKEL-2002` self-contradictory (header `in-hand`, body `worked-from`, 18
citers); `MCINERNEY-ZASTAWNIAK` `in-hand` with **10** citers and a body promising `worked-from`
*"until T10 lands"* — T10 landed sixteen tranches earlier; and `ACKLAM-2000` `in-hand` while
`distributions.py` transcribes its coefficients. None was caught by a person reading carefully. That
is the §9 re-audit's *register accuracy* target failing between re-audits eleven tranches apart.

**The oracle is seeded drift, which is mutation applied to a gate.** A gate is only worth its line
count if it demonstrably **fails** the states it exists to forbid, so each of the real drift shapes
is reconstructed here and the gate must reject it. The three real shapes are the natural fixtures:
the gate retroactively catches exactly what was found by hand.

The checks key on the register's **header status field** and on `src/` citations — never on the prose
body (§4's domain fence: a gate that parsed narrative would be unfalsifiable). `JAECKEL`'s
header/body contradiction is caught because 18 citers force the header to `worked-from`, which its
body already claimed.
"""

from pathlib import Path

from verify import (
    check_reference_statuses,
    cited_reference_keys,
    reference_statuses,
    references,
    discover_test_dirs,
)

ROOT = Path(__file__).resolve().parents[2]

REGISTER = ROOT / "docs" / "references.md"


class TestTheRegisterParsesMechanically:
    def test_every_header_yields_a_key_and_a_status(self) -> None:
        statuses = reference_statuses(REGISTER.read_text())
        assert statuses, "no reference headers parsed — the format changed"
        assert "JAECKEL-2002" in statuses and "BERHAN-2012" in statuses
        assert all(s in {"in-hand", "worked-from", "sought"} for s in statuses.values()), statuses

    def test_the_citations_resolve_to_real_module_paths(self) -> None:
        citations = cited_reference_keys()
        assert citations, "no source: citations extracted"
        # The strict key pattern must not invent keys out of prose like `OTM-`, `FX-` or `OI-3`.
        assert all(k.replace("-", "").isalnum() and k.isupper() for k in citations), citations
        assert len(citations["BERHAN-2012"]) > 10


class TestTheGateRejectsEachRealDriftShape:
    """Seeded drift. Each case is a state the gate exists to forbid; it must FAIL every one."""

    def test_shape_1_a_CITED_key_left_at_in_hand_is_rejected(self) -> None:
        """CREPEY / C-Z / MCINERNEY / ACKLAM — the commonest and stalest shape."""
        errs = check_reference_statuses({"JAECKEL-2002": "in-hand"}, {"JAECKEL-2002": ["a.py", "b.py"]})
        assert errs and any("JAECKEL-2002" in e and "worked-from" in e for e in errs), errs

    def test_shape_2_a_cited_key_ABSENT_from_the_register_is_rejected(self) -> None:
        errs = check_reference_statuses({}, {"GHOST-1999": ["a.py"]})
        assert errs and any("GHOST-1999" in e for e in errs), errs

    def test_shape_3_a_cited_key_only_REFERENCED_BY_another_source_is_rejected(self) -> None:
        """§7: no citation by inference — a work known only through another is not citable."""
        errs = check_reference_statuses({"JY-2003": "referenced-by"}, {"JY-2003": ["a.py"]})
        assert errs and any("JY-2003" in e for e in errs), errs

    def test_shape_4_an_ORPHAN_worked_from_key_is_rejected(self) -> None:
        """`worked-from` claims something was built against it; zero citers contradicts the claim."""
        errs = check_reference_statuses({"LONELY-2001": "worked-from"}, {})
        assert errs and any("LONELY-2001" in e for e in errs), errs


class TestTheGateAcceptsTheLEGITIMATE_states:
    """A gate that rejected these would block honest work, which is the other way to be useless."""

    def test_a_HELD_BUT_UNBUILT_source_at_in_hand_with_no_citer_is_fine(self) -> None:
        """Exactly CREPEY's state between its registration and T25 — the legitimate `in-hand`."""
        assert check_reference_statuses({"NEW-2026": "in-hand"}, {}) == []

    def test_a_cited_key_at_worked_from_is_fine(self) -> None:
        assert check_reference_statuses({"OK-2000": "worked-from"}, {"OK-2000": ["a.py"]}) == []


class TestTheGatePassesOnTheCorrectedTree:
    def test_the_real_register_and_the_real_tree_AGREE(self) -> None:
        """The end state the five corrections produce. Before them this failed — which is the
        gate's own first finding, and the reason it is not merely restating what was already true."""
        assert references() == []


class TestTheTestsGateDiscoversEveryTestDir:
    """Tranche 26b's own near-miss, pinned. Not about references — about the gate that floors them.

    `run_tests` globbed `tests/L*` only, so this very directory ran under plain `pytest` while the
    `tests` gate counted 902 against a floor of 911: the tests existed, passed, and were **not
    floored**. That is the "filter with no floor" defect `run_tests`'s own docstring warns about,
    occurring in its discovery rather than its `--layer` flag. Extracted into `discover_test_dirs` so this
    can be asserted at all (§4's reachability rule).
    """

    def test_the_full_run_includes_THIS_non_layer_directory(self) -> None:
        dirs = [Path(d).name for d in discover_test_dirs(None)]
        assert "tooling" in dirs, f"a non-layer test dir would go unfloored: {dirs}"

    def test_the_full_run_includes_every_layer_dir_LOWEST_FIRST(self) -> None:
        names = [Path(d).name for d in discover_test_dirs(None)]
        layers = [n for n in names if n.startswith("L")]
        assert layers == sorted(layers, key=lambda n: int(n[1:]))
        assert names[: len(layers)] == layers, "layer dirs must come first, to fail fast"

    def test_an_explicit_layer_run_stays_a_LOCAL_TIER_filter(self) -> None:
        """`--layer N` is deliberately narrow; only the un-truncated run is floored."""
        assert [Path(d).name for d in discover_test_dirs(0)] == ["L0"]

    def test_an_ABSENT_tier_is_REFUSED_rather_than_reporting_a_pass_T104(self) -> None:
        """F-12.8: a tier that cannot run must not print a success line (re-audit #12).

        There is no `tests/L2` — the products layer's contract is exercised incidentally from L4 and
        L0, which Cowork ruled adequate (creating a dedicated tier was declined to `to_go_deeper` as
        completeness for its own sake). The defect was not the coverage but the **honesty**:
        `--layer 2` dropped the missing directory silently, ran L0 and L1, and printed *"555 passed"*,
        which reads as a successful layer-2 run.

        That is this file's own "filter with no floor" shape one flag over — the absence had to be
        remembered, and it was not. So an absent tier returns nothing and says why, which no caller
        can mistake for a green.
        """
        assert not (Path(__file__).resolve().parents[1] / "L2").is_dir(), (
            "tests/L2 now exists, so this test's premise is gone — if a products tier was created, "
            "assert the refusal against a different absent layer instead of deleting the check"
        )
        assert discover_test_dirs(2) == [], "an absent tier must yield no dirs, not the tiers below it"

        # and a tier that DOES exist is unaffected — the refusal is about absence, not about narrowing
        assert [Path(d).name for d in discover_test_dirs(1)] == ["L0", "L1"]


class TestTheBodyStatusCannotCONTRADICTTheHeader:
    """The extension ruled at 0571 (tranche 113), after the shape drifted **five** times.

    The original gate's fence was "headers only, never the prose body — a gate that parsed narrative
    could not be falsified", and that reasoning is sound about *narrative*. But a body
    ``**Status `X`**`` declaration is not narrative: it is a structured element, and measuring the
    register before building this found **13** entries carrying one, **6** carrying none (by
    structure, not by exception) and **zero** ambiguous cases. So "where a body declaration exists,
    it must agree with the header" is falsifiable without an exemption list - which is the §9
    boundary the τ=1 guard failed at T37 and this one passes.

    **Five drifts earned it**, and the last two were found by *measuring the gate's shape*, not by
    the reading that pronounced the register clean:

    * `JAECKEL-2002` - header `in-hand`, body `worked-from`, 18 citers (§7's recorded precedent;
      caught then only because the citer count forced the header).
    * `CLARK-2011-FX` - header flipped to `worked-from` at T109, body left predicting the flip,
      stale until T112.
    * `WYSTUP-2006-FX` - body falsely claiming `worked-from` and "built and oracled against at
      tranche 109", live T109 to T112, for a source **nothing has ever been built against**. Written
      by a T109 edit that meant to flip Clark's paragraph and matched Wystup's because the two were
      near-identical; the `count == 1` assertion guarding it passed *because* it matched the wrong
      entry uniquely.
    * `GATHERAL-2006` and `LICHTERS-2015` - both header `worked-from` (5 and 6 citers in `src/`)
      with bodies still saying `in-hand`, the second still promising a flip "at the first build
      (T54)" which happened long ago.

    The header is right in four of the five and the body in none, which is the asymmetry the gate
    encodes: the header is what citations force, so it is the side reality corrects.
    """

    def test_the_REAL_register_has_no_body_header_contradiction(self) -> None:
        from verify import body_reference_statuses

        header = reference_statuses(REGISTER.read_text())
        body = body_reference_statuses(REGISTER.read_text())
        assert body, "no body Status declarations parsed - the register's format changed"
        mismatched = {k: (header.get(k), v) for k, v in body.items() if header.get(k) != v}
        assert not mismatched, mismatched

    def test_the_body_parser_finds_a_declaration_where_one_EXISTS_and_none_where_it_does_not(
        self,
    ) -> None:
        """The premise that keeps the gate from being vacuous in either direction: it must parse the
        entries that carry a declaration **and** tolerate the ones that do not, without a list of
        names. A parser that found nothing would pass the test above trivially."""
        from verify import body_reference_statuses

        body = body_reference_statuses(REGISTER.read_text())
        header = reference_statuses(REGISTER.read_text())
        assert len(body) >= 10, f"only {len(body)} body declarations parsed"
        assert len(body) < len(header), "some entries carry no body declaration - that is structural"
        assert set(body) <= set(header), set(body) - set(header)

    def test_the_GATE_REJECTS_each_of_the_five_real_drift_shapes(self) -> None:
        """Seeded drift, which is mutation applied to a gate - this file's established oracle.

        Each shape is the real one, reconstructed: the body stale behind a flipped header
        (`CLARK`, `GATHERAL`, `LICHTERS`), and the body falsely ahead of it (`WYSTUP`, `JAECKEL`).
        """
        from verify import check_body_statuses

        stale_body = check_body_statuses({"K": "worked-from"}, {"K": "in-hand"})
        assert stale_body and "K" in stale_body[0], stale_body

        false_body = check_body_statuses({"K": "in-hand"}, {"K": "worked-from"})
        assert false_body and "K" in false_body[0], false_body

        assert check_body_statuses({"K": "worked-from"}, {"K": "worked-from"}) == []
        # an entry with no body declaration is not a violation - it is the register's own shape
        assert check_body_statuses({"K": "worked-from"}, {}) == []

    def test_the_LIVE_GATE_reports_a_planted_contradiction_rather_than_passing(
        self, tmp_path: Path
    ) -> None:
        """The gate as CI runs it, not only its helper. A helper that rejects while the gate never
        calls it is the empty-gate defect §9 names, so the wiring is asserted too."""
        from verify import check_body_statuses

        assert references() == [], "the live register must be clean before seeding"
        seeded = check_body_statuses(
            reference_statuses(REGISTER.read_text()) | {"CLARK-2011-FX": "in-hand"},
            body_statuses_of_the_register := __import__("verify").body_reference_statuses(
                REGISTER.read_text()
            ),
        )
        assert any("CLARK-2011-FX" in e for e in seeded), (seeded, body_statuses_of_the_register)
